# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Up N Down. Plan jumps to collect flags and land on other cars."""

from functools import cache
from itertools import product
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    DF,
    DOWN,
    FIRE,
    NOOP,
    UF,
    UP,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._vision import associate, playfield_residual, window_reduce

type _Point = tuple[float, float]
type _Lanes = tuple[int, int]


# Read both roads. A scan line is either repeated or mirrored
# in the other half of the TV.
@cache
def _lanes() -> tuple[np.ndarray, ...]:
    left, copy, d = np.asarray(
        list(product(range(8, 81, 4), (-1, 1), (-1, 1)))
    ).T
    right = np.where(copy > 0, left + 80, 160 - left)
    dx = left - left[:, None]
    other = right - right[:, None]
    link = (abs(dx) <= 4) & (abs(other) <= 4) & ((dx == 0) | (np.sign(dx) == d))
    cost = (
        1.0 * (copy[:, None] != copy)
        + 0.75 * (d[:, None] != d)
        + 0.75 * ((copy * d)[:, None] != copy * d)
        + 0.5 * (dx == 0)
        + 0.5 * (other == 0)
    )
    cost[~link] = np.inf
    take = np.argsort(cost, kind="stable")[:, : int(link.sum(1).max())]
    return (
        left,
        right,
        d,
        d * copy,
        take,
        np.take_along_axis(cost, take, axis=1),
    )


@cache
def _edges() -> tuple[np.ndarray, ...]:
    centers = np.arange(8, 153, 4)
    return tuple(
        np.rint((centers + r) * 0.525).astype(int).clip(0, 84)
        for r in (-14, -10, -6, 6, 10, 14)
    )


_TINTS = np.array([64, 74, 95, 122, 148, 170, 214], "h")
_SCAN = (np.arange(123, 35, -4) * 0.4).astype(int)


def _map(f: np.ndarray, x: float, sign: int) -> list[_Lanes]:
    a, b, c, d, e, g = _edges()
    # A road is several pixels wide and nearly uniform in shade.
    ink = abs(f[_SCAN, :, None].astype("h") - _TINTS) <= 1
    ends = np.pad(ink.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    mass = (
        ends[:, d]
        - ends[:, c]
        - 0.8 * (ends[:, b] - ends[:, a] + ends[:, g] - ends[:, e])
    )
    score = mass.max(2) / 6.0
    left, right, to_left, to_right, follow, toll = _lanes()
    road = (
        score[:, (left - 8) // 4] + score[:, np.minimum(36, (right - 8) // 4)]
    )
    value = road[-1]
    choices = []
    ids = np.arange(left.size)
    for row in road[-2::-1]:
        offer = value[follow] - toll
        take = offer.argmax(1)
        choices.append(follow[ids, take])
        value = row + 0.96 * offer[ids, take]
    gap = np.minimum(
        abs(left - x) / 2 + (to_left != sign),
        abs(right - x) / 2 + (to_right != sign),
    )
    u = int(np.argmax(value - np.minimum(gap, 10)))
    line = [(int(left[u]), int(right[u]))]
    for way in choices[::-1]:
        u = int(way[u])
        line.append((int(left[u]), int(right[u])))
    return line


_AXIS = np.arange(8, dtype=np.float32)


def _actors(
    f: np.ndarray, x: float, y: float
) -> tuple[_Point | None, list[_Point]]:
    ink = np.maximum(abs(playfield_residual(f[12:74])) - 2.5, 0)
    ink[:, :3] = 0
    mass = window_reduce(ink, 8, 8, np.add)
    flag = None
    cars: list[_Point] = []
    for _ in range(8):
        r, c = divmod(int(mass.argmax()), mass.shape[1])
        size = mass[r, c]
        if size < 62:
            break
        mass[max(0, r - 7) : r + 8, max(0, c - 7) : c + 8] = 0
        tile = ink[r : r + 8, c : c + 8]
        rows = tile.sum(1)
        axis = tile @ _AXIS
        u, v = float(axis.sum() / size), float(rows @ _AXIS / size)
        a, b = (c + u + 0.5) * 160 / 84, (r + v + 12.5) * 2.5
        if abs(a - x) <= 9 and abs(b - y) < 11:
            continue

        depth = 111 - b
        # A mast is a tall stroke that stays at the same x from
        # the pennant all the way down to the road.
        if size >= 170 and rows @ (_AXIS - v) ** 2 > size * 2.9:
            seen = rows >= 3
            if np.mean((axis[seen] / rows[seen] - u) ** 2) <= 0.14:
                flag = a, depth
                continue
        # Two bright patches can come from the same car.
        if any(abs(u - a) <= 10 and abs(z - depth) <= 10 for u, z in cars):
            continue
        cars.append((a, depth))
    return flag, cars


_X = (np.arange(78) + 3.5) * 160 / 84
_Y = (np.arange(22) + 26.5) * 2.5


def _driver(f: np.ndarray, x: float, y: float) -> _Point:
    # White roof, and two groups of white pixels at the base.
    band = f[24:51].astype("h")
    sums = band[:, :-2] + band[:, 1:-1] + band[:, 2:]
    a, b = sums[:, :-4], sums[:, 4:]
    top = np.maximum(a[:-5], b[:-5])
    hub = np.minimum(a[4:-1], b[4:-1])
    shade = np.minimum(a[3:-2] + a[5:], b[3:-2] + b[5:])
    shape = top + hub + np.minimum(top, hub) - 0.75 * shade
    score = shape - np.minimum(400, 6 * abs(_X - x) + 4 * abs(_Y[:, None] - y))
    r, c = divmod(int(score.argmax()), len(_X))
    return (float(_X[c]), float(_Y[r])) if shape[r, c] >= 860 else (x, y)


_GRID = np.arange(19, 65, 3)
_MOTION = np.arange(-4, 9)
_PIXELS = np.floor(0.4 * _MOTION).astype(int)
_ROWS = _GRID - _PIXELS[:, None]
_FRACTION = (0.4 * _MOTION - _PIXELS).astype("f")[:, None, None]


def _scroll(obs: np.ndarray) -> int:
    prior, now = obs[-2:, :, 7::4].astype("f")
    previous = (1 - _FRACTION) * prior[_ROWS] + _FRACTION * prior[_ROWS - 1]
    error = np.minimum((now[_GRID] - previous) ** 2, 144).sum((1, 2))
    return int(_MOTION[error.argmin()])


class _Car(NamedTuple):
    x: float
    z: float  # distance up the road
    speed: float = 0.0
    missed: int = 0
    views: int = 1


def _track(old: list[_Car], points: list[_Point], scroll: int) -> list[_Car]:
    costs = []
    for i, e in enumerate(old):
        for j, (u, v) in enumerate(points):
            age = e.missed + 1
            speed = (v - e.z + scroll) / age
            sideways = abs(u - e.x) / age
            err = abs(speed - e.speed) + abs(abs(speed) - sideways) + age
            if abs(speed) <= 8 and sideways <= 8:
                costs.append((err, i, j, speed))
    matches, lost, _ = associate(len(old), len(points), costs)
    cars = [_Car(*p) for p in points]
    for i, j, s in matches:
        e = old[i]
        cars[j] = _Car(*points[j], 0.55 * e.speed + 0.45 * s, 0, e.views + 1)
    # If two tracks converge on one patch, keep the better match.
    claimed = {i for _, i, _, _ in costs}
    for i in lost:
        if i in claimed:
            continue
        e = old[i]
        if e.views >= 2 and e.missed < 5:
            cars.append(_Car(e.x, e.z - scroll, e.speed, e.missed + 1, e.views))
    return cars


@cache
def _times(speed: int, brake: int, crest: int) -> list[float] | None:
    z = t = 0.0
    v = speed * 0.5
    out = [0.0]
    while len(out) < len(_SCAN):
        if z + v >= 4 * len(out):
            out.append(t + (4 * len(out) - z) / v)
        z += v
        # Even with the accelerator held down the car loses
        # about a quarter pixel of speed per step on the hill.
        climb = crest - 24 <= z < crest
        pace = -1 if t < brake else -0.25 if climb else 0.5
        v = min(4.0, max(-4.0, v + pace))
        if v < 0:
            # A failed run; don't keep the approach times from it.
            while len(out) > 1 and z + v < 4 * (len(out) - 1):
                out.pop()
        t += 1
        if t > 110:
            return None
    return out


def _exits(lanes: list[_Lanes]) -> list[bool]:
    # Where the two branches meet, a car can go straight
    # through or turn. Off the junction it must follow its lane.
    gap = [b - a for a, b in lanes]
    return [
        k < 28 and (not i or k <= gap[i - 1]) and k < x
        for i, (k, x) in enumerate(zip(gap, gap[1:] + [0], strict=True))
    ]


def _traffic(
    lanes: list[_Lanes],
    cross: list[bool],
    times: list[float],
    cars: list[_Car],
) -> list[list[tuple[int, bool]]]:
    n = len(lanes)
    danger: list[list[tuple[int, bool]]] = [[] for _ in times]

    def row(z: float) -> int:
        return max(0, min(n - 1, round(z / 4)))

    passed = [0]
    for turn in cross:
        passed.append(passed[-1] ^ turn)
    for e in cars:
        if e.views < 2:
            continue
        line = int(e.x > 80) ^ passed[row(e.z)]
        path = [e.z + e.speed * (t + e.missed) for t in times]
        delta = [abs(z - 4 * i) for i, z in enumerate(path)]
        near = min(range(n), key=delta.__getitem__)
        for i, d in enumerate(delta):
            if d < 12:
                j = near if i == near else row(path[i])
                danger[i].append((lanes[j][line ^ passed[j]], i == near))
    return danger


def remaining_flags(obs: np.ndarray) -> np.ndarray:
    """Read the HUD icons in the order we pass them on the road."""
    return obs[..., 8, [38, 67, 57, 10, 48, 76, 19, 29]] > 0


class UpNDown(Atari):
    """Choose the next fork or shortcut by looking for a safe landing."""

    task = "UpNDown-v5"
    actions = (NOOP, FIRE, UP, DOWN, UF, DF)

    def _reset(self) -> None:
        self._x, self._y = 42.0, 111.0
        self._sign = 1
        self._speed = self._pedal = 0.0
        self._cars: list[_Car] = []
        self._pole: _Point = (0.0, -100.0)
        self._distance = -128
        self._remaining = set(range(8))
        self._pole_age = 100
        self._jump = self._brake = -100

    def _plan(
        self, lanes: list[_Lanes], cross: list[bool], brake: int
    ) -> tuple[float, bool, int]:
        # Look ahead in steps of four pixels up the road.
        times = _times(round(self._speed * 2), brake, self._crest)
        if times is None:
            return -np.inf, False, 0
        danger = _traffic(lanes, cross, times, self._cars)
        flag, z = self._pole
        n = len(lanes)
        # When we can steer, reward following the lane past the flag.
        # With only a jump to change roads, line up a little earlier
        # and aim at the flag itself.
        lead, span = (-1, 2) if self.continuous else (1, 1)
        station = round((z - lead) * 0.25)
        if self.continuous and 0 <= station < n:
            left, right = lanes[station]
            line = left if left + right > 2 * flag else right
            flag += max(-7, min(7, line - flag))
        bonus = 12 / (2 * span + 1)
        land = [(0.0, 0)] * (2 * n)
        if not self.continuous:
            # With no steering, we may have to switch roads before the
            # next flag comes into view. Flags alternate sides every 128
            # pixels. Look one flag beyond the stretch of visible road.
            ahead = (self._distance + 4 * (n - 1)) // 128 + 1
            if (
                ahead % 8 in self._remaining
                and 128 * ahead - self._distance <= 180
            ):
                land[-2 + ahead % 2] = 5.0, 0
            # With few flags left, a mast on a moving car is probably
            # the car's edge. Trust a fresh sighting on the first lap.
            if (
                len(self._remaining) <= 2
                and (self._pole_age >= 8 or self._distance >= 8 * 128)
                and any(
                    car.views >= 3
                    and abs(car.speed) > 0.6
                    and max(abs(car.x - flag), abs(car.z - z)) <= 8
                    for car in self._cars
                )
            ):
                bonus = 0
        landing = 10 if self.continuous else 10.5
        answer = 0.0, False, 0

        def collects(i: int, x: float, airborne: float) -> float:
            points = 0.0
            if abs(i - station) <= span:
                points = bonus * min(1.0, max(0.0, (18 - abs(x - flag)) / 8))
            for u, nearest in danger[i]:
                if abs(x - u) > 13:
                    continue
                if airborne >= 8.5:
                    points += 4.0 * nearest
                elif airborne < 1.5:
                    points -= 16 if nearest else 1.0
            return points

        for i in range(n - 2, -1, -1):
            for side in range(2) if i else (int(self._x > 80),):
                x = lanes[i][side] if i else round(self._x)
                dx = lanes[i][side] - lanes[i - 1][side] if i else self._sign
                sign = 1 if dx > 0 else -1
                next_side = side ^ cross[i]
                # The six discrete buttons don't include left or right.
                # At a fork we can still jump to change roads.
                choices = (
                    (next_side, side)
                    if self.continuous and cross[i]
                    else (next_side,)
                )
                best = -np.inf
                bias = 0
                jump = False
                for b in choices:
                    u = lanes[i + 1][b]
                    score, steer = land[2 * (i + 1) + b]
                    score += collects(i + 1, u, 0.0)
                    if score > best:
                        best, bias = score, (2 * b - 1 if cross[i] else steer)
                # A jump carries the car in its current direction.
                # Look for the first road we can land on. It can be
                # the other branch, even where the roads don't cross.
                turning = (lanes[i + 1][next_side] - lanes[i][side]) * sign < 0
                if times[-1] - times[i] >= 10.5 and not turning:
                    points = -0.02
                    for j in range(i + 1, n):
                        u = x + (j - i) * 4 * sign
                        if not 8 <= u < 160:
                            break
                        age = times[j] - times[i]
                        points += collects(j, u, age)
                        b = int(u > 80)
                        if age >= landing and abs(u - lanes[j][b]) <= 7:
                            left, right = lanes[min(n - 1, j + 1)]
                            onward = u + 4 * sign
                            gaps = abs(onward - left), abs(onward - right)
                            # When steering, check the branch the plan
                            # will follow after landing, too.
                            if min(gaps) > 7 or (
                                self.continuous and gaps[b] > 11
                            ):
                                continue
                            score, _ = land[2 * j + b]
                            if points + score > best:
                                best, bias, jump = points + score, sign, True
                            break
                land[2 * i + side] = best, bias
                if not i:
                    answer = best, jump, bias
        return answer

    def move(self, obs: np.ndarray, step: int) -> int:
        """Accelerate toward a flag, using cars as landing targets."""
        if not step:
            return FIRE
        f = obs[-1]
        distance = _scroll(obs)
        self._speed = float(
            max(-4.0, min(4.0, 0.5 * (self._speed + distance) + self._pedal))
        )
        x, y = _driver(f, self._x, self._y)
        if 0.5 <= abs(x - self._x) <= 8 and distance > 0:
            self._sign = 1 if x > self._x else -1
        self._x, self._y = x, y
        found, cars = _actors(f, x, y)
        self._cars = _track(self._cars, cars, distance)
        px, z = self._pole
        self._pole = (px, z - distance)
        self._pole_age += 1
        if found and (self._pole_age > 3 or abs(found[0] - px) < 6):
            self._pole = found
            self._pole_age = 0
        elif self._pole_age > 12:
            self._pole = (0.0, -100.0)
        if not self.continuous:
            # Correct the odometer at each pickup and restart.
            remaining = set(np.flatnonzero(remaining_flags(f)).tolist())
            taken = self._remaining - remaining
            spares = (obs[-2:, 80, [9, 13, 17, 22]] > 0).sum(1)
            self._distance += distance
            if remaining > self._remaining or spares[1] < spares[0]:
                self._distance = -128
            elif len(taken) == 1:
                self._distance = 128 * taken.pop() - 5
            self._remaining = remaining
        if y < 109 or step - self._jump < 9:
            self._pedal = -1 if step < self._brake else 0.5
            return DOWN if step < self._brake else UP

        # A dark road is uphill. Measure the crest from either
        # branch so we can see it even when a car covers one.
        slope = (f[13:54] == 74).sum(1) >= 5
        top = np.flatnonzero(slope[:-3] & slope[1:-2] & slope[2:-1] & slope[3:])
        self._crest = int(round(119 - (top[0] + 13) * 2.5)) if top.size else 999
        lanes = _map(f, x, self._sign)
        cross = _exits(lanes)
        best, jump, turn = self._plan(lanes, cross, 0)
        brake = 0
        if best < 0:
            stalled = not np.isfinite(best)
            # No pace that reaches the crest? Back up far enough
            # to make a fresh run at it.
            for pause in (5, 8, 11) if stalled else (1, 2, 3, 4):
                if pause > self._speed and not stalled:
                    break
                gain, hop, steer = self._plan(lanes, cross, pause)
                if gain - 0.1 * pause > best:
                    jump, turn, brake = hop, steer, pause
                    best = gain - 0.1 * pause
        self._pedal = -1 if brake else 0.5
        key = direction(turn if self.continuous else 0, 1 if brake else -1)
        if jump:
            self._jump = step
            self._brake = step + brake
            return with_fire(key)
        return key
