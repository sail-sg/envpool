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

"""Road Runner. Run through the birdseed to keep ahead of Wile E. Coyote."""

from functools import cache, lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import LEFT, Atari, direction, with_fire
from envpool.atari._paths import Links, bit_range
from envpool.atari._vision import (
    associate,
    boxes,
    coverage,
    spans,
    window_reduce,
)

type _Point = tuple[int, int]
# Where the bird can stand. Coordinates are those of his feet, in TV pixels.
_ALL = bit_range(115, 177)
_WIDE, _NARROW, _LOW, _SPLIT, _RAMP, _CANYON = range(6)
_BASES = (
    (126, 176),
    (135, 168),
    (144, 154),
    (115, 154),
    (115, 154),
    (134, 153),
)


def _walk(road: int, y: int, dy: int) -> int:
    top, bottom = _BASES[road]
    if road == _SPLIT:
        # Once he's on a ramp between the decks he can continue across.
        if y <= 120:
            bottom = 120
        if y >= 144:
            top = 144
    return min(bottom, max(top, y + 4 * dy))


@cache
def _routes(road: int, jumping: bool) -> Links:
    start, end = _BASES[road]
    edges = [
        (y, _walk(road, y, dy))
        for y in range(start - 14, end + 9)
        for dy in ((0,) if jumping else (0, -1, 1))
    ]
    return Links(*np.asarray(edges).T)


@lru_cache(maxsize=8192)
def _before(goal: int, road: int, jumping: bool) -> int:
    return _routes(road, jumping).predecessors(goal)


_MINE, _CANNON, _TRUCK, _JET, _SHOT, _GAP = range(6)
# The bird normally runs in this column. At a respawn, predict
# the route from the place he's about to run back to.
_COLUMN = 73


class _Danger(NamedTuple):
    x: int
    y: int
    kind: int = _MINE
    speed: int = 0

    @property
    def screen(self) -> bool:
        # Shots fly eight pixels per step even when the sand
        # stops scrolling. The rocket's speed tops out there too.
        return self.kind == _SHOT or (self.kind == _JET and self.speed > 0)

    def next_x(self, scroll: int) -> int:
        return self.x + self.speed + (0 if self.screen else scroll)


@cache
def _room(
    kind: int, y: int, bait: bool, on_bridge: bool
) -> tuple[int, int, int, int | None]:
    """Approach and departure margins and lanes clear on foot and in the air."""
    if kind == _TRUCK:
        ground = ~bit_range(y - 12, y + 13)
        # Jump into its lane only when drawing the Coyote after us.
        return 12, 24, ground, ~bit_range(y + 3, y + 22) if bait else ground
    if kind == _MINE:
        # Leave more room on the overpass, where we can't step
        # sideways from one deck to the other.
        front, below = (12, 15) if on_bridge else (10, 10)
        return front, 8, ~bit_range(y - 9, y + below), None
    if kind == _GAP:
        return 9, 9, ~bit_range(y - 24, y + 25), None
    # We can pass under a jet or stay on the upper deck to clear
    # the cannon. A jump raises us ten pixels.
    a, b = (y - 18, y + 8) if kind == _JET else (135, 176)
    front, back = (6, 7) if kind == _SHOT else (10, 10)
    return front, back, ~bit_range(a, b), ~bit_range(a + 10, b + 10)


@cache
def _footprints(running: bool, pause: int) -> tuple[list[int], list[bool]]:
    n = 26 + pause
    feet = [_COLUMN - 4 * max(t - pause, 0) for t in range(n)]
    moving = [running] + [False] * pause + [True] * 34
    # He can't change speed on the same step as a jump, or in mid-air.
    return feet, [sum(moving[t : t + 9]) in (0, 9) for t in range(n)]


def _plan(
    path: list[int],
    seed: _Point | None,
    danger: list[_Danger],
    y: int,
    running: bool,
    pause: int,
    lure: bool,
) -> tuple[int, bool, int]:
    # Stay on the ground to eat. Jumping commits us to a lane
    # for eight steps. When the Coyote is faster, aim to vault
    # the middle of a truck, drawing him into its path.
    feet, steady = _footprints(running, pause)
    n = len(feet)
    road = [path[max(7, round(u * 84 / 160))] for u in feet]
    road.extend([road[-1]] * 8)
    need = [0] * n
    ground = [_ALL] * (n + 8)
    air = ground.copy()
    wanted = [0] * n

    for t, r in enumerate(road):
        blocked = (
            bit_range(114, 144)
            if r == _LOW
            else bit_range(121, 144)
            if r == _SPLIT
            else 0
        )
        if blocked and t:
            ground[t - 1] &= ~blocked
            for i in range(max(0, t - 8), t):
                air[i] &= ~blocked
    if seed is not None:
        u, v = seed
        t = min(range(pause, n), key=lambda i: abs(feet[i] - u - 2))
        r = 3 if lure else 2
        need[t] = bit_range(v - r, v + r + 1)
    on_bridge = _LOW <= road[0] <= _RAMP
    for obstacle in danger:
        baits = obstacle.kind == _TRUCK and lure
        front, back, margin, over = _room(
            obstacle.kind, obstacle.y, baits, on_bridge
        )
        screen = obstacle.screen
        for t, foot in enumerate(feet):
            u = _COLUMN if screen else foot
            reach = t * 4 if obstacle.kind == _CANNON else 0
            dx = u - obstacle.x - obstacle.speed * t
            if baits and 11 <= dx <= 28:
                wanted[t] |= bit_range(obstacle.y - 1, obstacle.y + 3)
            if -back - reach <= dx <= front + reach:
                ground[t] &= margin
                if over is not None:
                    air[t] &= margin
                    for takeoff in range(max(0, t - 7), t):
                        air[takeoff] &= over

    # Work back from the left edge of the picture. Keep the lanes
    # from which he can safely run on, eat a seed or bait a truck.
    viable = [[_ALL, 0, 0]] * (n + 8)
    for t in range(n - 1, -1, -1):
        walk = [
            _before(goal & ground[t + 1], road[t + 1], False) & ground[t]
            for goal in viable[t + 1]
        ]
        leap = [
            _before(goal & ground[t + 8], road[t + 8], True) & air[t]
            if steady[t]
            else 0
            for goal in viable[t + 8]
        ]
        walk[1] |= walk[0] & need[t]
        leap[2] |= leap[0] & wanted[t]
        viable[t] = [a | b for a, b in zip(walk, leap, strict=True)]

    foot = 1 << y
    for k in (2, 1, 0):
        if viable[0][k] & foot:
            if not walk[k] & foot:
                return k, True, 0
            more = 0 if k == 1 and need[0] & foot else k
            ok = viable[1][more] & ground[1]
            can = (dy for dy in (0, 1, -1) if ok & (1 << _walk(road[1], y, dy)))
            if seed is not None and not lure:
                target = seed[1]
            elif lure or on_bridge:
                target = 154
            else:
                target = sum(_BASES[road[0]]) // 2
            return k, False, min(can, key=lambda dy: abs(y + 4 * dy - target))
    return -1, True, 0


@cache
def _scenery(highway: bool) -> tuple[np.ndarray, ...]:
    # Sand is light orange, the road black, its dashed lines white.
    # Reconstruct all three. Even the grey value of a blue bird
    # depends on whether he's running on black or on a white line.
    if highway:
        region = np.vstack([
            coverage(np.asarray(109), 70, 210),
            coverage(np.asarray(121), 48, 210),
        ])
        lines = [122, 136, 150, 164]
    else:
        lower = coverage(np.asarray(134), 20, 210)
        region = np.stack([
            lower,
            lower + coverage(np.asarray(106), 16, 210),
            coverage(np.asarray(106), 48, 210),
        ])
        lines = [137, 150]
    sand = (183 * (1 - region)).astype(np.float32)
    survey = np.flatnonzero(
        (np.ptp(region, axis=0) > 0.99)
        & np.all((region == 0) | (region == 1), axis=0)
    )

    starts = np.arange(-16, 160, 16)[:, None] + np.arange(16)
    # In the TV frames that make up one observation, a dash can
    # advance four pixels and the scan line can shift by one.
    dash = coverage(starts, 4, 160).sum(0)[:, 5:]
    pooled = np.concatenate((dash, dash + np.roll(dash, 4, axis=0)))
    stripes = coverage(np.asarray(lines) + np.arange(2)[:, None], 1, 210).sum(1)
    rows = np.nonzero(stripes.any(0))[0]
    a, b = stripes[:, rows, None]
    added = np.concatenate((dash, np.roll(dash, 4, axis=0)))
    now = np.tile(dash, (2, 1))
    paint = (
        236
        * np.concatenate((
            a * pooled[:, None],
            b * pooled[:, None],
            a * now[:, None] + b * added[:, None],
        ))
    ).astype(np.float32)
    return sand, survey, rows, paint, np.einsum("ijk,ijk->i", paint, paint)


def _desert(f: np.ndarray, highway: bool) -> tuple[np.ndarray, list[int], int]:
    sand, survey, rows, paint, norm = _scenery(highway)
    error = (
        np
        .minimum(abs(f[survey] - sand[:, survey, None]), 100 if highway else 20)
        .sum(1)
        .cumsum(1)
    )
    columns = np.pad(
        (error[:, 5:] - error[:, :-5]).argmin(0), (3, 2), mode="edge"
    )
    delta = f - sand[columns].T
    phase = int(
        (norm - 2 * np.einsum("ijk,jk->i", paint, delta[rows, 5:])).argmin()
    )
    delta[rows, 5:] -= paint[phase]
    if not highway:
        columns += _LOW
    return delta, columns.tolist(), phase % 16


_X = (np.arange(28, 47) + 2) * 160 / 84
_Y = (np.arange(36) + 39) * 2.5 - 1


def _feet(f: np.ndarray, change: np.ndarray, x: int, y: int) -> int:
    crop = f[35:74, 28:50]
    dots = ((crop >= 16) & (crop < 160)) * np.minimum(
        abs(change[35:74, 28:50]), 65
    )
    padded = np.pad(dots, ((0, 2), (2, 2)))
    mass = window_reduce(dots, 4, 4, np.add)
    sides = window_reduce(padded[:-2], 4, 8, np.add) - mass
    below = window_reduce(padded[4:, 2:-2], 2, 4, np.add)
    dx, dy = abs(_X - x), abs(_Y[:, None] - y)
    score = mass - 0.4 * sides - below - 20 * dx - 5 * dy
    i, j = divmod(
        int(np.where((dx < 10) & (dy < 14), score, -1).argmax()), len(_X)
    )
    return round(float(_Y[i])) if score[i, j] >= 530 else y


_OVERPASS, _HIGHWAY, _GORGE = range(3)
_LANES = ([107, 118, 139, 152], [124, 138, 152, 166], [131, 147])


@cache
def _strips(course: int) -> tuple[np.ndarray, ...]:
    rows = np.array(_LANES[course])
    inside = coverage(rows - 1, 4, 210) > 0
    outside = (coverage(rows - 6, 14, 210) > 0) & ~inside
    return inside.astype(np.float32), outside.astype(np.float32)


def _piles(
    delta: np.ndarray, course: int
) -> tuple[list[_Point], list[_Point], bool]:
    horizontal, margin = _strips(course)
    signal = np.einsum("ij,jk->ik", horizontal, np.maximum(0, delta))
    other = np.einsum("ij,jk->ik", margin, abs(delta))
    # Grain is six scattered dots. A mine is a solid square
    # and steel shot is even larger.
    steel_shot = False
    seeds: list[_Point] = []
    traps: list[_Point] = []
    for y, line, sides in zip(_LANES[course], signal, other, strict=True):
        for a, b in spans(line > 8).tolist():
            size = float(line[a:b].sum())
            if 16 <= a + b <= 62 and size >= 110 and sides[a:b].sum() < 60:
                steel_shot |= size >= 465
                pile = seeds if size < (207, 250, 310)[course] else traps
                pile.append((round((a + b) * 80 / 84), y + 3))
    return seeds, traps, steel_shot


def _update(
    old: list[_Point], seen: list[_Point], scroll: int, last: int
) -> list[_Point]:
    # Remember objects through occlusion.
    active: list[_Point] = []
    for u, v in seen + [(x + scroll, y) for x, y in old]:
        if 10 <= u < last and all(
            abs(u - x) > 6 or abs(v - y) > 4 for x, y in active
        ):
            active.append((u, v))
    return sorted(active, reverse=True)


class RoadRunner(Atari):
    """Read the lane markings to measure the road and its speed."""

    task = "RoadRunner-v5"

    def _reset(self) -> None:
        self._here = False
        self._course = _HIGHWAY
        self._y = 141
        self._dx = self._dy = self._air = self._phase = 0
        self._food: list[_Point] = []
        self._traps: list[_Point] = []
        self._hazards: list[tuple[_Danger, int]] = []
        self._lure = False
        self._gaps: list[_Point] = []

    def _traffic(self, f: np.ndarray, delta: np.ndarray, scroll: int) -> None:
        vehicles: list[_Danger] = []
        if self._course == _HIGHWAY:
            rows, cols = np.nonzero(f[40:71, 4:39] > 193)
            if cols.size >= 2:
                # White truck, measured from the front bumper.
                near = round((int(cols.max()) + 5) * 160 / 84)
                if near < 70:
                    vehicles.append(
                        _Danger(
                            near,
                            round((int(rows.max()) + 41) * 2.5) + 1,
                            _TRUCK,
                            4,
                        )
                    )

        else:
            # Find the flat hull. The line sits seven pixels above
            # the feet and can be seen over the road dashes too.
            tv = f[41:62, 4:80]
            hull = (tv == 107) | (tv == 116)
            for i, j, w, h in boxes(window_reduce(hull, 1, 4, np.logical_and)):
                x = round((i + 4 + 1.5 + w / 2) * 160 / 84)
                y = round((40 + j + h) * 2.5) + 7
                speed = 8 if x < _COLUMN else -8
                vehicles.append(_Danger(x, y, _JET, speed))
            # Cannon and shot both start at TV row 128. Include
            # the space above and below so we don't mistake a
            # slice of the bird for a cannon.
            for i, j, w, h in boxes(abs(delta[48:58, 4:80]) >= 12):
                if j != 3:
                    continue
                x = round((i + 4 + w / 2) * 160 / 84)
                if 3 <= h <= 4 and 4 <= w <= 9:
                    vehicles.append(_Danger(x, 135, _CANNON))
                elif h <= 2 and w <= 4:
                    vehicles.append(
                        _Danger(x, 131, _SHOT, 8 if x < _COLUMN else -8)
                    )

        old = self._hazards
        pairs, missing, _ = associate(
            len(old),
            len(vehicles),
            (
                (error, i, j, d.x - prev.x)
                for i, (prev, _) in enumerate(old)
                for j, d in enumerate(vehicles)
                if d.kind == prev.kind
                and (
                    error := abs(d.y - prev.y) + abs(d.x - prev.next_x(scroll))
                )
                <= 12
            ),
        )
        for i, j, dx in pairs:
            d = vehicles[j]
            if d.kind in (_JET, _SHOT):
                velocity = 8 if dx >= 2 else -8 if dx <= -2 else old[i][0].speed
                vehicles[j] = d._replace(speed=velocity)
        active = [(d, 0) for d in vehicles]
        for i in missing:
            d, age = old[i]
            if 7 <= (x := d.next_x(scroll)) < 155 and age < 6:
                active.append((d._replace(x=x), age + 1))
        self._hazards = active

    def move(self, obs: np.ndarray, step: int) -> int:
        """Pick a lane to eat in, or jump through danger."""
        f = obs[-1]
        if not f[44:72, 6:78].any():
            self._here = False
            return LEFT
        if not self._here:
            self._reset()
            # Look below the road for the shaded cliff face.
            base = np.median(f[63:66, 6:78], 1)
            self._course = (
                _GORGE
                if np.ptp(base) > 20
                else _HIGHWAY
                if base[0] < 100
                else _OVERPASS
            )
        self._air -= 1
        if self._course == _GORGE:
            delta = f - np.median(f[:, 8:], 1, keepdims=True)
            path = [_CANYON] * 84
            dash = 0
            scroll = 4 * int(self._dx < 0)
        else:
            delta, path, dash = _desert(f, self._course == _HIGHWAY)
            scroll = (dash - self._phase + 8) % 16 - 8 if self._here else 0
        self._here, self._phase = True, dash
        surface = path[round(_COLUMN * 84 / 160)]
        y = _walk(surface, self._y, self._dy)
        if self._air <= 0:
            # The picture slightly lags the controls.
            v = _feet(f, delta, _COLUMN - self._dx, y - self._dy)
            if abs(v + self._dy - y) >= 4:
                y = _walk(surface, v + self._dy, 0)
        self._y = y
        seeds, traps, steel_shot = _piles(delta, self._course)
        # Steel shot signals a faster Coyote who'll catch up on a straight road.
        if self._course == _HIGHWAY and steel_shot:
            self._lure = True
        self._traps = _update(self._traps, traps, scroll, _COLUMN + 11)
        self._food = [
            (u, v)
            for u, v in _update(self._food, seeds, scroll, _COLUMN - 2)
            if all(abs(u - p) > 8 or abs(v - q) > 4 for p, q in self._traps)
        ]
        if self._course == _GORGE:
            # Cracks span the canyon from one wall to the other.
            cuts = (f[51:61] > 108).sum(0) >= 7
            seen = [
                (round((a + b) * 80 / 84), 144)
                for a, b in spans(cuts).tolist()
                if a + b < 68
            ]
            self._gaps = _update(self._gaps, seen, scroll, _COLUMN + 16)
        else:
            self._traffic(f, delta, scroll)
        if self._air > 0:
            return direction(self._dx, 0)

        danger = [_Danger(*item) for item in self._traps] + [
            k for k, _ in self._hazards
        ]
        danger.extend(_Danger(u, v, _GAP) for u, v in self._gaps)
        running = self._dx < 0
        self._dx, self._dy, jump = -1, 0, True
        best = -1
        bait = self._lure and any(v.kind == _TRUCK for v in danger)
        nearest = self._food[0] if self._food else None
        target = 2 if bait else int(nearest is not None)
        for coast in (0, 1, 2, 4, 8):
            n, hop, dy = _plan(
                path,
                nearest,
                danger,
                y,
                running,
                coast,
                self._lure,
            )
            if n > best:
                best = n
                self._dx, self._dy, jump = (-1 if not coast else 0), dy, hop
                if n == target:
                    break
        if best < 0 and self._course == _OVERPASS:
            self._dx, self._dy, jump = -1, (1 if y < 144 else 0), y >= 144
        button = direction(self._dx, self._dy)
        if jump:
            self._air = 8
            return with_fire(button)
        return button
