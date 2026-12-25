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

"""Dodge the robots' fire and find an exit in Berzerk."""

from functools import cache

import numpy as np

from envpool.atari._controller import RF, Atari, direction, with_fire
from envpool.atari._paths import distances
from envpool.atari._vision import SpriteLocator, associate, boxes, window_reduce

_Point = tuple[float, float]
_Track = tuple[
    float, float, float, float, int
]  # position, velocity, steps out of sight
_Target = tuple[float, float, float, float]

_STEPS = {direction(x, y): (x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)}
_KEYS = np.array(sorted(_STEPS))
_AXES = np.array([_STEPS[k] for k in _KEYS[1:]])
_BULLET = _AXES.astype(np.float32) * 8
# Fire each way in an empty room. Trace the bullet (2 pixels per TV
# frame on each axis it moves on) back to its muzzle. Offsets are
# relative to the centre of the head, 10 rows down from its top.
_MUZZLES = np.array(
    [
        [3, -5],
        [1.5, -3],
        [-0.5, -3],
        [4, 1],
        [1.5, -1],
        [-0.5, -1],
        [1.5, -1],
        [-0.5, -1],
    ],
    dtype=np.float32,
)

# The walls are blue, on a four-pixel grid. Read the middle of each
# brick and map each observation pixel back to its brick.
_BRICKS = np.ix_(
    ((np.arange(45) * 4 + 2) * 0.4).astype(int),
    ((np.arange(40) * 4 + 2) * 0.525).astype(int),
)
_IMAGE = np.ix_(
    ((np.arange(72) + 0.5) / 0.4 // 4).astype(int),
    ((np.arange(84) + 0.5) / 0.525 // 4).astype(int),
)

_STRIDE = 3  # decisions before the planned turn
_PACE = 1.75  # walking advances seven pixels in four decisions
_TIME = np.arange(1, 9, dtype=np.float32)
_WEIGHT = 1 / (1 + 0.18 * _TIME)


def _routes() -> np.ndarray:
    # Consider one turn so we can step out of a bullet's way and
    # still get around a corner. A shot holds us still for one step.
    paths = []
    for start in _KEYS:
        n = _STRIDE if start else 1
        for turn in _KEYS:
            paths.append(
                [_STEPS[start]] * n + [_STEPS[turn]] * (len(_TIME) - n)
            )
    return np.cumsum(paths, axis=1, dtype=np.float32).transpose(2, 0, 1) * _PACE


_DX, _DY = _routes()
# After each walking start, the first continuation is to stand still.
_PAUSES = np.arange(len(_KEYS), len(_DX), len(_KEYS))


def _expand(mask: np.ndarray, x: int, y: int) -> np.ndarray:
    padded = np.pad(mask, ((y, y), (x, x)))
    return window_reduce(padded, 2 * y + 1, 2 * x + 1, np.logical_or)


def _brick(x: float, y: float) -> tuple[int, int]:
    return min(44, max(0, int(y / 4))), min(39, max(0, int(x / 4)))


def _walls(frame: np.ndarray) -> np.ndarray:
    # We can lose a brick or two at observation resolution. Fill
    # those gaps along each row or column and keep runs of ten.
    centres = frame[_BRICKS]
    blue = (centres >= 62) & (centres <= 104)
    walls = np.zeros_like(blue)
    for src, dst in ((blue, walls), (blue.T, walls.T)):
        run = np.pad(src, ((0, 0), (3, 3)))
        joined = window_reduce(run, 1, 4, np.logical_or)
        line = window_reduce(joined, 1, 4, np.logical_and)
        starts = window_reduce(line, 1, 10, np.logical_and)
        padded = np.pad(starts, ((0, 0), (9, 9)))
        dst |= window_reduce(padded, 1, 10, np.logical_or)
    return walls


def _lines(bricks: np.ndarray) -> np.ndarray:
    """Count free bricks up to the first wall in each firing direction."""
    clear = np.pad(~bricks, 1).astype(np.uint8)
    rays = []
    for x, y in _AXES:
        run = clear.copy()
        for n in (1, 2, 4, 8, 16, 32):
            ahead = np.roll(run, (-y * n, -x * n), axis=(0, 1))
            run += (run == n) * ahead
        rays.append(run[1:-1, 1:-1] * 4)
    return np.stack(rays)


@cache
def _heads(margin: int) -> SpriteLocator:
    # Arms and legs change shape. The head is always 2 by 4, moving
    # at most one pixel between the two exposures of a pooled frame.
    portraits = np.zeros((9, margin + 4, 6), np.uint8)
    portraits[:, margin:, 2:4] = 183
    for portrait, (x, y) in zip(portraits, _STEPS.values(), strict=True):
        portrait[margin - y : margin + 4 - y, 2 - x : 4 - x] = 183
    return SpriteLocator(portraits)


def _follow(
    old: list[_Track], spots: list[_Point], speed: int, memory: int
) -> list[_Track]:
    candidates = []
    for i, (x, y, u, v, age) in enumerate(old):
        for j, (a, b) in enumerate(spots):
            dx, dy = (a - x) / (age + 1), (b - y) / (age + 1)
            if abs(dx) < speed and abs(dy) < speed:
                error = (dx - u) ** 2 + (dy - v) ** 2
                candidates.append((
                    error,
                    i,
                    j,
                    (0.35 * u + 0.65 * dx, 0.35 * v + 0.65 * dy),
                ))
    pairs, missing, fresh = associate(len(old), len(spots), candidates)
    return [
        *((*spots[j], *velocity, 0) for _, j, velocity in pairs),
        *((*spots[j], 0, 0, 0) for j in fresh),
        *((*old[i][:4], old[i][4] + 1) for i in missing if old[i][4] < memory),
    ]


def _positions(tracks: list[_Track]) -> list[_Target]:
    return [(x + u * age, y + v * age, u, v) for x, y, u, v, age in tracks]


def _axis_risk(
    x: np.ndarray, y: np.ndarray, robot: _Target, reach: np.ndarray
) -> np.ndarray:
    a, b, u, v = robot
    dx, dy = x - (a + u * _TIME), y - (b + v * _TIME)
    horizontal = abs(dy) < 2 * abs(dx)
    axis = np.where(horizontal, np.where(dx >= 0, 1, 2), 3 * (dy >= 0))
    along = np.where(horizontal, abs(dx), abs(dy))
    gap = np.where(horizontal, abs(dy) / 18, abs(dx) / 9)
    touch = np.maximum(0, 1 - np.maximum(abs(dx) / 14, abs(dy) / 22))
    return touch + np.maximum(0, 1 - gap**2) * (along < reach[axis] + 3) / (
        1 + 0.04 * along
    )


def _sighting(
    f: np.ndarray, guesses: list[_Point], margin: int
) -> _Point | None:
    closest = 12.0
    near: set[_Point] = set()
    top, left, _ = _heads(margin)(f)
    for x, y in zip(left + 2.5, top + margin + 10, strict=True):
        if y >= 187 or f[int((y - 1) * 0.4), int((x + 0.5) * 0.525)] < 65:
            continue
        d = min(max(abs(x - a), abs(y - b)) for a, b in guesses)
        if d < closest:
            closest = d
            near.clear()
        if d == closest:
            near.add((x, y))
    if not near:
        return None
    return sum(x for x, _ in near) / len(near), sum(y for _, y in near) / len(
        near
    )


class Berzerk(Atari):
    """Approach on diagonals so we can fire before a robot has a clear shot."""

    task = "Berzerk-v5"

    def _reset(self) -> None:
        self._playing = False
        self._x, self._y = 14.0, 90.0
        self._last = RF

    def _enter(self, f: np.ndarray, step: int) -> None:
        self._unseen = 0
        walls = _walls(f)
        self._rays = _lines(walls)
        self._border = _expand(walls[_IMAGE], 1, 1)
        self._blocked = _expand(walls.repeat(2, 0).repeat(2, 1), 3, 5)
        doors = np.zeros((2, *self._blocked.shape), bool)
        doors[0, 0, 38:43] = not walls[1, 20]
        doors[1, 40:48, -1] = not walls[22, 38]
        # Keep both side exits open without connecting them across rows.
        self._floor = np.pad(~self._blocked, 1)
        north, east = (
            distances(self._floor, np.pad(door, 1)).astype(np.int16)
            for door in doors
        )
        # Allow a detour of up to 36 steps to take the north exit.
        self._distance = np.minimum(north, east + 36)[1:-1, 1:-1]
        # The door shuts behind us. After a death both side doors
        # can be shut, so use the first sighting to pick our entrance.
        self._entrances: list[_Point] = [
            (x, y)
            for row, col, x, y in (
                (1, 20, 80, 20),
                (22, 38, 146, 90),
                (44, 20, 80, 157),
                (22, 1, 14, 90),
            )
            if walls[row, col]
        ]
        if self._entrances:
            self._x, self._y = self._entrances[-1]
        self._robots: list[_Track] = []
        self._shots: list[_Track] = []
        self._reload = step
        self._playing = True

    def _ranges(self, x: float, y: float) -> np.ndarray:
        row, col = _brick(x, y)
        return self._rays[:, row, col]

    def _locate(self, f: np.ndarray) -> _Point:
        u, v = _STEPS.get(self._last, (0, 0))
        expected = (self._x + u * _PACE, self._y + v * _PACE)
        guesses = [expected, *self._entrances]
        found = _sighting(f, guesses, 6)
        # Under a wall the top of the portrait can overlap the bricks.
        # If we keep losing sight of him, try a smaller top margin.
        self._unseen = self._unseen + 1 if found is None else 0
        if self._unseen > 48:
            found = _sighting(f, guesses, 4)
        if found is None:
            return expected
        self._entrances.clear()
        return found

    def _detect(self, f: np.ndarray) -> None:
        self._x, self._y = self._locate(f)
        # His gun and feet both stick out past the narrow head.
        mask = (f[:72] > 27) & ~self._border
        r, c = int(self._y * 0.4), int(self._x * 0.525)
        mask[max(0, r - 5) : max(0, r + 5), max(0, c - 2) : max(0, c + 3)] = (
            False
        )
        mask[max(0, r - 2) : max(0, r + 5), max(0, c - 3) : max(0, c + 4)] = (
            False
        )
        bots: list[_Point] = []
        bolts: list[_Point] = []
        for l, t, w, h in boxes(mask, gap=2):
            point = (l + w / 2) / 0.525 - 0.5, (t + h / 2) / 0.4 - 0.5
            if h >= 4 and w >= 2:
                bots.append(point)
            elif h <= 3 and w + h >= 3:
                bolts.append(point)
        self._robots = _follow(self._robots, bots, 4, 1)
        self._shots = _follow(self._shots, bolts, 12, 2)

    def _aim(
        self, targets: list[_Target], x0: float, y0: float
    ) -> tuple[int, float, float]:
        # Closest approach of our shot to each moving robot.
        x, y, u, v = np.array(targets).T
        muzzle_x, muzzle_y = _MUZZLES.T
        dx = (x - x0).astype(np.float32) - muzzle_x[:, None]
        dy = (y - y0).astype(np.float32) - muzzle_y[:, None]
        du = _BULLET[:, :1] - u.astype(np.float32)
        dv = _BULLET[:, 1:] - v.astype(np.float32)
        flight = (dx * du + dy * dv) / np.maximum(1, du**2 + dv**2)
        miss = abs(dx - du * flight) / 6 + abs(dy - dv * flight) / 9
        reach = self._ranges(x0, y0)
        clear = (flight > 0) & (8 * flight <= reach[:, None] + 3)
        value = (
            clear
            * np.maximum(0, 1 - 0.5 * miss**2)
            / (1 + 0.075 * np.maximum(flight, 0))
        )
        axis, target = divmod(int(value.argmax()), len(x))
        return (
            with_fire(int(_KEYS[axis + 1])),
            float(value[axis, target]),
            float(flight[axis, target]),
        )

    def _options(self, bots: list[_Target]) -> np.ndarray:
        x, y = self._x + _DX, self._y + _DY
        col = np.clip((x * 0.5).astype(int), 0, 79)
        row = np.clip((y * 0.5).astype(int), 0, 89)
        danger = self._blocked[row, col] * np.float32(200)
        for a, b, u, v in _positions(self._shots):
            gap = np.maximum(
                abs(x - (a + u * _TIME)) / 9, abs(y - (b + v * _TIME)) / 13
            )
            danger += np.maximum(0, 1.4 - gap) ** 2 * 120
        for robot in bots:
            a, b, u, v = robot
            # Eight steps take us at most 14 pixels in either direction.
            if (
                abs(a - self._x) <= 28 + abs(u) * 8
                or abs(b - self._y) <= 36 + abs(v) * 8
            ):
                danger += 8 * _axis_risk(x, y, robot, self._ranges(a, b))
        walk = self._distance[row, col]
        if len(bots) == 1:
            # The kill pays 50, then there's a bonus at the door.
            # That's worth about 40 extra squares on the way out.
            r, c = _brick(*bots[0][:2])
            r, c = 2 * r + 1, 2 * c + 1
            goal = np.zeros_like(self._floor)
            goal[r + 1, c + 1] = True
            via = distances(self._floor, goal)[row + 1, col + 1].astype(
                np.int16
            )
            via[via < 255] += self._distance[r, c] - 40
            walk = np.minimum(walk, via)
        # Sum each route the same way so identical risks tie.
        risk = (danger * _WEIGHT).sum(axis=1, dtype=np.float64)
        paths = walk[:, -1] + 0.1 * walk.mean(1) + risk
        if bots:
            # On the routes where we stop after walking, price the shot
            # we could take. The cost of staying exposed is already in paths.
            reward = 8
            close = _PAUSES[paths[_PAUSES] < paths.min() + reward]
            if close.size:
                n = _STRIDE
                t = n / 2
                ahead = [(a + t * u, b + t * v, u, v) for a, b, u, v in bots]
                for route in close:
                    x0, y0 = x[route, n - 1], y[route, n - 1]
                    if 5 <= x0 < 152 and 15 <= y0 < 164:
                        paths[route] -= reward * self._aim(ahead, x0, y0)[1]
        best = paths.reshape(len(_KEYS), -1).min(axis=1)
        return best - 0.1 * (_KEYS == self._last)

    def _choose(self, obs: np.ndarray, step: int) -> int:
        f = obs[-1]
        # The first view of a room can still contain the previous wall.
        if not (obs[-2:, 2, 10:23] > 80).all():
            self._playing = False
            return RF
        if not self._playing:
            self._enter(f, step)
        self._detect(f)
        bots = _positions(self._robots)
        costs = self._options(bots)
        # Compare the safest walk with stopping to make a shot.
        stride = 1 + costs[1:].argmin()
        if bots and step >= self._reload:
            shot, value, flight = self._aim(bots, self._x, self._y)
            if value and costs[0] - 18 * value <= costs[stride]:
                self._reload = step + max(1, round(flight))
                return shot
        # If we can't shoot, we can still let a bullet pass.
        if self._shots and costs[0] + 12 < costs[stride]:
            stride = 0
        return int(_KEYS[stride])

    def move(self, obs: np.ndarray, step: int) -> int:
        """Read walls on entry and track both gunfire and robots on each step."""
        self._last = self._choose(obs, step)
        return self._last
