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

"""Frogger. Plan each crossing from the traffic and open homes on screen."""

from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import DOWN, LEFT, NOOP, RIGHT, UP, Atari
from envpool.atari._vision import coverage

# One bit for each possible x at each height. Padding keeps a jump from
# spilling into the next lane. A jump moves eight screen pixels, even
# though pooling makes it look like four or five.
_W = 192
_LANES = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11)
_ROWS = (65, 60, 54, 49, 44, 34, 28, 23, 18, 13)
_BUTTONS = (NOOP, UP, LEFT, RIGHT, DOWN)
_JUMPS = (0, _W, -8, 8, -_W)
_GOALS = tuple(31 << (12 * _W + 11 + 32 * i) for i in range(5))

# Velocities measured in pixels per eight frames. From bottom to top,
# first the five traffic lanes, then five currents and the snake on shore.
_SPEED = (
    (-2, 1, -1, 2, -1, -2, 4, 2, -4, 4, 4),
    (-4, 2, -2, 4, -2, -4, 2, 4, -2, 2, 8),
    (-2, 4, -2, 4, -2, -4, 4, 8, -2, 4, 8),
    (-8, 4, -2, 4, -8, -1, 2, 4, -4, 2, 2),
    (-8, 2, -8, 2, -4, -8, 4, 2, -4, 4, 4),
    (-4, 8, -8, 1, -8, -4, 2, 4, -2, 1, 1),
    (-8, 4, -2, 4, -8, -1, 2, 4, -4, 2, 2),
    (-4, 2, -2, 4, -2, -4, 2, 4, -2, 2, 8),
    (-4, 8, -8, 1, -8, -4, 2, 4, -2, 1, 1),
    (-2, 8, -4, 2, -8, -2, 1, 2, -4, 4, 2),
)


def _strip(a: int, b: int) -> int:
    return (1 << b) - (1 << a)


def _shift(x: int, n: int) -> int:
    return x << n if n >= 0 else x >> -n


def _motion(t: int, v: int) -> int:
    pixels = -(-t // (8 // abs(v)))
    return pixels if v > 0 else -pixels


def _repeat(width: int, *starts: int) -> int:
    strip = sum(_strip(x, x + width) for x in starts)
    strip = (strip | strip >> 160) & _strip(0, 160)
    return strip | strip << 160 | strip << 320


# The same caravans recur at different speeds. The starts of the
# first four lanes repeat after half a screen.
_CARS = (
    ((0,), (0,), (0, 32), (0,)),
    ((0, 32), (0, 16), (0, 16), (0, 16)),
    ((0, 16), (0, 16, 48), (0,), (0, 16, 32)),
    ((0, 16, 32), (0, 16, 48), (0, 16, 32), (0, 16, 48)),
)


_LAYOUTS = (0, 1, 2, 1, 0, 1, 0, 3, 2, 3)


@lru_cache(None)
def _lanes(pattern: int) -> tuple[tuple[int, ...], np.ndarray]:
    cars = tuple(
        _repeat(8, *(start + d + h for d in offsets for h in (0, 80)))
        for start, offsets in zip((63, 18, 5, 38), _CARS[pattern], strict=True)
    )
    logs = (124, 156) if pattern == 2 else (124, 156, 28)
    fields = (
        *cars,
        _repeat(16, 7, 87),
        _repeat(8, 147, 3, 19),
        _repeat(16, *logs),
        _repeat(64, 27),
        _repeat(8, 34, 50),
        _repeat(32, 37, 117),
    )
    # Project every circular shift onto the interior of the DQN picture.
    x = np.arange(160)
    masks = np.array(
        [[(bits >> i) & 1 for i in range(160)] for bits in fields], np.float32
    )
    projected = (
        masks[:, (x[None, :] - x[:, None]) % 160] @ coverage(x, 1, 160)[:, 6:78]
    )
    return fields, projected


def _scan(obs: np.ndarray) -> np.ndarray:
    f = obs[:, _ROWS, 6:78].astype(float)
    f[:, 5:] -= 32
    return np.clip(f / np.maximum(f.max(axis=2, keepdims=True), 1), 0, 1)


def _phase(obs: np.ndarray) -> int:
    # Estimate the initial animation phase from three full exposures.
    # Include zero opening waits (first exposure ends one beat early).
    # Each exposure combines the last two frames of a four-frame turn.
    _, tiles = _lanes(0)
    t = np.arange(32)
    shifts = np.array([
        [_motion(i, v) % 160 for v in _SPEED[0][:-1]] for i in range(-1, 43)
    ])
    scene = tiles[np.arange(10), shifts]
    pair = np.maximum(scene[:-1], scene[1:])
    templates = pair[t[:, None] + np.array([3, 7, 11])]
    return int(((templates - _scan(obs)[1:]) ** 2).sum((1, 2, 3)).argmin()) - 1


def _traffic(obs: np.ndarray, t: int, level: int) -> list[int]:
    # Cars can change phase when the frog gets home. Refit them
    # directly rather than extrapolating through the celebration.
    current = _scan(obs)
    _, tiles = _lanes(_LAYOUTS[level])
    phase = []
    for j, v in enumerate(_SPEED[level][:5]):
        error = np.zeros(160)
        for k in range(4):
            moment = t + 4 * k - 12
            shift = np.arange(160) + _motion(moment, v) - _motion(t, v)
            before = shift + _motion(moment - 1, v) - _motion(moment, v)
            pair = np.maximum(tiles[j, shift % 160], tiles[j, before % 160])
            error += ((pair - current[k, j]) ** 2).sum(axis=1)
        phase.append(int(error.argmin()) - _motion(t, v))
    return phase


def _occupied(f: np.ndarray) -> int:
    flags = 0
    for i, home in enumerate(_GOALS):
        x = 8 + 32 * i
        # A fly or crocodile in the same recess is brighter.
        if (
            90
            < f[6:10, (x * 84 + 159) // 160 : (x + 16) * 84 // 160].max()
            <= 105
        ):
            flags |= home
    return flags


def _snake(f: np.ndarray) -> int:
    x = np.where(f[38:41, 6:78] < 190)[1]
    if not x.size:
        return 0
    center = (x.min() + x.max() + 13) * 80 / 84
    if center > 145:
        return 151
    return 9 if center < 14 else round(float(center))


def _pad(bits: int, n: int) -> int:
    step = 1
    while n:
        k = min(step, n)
        bits |= bits << k
        n -= k
        step *= 2
    return bits


_RIVER = _strip(6 * _W, 12 * _W)
_BANK = _strip(11, 143)
_INNER = _strip(8, 144)
_Front = tuple[int, ...]


def _choices(positions: _Front) -> _Front:
    # A jump needs a release or a change of direction first.
    # The same restriction applies when tracing paths backwards.
    idle, up, left, right, down = positions
    north_south = idle | up | down
    east_west = idle | left | right
    return (
        north_south | east_west,
        east_west | down,
        north_south | right,
        north_south | left,
        east_west | up,
    )


class _Hop(NamedTuple):
    # Group destinations that drift the same distance after landing.
    drifts: tuple[tuple[int, int], ...]
    launch: bool
    climb: bool

    def _boarding(self, bits: int, button: int, direction: int) -> int:
        # The first turtle can start carrying us one beat late.
        # The last beat of its drift can carry us back onto the bank.
        if button == 1 and self.launch:
            row = 7
        elif button == 4:
            row = 6
        else:
            return bits
        affected = bits & _strip(row * _W, (row + 1) * _W)
        return (bits ^ affected) | _shift(affected, direction)

    def forward(self, positions: _Front) -> _Front:
        choices = _choices(positions)
        places = []
        for i, dx in enumerate(_JUMPS):
            target = self._boarding(_shift(choices[i], dx), i, 1)
            after = 0
            for safe, drift in self.drifts:
                after |= _shift(target & safe, drift)
            if self.climb and i == 4:
                after &= ~_RIVER
            places.append(after)
        return tuple(places)

    def backward(self, wins: _Front) -> _Front:
        good = []
        for i, dx in enumerate(_JUMPS):
            origin = 0
            for safe, drift in self.drifts:
                origin |= _shift(wins[i], -drift) & safe
            good.append(_shift(self._boarding(origin, i, -1), -dx))
        return _choices(tuple(good))


def _plan(steps: Iterator[_Hop], goal: int) -> list[int]:
    # Breadth first search over possible (lane, x, last direction).
    start: _Front = (1 << 79, 0, 0, 0, 0)
    fronts = [start]
    hops = []
    for hop in steps:
        front = hop.forward(fronts[-1])
        if not any(front):
            return []
        fronts.append(front)
        hops.append(hop)
        if any(goal & f for f in front):
            break
    else:
        return []
    # Only retain predecessors of an earliest arrival. With ties,
    # climb early and prefer waiting to making extra sideways jumps.
    winners = [tuple(q & goal for q in fronts.pop())]
    for hop, front in zip(reversed(hops), reversed(fronts), strict=True):
        links = hop.backward(winners[-1])
        winners.append(tuple(w & u for w, u in zip(links, front, strict=True)))
    route = []
    for hop, wins in zip(hops, winners[-2::-1], strict=True):
        options = hop.forward(start)
        choice = next(i for i in (1, 0, 2, 3, 4) if options[i] & wins[i])
        start = tuple(u if j == choice else 0 for j, u in enumerate(options))
        route.append(_BUTTONS[choice])
    return route


class Frogger(Atari):
    """Read traffic, follow the currents and fill all five home slots."""

    task = "Frogger-v5"
    actions = NOOP, UP, RIGHT, LEFT, DOWN

    def _reset(self) -> None:
        self._phase = 0
        self._stage = 0
        self._river = [0] * 5
        self._occupied = 0
        self._retry = 0
        self._deadline = 0
        self._route: Iterator[int] = iter(())

    def _steps(
        self, obs: np.ndarray, start: int, free: int, retry: bool
    ) -> Iterator[_Hop]:
        level = self._stage % 10
        speed = _SPEED[level]
        fields, _ = _lanes(_LAYOUTS[level])
        offsets = _traffic(obs, start, level) + self._river
        snake = _snake(obs[-1]) - _motion(start, speed[-1])
        dive = retry or self._stage >= 10
        climb = not retry and self._stage >= 9
        for frame in range(start, start + 4 * (380 if retry else 305), 4):
            # Alternating groups of turtles dive for a quarter
            # of a cycle. Stay clear of both transitions.
            phase = (frame // 4 - 47) % 256
            t = (frame + 1) & ~1
            safe = {0: _BANK | (_BANK << (6 * _W)) | free}
            for j, row in enumerate(_LANES):
                field = fields[j]
                if dive and row == 7 and 70 <= phase < 249:
                    field |= field << 65
                if dive and row == 10 and 6 <= phase < 185:
                    field |= field >> 60
                if row == 11 and self._stage:
                    # Avoid the jaws on the front of the crocodile.
                    field = _repeat(19, 37) | _repeat(32, 117)
                v = speed[j]
                first = _motion(t, v)
                positions = field >> (160 - (first + offsets[j]) % 160)
                if row <= 5:
                    # Cover both landing and the next chance to jump.
                    positions |= _shift(positions, _motion(t + 5, v) - first)
                    allowed = _INNER & ~(_pad(positions, 9) >> 8)
                    dx = 0
                else:
                    allowed = _INNER & (positions >> 2) & (positions >> 4)
                    dx = _motion(t + 3, v) - _motion(t - 1, v)
                safe[dx] = safe.get(dx, 0) | (allowed << (row * _W))
            avoid = 0
            if self._stage >= 3:
                x = (snake + _motion(frame, speed[-1])) % 160
                avoid = _strip(max(0, x - 18), min(160, x + 14)) << (6 * _W)
            if self._stage >= 4 and not retry:
                # The snake on the long log slithers from end to end.
                center = (59 + _motion(frame, speed[7]) + offsets[7]) % 160
                if center > 30:
                    x = (
                        2 * center - 57
                        if center < 86
                        else max(114, 2 * center - 160)
                    )
                    gap = 13 if self._stage >= 9 else 12
                    avoid |= _strip(max(0, x - gap - 5), min(160, x + gap)) << (
                        9 * _W
                    )
            yield _Hop(
                tuple((mask & ~avoid, dx) for dx, mask in safe.items()),
                t % 4 == 2,
                climb,
            )

    def move(self, obs: np.ndarray, step: int) -> int:
        """Plan again whenever a new frog is ready at the curb."""
        if step < 3:
            return NOOP
        if step == 3:
            self._phase = _phase(obs)
        frame = step * 4 + self._phase
        # The starting countdown holds the first frog at the curb.
        if frame < 437:
            return NOOP
        button = next(self._route, None)
        if button is not None:
            return button
        if step < self._retry or obs[-1, 69:71, 42:45].min() >= 195:
            return NOOP
        flags = _occupied(obs[-1])
        if not flags and self._occupied >= 4 and step > self._deadline:
            # Long intermission followed by five empty homes. Keep the
            # current positions continuous as the next level speeds up.
            old = _SPEED[self._stage % 10]
            self._stage += 1
            self._occupied = 0
            new = _SPEED[self._stage % 10]
            boundary = frame - (2 if 4 <= self._stage < 7 else 4)
            for i in range(5):
                self._river[i] += _motion(boundary, old[i + 5]) - _motion(
                    boundary, new[i + 5]
                )
            self._retry = step + (7 if self._stage >= 9 else 6)
            return NOOP
        self._occupied = max(
            self._occupied, sum(bool(flags & g) for g in _GOALS)
        )
        goal = sum(_GOALS) & ~flags
        # On the faster boards, aim at the middle of each opening
        # to leave room for the last tick of drift before landing.
        aim = goal & goal << 1 & goal >> 1 if self._stage >= 9 else goal
        route = _plan(self._steps(obs, frame, aim, False), aim)
        if not route and self._stage >= 9:
            route = _plan(self._steps(obs, frame, goal, True), goal)
        if not route:
            self._retry = step + 55
            return NOOP
        self._retry = step + len(route) + (4 if self._stage >= 9 else 5)
        self._deadline = self._retry + 75
        self._route = iter(route)
        return next(self._route)
