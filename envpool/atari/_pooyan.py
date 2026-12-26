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

"""Shoot wolves from the basket and dodge their return fire in Pooyan."""

from collections.abc import Iterator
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
    with_fire,
)

# Read each of six balloons by the brightness of its fabric. A wolf
# underneath a balloon may raise a shield or abandon it altogether.
_PAINT = np.array([236, 116, 157, 172, 128, 147])
_SHADE = np.full(256, -1)
_SHADE[(_PAINT[:, None] + np.arange(-2, 3)).ravel()] = np.repeat(
    np.arange(6), 5
)


class _Balloon(NamedTuple):
    column: int
    row: int
    wolf: bool
    shield: bool


def _balloons(f: np.ndarray, top_first: bool) -> dict[int, _Balloon]:
    fabric = _SHADE[f[25:66:8, 24:60:17]]
    coat = f[27:68:8, 24:60:17]
    # A pooled balloon may be visible on two rungs during a move.
    view = {}
    for row, col in zip(*np.nonzero(fabric != -1), strict=True):
        i = int(fabric[row, col])
        if i in view and top_first:
            continue
        p = int(coat[row, col])
        view[i] = _Balloon(
            int(col), int(row), p >= 65, p >= (98, 115, 120)[col]
        )
    return view


def _flight(row: int, bait: bool) -> Iterator[tuple[int, int, int]]:
    """Yield the column, rung and travel time in TV frames."""
    if bait:
        yield 2, row, 6
        yield 1, row, 22
        for drop in range(2, 6 - row):
            yield 0, row + drop, 28 + 3 * drop
    else:
        yield 2, row, 3
        yield 1, row, 11
        yield 0, row, 19


class Pooyan(Atari):
    """Protect the piglets on descent and the cliff on the way back up."""

    task = "Pooyan-v5"
    actions = NOOP, FIRE, UP, DOWN, UF, DF

    def _reset(self) -> None:
        self._ready = False
        self._last = NOOP
        self._rung = self._watch = -1
        self._ticks = 4
        self._release = -10
        self._clear = 0
        self._aimed: set[int] = set()
        self._stones: dict[tuple[int, int], int] = {}
        self._edges: np.ndarray | None = None
        self._cliff = False
        self._rock = 0

    def _targets(self, row: int, bait: bool) -> tuple[dict[int, int], float]:
        hits: dict[int, int] = {}
        value = 0.0

        def price(i: int) -> float:
            w = self._view[i]
            left = w.row if self._up else 5 - w.row
            return 1 + 1.6 / (1 + left) ** 2 + (0.3 if w.column == 2 else 0)

        def target(col: int, y: int) -> int | None:
            i = self._at.get((col, y))
            return None if i in hits or i in self._aimed else i

        for col, y, t in _flight(row, bait):
            i = target(col, y)
            if i is None:
                continue
            w = self._view[i]
            if not bait:
                reward = price(i) * (0.3 if w.shield else 1) if w.wolf else 0.14
                return {i: t}, reward
            if w.wolf:
                hits[i] = t
                value += price(i)
                continue
            # Bait can bounce off an empty balloon. On its way back
            # down it sweeps the nearest column.
            if col == 1:
                for j, extra in enumerate((11, 12, 15, 18), 1):
                    other = target(2, y + j)
                    if other is not None and self._view[other].wolf:
                        hits[other] = t + extra
                        value += price(other)
            break
        return hits, 2 * value

    def _threats(self, f: np.ndarray) -> tuple[list[float], list[float]]:
        # A stone has a bright right edge and travels about two pooled
        # pixels per decision. Allow for a wolf changing rungs as it fires.
        scan = f[25:66:8, 22:71].astype(np.int16)
        pairs = scan[:, :-1] + scan[:, 1:]
        edges = pairs[:, :-2] - pairs[:, 2:] > 90
        edges[:, :-1] &= ~edges[:, 1:]
        approaching = [0.0] * 6
        danger = [0.0] * 6
        later = [0.0] * 6
        previous = self._edges
        self._edges = edges
        if previous is not None:
            near = previous[:, :-2].copy()
            near[1:] |= previous[:-1, :-2]
            near[:-1] |= previous[1:, :-2]
            match = near.copy()
            match[:, 1:] |= near[:, :-1]
            match[:, :-1] |= near[:, 1:]
            movers = edges[:, 2:] & match & ~previous[:, 2:]
            stones: dict[tuple[int, int], int] = {}
            for r, col in zip(*np.nonzero(movers), strict=True):
                x = round((26 + int(col)) * 160 / 84)
                if x >= 129 or (x - 50) % 32 <= 25:
                    stones[int(r), x] = 0
            for (r, x), age in self._stones.items():
                x += 4
                if x > 145 or age >= (4 if self._cliff else 5):
                    continue
                if not any(
                    abs(j - x) < 5 and abs(h - r) <= 1 for h, j in stones
                ):
                    stones[r, x] = age + 1
            self._stones = stones
            for (r, x), age in stones.items():
                weight = 1.0 if age < 2 else 0.3
                center = 133 if self._cliff else 134
                if x <= center:
                    approaching[r] += weight
                touch = x + 4 * (self._ticks - (2 if self._cliff else 0))
                radius = 10 if self._cliff else 5
                if touch <= center + radius and touch + 16 >= center - radius:
                    danger[r] += weight
                if (
                    touch + 16 <= center + radius
                    and touch + 32 >= center - radius
                ):
                    later[r] += weight
        # The wolves behind the basket show their snouts a little
        # before lunging. Prioritize dodging them over shooting stones.
        for r in np.flatnonzero(f[23:71, 74].reshape(6, 8)[:, :6].max(1) > 42):
            danger[r] += 5
            later[r] += 5
        if self._cliff:
            # Leave at least one escape route for the following stride.
            for r in range(6):
                danger[r] += 3 * min(later[max(0, r - 1) : r + 2])
        return approaching, danger

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose a reachable rung, leaving a free tick for a last dodge."""
        f = obs[-1]
        # Distinguish the return journey by the boulder on the cliff.
        rock = np.count_nonzero(f[10, 29:62] == 110) >= 2
        self._rock = min(15, self._rock + 1) if rock else max(0, self._rock - 1)
        if self._rock >= 9:
            self._cliff = True
        elif not self._rock:
            self._cliff = False
        dim = bool(f[77, 17] < 173)
        self._view = _balloons(f, dim)
        self._at = {(w.column, w.row): i for i, w in self._view.items()}
        self._up = dim or self._cliff

        seats = np.flatnonzero(f[24:65:8, 71] >= 85)
        if not seats.size:
            self._rung = -1
            self._ticks = 4
            self._last = NOOP
            return NOOP
        m = int(seats[0])
        red = bool(f[14, 72] < 112)
        held = red and f[26 + 8 * m, 70] == 115
        load = not red and f[26, 70] == 236
        # During a downward move, read the bait at the old seat and
        # steer from the lower of the two overlapping seats.
        if self._last in (DOWN, DF) and len(seats) == 2:
            m = int(seats[-1])
        if self._rung != m:
            self._ticks = 4
            self._rung = m
        # Synchronize the first shot to the strip of grass lighting up.
        # Hold one turn if the first balloon has already entered the field.
        entering = not self._ready and not dim
        self._ready |= entering
        delay = entering and f[20:66, 22:60].max() > 100
        if step >= self._clear:
            self._aimed.clear()
        approach, danger = self._threats(f)
        worth = [0.0] * 6
        if not red or held:
            for r in range(6):
                _, v = self._targets(r, held)
                if not held and approach[r]:
                    v = max(v, 0.2 if self._cliff else 0.7)
                worth[r] = v
        worth[1 if self._cliff else 0] += 0.75 if self._cliff else 1.5
        if load or (red and not held):
            worth[0] += 4 if self._cliff else 3

        def rank(y: int) -> tuple[float, int, int]:
            # A full displacement takes four decisions. Only the first
            # rung of a longer journey is committed on this turn.
            distance = abs(m - y)
            first = max(m - 1, min(m + 1, y))
            cost = (10 if self._cliff else 200) * danger[first]
            cost += 0.2 * approach[first]
            travel = max(0, distance - 1) + (self._ticks / 4 if distance else 0)
            score = worth[y] / (1 + travel * (0.1 if self._cliff else 0.18))
            score += (0.5 if self._cliff else 0.1) * (self._watch == y) + (
                0.3 if self._cliff else 0.1
            ) * (not distance)
            return score - cost, -distance, y

        y = max(range(6), key=rank)
        self._watch = y
        fetch = load and y == m == 0
        fire = not (red and not held or fetch) and step >= self._release + 2
        fire = fire and (
            m == y or (not held and worth[m] >= (2.5 if self._cliff else 0.8))
        )
        if y < m or fetch:
            b = UP
        elif y > m:
            b = DOWN
        else:
            b = UP if self._ticks > 1 else NOOP
        if b:
            self._ticks = 4 if self._ticks == 1 else self._ticks - 1
        if self._ready and not delay and fire:
            hits, _ = self._targets(m, held)
            self._release = step
            self._clear = step + (
                10
                if held
                else max(1, (max(hits.values(), default=27) + 2) // 4)
            )
            self._aimed = set(hits)
            b = with_fire(b)
        self._last = b
        return b
