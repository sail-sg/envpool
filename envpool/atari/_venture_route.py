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

"""Move an archer through Venture's rooms."""

from functools import lru_cache

import numpy as np

from envpool.atari._paths import distances
from envpool.atari._vision import window_reduce

MOVE = np.array([
    (1, 0),
    (-1, 0),
    (0, -1),
    (0, 1),
    (1, -1),
    (-1, -1),
    (1, 1),
    (-1, 1),
    (0, 0),
])
DEPTH = 12
Y, X = np.ogrid[:105, :160]
DY, DX = np.ogrid[-DEPTH : DEPTH + 1, -DEPTH : DEPTH + 1]
_WINDOWS = [
    np.s_[i : 2 * DEPTH + 1 - i, i : 2 * DEPTH + 1 - i]
    for i in range(DEPTH - 1)
]


def shrink(
    cells: np.ndarray, width: int, height: int, *, outside: int = 0
) -> np.ndarray:
    """Allow for the space a sprite occupies."""
    y, x = height // 2, width // 2
    pad = ((y, height - 1 - y), (x, width - 1 - x))
    return window_reduce(
        np.pad(cells, pad, constant_values=outside),
        height,
        width,
        np.minimum,
    )


@lru_cache(64)
def nearest(floor: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Extend a route to a nearby starting point, e.g. against a wall."""
    clear = np.frombuffer(floor, bool).reshape(105, 160)
    # In each row first try the closest open column. Then compare rows.
    left = np.maximum.accumulate(np.where(clear, X, -256), 1)
    right = np.minimum.accumulate(np.where(clear, X, 415)[:, ::-1], 1)[:, ::-1]
    column = np.where(X - left <= right - X, left, right)
    squared = (X - column).T[:, None, :] ** 2 + (Y - Y.T) ** 2
    row = squared.argmin(2).T
    col = column[row, X]
    where = np.stack((col, row), -1)
    gap = np.hypot(Y - row, X - col).astype(np.float32)
    return where, gap


def route(
    floor: np.ndarray, goals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Price the way to the nearest goal."""
    moves = distances(np.pad(floor, 1), np.pad(goals, 1))[1:-1, 1:-1]
    where, gap = nearest((moves < 255).tobytes())
    return moves[where[..., 1], where[..., 0]] + gap, gap


def advance(
    start: np.ndarray,
    step: np.ndarray,
    count: int | np.ndarray,
    padded: np.ndarray,
) -> np.ndarray:
    """Take one or two paces unless obstructed by a wall."""
    dx, dy = step.T
    x, y = (start + step + 2).T
    one = (count > 0) & padded[y, x]
    extra = (count > 1) & padded[y + dy, x + dx]
    return start + step * (one * (1 + extra))[..., None]


def _cadences() -> tuple[np.ndarray, ...]:
    # He moves once in three game frames, so some decisions take
    # two paces. The face can be two game frames behind.
    phase = np.arange(6) % 3
    lag = np.repeat([0, 2], 3)
    clock = 4 * np.arange(3)[:, None] - phase
    pictures = (clock - 4 - lag, clock - 4, clock - lag, clock, clock + 4)
    return tuple(np.diff(np.stack(pictures) // 3, axis=0))


_CADENCES = _cadences()


class Motion:
    """Work out when the player's next step will land."""

    def __init__(self, free: np.ndarray) -> None:
        self._padded = np.pad(free, 2)
        self.free = self._padded[2:-2, 2:-2]
        self._tick = 0
        self._loss = np.zeros(6)
        self._before: np.ndarray | None = None
        self._earlier = MOVE[-1]
        self.action = self._earlier
        self.paces = 1

    def locate(self, seen: np.ndarray) -> np.ndarray:
        """Account for movement since the last sighting."""
        old, steps, pending, upcoming = (n[self._tick % 3] for n in _CADENCES)
        if self._before is not None and np.any(self._before != seen):
            change = advance(self._before, self._earlier, old, self._padded)
            new = advance(change, self.action, steps, self._padded)
            self._loss *= 0.95
            self._loss += abs(new - seen).sum(1)
        best = self._loss.argmin()
        self._before, self._earlier = seen, self.action
        self.paces = int(upcoming[best])
        self._tick += 1
        return advance(seen, self.action, pending[best], self._padded)


class Plan:
    """Look a few moves ahead along a longer route."""

    def __init__(
        self,
        remaining: np.ndarray,
        floor: np.ndarray,
        fees: np.ndarray | None = None,
        finish: np.ndarray | None = None,
    ) -> None:
        self._padded = np.pad(floor, 2)
        self.nearest, _ = nearest(floor.tobytes())
        toll = np.where(floor, 1, 10000) if fees is None else fees
        self._fare = self._pad(toll)
        self._route = self._pad(remaining)
        self._finish = None if finish is None else np.pad(finish, DEPTH)

    @staticmethod
    def _pad(grid: np.ndarray) -> np.ndarray:
        return np.pad(grid.astype(np.float32), DEPTH, constant_values=10000)

    def costs(
        self, center: np.ndarray, hazards: np.ndarray, paces: int
    ) -> np.ndarray:
        """Return the travel cost for each of the nine moves."""
        x, y = center
        box = np.s_[y : y + 2 * DEPTH + 1, x : x + 2 * DEPTH + 1]
        base = self._route[box]
        toll = self._fare[box]
        value = base
        for i, window in enumerate(_WINDOWS):
            value = value + hazards[DEPTH - 1 - i][window] + toll[window]
            if self._finish is not None:
                np.copyto(value, base[window], where=self._finish[box][window])
            at_two = value
            value = window_reduce(value, 3, 3, np.minimum)

        here = np.s_[DEPTH - 1 : DEPTH + 2, DEPTH - 1 : DEPTH + 2]
        next_place = (
            advance(center, MOVE, 1, self._padded) if paces else center + MOVE
        )
        px, py = (next_place - center + 1).T
        result = (hazards[0][here] + toll[here])[py, px]
        if paces == 2:
            dx, dy = (advance(next_place, MOVE, 1, self._padded) - center + 2).T
            result += at_two[dy, dx]
        else:
            result += value[py, px]
        if self._finish is not None:
            ends = self._finish[box][here][py, px]
            result[ends] = base[here][py[ends], px[ends]]
        return result + 0.1 * ((next_place == center).all(1) & (paces != 0))


def exposure(
    floor: np.ndarray, reachable: np.ndarray, doors: np.ndarray
) -> np.ndarray:
    """How much head start would we need to reach each door safely?"""
    height, width = floor.shape
    latest = np.full((height + 2, width + 2, len(doors)), -255, np.int16)
    leave = latest[1:-1, 1:-1]
    deadline = np.where(floor, reachable.astype(np.int16), -255)
    x, y = doors.T
    leave[y, x, np.arange(len(x))] = deadline[y, x]
    while True:
        # There's time to walk to the next spot, and we leave this
        # spot before a guard can get here.
        via = window_reduce(latest, 3, 3, np.maximum) - 1
        when = np.minimum(deadline[..., None], via)
        if not np.any(when > leave):
            head_start = (3 - leave).clip(0, 255)
            return np.moveaxis(head_start, -1, 0)
        np.maximum(leave, when, out=leave)
