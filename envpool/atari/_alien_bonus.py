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

"""Cross the six lanes in Alien after clearing a maze.

Each lane has a pair of runners. They move in formation, so after
we see them once we can track all six lanes with a single offset.
Look for gaps wide enough for the pilot to fit through. Sometimes
we have to pass up an opening to avoid running headfirst into the
aliens in the next lane. Plan as far as the prize at the very top.
"""

from __future__ import annotations

from functools import cache, lru_cache

import numpy as np

from envpool.atari._controller import NOOP, UP
from envpool.atari._paths import crossing, distances
from envpool.atari._vision import SpriteLocator, bitmap, coverage

RUNNER = bitmap(
    "18101810183c3c381c34342424 181018123e7c58183e6f61c181 18101810181818181818181818",
    (3, 13, 8),
)

ALIEN = bitmap(
    "50f4bc2d0f0c0e2ebeee0a0a0a 68f8ba2e0c0c0e2ebce4040404 68f8ba2e0c0c0e2ebefb113121",
    (3, 13, 8),
)


_LANES = np.arange(42, 143, 20)
_COLUMNS = np.arange(117)
# The left of each pair, starting at the edge and moving along its lane.
_PAIRS_X = np.array([129 - _COLUMNS, 12 + _COLUMNS] * 3, dtype=np.int16)
_ROW = np.arange(6)[:, None]


@cache
def _lineup() -> tuple[np.ndarray, np.ndarray]:
    # Where to look for each possible pair. The second runner is
    # 32 TV pixels to the right of the first one.
    shape = ALIEN.sum(1).mean(0).astype(np.float32)
    pair = _PAIRS_X[:2, :, None] + np.arange(8)
    strips = coverage(pair, 1, 160) + coverage(pair + 32, 1, 160)
    body = np.stack((shape, shape[::-1]))[:, None, :, None]
    return coverage(_LANES - 5, 13, 210), np.sum(body * strips, axis=-2)


def _sight(f: np.ndarray) -> np.ndarray:
    height, pairs = _lineup()
    scans = height @ f.astype("f")
    out = np.empty((6, 117), np.float32)
    for side in range(2):
        out[side::2] = scans[side::2] @ pairs[side].T
    return out


@lru_cache(maxsize=4)
def _badge() -> SpriteLocator:
    clip = RUNNER[:, :8]
    return SpriteLocator(
        np.where(np.concatenate((clip, clip[..., ::-1])), 153, 0)
    )


_LR = _ROW % 2


_Y = np.arange(16, 165, 2)


@cache
def _touch() -> np.ndarray:
    who = np.asarray(RUNNER.any(0))
    who |= who[:, ::-1]
    threats = np.asarray(ALIEN.any(0))
    pad = 40
    space = np.zeros((2, pad * 2 + 1, pad * 2 + 1), bool)
    space[:, 1:-1, 1:-1] = True
    contact = np.zeros_like(space)
    ry, rx = np.nonzero(who)
    for k, bug in enumerate([threats, threats[:, ::-1]]):
        y, x = np.nonzero(bug)
        contact[k, pad + y[:, None] - ry, pad + x[:, None] - rx] = True
    approach = distances(space, contact).astype("i")
    back = distances(space, ~contact).astype("i")
    # Distance to the danger zone, or depth within it.
    return np.maximum(approach - 0.5, 0) - np.maximum(back - 0.5, 0)


@cache
def _openings() -> np.ndarray:
    separation = _touch()
    dx = 77 - np.stack([_PAIRS_X, _PAIRS_X + 32])  # compare left edges
    dy = (_Y - 6) - (_LANES[:, None] - 5)  # compare top edges
    columns = (40 + dx).clip(1, 79)
    rows = (40 + dy).clip(1, 79)
    pairs = separation[
        _LR[..., None], rows[None, :, None, :], columns[..., None]
    ]
    return pairs.min(0).astype(np.float32)


def _gaps(formation: np.ndarray) -> np.ndarray:
    posts = (formation[:, None] + _COLUMNS) % 117
    return _openings()[_ROW, posts].min(0)


def _pace(maze: int) -> tuple[float, float, float, int]:
    # Per game frame, estimate how far we can run, how far each pair
    # goes before and after it speeds up, and when that happens.
    early = maze <= 6
    tier = (maze + 1) // 2 if early else 2
    speed = 0.89 + 0.15 * tier
    easy = 0.317 + 0.027 * tier
    hard = speed / 2 if maze < 7 else (0.58 if maze < 9 else 0.65)
    if maze == 7:
        speed = 1.113
    switch = 122 - 9 * maze if early else (24 if maze < 9 else 0)
    return speed, easy, hard, switch


class Sprint:
    """Read the formation from the settling picture and time our run."""

    margin = 7.0
    lineup = 14  # At first the runners stand still.
    deadline = 139
    again = 9

    def __init__(self, level: int) -> None:
        """Start below the lowest alien lane."""
        self.speed, self.easy, self.hard, self.switch = _pace(level)
        self.y = 164.0
        self.age = 0
        self.formation: np.ndarray | None = None
        self.plan: list[int] = []

    def _paths(self, phase: float) -> list[int]:
        # Lay out a course. Each step is as far up the screen as
        # we can walk in a single game frame.
        frames = 4 * max(20, self.deadline - self.age)
        t = 4 * (self.age - self.lineup) + np.arange(frames) + 1
        speed = np.where(t > self.switch, self.hard, self.easy)
        self.dots = phase + 0.3 + (speed * (t > 0)).cumsum()
        r = self.y - self.speed * np.arange(220)
        rows = (r - 16) / 2
        floor = rows.clip(0, self.gaps.shape[1] - 1).astype(int)
        next_ = np.minimum(floor + 1, self.gaps.shape[1] - 1)
        fraction = (rows % 1).astype("f")
        at = (
            self.gaps[:, floor] * (1 - fraction)
            + self.gaps[:, next_] * fraction
        )
        lanes = np.asarray(self.dots.round(), int) % 117
        safe = at[lanes]
        safe[:, r < 20] = 100.0
        goal = max(0, int(np.sum(r > 24)))
        self.made = self.age
        for cushion in [self.margin, 1.0, 0.0]:
            seats = [
                int.from_bytes(b, "little")
                for b in np.packbits(safe > cushion, axis=1, bitorder="little")
            ]
            plan = crossing(seats.__getitem__, 0, goal, UP, range(0, frames, 4))
            if plan:
                return plan
        return [UP]

    def move(self, f: np.ndarray) -> int:
        """Take one step through a gap. Replan if a runner is off course."""
        if self.age < self.lineup:
            self.age += 1
            return NOOP
        top, col, _ = _badge()(f)
        y = top[abs(col - 77) < 6] + 6
        if y.size:
            self.y = float(y[np.argmin(abs(y - self.y))])
        ink = _sight(f)
        if self.formation is None:
            self.formation = np.asarray(ink.argmax(1))
            self.gaps = _gaps(self.formation)
        shifted = (self.formation[:, None] + _COLUMNS) % 117
        phase = int(ink[_ROW, shifted].sum(0).argmax())
        lag = self.age - self.made if self.plan else 0
        if self.plan and lag < self.again:
            offset = phase + 0.3 - self.dots[4 * lag - 1]
            if abs((offset + 58.5) % 117 - 58.5) > 1.7:
                self.plan = []
        if not self.plan or lag >= self.again:
            self.plan = self._paths(phase)
        self.age += 1
        key = self.plan.pop(0)
        if key == UP:
            self.y = max(16.0, self.y - self.speed * 4)
        return key
