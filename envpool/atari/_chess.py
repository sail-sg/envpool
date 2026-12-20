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

"""Play the Blackmar–Diemer Gambit against the default chess opponent."""

from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    EIGHT_WAY,
    FIRE,
    NOOP,
    JoystickSequence,
    direction,
)

_R, _C = divmod(np.arange(64), 8)
_LEFT = ((44 + 8 * _C) * 84 + 159) // 160
_BOTTOM = (36 + 17 * (_R + 1)) * 84 // 210
_SHADE = np.where((_R + _C) % 2, 41, 64)
# Sample inside the square, where even a pawn is tall enough to see.
_X = _LEFT[:, None, None] + np.arange(3)
_Y = _BOTTOM[:, None, None] + np.arange(-4, 0)[:, None]


def _square(name: str) -> int:
    return 8 * (8 - int(name[1])) + ord(name[0]) - ord("a")


# On move nine the pawn on d5 takes en passant on e6. Keep driving
# it forward to draw the king out. By the time the king takes refuge
# on f7, the knight on c7 protects the queen's mating square.
_BOOK = tuple(
    (_square(move[:2]), _square(move[2:]))
    for move in (
        "d2d4 d7d5 b1c3 b8c6 e2e4 d5e4 d4d5 c6b4 a2a3 b4a6 f1b5 c8d7 "
        "b5a6 b7a6 d1e2 e7e5 d5e6 d7c6 e6f7 e8f7 e2c4 c6d5 c3d5 a8b8 "
        "d5c7 f7g6 c4e4 g6f7 e4e6"
    ).split()
)


def _distances(a: int) -> np.ndarray:
    """Number of squares to slide in one direction (100 if unreachable)."""
    x, y = np.abs(_C - a % 8), np.abs(_R - a // 8)
    return np.where((x == 0) | (y == 0) | (x == y), np.maximum(x, y), 100)


class VideoChess(JoystickSequence):
    """Enter moves and recognize each book reply by the flashing piece."""

    task = "VideoChess-v5"
    actions = (NOOP, FIRE, *EIGHT_WAY)

    @staticmethod
    def occupied(obs: np.ndarray) -> np.ndarray:
        """Read occupied squares in order from a8 to h1, including the cursor."""
        return np.any(obs[-1][_Y, _X] != _SHADE[:, None, None], axis=(1, 2))

    def _tile(self, i: int) -> np.ndarray:
        return self.obs[-1][_Y[i], _X[i]]

    def _empty(self, i: int) -> bool:
        return bool(np.all(self._tile(i) == _SHADE[i]))

    def _board(self) -> bool:
        # During a computer move the checkerboard disappears.
        return bool(self.obs[-1, 14, 23] != self.obs[-1, 14, 52])

    def _slide(self, a: int, b: int, blinking: int = -1) -> Iterator[int]:
        stops = [b]
        travel = _distances(a)
        if travel[b] > 7:
            # Turn somewhere we'll see the piece arrive. A knight passing
            # over our other knight momentarily disappears.
            cost = travel + _distances(b) + 20 * self.occupied(self.obs)
            if blinking >= 0:
                cost[blinking] += 40
            stops.insert(0, int(cost.argmin()))

        for stop in stops:
            if stop != a:
                command = direction(stop % 8 - a % 8, stop // 8 - a // 8)
                before = self._tile(stop)
                while np.array_equal(self._tile(stop), before):
                    yield command
                a = stop

    def play(self) -> Iterator[int]:
        """Follow the cursor, pick up our piece, then carry it to its square."""
        cursor, blinking = _square("d4"), -1
        line = iter(_BOOK)
        for src, target in line:
            yield from self._slide(cursor, src, blinking)
            while not self._empty(src):
                yield FIRE
            yield from self._slide(src, target)

            reply = next(line, None)
            if reply is None:
                break

            # The computer leaves our cursor where it picked up its
            # piece, and blinks that piece on its new square.
            cursor, blinking = reply
            old = self._tile(cursor)
            while self._board():
                yield FIRE
            while (
                not self._board()
                or np.array_equal(self._tile(cursor), old)
                or not self._empty(blinking)
            ):
                yield NOOP
            while self._empty(blinking):
                yield NOOP

        yield from repeat(FIRE)
