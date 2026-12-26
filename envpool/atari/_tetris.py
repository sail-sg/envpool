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

"""Play Tetris near the ceiling so the pieces have less far to fall."""

from collections import deque
from collections.abc import Iterator
from functools import cache

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    JoystickSequence,
)

# The deal, drawn as it appears at the top of the well.
_DEAL = """
##.. ##.. .##. .#.. ##.. ..#. .#.. .#.. .... .#.. .... .#.. .... ##.. .... .#..
##.. ##.. ##.. .##. .##. .##. ###. .##. ###. ##.. ###. .#.. ###. .#.. #### .#..
.... .... .... ..#. .... .#.. .... .#.. .#.. .#.. ..#. ##.. #... .#.. .... .#..
.... .... .... .... .... .... .... .... .... .... .... .... .... .... .... .#..
"""
_SHAPES = (np.asarray([list(s) for s in _DEAL.split()]) == "#").reshape(
    4, 16, 4
)


_TURNS = (1,) * 2 + (2,) * 4 + (4,) * 8 + (2,) * 2
_GRIPS = ((0, 1, FIRE), (-1, 0, LEFT), (1, 0, RIGHT), (-1, 1, LF), (1, 1, RF))
_Piece = tuple[tuple[int, int], ...]


@cache
def _cells(i: int, pivot: int, turns: int) -> _Piece:
    if _TURNS[i] < 4:
        shape = _SHAPES[:, i ^ (turns % 2)]
    else:
        shape = np.rot90(_SHAPES[:3, i, :3], -turns)
    return tuple((y, x + pivot - 1) for y, x in np.argwhere(shape).tolist())


def _chart(*rows: str) -> dict[tuple[int, ...], list[tuple[int, int, bool]]]:
    chart = {}
    for row in rows:
        skyline, *placements = row.split()
        chart[tuple(int(h, 36) for h in skyline)] = [
            (int(pose[1]), "^>v<".index(pose[0]), pose.endswith("*"))
            for pose in placements
        ]
    return chart


# How to play a row of the chart with a joystick
#
# Read the heights of your columns, left to right, relative to the
# lowest (A means ten, B eleven, etc.). Find the matching skyline.
# Then place the sixteen pieces above in order. ^ means as dealt.
#
# For example, ">2" says turn once and put the piece's pivot in
# column 2. The pivot starts in column 4. On a continuous stick
# you can slide left while turning. After a *, let gravity lock
# that piece to give the next one a full four ticks to steer.
_DISCRETE = _chart(
    "0000000000  ^8* ^7 >5 ^4 ^3 >1 ^6 v8 ^4 v6 ^8 ^3 ^6 >1 >0 ^1",
    "6633022211  ^9 ^3 ^7 ^8 ^2 ^4 v6 <6 >9 <7 v8 v5 ^1 >1 >4 ^3",
    "3344033433  ^9 ^9 ^1 ^2 >6 ^4 >6 ^0 ^1 >8 ^4 >1 ^6 ^3 >4 ^9",
    "3233022225  ^8 ^3 >0 ^0 ^2 ^8 ^5 ^6 ^7 ^5 ^2 >8 ^1 >1 >4 ^3",
    "4456011322  ^6 ^9 ^1 >7 >4 ^0 v6 <6 >9 <8 v3 ^9 ^1 ^3 >5 ^4",
    "2233041124  ^7 ^1 >7 ^5 ^2 ^0 v8 >6 ^3 ^9 ^3 >7 ^1 >8 >5 ^4",
    "1110042223  ^1 ^1 ^8 ^2 ^3 >2 >6 ^0 <5 ^2 >9 v8 >7 >6 >4 ^3",
)

_CONTINUOUS = _chart(
    "0000000000  ^6* ^5 ^4 >3 ^5 >3 >1 <3 v5 <7 ^8 ^1 >2 <5 ^5 ^0",
    "4330333322  ^9 ^5 ^7 ^8 >6 ^5 <1 ^2 <0 ^1 ^8 ^4 <2 <6 >3 ^0",
    "6320122211  ^9 ^7 >1 ^0 >4 >8 >4 v9 ^6 v2 v7 >1 ^8 >4 >3 >4",
    "3110122211  ^9 ^2 ^7 ^8 >4 ^6 ^1 ^0 <4 ^1 ^8 ^6 <2 >4 >2 ^3",
    "2350122111  ^9 ^9 >6 ^6 ^7 ^4 >0 ^1 ^4 ^9 <0 ^5 >2 v7 >3 ^0",
    "7440132533  ^9 ^2 >5 ^5 ^7 >1 <4 v9 >4 v8 ^1 ^7 v4 >1 >3 ^9",
    "3340121336  ^8 ^1 >5 ^5 >8 >6 v7 v2 >4 v0* >4 >8 <1 ^2 >3 ^0",
    "6550112433  ^9 ^2 ^5 >4 >6 >8 >0 ^5 >4 ^1 ^8 <5 <2 v7 >6 ^3",
    "3430115421  ^5 ^5 >8 ^6 >0 ^0 <9 ^2 ^8 >7 >5 >3 ^1 >1 >3 ^9",
    "4450122325  ^1 ^6 >1 ^7 >6 ^3 >8 ^4 ^5 ^9 <0 >6 >2 v7 >3 ^0",
)

# Centers of the cells, projected onto the policy image.
_ROW = (32 + 8 * np.arange(22)[:, None]) * 84 // 210
_COL = ((25.5 + 4 * np.arange(10)) * 84 / 160).astype(int)
_LEVEL = np.arange(22, 0, -1)[:, None]


def _landing(piece: _Piece, heights: list[int]) -> int:
    return min(21 - y - heights[x] if 0 <= x < 10 else -1 for y, x in piece)


class Tetris(JoystickSequence):
    """Read the stack and plan the next deal."""

    task = "Tetris-v5"
    actions = (NOOP, FIRE, RIGHT, LEFT, DOWN)

    @staticmethod
    def well(obs: np.ndarray) -> np.ndarray:
        """Read occupied squares, including those of the falling piece."""
        return obs[..., _ROW, _COL] != 111

    def _aim(
        self,
        i: int,
        goal: tuple[int, int],
        heights: list[int],
        y: int,
        beat: int,
    ) -> Iterator[int]:
        """Find a shortest route with enough headroom for every turn."""
        if goal == (4, 0):
            return iter(())
        moves = _GRIPS if self.continuous else _GRIPS[:3]
        queue: deque[tuple[int, int, tuple[int, ...]]] = deque([(4, 0, ())])
        seen = {(4, 0)}
        while queue:
            x, r, path = queue.popleft()
            clock = beat + len(path)
            for slide, spin, key in moves:
                pose = x + slide, (r + spin) % _TURNS[i]
                if pose in seen:
                    continue
                floor = _landing(_cells(i, *pose), heights)
                if floor < y + clock // 4:
                    continue
                # It's OK to lock on this command if we've arrived.
                if pose == goal:
                    return iter((*path, key))
                if floor >= y + (clock + 1) // 4:
                    seen.add(pose)
                    queue.append((*pose, (*path, key)))
        raise ValueError("No room to steer into the Tetris pattern")

    def play(self) -> Iterator[int]:
        """Find short drops that leave room to steer the next piece."""
        chart = _CONTINUOUS if self.continuous else _DISCRETE
        # Time one natural fall. Gravity ticks every four commands.
        yield NOOP
        yield NOOP
        bottom = self.well(self.obs[-1]).nonzero()[0][-1]
        while True:
            yield NOOP
            square = self.well(self.obs[-1]).nonzero()[0]
            if square[-1] > bottom:
                break

        # The pooled picture shows three rows if it caught the
        # square both before and after the fall.
        beat = 0 if square[-1] - square[0] == 2 else 1
        y = int(square[-1]) - 1
        heights = [0] * 10
        while True:
            base = min(heights)
            skyline = tuple(h - base for h in heights)
            for i, (x, r, hold) in enumerate(chart[skyline]):
                target = x, r
                piece = _cells(i, *target)
                landing = _landing(piece, heights)
                keys = self._aim(i, target, heights, y, beat)
                while y <= landing:
                    key = next(keys, NOOP if hold and y == landing else DOWN)
                    yield key
                    beat = (beat + 1) % 4
                    y += (key == DOWN) + (beat == 0)

                # Photograph the stack just before lock, including
                # any holes. The falling piece is above the skyline.
                well = self.well(self.obs[-2]) & (_LEVEL <= heights)
                for row, col in piece:
                    well[row + landing, col] = True
                kept = well[~well.all(axis=1)]
                columns = np.where(kept, _LEVEL[-len(kept) :], 0)
                heights = columns.max(axis=0).tolist()
                # If DOWN locked the piece, gravity could already
                # have dropped the next one by a row.
                y -= landing + 1
