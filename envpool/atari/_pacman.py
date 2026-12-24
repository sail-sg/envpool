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

"""Play the home-console Pac-Man by sweeping one corner at a time.

The TV shows each ghost once in four frames. Two may be absent from
*every* observation. Pac-Man players use patterns here, taking advantage
of the ghosts' predictable turns. Our pattern for clearing a corner
works either way round, on every board. As the ghosts get faster, change
where we cross between corners to keep them near us when we eat a pill.
"""

from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import DOWN, LEFT, NOOP, RIGHT, UP, Atari

# L and R are the lanes either side of the ghost pen, C is the tunnel
# column. Number rows from the top. For R4, go vertically to row 4,
# then over to R. A star means take the outward exit and eat all the
# wafers in that corner. Entering on the lower row reverses the sweep.
# A double star loops back to the center to intercept a returning ghost.
# Keep using familiar routes when they work on later boards.
_ROUTES = {
    "R6 C7 R0 R1* L4 L1* R5 L7* R6 R7* L1 R4 L2 L0": (1,),
    "L6 R5* L7 L5* R6 L2 R0 R1* L1* R4 R3": (2,),
    "R6 L5 R7* L2 R1* L4 R5 L7* L1* R0": (3,),
    "R6 L7* R5 L6 R7* L2 R1* L0 L1* R4": (4,),
    "R6 L5 R7* L2 R1* L0 L1* L7* R4": (5, 6),
    "L6 R7* L5 L7* L3* R2 L0 R1* L4 R6": (7,),
    "L6 L7* R7* R3* L1 R0 L2 L1* R4 L5 R6": (8, 21),
    "R6 C7 R0 L1* R0 R1* L2 R4 L6 R7* L5 L7* R1 L2 L0": (9, 29),
    "R6 C7 R0 L1* R7* L2 R1* L6 L7* R5 L4 L0": (10, 15, 20, 23, 26, 31),
    "L6 L7* R7* R3* L0 R1 L2 L1* R4 L5 R6": (11, 14),
    "L6 R5 L7* R0 R1* L2 R1 L0 L1* R6 R7* L4": (12,),
    "L6 R5 L7* R0 R1* L0 L1* R6 R7* L4 R2 L1": (13,),
    "L6 R5 L7* R7* L2 R1* L0 L1* R4 C6": (16,),
    "L6 R5 L7* R0 R1* L1* R6 R7* L4 R2 L1": (17, 32),
    "L6 C7 R0 R1* L6 R7* L1* L7* R5 L4 R2 L1 L0": (18,),
    "R6 C7 L0 L1* R7* L2 R1* C0 L7* R5 L4": (19, 25),
    "L6 C7 R0 R1* L6 R7* L1* L7* R5 L4 R2 L0": (22, 24, 30),
    "R6 C7 R0 L1* R7* L2 R1* L7* R5 L4 L0": (27,),
    "L6 L7* R7* R3* L1 R2 L0 L1* R4 L5 R6": (28,),
    "L6 L7* R7* L6 L3* R1 L0 R2 R3* L4 R5": (33,),
    "L6 R5 L7* R7** L2 R1* L0 L1* R4 C6": (34,),
}
_TOURS = {board: tour for tour, boards in _ROUTES.items() for board in boards}

_ROWS = range(33, 188, 22)
_SCAN = np.array(_ROWS) * 84 // 250
_UNIT = {UP: (0, -1), LEFT: (-1, 0), RIGHT: (1, 0), DOWN: (0, 1)}


def _corner(side: str, door: int, hunt: bool) -> list[tuple[int, int]]:
    path = [(92, 5)]
    across = ((120, 6), (120, 5), (80, 5), (92, 7)) if hunt else ((120, 7),)
    for column, row in (
        (104, 4),
        (132, 5),
        (152, 4),
        (104, 5),
        *across,
        (104, 6),
        (152, 7),
        (132, 6),
        (120, 7),
    ):
        path.extend(((column, path[-1][1]), (column, row)))
    path.append((92, 7))
    if door % 4 == 3:
        path.reverse()
    return [
        (160 - x if side == "L" else x, y - 4 * (door < 4)) for x, y in path
    ]


class _Turn(NamedTuple):
    x: int
    y: int
    button: int


@lru_cache
def _route(tour: str) -> tuple[_Turn, ...]:
    path = [(80, 6)]
    for stop in tour.split():
        side, row = stop[0], int(stop[1])
        lane = {"L": 68, "R": 92, "C": 80}[side]
        path.extend(((path[-1][0], row), (lane, row)))
        if stop.endswith("*"):
            path.extend(_corner(side, row, stop.endswith("**")))

    turns: list[_Turn] = []
    for (x, i), (u, j) in pairwise(path):
        if x != u:
            key = RIGHT if u > x else LEFT
        elif i != j:
            tunnel = x == 80 and abs(i - j) == 7
            key = DOWN if (j > i) ^ tunnel else UP
        else:
            continue
        if turns and turns[-1].button == key:
            turns.pop()
        turns.append(_Turn(u, _ROWS[j], key))
    return tuple(turns)


class Pacman(Atari):
    """Read Pac-Man's position and signal each turn before its junction."""

    task = "Pacman-v5"
    actions = (NOOP, UP, RIGHT, LEFT, DOWN)
    advance_x = 6
    advance_y = 11

    def _reset(self) -> None:
        self._board = self._turn = 0
        self._food = len(_SCAN) * 84

    def move(self, obs: np.ndarray, step: int) -> int:
        """Signal the turn once we're close enough to its junction."""
        f = obs[-1]
        crumbs = np.count_nonzero(f[_SCAN] >= 82)
        if crumbs > self._food + 100:  # The maze refilled.
            self._board += 1
            self._turn = 0
        self._food = int(crumbs)
        tour = _route(_TOURS[min(self._board + 1, len(_TOURS))])
        tx, ty, key = tour[self._turn]
        if self._turn + 1 == len(tour):
            return key

        pac = f[:68] > 202
        pac[39:42, 41:43] = 0  # The vitamin is the same color.
        rows, cols = np.nonzero(pac)
        if not len(rows):
            return key
        dx = tx - round((cols.min() + cols.max() + 1) * 80 / 84)
        dy = ty - round((rows[0] + rows[-1] + 1) * 125 / 84)
        if tx == 80:
            dy = (dy + 88) % 176 - 88
        vx, vy = _UNIT[key]
        next_key = tour[self._turn + 1].button
        lead = self.advance_x if vx else self.advance_y
        if _UNIT[next_key] == (-vx, -vy):
            lead = 1  # Pac-Man can reverse between junctions.
        if abs(dy * vx + dx * vy) < 6 and -16 < dx * vx + dy * vy <= lead:
            self._turn += 1
            return next_key
        return key
