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

"""Trace the gorilla and paint roller mazes in Amidar.

Leaving two neighboring boxes with only their common side unpainted can
cost you a bonus. If the fourth corner box also finishes the maze,
you miss the chicken chase altogether.

To try the last stroke yourself, see examples/heuristic/atari.md.
"""

from collections.abc import Iterator
from itertools import repeat
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    FOUR_WAY,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    JoystickSequence,
    with_fire,
)

# Number the rows A to F from the top and the columns 1 to 32
# from the left, one column per four-pixel segment.
_ROW = (17, 47, 77, 107, 137, 163)
_HOME = np.array([142, 92])
_ARROWS = ((RIGHT, LEFT), (DOWN, UP))


class _Pattern(NamedTuple):
    """Count joystick updates from the tracer leaving the top-left corner."""

    corners: str  # +n adds n moves to the schedule.
    jumps: tuple[int, ...]


_BOTTOM_RIGHT = "C29 D29 D27 E27 E32 F32 F26 E26"
_PATTERNS = (
    _Pattern(
        f"+4 {_BOTTOM_RIGHT} E13 F13 F7 E7 E1 A1 +6 A26 B26 "
        "B32 A32 A22 B22 B13 C13 C20 B20 B18 A18 A15 B15 B11 +6 A11 A7 B7 "
        "B1 C1 C5 B5 B10 C10 C12 D12 D21 +6 C21 C23 B23 B28 C28 C23 B23 B32 "
        "D32 D18 E18 E15 D15 +4 D1 F1 F13 +15 F20 E20 E7 +22 E6 D6 D4 C4 "
        "C12 D12 D15 E15 E20 F20 F32 D32",
        jumps=(103, 1017, 1543),
    ),
    _Pattern(
        f"+1 {_BOTTOM_RIGHT} E13 F13 F1 B1 +3 B7 A7 A11 B11 "
        "B15 A15 A26 B26 B32 D32 +4 D18 E18 E15 D15 D21 C21 C28 +2 B28 B32 "
        "A32 A22 B22 B18 A18 A15 +4 A1 C1 C5 B5 B10 C10 C12 D12 +2 D1 E1 E7 "
        "F7 F13 +11 F20 +3 E20 E13 +10 E6 +7 D6 D4 C4 C12 D12 D21 C21 C13 "
        "B13 B20 +1 C20 C23 B23 B32 F32 F20",
        jumps=(92, 1296, 1361, 1536),
    ),
    _Pattern(
        f"{_BOTTOM_RIGHT} E13 F13 F1 A1 A22 B22 B13 C13 C21 "
        "D21 D12 C12 C5 B5 B10 C10 C13 B13 B26 A26 A32 B32 B18 A18 A15 B15 "
        "B11 A11 A7 B7 B5 +4 B1 E1 E7 F7 F13 +6 F20 E20 E13 +10 E6 D6 D1 C1 "
        "C4 D4 D15 E15 E18 D18 D32 C32 C20 B20 B22 A22 A26 B26 B23 C23 C28 "
        "B28 B32 F32 F20",
        jumps=(87, 113, 1433, 1484),
    ),
)


def _roller_board(pic: np.ndarray) -> bool:
    """Distinguish the green roller maze from the orange gorilla maze."""
    count = np.bincount(pic[7:67, 10:73].ravel(), minlength=256)
    return bool(
        count[61:64].sum() + count[100:103].sum()
        > count[65:68].sum() + count[103:106].sum()
    )


def _lives(pic: np.ndarray) -> int:
    """Count the yellow marks to the right of the score."""
    return int(np.count_nonzero(pic[71, (61, 69, 77)] >= 55))


def _player(pic: np.ndarray, last: np.ndarray) -> np.ndarray | None:
    row, col = np.nonzero(pic[:69] > 158)
    if not row.size:
        return None
    xy = (np.column_stack((col, row)) + 0.5) * (160, 210) / 84 - 0.5
    # The chickens are the same yellow as the player.
    gaps = abs(xy - last).max(axis=1)
    spot = gaps.argmin()
    if gaps[spot] > 12:
        return None
    near = abs(xy - xy[spot]).max(axis=1) < 8
    weights = (pic[row, col].astype(float) - 152) * near
    return np.asarray(weights @ xy / weights.sum())


class Amidar(JoystickSequence):
    """Change course as the patrols speed up."""

    task = "Amidar-v5"
    actions = (NOOP, FIRE, *FOUR_WAY, *map(with_fire, FOUR_WAY))

    def play(self) -> Iterator[int]:
        """Start again at each new maze or lost life."""
        maze = spares = 0
        drawing = None
        while True:
            count = _lives(self.obs[-1])
            if not count:
                yield UP
                continue
            clear = _roller_board(self.obs[-1]) != bool(maze % 2)
            if drawing is None or clear or count < spares:
                maze += clear
                speed = min(maze // 2, len(_PATTERNS) - 1)
                drawing = self._draw(_PATTERNS[speed])
            spares = count
            yield next(drawing)

    def _draw(self, pattern: _Pattern) -> Iterator[int]:
        # Start counting as the tracer passes just to the right of A1.
        # The first pooled picture can still contain the previous maze.
        yield UP
        while self.obs[-1, 7, 13] <= 110:
            yield UP
        start = self.step
        here = _HOME.astype(float)
        corner = _HOME
        last_axis = 1
        # First go up the right wall to C32, leaving on move five.
        # Carry hundredths of a move between junctions. Rounding the
        # time at each corner can put us a jump late by the end.
        arrival = 500 - 15 * 65
        now = 0
        ahead = 0.0
        for mark in ["C32", *pattern.corners.split()]:
            if mark.startswith("+"):
                arrival += 100 * int(mark[1:])
                continue
            target = np.array((
                14 + 4 * int(mark[1:]),
                _ROW["ABCDEF".index(mark[0])],
            ))
            axis = int(target[0] == corner[0])
            span = int(target[axis] - corner[axis])
            sign = 1 if span > 0 else -1
            along = _ARROWS[axis][sign < 0]
            lead = min(5.0, abs(span) - 1.25)

            # We may already be walking the last pixels of the approach.
            depart = max(
                now, round(arrival / 100) - round(max(0.0, ahead - 1) / 1.5)
            )
            turned = depart
            arrival += abs(span) * (65 if axis else 68)
            if axis != last_axis:
                arrival += 84
                # Lead the turn, then get onto the road before asking
                # for another turn. Two ladders can be one square apart.
                turned += max(2, round((max(0.0, ahead) + 1.2) / 1.5))
            off = float(target[1 - axis] - here[1 - axis])
            while True:
                if now < depart:
                    button = NOOP
                elif now >= turned and abs(off) > 3:
                    button = _ARROWS[1 - axis][off < 0]
                else:
                    button = along
                # A four-frame press can fall between button samples.
                jump = now in pattern.jumps or now - 1 in pattern.jumps
                yield with_fire(button) if jump else button
                now = self.step - start
                pos = _player(self.obs[-1], here)
                if pos is not None:
                    here = pos
                elif now > depart:
                    here[axis] += sign * 1.5
                ahead = float(target[axis] - here[axis]) * sign
                off = float(target[1 - axis] - here[1 - axis])
                if now >= turned and ahead <= lead and abs(off) < 3:
                    corner = target
                    last_axis = axis
                    break

        yield from repeat(along)
