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

"""Kangaroo. Find a route to the baby on each of the three screens."""

import numpy as np

from envpool.atari._controller import (
    DOWN,
    LEFT,
    LF,
    RF,
    RIGHT,
    UL,
    UP,
    UR,
    Atari,
)


class Kangaroo(Atari):
    """Use ladders, leap between branches and punch on the way up."""

    task = "Kangaroo-v5"

    def _reset(self) -> None:
        self._x, self._y = 13.0, 65.0
        self._stage = 0
        self._start()

    def _start(self) -> None:
        self._floor = 0
        self._end = self._turn = 0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Locate the player by her bright gloves and read the platforms."""
        frame = obs[-1]
        y, x = np.nonzero(frame[11:69, 7:77] > 170)
        if x.size:
            x += 7
            y += 11
            glove = frame[y, x].argmax()
            body = (abs(x - x[glove]) < 6) & (abs(y - y[glove]) < 10)
            self._x = float(x[body].mean())
            self._y = float(y[body].mean())

        # Wait until the new set of branches appears. The rescue and
        # remaining-time bonus play out on the old screen.
        layout = frame[31, 40], frame[66, 25]
        stage = self._stage
        if layout == (110, 39):
            stage = 0
        elif layout == (39, 110):
            stage = 1
        elif layout == (39, 39) and frame[43, 37] == 96:
            stage = 2
        if stage != self._stage:
            self._stage = stage
            self._start()
        elif self._floor and self._x < 17 and self._y > 61:
            self._start()
        if not self._stage:
            if x.size and self._y >= 54 and step >= self._end:
                self._floor = 0
            return self._ladders(step)
        if self._stage == 1:
            return self._gaps(step)
        return self._branches(step)

    def _ladders(self, step: int) -> int:
        if step < self._end:
            return UP
        x = self._x
        if self._floor == 3:
            return LEFT if x > 65 else RIGHT
        # Climbing takes 27 decisions. Step clear of the top rung before
        # ducking the first apple or waiting for it to pass.
        west = self._floor == 1
        at_ladder = x <= 11.5 if west else x >= 69.5
        if step >= self._turn and at_ladder:
            self._floor += 1
            self._end = step + 27
            self._turn = self._end + 5
            return UP
        if west:
            if 0 <= step - self._turn < 7:
                return DOWN
            return LF if x <= 39 else LEFT
        if self._floor == 2 and x >= 65:
            return RF
        return RIGHT

    def _gaps(self, step: int) -> int:
        x, y = self._x, self._y
        if self._floor == 0 and x >= 69 and 14 <= y < 68:
            self._floor = 1
        if self._floor == 1 and x <= 17 and y < 46:
            self._floor = 2
            self._end = step + 21
        if self._floor == 2:
            if x >= 68:
                self._floor = 3
            elif step < self._end:
                return UP
        if self._floor == 3:
            if x > 16:
                return LEFT if x < 24 else UL
            self._floor = 4
        if self._floor in (2, 4):
            # A gap after every 28-pixel step. Holding up-right
            # can start the next jump too early. Take a run-up.
            gaps = (48 if self._floor == 2 else 56) - x / 0.525
            if any(5 < gaps + k <= 15 for k in (0, 28, 56)):
                return RIGHT
        return UL if self._floor == 1 else UR

    def _branches(self, step: int) -> int:
        # Zigzag across the third board. At the last three turns,
        # climb each ladder before setting off toward the next one.
        turns = ((56, 0), (42, 0), (64, 0), (16, 5), (69, 14), (59, 26))
        if step >= self._end and self._floor < len(turns):
            edge, climb = turns[self._floor]
            reached = self._x <= edge if self._floor % 2 else self._x >= edge
            if reached:
                self._floor += 1
                self._end = step + climb
        if step < self._end:
            return UP
        if self._floor == len(turns):
            return RIGHT
        return UL if self._floor % 2 else UR
