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

"""Video Pinball. Predict the ball's path across the central drain."""

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UF,
    UP,
    Atari,
)

_FIELD = np.s_[9:72, 7:77]


class VideoPinball(Atari):
    """Launch each ball, nudge it clear of the drain and time the flippers."""

    task = "VideoPinball-v5"
    actions = NOOP, FIRE, UP, RIGHT, LEFT, DOWN, UF, RF, LF

    def _reset(self) -> None:
        self._pull = self._nudges = self._side = 0
        self._last = self._start = self._seen = -100
        self._x, self._y = 42.0, 0.0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Use the ball's motion while ignoring lights and rotating spinners."""
        f = obs[-1]
        if step == 0:
            background = f.astype(np.int16) + 16
            background[34:42, 14:20] = 255
            background[34:42, 65:71] = 255
            for y in (22, 47):
                for x in (25, 42, 59):
                    background[y - 2 : y + 7, x - 2 : x + 2] = 255
            background[46:55, 39:45] = 255
            self._back = background[_FIELD]

        # At rest in the chute, the ball covers the top of the plunger.
        if f[52, 78] == 74 and f[51, 78] == 30:
            self._start = -100
            self._pull += 1
            if self._pull <= 13:
                return DOWN
            self._pull = 0
            return FIRE
        self._pull = 0
        # The ball is brighter than the empty table. Reject stationary
        # lights by also requiring a change since the last observation.
        field = f[_FIELD]
        previous = obs[-2][_FIELD].astype(np.int16)
        ys, xs = np.nonzero((field > self._back) & (field > previous + 16))
        if not 0 < xs.size <= 14:
            return UP if step - self._seen <= 4 and self._y >= 61 else NOOP
        cx = float(xs.mean() + 7.5)
        cy = float(ys.mean() + 9.5)
        dx = cx - self._x if self._seen == step - 1 else 0.0
        dy = cy - self._y if self._seen == step - 1 else 4.0
        self._x, self._y, self._seen = cx, cy, step

        if cy > 56 and step - self._start > 10:
            self._start = step
            self._nudges = self._side = 0
        if 56 <= cy < 65 and dy > 0 and self._nudges < 2:
            # Project up to five decisions ahead, including a small
            # downward acceleration. Limit each nudge to avoid a tilt.
            eta = min(5.0, (73 - cy) / max(1.0, dy + 0.3))
            aim = cx + eta * dx
            if abs(aim - 42) < 6 and (
                step - self._last >= 14
                or (self._nudges and step == self._last + 1)
            ):
                self._last = step
                self._nudges += 1
                if not self._side:
                    self._side = RF if aim >= 42 else LF
                return self._side

        if cy < 65:
            return NOOP
        if dy > 0 and abs(cx - 42) < 7:
            # For a ball crossing the gap, let the far flipper stay
            # low enough to receive it before pressing both flippers.
            return LEFT if dx >= 0 else RIGHT
        return UP
