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

"""Hook the ball into the pocket."""

from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    DF,
    DOWN,
    FIRE,
    NOOP,
    UF,
    UP,
    JoystickSequence,
)


class Bowling(JoystickSequence):
    """Repeat a strike every eight seconds. Collect the bonuses on frame ten."""

    task = "Bowling-v5"
    actions = (NOOP, FIRE, UP, DOWN, UF, DF)

    def _ink(self, x: int, top: int = 54, bottom: int = 68) -> bool:
        """Look down a column for a ball, a pin or a digit."""
        return bool(np.any(self.obs[-1, top:bottom, x] < 108))

    def play(self) -> Iterator[int]:
        """Hook the ball when it crosses the aiming mark."""
        turn = 40
        while self.step < turn and not self._ink(36):
            yield NOOP
        while True:
            tenth = self._ink(13, 2, 6)  # Tens digit of the frame number.
            if self._ink(63):  # Head pin still standing.
                if self.step < turn:
                    # Reset released this ball from the initial stance.
                    yield NOOP
                else:
                    if tenth:
                        # Stand a little lower and serve later for nine pins.
                        yield from repeat(NOOP, 5)
                    yield from repeat(UP, 5 if tenth else 6)
                    while not self._ink(49):
                        yield FIRE
                yield from repeat(UP, 3)
            else:
                # Take the spare. In the tenth, a spare costs eight points.
                if not tenth:
                    yield from repeat(UP, 2)
                yield FIRE

            turn += 120
            yield from repeat(NOOP, turn - self.step)
