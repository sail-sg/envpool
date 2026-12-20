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
    """Repeat a strike by timing the release to the 80-frame pin cycle."""

    task = "Bowling-v5"
    actions = (NOOP, FIRE, UP, DOWN, UF, DF)

    def _ball_x(self) -> float:
        _, i = np.nonzero(self.obs[-1, 43:68, 24:59] < 108)
        return float((i.mean() + 24.5) / 0.525 - 2) if i.size else 0

    def play(self) -> Iterator[int]:
        """Use the opening roll to time the remaining deliveries."""
        yield FIRE
        release = None
        hook, turn = True, 67
        while True:
            while self._ball_x() < turn:
                yield NOOP
            if release is None:
                release = self.step + 11
            while self._ball_x():
                yield UP if hook else NOOP

            # Wait for the ball to return and the next rack to appear.
            while not np.any(self.obs[-1, 48:68, 12] < 95):
                yield NOOP
            yield from repeat(NOOP, 8)
            hook = np.count_nonzero(self.obs[-1, 46:65, 62:72] < 118) >= 20
            tenth = np.any(self.obs[-1, 3:6, 12:15] < 100)
            if not hook and not tenth:
                # Line up the single pin. Shift the phase so subsequent
                # throws strike from the new stance.
                yield UP
                yield UP
                release -= 4

            # ALE ends the game before any bonus rolls. Finish with nine
            # pins in the tenth to collect the two pending strike bonuses.
            turn = 71 if tenth else 67
            serve = release - 4 if tenth else release
            yield NOOP
            while (self.step - serve) % 20:
                yield NOOP
            yield FIRE
