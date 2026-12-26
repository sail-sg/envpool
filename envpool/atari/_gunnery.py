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

"""Aim from a fixed position."""

from collections.abc import Iterator

from envpool.atari._controller import FIRE, LEFT, NOOP, JoystickSequence


class SpaceWar(JoystickSequence):
    """Line up on the stationary second ship in Game 1."""

    task = "SpaceWar-v5"

    def play(self) -> Iterator[int]:
        """Sight along the nose and a wing, then fire until the gauge empties."""
        while min(self.obs[-1, 24, 25], self.obs[-1, 23, 22]) < 40:
            yield LEFT
        while True:
            yield FIRE if self.obs[-1, 12, 41] > 40 else NOOP
