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

"""Defend Atlantis by watching ships cross marks on the skyline."""

import numpy as np

from envpool.atari._controller import FIRE, LF, NOOP, RF, Atari

_COLUMNS = np.arange(84)
# Speeds in native pixels per frame. Tap the named gun as the ship
# crosses the column. Lead a fast ship on its return pass.
_SIGHTS = {
    1: ((47, LF),),
    2: ((25, LF),),
    3: ((28, LF), (47, RF)),
    4: ((36, RF),),
    -1: ((36, RF),),
    -2: ((25, LF),),
    -3: ((59, LF), (47, LF)),
    -4: ((25, RF),),
}
# For speed 3 there's time for a covering shot. That round can meet
# the next attacker even before we'd have had time to react to it.


class Atlantis(Atari):
    """Follow each attacker on a single scanline."""

    task = "Atlantis-v5"
    actions = (NOOP, FIRE, RF, LF)

    def move(self, obs: np.ndarray, step: int) -> int:
        """Check if we just crossed a firing mark."""
        light = obs[-2:, 9]
        light = light * (light >= 64)  # ignore faint dots from spent rounds
        mass = light.sum(axis=1)
        if np.any((mass < 128) | (mass > 2400)):  # empty sky or flash
            return NOOP
        prev, x = (light @ _COLUMNS) / mass
        speed = round((x - prev) * 160 / (4 * 84))
        for mark, gun in _SIGHTS.get(speed, ()):
            if prev < mark <= x or x <= mark < prev:
                return gun
        return NOOP
