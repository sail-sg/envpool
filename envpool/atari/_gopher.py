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

"""Watch the tunnels and guard the carrot patch from either side."""

import numpy as np

from envpool.atari._controller import (
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UF,
    UP,
    Atari,
    with_fire,
)

_COLUMNS = np.arange(84)


class Gopher(Atari):
    """Intercept a dash for the carrots and fill tunnels on patrol."""

    task = "Gopher-v5"
    actions = NOOP, FIRE, UP, RIGHT, LEFT, UF, RF, LF

    def _reset(self) -> None:
        self._x = 150.0
        self._y = 188.0
        self._still = 0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Stay near the carrots until the gopher commits to one side."""
        f = obs[-1]
        # The farmer's hat and overalls stand out against the black sky.
        weight = f[39:54].sum(axis=0)
        farmer = (weight @ _COLUMNS) * 160 / 84 / max(1, weight.sum()) + 1
        # Dark brown fur is visible under the grass until a gopher
        # turns around. Keep the last sighting through that brief gap.
        row, col = np.nonzero(f[59:78] < 90)
        prior = self._y
        self._still += 1
        if col.size:
            x = col.mean() * 160 / 84 + 0.5
            y = row.mean() * 2.5 + 148.75
            if x != self._x or y != self._y:
                self._still = 0
            self._x, self._y = x, y
        if self._still >= 12:
            # Resume play after losing a carrot.
            self._still = 0
            return FIRE
        # Just before a dash from one of the two nearest holes, the
        # gopher ducks its head. Start swinging before it surfaces.
        if 158 < prior < 162 and 162 < self._y < 165 and 46 <= self._x <= 114:
            return FIRE
        # The shovel lands to the farmer's right. Meet the faster
        # surface run a little earlier when it comes from that side.
        left = self._x < 80
        if self._y < 158:
            ahead = farmer - self._x if left else self._x - farmer
            if abs((5 if left else 16) - ahead) <= 7:
                return FIRE
        # Patrol farther out while the gopher is still underground.
        target = 58 if left else 100
        if self._y >= 181:
            target = 80 + (target - 80) * 2.1
        dx = target - farmer
        walk = LEFT if dx < -2 else RIGHT if dx > 2 else NOOP
        return with_fire(walk) if self._y >= 183 and step % 2 == 0 else walk
