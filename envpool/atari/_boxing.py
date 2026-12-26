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


"""Pin the other boxer against the right-hand ropes."""

import numpy as np

from envpool.atari._controller import NOOP, RIGHT, Atari, direction, with_fire


class Boxing(Atari):
    """Line up our free glove while the other arm is extended."""

    task = "Boxing-v5"

    def _reset(self) -> None:
        self._bell = True
        self._target: float | None = None
        self._extended = False

    def move(self, obs: np.ndarray, step: int) -> int:
        ring = obs[-1, 15:70, 17:67]
        y, x = np.nonzero(ring > 173)
        v, u = np.nonzero(ring < 66)
        if not x.size or not u.size:
            return RIGHT
        us = (int(y[0]) + int(y[-1])) / 2
        them = (int(v[0]) + int(v[-1])) / 2
        if self._bell:
            self._bell = abs(them - us) > 2
            return NOOP if self._bell else RIGHT

        left = int(x.min())
        # Our span grows from 6–7 to 9–10 pixels when we punch.
        extended = int(x.max()) - left >= 9
        # Just before a scoring punch, our centers differ by about four rows.
        if extended and not self._extended:
            offset = 4 if y[x.argmax()] < us else -4
            self._target = them + offset
        self._extended = extended
        # Start low, then alternate height as each glove comes forward.
        stride = direction(1, 1 if self._target is None else self._target - us)
        # In that same picture the outer edges are 13–14 columns apart.
        if not extended and u.max() - left <= 14:
            return with_fire(stride)
        return stride
