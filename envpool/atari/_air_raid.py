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


"""Patrol the skyline and intercept the three columns of attackers."""

import numpy as np

from envpool.atari._controller import (
    HORIZONTAL_FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    Atari,
)
from envpool.atari._vision import boxes


class AirRaid(Atari):
    """Keep moving between the towers while the previous shot travels."""

    task = "AirRaid-v5"
    actions = HORIZONTAL_FIRE

    def _reset(self) -> None:
        self._x = 68
        self._direction = 1
        self._ready = 0
        self._fired_at = -1
        self._targets: dict[int, tuple[float, float, int, float]] = {}

    def move(self, obs: np.ndarray, step: int) -> int:
        """Track each attacker in the 160 by 250 playfield."""
        frame = obs[-1]
        sky = frame[14, 5]
        gun = np.flatnonzero((frame[52:57, 5:] != sky).any(axis=0))
        if not gun.size:
            self._x = 68
            return NOOP

        # Moving by eight each decision is more accurate than reading
        # the flickering wings. Reacquire after a collision or respawn.
        center = (int(gun[0]) + int(gun[-1]) + 11) * 80 / 84
        if abs(center - self._x) > 3:
            self._x = round(center)
        for left, top, width, height in boxes(frame[10:52, 5:] != sky):
            if width < 6 or height < 3:
                continue
            x = (left + 5 + width / 2) * 160 / 84
            y = (top + 10 + height / 2) * 250 / 84
            lane = round((x - 32) / 50)
            _, old_y, seen, speed = self._targets.get(lane, (0, 0, -40, 0))
            if step - seen > 5 or y < old_y - 6:
                speed = 2.7
            else:
                speed = 0.53 * speed + 0.47 * (y - old_y) / max(1, step - seen)
            self._targets[lane] = x, y, step, speed

        if self._x >= 131:
            self._direction = -1
        elif self._x <= 38:
            self._direction = 1

        fire = False
        if step >= self._ready:
            for lane, (x, y, seen, speed) in self._targets.items():
                if step - seen > 2 or y > 146:
                    continue
                if lane == self._fired_at and step == self._ready:
                    continue
                # The muzzle moves two pixels before releasing a shot.
                error = x - self._x
                if abs(error) < 5:
                    if abs(error - 2 * self._direction) > 3:
                        self._direction *= -1
                    # One shot at a time. Allow a beat after interception.
                    self._ready = (
                        step + round((154 - y) / (12 + max(1, speed))) + 1
                    )
                    self._fired_at = lane
                    fire = True
                    break

        self._x = min(135, max(20, self._x + self._direction * 8))
        if self._direction < 0:
            return LF if fire else LEFT
        return RF if fire else RIGHT
