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

"""Aim the tank from the periscope in BattleZone."""

import numpy as np

from envpool.atari._controller import FIRE, NOOP, UL, UP, UR, Atari, with_fire
from envpool.atari._vision import spans


class BattleZone(Atari):
    """Turn toward the largest nearby target and fire just as it crosses."""

    task = "BattleZone-v5"

    def _reset(self) -> None:
        self._seen = self._shot = -100
        self._turn = 1

    @staticmethod
    def _bearing(frame: np.ndarray) -> float | None:
        # The ground changes shade with depth. Estimate each stripe from
        # five samples across the screen, then look for a broad silhouette.
        view = frame[34:46, 4:80].astype(np.int16)
        ground = np.partition(view[:, ::18], 2, axis=1)[:, 2:3]
        occupied = (np.abs(view - ground) > 12).any(axis=0)
        best = None
        rank = float("inf")
        for left, right in spans(occupied).tolist():
            width = right - left
            if 4 <= width <= 44:
                x = (left + right + 8) * 80 / 84 - 79
                cost = abs(x) - 4 * width
                if cost < rank:
                    best, rank = x, cost
        return best

    def move(self, obs: np.ndarray, step: int) -> int:
        """Watch for the white aiming mark and keep moving after firing."""
        if not step:
            return FIRE
        frame = obs[-1]
        # After losing a tank the horizon flashes. Wait for the dark
        # centre and both lighter sides of our chassis to reappear.
        if abs(int(frame[67, 41]) - 52) > 5 or any(
            abs(int(frame[67, j]) - 71) > 5 for j in (36, 47)
        ):
            return NOOP
        x = self._bearing(frame)
        elapsed = step - self._shot
        if elapsed <= 2:
            turn = 0
        elif x is not None:
            self._seen = step
            if abs(x) > 2:
                self._turn = 1 if x > 0 else -1
            turn = int(x > 3) - int(x < -3)
        else:
            # A disappearing tank may just be flickering. Give it a
            # moment to reappear before sweeping the rest of the horizon.
            turn = self._turn if step - self._seen >= 12 else 0
        command = (UL, UP, UR)[turn + 1]
        if frame[32, 41] >= 135 or (x is not None and abs(x) < 7):
            if elapsed > 24:
                self._shot = step
            return with_fire(command)
        return command
