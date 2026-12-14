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

"""Rule-based policies for classic control tasks."""

import numpy as np

from envpool.heuristic import Heuristic


class CartPole(Heuristic):
    """Balance the pole for the full episode."""

    task = "CartPole-v1"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Catch the falling pole while steering the cart back toward the center."""
        x, vx, tilt, spin = obs.T
        return (tilt + 0.25 * spin + 0.04 * x + 0.07 * vx > 0).astype(np.int32)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "unbalanced" if terminated else "balanced"


class MountainCar(Heuristic):
    """Build momentum to reach the summit in as few steps as possible."""

    task = "MountainCar-v0"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Reverse thrust just before each turning point to shorten the climb."""
        x, v = obs.T
        # The two curves estimate when to brake on the approach to each slope.
        # Once moving fast enough to clear the valley, keep pushing right.
        start_left = (
            (x < 0) & (v < 0.022) & (x >= -0.474 + v * (6.49 - 133 * v))
        )
        keep_left = x > -0.849 + v * (8.22 + 178 * v)
        left = np.where(v < 0, keep_left, start_left)
        return np.where(left, 0, 2).astype(np.int32)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if not terminated:
            return "timeout"
        return "summit" if obs[0] >= 0.5 and obs[1] >= 0 else "missed_goal"
