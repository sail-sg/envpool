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

"""Rule-based policies for Box2D tasks."""

import numpy as np

from envpool.heuristic import Heuristic


class _Lander(Heuristic):
    """Shared steering, braking and landing checks for both action modes."""

    _tilt: tuple[float, float, float, float]
    _descent: tuple[float, float, float]
    _centering: tuple[float, float, float, float]
    _braking: tuple[float, float, float]
    _threshold: float

    def _commands(
        self, obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x, y, vx, vy, angle, spin, left, right = obs.T
        position, speed, max_tilt, damping = self._tilt
        slope, sink, cushion = self._descent
        center, drift, lead, turn = self._centering
        landing_speed, braking, tilt_margin = self._braking

        tilt = np.clip(position * x + speed * vx, -max_tilt, max_tilt)
        steering = angle + damping * spin - tilt
        # Allow time to recenter when the projected touchdown is off target.
        offset = x + lead * vx - turn * angle
        descent = slope * np.sqrt(np.maximum(0, y)) + sink
        descent -= center * np.abs(x) + drift * np.abs(offset)
        # A leg can briefly lose contact while the lander is settling.
        resting = (y < 0.01) & (np.abs(vx) + np.abs(vy) < 0.07)
        contact = (left + right > 0) | resting
        steering = np.where(contact, 0, steering)
        thrust = -np.where(contact, cushion, descent) - vy
        # Full braking has priority if there is too little altitude left.
        safe = landing_speed**2 + braking * y - tilt_margin * np.abs(angle)
        brake = vy < -np.sqrt(np.maximum(0.01, safe))

        # With both feet down, sliding distance is roughly proportional to
        # squared speed. Use side thrust to stop near the center of the pad.
        stop = x + vx * np.abs(vx)
        sliding = (left + right == 2) & (np.abs(stop) > 0.002)
        side = np.where(
            sliding, -np.sign(stop), 0.5 * steering / self._threshold
        )
        return thrust, side, brake, steering

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if not terminated:
            return "timeout"
        # LunarLander gives +100 when the body comes to rest, even off the pad.
        if reward != 100:
            return "crash_or_out_of_bounds"
        return "on_pad" if abs(obs[0]) <= 0.2 else "off_pad"


class LunarLander(_Lander):
    """Land using one engine at a time."""

    task = "LunarLander-v3"
    _tilt = 1.02, 1.25, 0.83, 1.75
    _descent = 0.76, 0.40, 0.083
    _centering = 0.82, 1.76, 0.32, 0.23
    _braking = 0.26, 1.28, 0.03
    _threshold = 0.075

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Prioritize braking, then choose between lift and steering."""
        thrust, side, brake, steering = self._commands(obs)
        fire = brake | (
            thrust > 2.34 * np.maximum(np.abs(steering) - self._threshold, 0)
        )
        lateral = np.where(side < -0.5, 1, np.where(side > 0.5, 3, 0))
        return np.where(fire, 2, lateral).astype(np.int32)


class LunarLanderContinuous(_Lander):
    """Land using independent main and side thrust."""

    task = "LunarLanderContinuous-v3"
    _tilt = 1.29, 1.04, 0.93, 0.74
    _descent = 1.15, 0.20, 0.09
    _centering = 1.06, 0.29, 0.33, -0.09
    _braking = 0.25, 1.14, 0.04
    _threshold = 0.057

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Throttle each engine, applying full thrust for emergency braking."""
        thrust, side, brake, _ = self._commands(obs)
        main = np.where(brake, 1, np.clip(12.91 * thrust, 0, 1))
        return np.column_stack((main, np.clip(side, -1, 1))).astype(np.float32)
