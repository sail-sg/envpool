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

from dataclasses import dataclass

import numpy as np

from envpool.heuristic import Heuristic


class Acrobot(Heuristic):
    """Pump the elbow, then use the shoulder's swing to raise the tip."""

    task = "Acrobot-v1"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Switch between starting the swing, pumping and extending."""
        c1, s1, c2, s2, v1, v2 = obs.astype(np.float64).T
        if step < 3:
            # Start in phase with the motion and initial displacement.
            return (2 * (v2 + v1 + s2 - s1 > 0)).astype(np.int32)
        tip_sin, tip_cos = s1 * c2 + c1 * s2, c1 * c2 - s1 * s2
        # Potential relative to hanging straight down plus kinetic energy
        # of the two unit links. The elbow angle is relative to the shoulder.
        energy = (
            14.7 * (1 - c1)
            + 4.9 * (1 - tip_cos)
            + (3.5 + c2) * v1**2 / 2
            + 0.625 * v2**2
            + (1.25 + 0.5 * c2) * v1 * v2
        )
        start = -3.33 * s1 - 1.23 * s2 + 0.8 * v1 + v2
        pump = 1.02 * s1 + 1.55 * tip_sin - 6.44 * v1 + 1.56 * v2
        blend = np.clip((energy - 1) / 11.1, 0, 1)
        swing = (1 - blend) * start + blend * pump
        coast = abs(swing) < 0.8 * blend
        # Brake lateral tip motion on the last upswing.
        tip_vx = c1 * v1 + tip_cos * (v1 + v2)
        extend = v2 - 1.74 * tip_sin - 1.87 * v1 - 1.7 * tip_vx
        ready = energy > 23.7 + 0.93 * (1 - c1) + 1.73 * tip_cos
        torque = np.where(ready, extend, swing)
        return np.where(coast & ~ready, 1, 2 * (torque > 0)).astype(np.int32)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        c1, s1, c2, s2 = obs[:4]
        height = -c1 - c1 * c2 + s1 * s2
        return "goal" if terminated and height >= 1 else "failed"


@dataclass(frozen=True)
class CartPole(Heuristic):
    """Balance the pole for the full episode."""

    task: str = "CartPole-v1"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Catch the falling pole while steering the cart back toward the center."""
        x, vx, tilt, spin = obs.T
        return (tilt + 0.25 * spin + 0.04 * x + 0.07 * vx > 0).astype(np.int32)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "unbalanced" if terminated else "balanced"


class MountainCar(Heuristic):
    """Build momentum to reach the summit in as few steps as possible."""

    task = "MountainCar-v0"
    goal = 0.5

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
        return (
            "summit" if obs[0] >= self.goal and obs[1] >= 0 else "missed_goal"
        )


class MountainCarContinuous(MountainCar):
    """Build energy gradually to minimize the sum of squared thrusts."""

    task = "MountainCarContinuous-v0"
    goal = 0.45

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Pump in phase with the swing, then power the last climb."""
        x, velocity = obs.astype(np.float64).T
        # Estimate energy at the midpoint of a gravity-only step. The
        # potential is the integral of 0.0025 cos(3x). Use units of 0.001.
        v = velocity - 0.00125 * np.cos(3 * x)
        if step == 0:
            return np.copysign(0.02, v[:, None]).astype(np.float32)
        energy = 500 * v**2 + (5 / 6) * np.sin(3 * x)
        speed = np.sqrt(0.002 * np.maximum(energy + 5 / 6, 1e-7))
        # Aim for the left wall with time to spare for another oscillation.
        amplitude = 1369 * (0.04988 - speed) / max(30, 856.6 - step)
        pump = np.where(energy > 0.375, 0, amplitude * v / speed)
        # Distinguish the final upswing from a lower-energy rightward pass.
        climb = (v > 0) & (
            energy > 0.3692 + 0.17 * np.maximum(0, x + 1.2) ** 1.5
        )
        thrust = np.where(climb, 4.849 * v, pump)
        return np.clip(thrust[:, None], -1, 1).astype(np.float32)


@dataclass(frozen=True)
class Pendulum(Heuristic):
    """Swing up from either side and brake to rest at the upright position."""

    task: str = "Pendulum-v1"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Choose a direction using the energy available at full torque."""
        cosine, sine, velocity = obs.astype(np.float64).T
        angle = np.arctan2(sine, cosine)
        side = np.copysign(1, angle)
        x, v = np.abs(angle), side * velocity
        # With maximum torque the angular acceleration is 15 sin(x) ± 6.
        # Estimate both swing energies using the half-step velocity.
        drift = v + 0.375 * np.sin(x)
        potential = 15 * np.cos(x)
        inward = 0.5 * (drift - 0.15) ** 2 + potential + 6 * x
        outward = 0.5 * (drift + 0.15) ** 2 + potential + 6 * (2 * np.pi - x)

        # At the peak of the tilted potential, gravity balances the motor.
        # Can we clear it now, go around the other side, or must we rock first?
        peak = np.arcsin(0.4)
        barrier = 15 * np.cos(peak) - potential + 6 * (peak - x)
        catch = drift - 0.15 < np.copysign(
            np.sqrt(2 * np.maximum(barrier, 0)), peak - x
        )
        brake = -5.144 * (v + x * (3.901 - 0.317 * x))
        swing = 7 * (x * (2.351 + 0.806 * x) - v)
        reverse = ((inward > 4.567) & (v < 0)) | (
            (outward < 4.567) & (v < 4.749 * (np.pi - x))
        )
        torque = np.select(
            (catch, outward > 16.333, reverse), (brake, swing, -2), 2
        )
        return np.clip(side * torque, -2, 2)[:, None].astype(np.float32)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if not terminated and obs[0] > 0.999 and abs(obs[2]) < 0.02:
            return "upright"
        return "swinging"
