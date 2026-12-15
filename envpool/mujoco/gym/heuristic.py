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

"""Rule-based policies for Gymnasium MuJoCo tasks."""

import numpy as np

from envpool.heuristic import Heuristic
from envpool.python.protocol import InfoDict


class Humanoid(Heuristic):
    """Accelerate from walking to running while staying upright."""

    task = "Humanoid-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Run with alternating strides and feedback from the root and 17 joints."""
        height, w, x, y, z = obs[:, :5].T
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (z * z + y * y))
        q = obs[:, 5:22].T
        vx, vy, vz, wx, wy, wz = obs[:, 22:28].T
        dq = obs[:, 28:45].T

        # One action lasts 15 ms. Integrate the two linear changes in cadence
        # so the clock is continuous and settles at one cycle every 22 actions.
        dt = 0.015
        t = step * dt
        ramp = min(1, t / 0.849)
        walk = min(1, max(0, (t - 2) / 2))
        run = min(1, max(0, (t - 4) / 2))

        def target(start: float, walking: float, running: float) -> float:
            return start + walk * (walking - start) + run * (running - walking)

        start_hz, walk_hz = 2.83008, 2.8756
        cycle = -1.045 / (2 * np.pi) + start_hz * t
        cycle += (walk_hz - start_hz) * walk * (t - 2 - walk)
        cycle += (1 / (22 * dt) - walk_hz) * run * (t - 4 - run)
        speed_error = vx - 4.702
        phase_error = (
            0.004554
            + 0.00307 * speed_error
            + 0.3381 * (height - 1.135)
            + 0.02838 * (pitch + 0.135)
        )
        clock = cycle + run * np.clip(phase_error, -0.045, 0.045)
        legs = np.stack((clock, clock + 0.5)) % 1
        stance = 0.5458 - 0.0685 * run
        phase = np.pi * np.where(
            legs < stance, legs / stance, 1 + (legs - stance) / (1 - stance)
        )
        support = np.clip(0.5 + 2 * np.sin(phase + 0.0661 * run), 0, 1)
        support /= np.maximum(1, support.sum(axis=0))
        swing = 1 - support
        side = np.array([[1], [-1]])  # right, left

        # Extend the stance leg and lift the swing knee. Move the swing foot
        # farther forward or outward to catch excess forward or lateral motion.
        stride = ramp * np.cos(phase - 0.0647 - 0.1515 * run)
        hip_center = target(-0.493, -0.492, -0.051)
        hip_swing = target(0.549, 0.579, 0.844)
        reach = target(0.337, 0.339, 0.519)
        hip = hip_center - hip_swing * stride - (pitch + q[1])
        hip -= swing * reach * (vx - 0.445 * ramp)
        lift = np.maximum(0, -np.sin(phase + 0.1077 - 0.2494 * run))
        lift = lift ** (0.964 + 0.2935 * run)
        flexion = target(-0.681, -0.739, -0.774) - run * 0.0341 * speed_error
        knee = flexion - ramp * target(1.631, 1.674, 2.306) * lift
        lateral = -0.0057 + side * (swing * 0.268 * vy - (roll + q[2]))

        # Use the supporting hip to counter the net reaction on the torso.
        # The lateral and yaw joint axes are mirrored across the two legs.
        lean = target(-0.0178, -0.0954, 0.076)
        target_height = target(1.106, 1.090, 1.036)
        balance = 0.9333 * support
        torque = np.empty_like(q)
        for joints, angle, kp, kd, reaction, sign in (
            ([3, 7], lateral, 149.6, 4.302, 332.5 * roll + 49.09 * wx, side),
            ([4, 8], 0, 149.6, 4.302, 61.12 * yaw + 4.789 * wz, side),
            ([5, 9], hip, 160.9, 14.28, 276.5 * (pitch - lean) + 11.22 * wy, 1),
        ):
            servo = kp * (angle - q[joints]) - kd * dq[joints]
            torque[joints] = servo + balance * sign * (
                reaction - (sign * servo).sum(axis=0)
            )
        torque[[6, 10]] = 197.2 * (knee - q[[6, 10]]) - 3.936 * dq[[6, 10]]
        torque[[6, 10]] += support * (
            147.2 * (target_height - height) - 17.79 * vz
        )

        # Abdominal motors swap the first two joint coordinates. Swing the
        # arms opposite the legs and convert desired torques to motor commands.
        spine = [1, 0, 2]
        torque[:3] = -279.7 * q[spine] - 5.429 * dq[spine]
        torque[0] += 279.7 * 0.2137
        torque[11:] = -12 * q[11:] - 2 * dq[11:]
        torque[[12, 15]] += 12 * side * 0.944 * stride
        torque[[13, 16]] += 12 * 0.339
        gear = [100] * 3 + [100, 100, 300, 200] * 2 + [25] * 6
        return np.clip(torque.T / gear, -0.4, 0.4)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "unhealthy" if terminated else "finished"

    def _measurements(self, info: InfoDict) -> dict[str, np.ndarray]:
        # Forward velocity of the center of mass, including the final step.
        return {"speed_m_s": info["x_velocity"]}
