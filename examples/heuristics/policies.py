# Copyright 2021 Garena Online Private Limited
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

"""Rule-based controllers taking a batch of observations and a zero-based step."""

from collections.abc import Callable
from functools import partial

import numpy as np

Policy = Callable[[np.ndarray, int], np.ndarray]


def cartpole(obs: np.ndarray, _: int) -> np.ndarray:
    """Catch the falling pole while steering the cart back toward the center."""
    x, vx, tilt, spin = obs.T
    return (tilt + 0.25 * spin + 0.04 * x + 0.07 * vx > 0).astype(np.int32)


def mountain_car(obs: np.ndarray, _: int) -> np.ndarray:
    """Reverse thrust just before each turning point to shorten the climb."""
    x, v = obs.T
    # The two curves estimate when to brake on the approach to each slope.
    # Once moving fast enough to clear the valley, keep pushing right.
    start_left = (x < 0) & (v < 0.022) & (x >= -0.474 + v * (6.49 - 133 * v))
    keep_left = x > -0.849 + v * (8.22 + 178 * v)
    left = np.where(v < 0, keep_left, start_left)
    return np.where(left, 0, 2).astype(np.int32)


def lunar_lander(obs: np.ndarray, _: int, *, continuous: bool) -> np.ndarray:
    """Steer toward the pad, brake on descent and cushion the first contact."""
    x, y, vx, vy, angle, spin, left, right = obs.T
    if continuous:
        position, speed, max_tilt, damping = 1.29, 1.04, 0.93, 0.74
        slope, sink, cushion = 1.15, 0.20, 0.09
        center, drift, lead, turn = 1.06, 0.29, 0.33, -0.09
        threshold, gain = 0.057, 12.91
        landing_speed, braking, tilt_margin = 0.25, 1.14, 0.04
    else:
        position, speed, max_tilt, damping = 1.02, 1.25, 0.83, 1.75
        slope, sink, cushion = 0.76, 0.40, 0.083
        center, drift, lead, turn = 0.82, 1.76, 0.32, 0.23
        threshold, gain = 0.075, 2.34
        landing_speed, braking, tilt_margin = 0.26, 1.28, 0.03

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
    side = np.where(sliding, -np.sign(stop), 0.5 * steering / threshold)
    if continuous:
        main = np.where(brake, 1, np.clip(gain * thrust, 0, 1))
        return np.column_stack((main, np.clip(side, -1, 1))).astype(np.float32)
    # Discrete actions can fire only one engine at a time.
    fire = brake | (thrust > gain * np.maximum(np.abs(steering) - threshold, 0))
    lateral = np.where(side < -0.5, 1, np.where(side > 0.5, 3, 0))
    return np.where(fire, 2, lateral).astype(np.int32)


def humanoid(obs: np.ndarray, step: int) -> np.ndarray:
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
    torque[[6, 10]] += support * (147.2 * (target_height - height) - 17.79 * vz)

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


POLICIES: dict[str, Policy] = {
    "CartPole-v1": cartpole,
    "MountainCar-v0": mountain_car,
    "LunarLander-v3": partial(lunar_lander, continuous=False),
    "LunarLanderContinuous-v3": partial(lunar_lander, continuous=True),
    "Humanoid-v5": humanoid,
}
