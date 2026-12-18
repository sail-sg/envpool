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


def _support_torque(
    servo: np.ndarray,
    balance: np.ndarray,
    reaction: np.ndarray,
    sign: np.ndarray | int = 1,
) -> np.ndarray:
    """Distribute the missing torso reaction over the weight-bearing hips."""
    return servo + balance * sign * (reaction - (sign * servo).sum(axis=0))


class _Survival(Heuristic):
    """Count a time-limit finish as a success if the agent stayed healthy."""

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "unhealthy" if terminated else "finished"


class Humanoid(_Survival):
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
            torque[joints] = _support_torque(servo, balance, reaction, sign)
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


class InvertedPendulum(_Survival):
    """Balance the pole and bring the cart back to the origin."""

    task = "InvertedPendulum-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Apply linear feedback about the upright equilibrium."""
        x, angle, speed, spin = obs.T
        force = 0.72 * x + 7 * angle + 0.96 * speed + 1.11 * spin
        return np.clip(force[:, None], -3, 3)


class InvertedDoublePendulum(_Survival):
    """Stabilize both links while centering the cart."""

    task = "InvertedDoublePendulum-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Recover the two joint angles and apply upright feedback."""
        lower, upper = np.arctan2(obs[:, 1:3], obs[:, 3:5]).T
        speed, lower_rate, upper_rate = obs[:, 5:8].T
        force = -(0.14356 * obs[:, 0] + 0.25291 * speed)
        force -= 2.05959 * lower + 6.21395 * upper
        force -= 0.92724 * lower_rate + 0.91623 * upper_rate
        return np.clip(force[:, None], -1, 1)


class Reacher(Heuristic):
    """Move the fingertip to the goal with a damped two-link servo."""

    task = "Reacher-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Choose the shorter of the elbow-up and elbow-down paths."""
        shoulder, elbow = np.arctan2(obs[:, 2:4], obs[:, :2]).T
        x, y, ds, de = obs[:, 4:8].T
        # Links of 0.10 and 0.11 m, with a 3 radian elbow limit.
        cosine = (x * x + y * y - 0.0221) / 0.022
        bend = np.minimum(3, np.arccos(np.clip(cosine, -1, 1)))
        offset = np.arctan2(0.11 * np.sin(bend), 0.1 + 0.11 * np.cos(bend))
        heading = np.arctan2(y, x) - shoulder
        up = (heading - offset + np.pi) % (2 * np.pi) - np.pi
        down = (heading + offset + np.pi) % (2 * np.pi) - np.pi
        positive = np.abs(up) - np.abs(down) < 1.71 * elbow
        turn = np.where(positive, up, down)
        fold = np.where(positive, bend, -bend) - elbow

        # Use less torque on long moves and brake more firmly near the goal.
        gain = (turn**2 + fold**2 + 0.0025) ** -0.3075
        brake = np.sqrt(gain)
        a = gain * (0.388 * turn + 0.085 * fold) - brake * (
            0.0586 * ds + 0.0071 * de
        )
        b = gain * (0.325 * fold + 0.085 * turn) - brake * (
            0.0533 * de + 0.0071 * ds
        )
        return np.clip(np.column_stack((a, b)), -1, 1)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "reached" if np.linalg.norm(obs[8:10]) <= 0.02 else "missed"


class Swimmer(_Survival):
    """Propagate a body wave down the two hinges and steer along +x."""

    task = "Swimmer-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Adjust the first and last strokes of the 1,000-step swim."""
        yaw, neck, tail, _, vy, spin = obs[:, :6].T
        start = max(0, 1 - step / 36)
        finish = max(0, (step - 964) / 36)
        phase = (
            2 * np.pi * step / 36.157 + 5.665 - 0.273 * start - 0.9391 * finish
        )
        # Lateral velocity times the kick. Counter yaw at the rear hinge.
        front = (
            0.5145 * np.sin(phase)
            + 0.722 * vy
            + 0.08811 * start
            - 9.832 * finish
        )
        steering = 0.8926 * yaw - 0.5155 * spin - 0.5166 * neck - 2.492 * tail
        rear = (
            4.618 * np.sin(phase - 2.663)
            + steering
            + vy
            + 0.9722 * start
            - 1.802 * finish
        )
        return np.clip(np.column_stack((front, rear)), -1, 1)


class Pusher(Heuristic):
    """Approach from behind the puck, then push it into the goal disk."""

    task = "Pusher-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Aim the gripper in table coordinates and solve the arm geometry."""
        tip, puck, goal = np.split(obs[:, 14:], 3, axis=1)
        dx, dy = (goal - puck)[:, :2].T
        gap = np.hypot(dx, dy)
        rx, ry, rz = (puck - tip).T

        # Near the far edge a straight approach runs out of reach. Angle
        # the wrist inward to catch the puck with the side of the gripper.
        edge = np.clip((0.72 - dx / 0.17 - dy / 0.16) / 0.86, 0, 1)
        heading = np.arctan2(np.maximum(0.01345, dy), dx) - 0.5075 * edge
        cx, cy = np.cos(heading), np.sin(heading)
        ahead, across = rx * cx + ry * cy, ry * cx - rx * cy
        push = np.clip((0.1532 - np.sqrt(rx**2 + ry**2 + rz**2)) / 0.1, 0, 1)
        move = push * np.minimum(1, gap / 0.07)
        lead = (
            -0.05961 + 0.03506 * push - 0.09149 * np.maximum(0, 1 - gap / 0.06)
        )
        lead += move * (1.085 * ahead - 0.02413 * cx - 0.01863 * cy)
        offset = move * (-0.3234 * across - 0.006386 + 0.01401 * cx)
        x = (
            puck[:, 0]
            + lead * cx
            - offset * cy
            + push * (0.9037 * rx - 0.006118)
        )
        y = (
            puck[:, 1]
            + lead * cy
            + offset * cx
            + push * (0.6176 * ry - 0.01426)
        )
        x += edge * (-0.07942 + 0.07747 * push)
        y += 0.6 + edge * (0.01433 - 0.02979 * push)
        z = 0.3103 - 0.05132 * abs(cx) - 0.009218 * edge
        z += (-0.0123 + 0.01384 * push) * cx - 0.01163 * push
        swivel = np.minimum(
            1.5, 1.566 + 0.2518 * cx - 0.2379 * push + 0.09774 * edge
        )

        # The shoulder is offset by 0.10 m. With links of 0.40 and
        # 0.321 m, solve the reach quadratic for 0.40 + 0.321 cos(bend).
        c, s = np.cos(swivel), np.sin(swivel)
        h = (x * x + y * y + z * z + 0.4**2 - 0.321**2 - 0.1**2) / 0.2
        b = 4 * h + 0.4 * c * c
        disc = b * b - (15 + c * c) * (
            h * h + z * z + c * c * (0.4**2 - 0.321**2)
        )
        reach = (b - np.sqrt(np.maximum(0, disc))) / (15 + c * c)
        bend = np.arccos(np.clip((reach - 0.4) / 0.321, -1, 1))
        sb, cb = np.sin(bend), np.cos(bend)
        radius = np.sqrt(
            np.maximum(0, reach**2 + (0.321 * sb * c) ** 2 - z * z)
        )
        lift = np.arctan2(z, radius) + np.arctan2(0.321 * c * sb, reach)
        pan = np.arctan2(y, x) - np.arctan2(0.321 * s * sb, 0.1 + radius)
        sl, cl = np.sin(lift), np.cos(lift)
        elbow = np.arctan2(cl * s, sl * sb + cl * c * cb)
        hand = pan + np.arctan2(s * sb, cl * cb + sl * c * sb)

        roll = (
            0.9592 * (heading - hand) + 0.7213 - 0.4985 * bend + 1.653 * across
        )
        wrist = -0.8779 - 0.0397 * cx - 0.1781 * edge
        roll = np.clip(np.clip(roll, -1.49, 1.49) + 0.3832 * edge, -1.48, 1.48)
        elbow += -0.05081 - 0.068 * cx + 0.254 * edge
        target = np.column_stack((
            pan,
            lift,
            -swivel,
            -bend,
            elbow,
            wrist,
            roll,
        ))

        # Stiffen the shoulder on contact while keeping the wrist compliant.
        group = [0, 0, 1, 1, 2, 2, 2]
        kp = [2.508, 0.9888, 0.2792] + push[:, None] * [
            1.773,
            0.2698,
            -0.003313,
        ]
        kd = [0.9282, 0.2836, 0.02664] + push[:, None] * [
            0.8385,
            -0.01728,
            0.03065,
        ]
        return np.clip(
            kp[:, group] * (target - obs[:, :7]) - kd[:, group] * obs[:, 7:14],
            -2,
            2,
        )

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # The object and goal have different fixed heights.
        return (
            "pushed"
            if np.linalg.norm(obs[17:19] - obs[20:22]) <= 0.08
            else "missed"
        )


class HumanoidStandup(Heuristic):
    """Rock onto the feet and alternate support to stay upright."""

    task = "HumanoidStandup-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Blend the get-up sequence into upright balance on the two feet."""
        # Brace the waist, knees and arms to settle the initial bounce
        # before curling up. Mirror the two shoulder motors.
        t = step - 15
        if t < 0:
            preload = np.zeros((len(obs), 17))
            preload[:, 0] = 0.095
            preload[:, [5, 9]] = 0.04
            preload[:, [6, 10]] = 0.075
            preload[:, 11] = -0.03
            preload[:, 14] = 0.03
            preload[:, [13, 16]] = -0.015
            return preload
        w, x, y, z = obs[:, 1:5].T
        q, dq = obs[:, 5:22].T, obs[:, 28:45].T
        vx, vy, _, wx, wy, wz = obs[:, 22:28].T
        # The model starts on its back. Up in body coordinates is -x.
        up = 2 * (w * y - x * z)
        bank = 2 * (w * x + y * z)
        incline = 2 * (x * x + y * y) - 1
        fx, fy = 2 * (x * z + w * y), 2 * (y * z - w * x)
        side = np.array([[1], [-1]])
        legs, arms = np.array([3, 7]), np.array([11, 14])

        def ramp(start: float, duration: float) -> float:
            return max(0, min(1, (t - start) / duration))

        blend = ramp(29.886, 15.623)
        if blend < 1:
            curl = ramp(1.7959, 11.468)
            thrust = ramp(14.31, 8.9373)
            extend = ramp(15.616, 11.022)
            brace = ramp(11.782, 3.6146)
            waist = -0.082639 - 1.3308 * curl + 1.5026 * thrust
            tilt = np.arctan2(incline, up) + 0.73 * q[1]
            hip = -2.777 + thrust * (
                5.6009
                + 0.24704 * tilt
                - 0.25428 * wy
                - 0.046747 * (vx * fx + vy * fy)
            )
            knee = (
                0.76079 - 4.3234 * curl + 6.425 * extend - side * 1.1938 * bank
            )
            rise = np.empty_like(q)
            rise[0] = 2 * (waist - q[1] - 0.08 * dq[1])
            rise[1] = -3.1537 * q[0] - 0.14717 * dq[0]
            rise[2] = -2.1025 * q[2] - 0.084098 * dq[2]
            for joint, angle, gain, damping in (
                (legs, 0.5108 - 0.1475 * thrust, 2.4256, 0.04),
                (
                    legs + 1,
                    -0.10212 + 0.25913 * thrust - side * 0.44754 * bank,
                    0.89336,
                    0.05,
                ),
                (legs + 2, hip, 0.64288, 0.035),
                (legs + 3, knee, 0.96523, 0.035),
                (arms, -side * (1.0053 + 0.047781 * brace), 1, 0.065),
                (arms + 1, -0.081865 - 0.78797 * brace, 1, 0.058),
                (arms + 2, -0.9 * brace, 1, 0.045),
            ):
                rise[joint] = gain * (angle - q[joint] - damping * dq[joint])
            rise = np.clip(rise.T, -0.4, 0.4)
            if blend == 0:
                return rise

        roll = np.arctan2(bank, up)
        pitch = np.arcsin(np.clip(incline, -1, 1))
        yaw = np.arctan2(fy, fx)
        forward = vx * np.cos(yaw) + vy * np.sin(yaw)
        lateral = vy * np.cos(yaw) - vx * np.sin(yaw)
        phase = (t - 55) * 0.37649 + 0.29767
        support = np.clip(0.5 + 1.8012 * side * np.sin(phase), 0, 1)
        swing = 1 - support
        # First catch the fall with short steps, then extend the legs.
        # Keep planting the swinging foot in the direction of drift.
        tall = ramp(100, 96)
        knee = (
            0.034847
            + 0.19 * tall
            - 0.99972 * np.maximum(0, -side * np.sin(phase + 0.077725))
        )
        hip = -0.14693 + 0.1 * tall - 0.96159 * (pitch + q[1]) + 0.21506 * knee
        hip = hip - 0.89631 * swing * forward
        hip -= (0.10248 - 0.088 * tall) * side * np.cos(phase)
        spread = (
            -0.042446
            + 0.064 * tall
            + side * (0.38998 * swing * lateral - 1.5789 * (roll + q[0]))
        )
        a = np.empty_like(q)
        a[0] = 2.1009 * (-0.48086 - 0.14 * tall - q[1]) - 0.086 * dq[1]
        a[1] = -2 * q[0] - 0.082 * dq[0]
        a[2] = -2 * q[2] - 0.08 * dq[2]
        a[legs] = (
            1.65 * (-0.1863 - q[legs]) - 0.051 * dq[legs] + side * 0.07 * wx
        )
        a[legs + 1] = _support_torque(
            2.1451 * (spread - q[legs + 1]) - 0.10056 * dq[legs + 1],
            0.55927 * support,
            2.7713 * roll + 0.71473 * wz,
            side,
        )
        a[legs + 2] = _support_torque(
            0.49454 * (hip - q[legs + 2]) - 0.023983 * dq[legs + 2],
            0.56445 * support,
            0.92919 * (pitch - 0.062297 - 0.088 * tall) + 0.068155 * wy,
        )
        # Push through the planted leg once the torso is balanced.
        knee += ramp(165, 90) * (0.17 * support)
        a[legs + 3] = 0.9948 * (knee - q[legs + 3]) - 0.032524 * dq[legs + 3]
        a[arms] = -0.60064 * side - q[arms] - 0.065 * dq[arms]
        a[arms + 1] = 0.0088436 - q[arms + 1] - 0.058 * dq[arms + 1]
        a[arms + 2] = -0.90442 - q[arms + 2] - 0.045 * dq[arms + 2]
        walk = np.clip(a.T, -0.4, 0.4)
        return (1 - blend) * rise + blend * walk if blend < 1 else walk

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        height, w, x, y, z = obs[:5]
        return (
            "standing"
            if height > 1.05 and 2 * (w * y - x * z) > 0.8
            else "down"
        )


class Hopper(_Survival):
    """Use height and vertical velocity to time push-off and landing."""

    task = "Hopper-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Pump the leg toward running speed and catch backward rotation."""
        z, pitch, thigh, knee, ankle, vx, vz, spin, dh, dk, da = obs.T
        height = z - 1.25
        shin = pitch - thigh - knee
        # Twice the excess energy per unit mass over 3 m/s at reset height.
        energy = vx**2 + vz**2 + 19.6 * height - 9
        kick = np.clip(11.209 - 12 * z - 0.7796 * vz + 0.89219 * vx, 0, 1)
        land = np.clip(0.57248 - vz, 0, 1)

        # The hip normally keeps the torso level. Near the hip stop, use
        # the knee and ankle to arrest the fall before |pitch| reaches 0.2.
        lean = pitch + 0.024 * spin
        guard = lean - np.clip(lean, -0.126, 0.126)
        tip = np.maximum(0, -0.153 - pitch - 0.035 * spin) * np.clip(
            8 * (0.15 + thigh), 0, 1
        )
        hip = -0.58105 - 0.16978 * land - kick * (0.18591 + 0.14901 * shin)
        hip += (
            0.0032828 * vx - 0.49153 * vz - 0.6294 * height - 0.013177 * energy
        )
        hip += 0.81215 * shin + 0.4729 * knee - 0.029466 * dh
        hip -= 17.004 * pitch + 0.73278 * spin + 3.9978 * guard

        bend = 1.0102 + 0.35528 * land + kick * (1.8728 + 1.7613 * shin)
        bend -= (
            0.69354 * vx + 0.37738 * vz + 1.0998 * height + 0.095995 * energy
        )
        bend -= 0.77354 * shin + 1.8775 * knee + 0.12158 * ankle
        bend -= (
            0.057892 * dh
            + 0.11219 * dk
            + 0.034312 * spin
            + 11.433 * guard
            - 11.081 * tip
        )

        toe = 0.35907 + 3.1808 * land + kick * (-2.5024 + 0.747 * shin)
        toe += 7.2732 * height - 0.63841 * vx - 0.14923 * vz - 0.012523 * energy
        toe += 0.29981 * shin - 0.086718 * knee - 0.92009 * ankle
        toe += (
            0.0057198 * dk
            + 0.038557 * da
            - 0.18931 * spin
            + 18.064 * guard
            + 10.06 * tip
        )
        return np.clip(np.column_stack((hip, bend, toe)), -1, 1)


class Ant(Heuristic):
    """Run along a body diagonal and distribute the push by foot clearance."""

    task = "Ant-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Use legs 1 and 3 for thrust and legs 4 and 2 to catch pitch and yaw."""
        height, w, x, y, z = obs[:, :5].T
        # Each leg has a hip and an ankle. Joint coordinates are in leg order.
        h1, k1, h2, k2, h3, k3, h4, k4 = obs[:, 5:13].T
        vx, vy, vz, wx, wy, wz = obs[:, 13:19].T
        dh1, dk1, dh2, dk2, dh3, dk3, dh4, dk4 = obs[:, 19:27].T

        # Heading relative to 45 degrees. Project tilt and angular velocity
        # onto the two diagonals, then anticipate the rotation during a push.
        along = 1 - 2 * (z * z + y * y)
        across = 2 * (w * z + x * y)
        yaw = np.arctan2(across - along, along + across)
        roll, pitch = 2 * (w * x + y * z), 2 * (w * y - x * z)
        dr, dp = (wx - wy) / np.sqrt(2), (wx + wy) / np.sqrt(2)
        bank = (roll - pitch) / np.sqrt(2) + 0.037 * dr
        lean = (roll + pitch) / np.sqrt(2) + 0.037 * dp

        # Approximate the tip heights halfway through the next 50 ms.
        # Each outer leg is 0.4 * sqrt(2) m long with an 8 cm radius.
        level = height + 0.025 * vz - 0.08
        left = level + bank + h1 * lean - 0.566 * np.sin(k1 + 0.025 * dk1)
        right = level - bank - h3 * lean + 0.566 * np.sin(k3 + 0.025 * dk3)
        left = np.clip(1 - 6 * left, 0, 1)
        right = np.clip(1 - 6 * right, 0, 1)
        load, skew = (left + right) / 2, (left - right) / 2
        front = np.clip(
            1 - 5 * (level - lean + h4 * bank - 0.566 * np.sin(k4)), 0, 1
        )
        back = np.clip(
            1 - 5 * (level + lean - h2 * bank + 0.566 * np.sin(k2)), 0, 1
        )
        offset = height - 0.55
        dip = np.clip(0.5 - 5 * offset - 0.10 * vz, 0, 1)
        rise = np.maximum(0, vz)
        slow = 7 - vx

        # The two driving ankles have opposite signs at their 30 degree
        # stops. Differences describe the common stride, sums its asymmetry.
        stride = h1 - h3
        sweep = dh1 - dh3
        extend = dk1 - dk3
        steer = h1 + h3
        flex = k1 - k3 - 1.05
        reach = k1 + k3
        pivot = dh1 + dh3
        ankle_rate = dk1 + dk3
        fore = k4 - 0.52
        aft = k2 + 0.52
        retract = np.clip(0.3 + 2 * (stride + 0.0252 * sweep), 0, 1)
        swing = np.clip(0.5 + 0.0765 * sweep - 0.408 * stride, 0, 1)
        nose_down = np.clip(0.12 + 6.4 * lean, 0, 1)
        # Height above 0.65 m at the apex, with 1 / (2g) ≈ 0.051.
        jump = np.maximum(0, height + 0.051 * rise**2 - 0.65)

        # Estimate the depth of the crouch and the previous leg spread
        # from the torso velocity and the hip sweep.
        crouch = np.clip(1 - 10 * (height - 0.43) - 0.32 * vz, 0, 1)
        arc = np.clip(0.8 * (stride - 0.0495 * sweep), -1, 1)
        # Project the heading two actions ahead to correct sideways drift.
        course = yaw + 0.1 * wz
        drift = vy - 2 * course

        # Mirror thrust and extension at the two driving legs. Add the
        # same hip and ankle offsets to both to correct yaw and roll.
        push = -1.01 + 0.8774 * lean + 0.09961 * dp + 0.8242 * flex
        push -= 0.07113 * sweep + 0.9463 * aft - 0.03889 * dk4
        push -= 1.679 * np.abs(bank) - 0.7082 * rise - 0.2524 * retract
        push += 0.6136 * swing - stride * (0.1635 - 1.034 * lean)
        push += load * (0.7034 - 0.121 * slow - 0.4514 * stride)
        push += dip * (0.4189 - 0.7609 * vz + 0.06157 * sweep)
        push += 7.468 * bank * skew - crouch * (0.6799 * stride - 2.847 * flex)
        push -= 0.1662 * stride * arc + 0.2 * stride * front
        lift = -0.04662 * slow + 0.01117 * sweep - 0.04093 * extend
        lift -= 0.2185 * rise + 0.1545 * retract
        lift -= load * (
            0.3919
            - 0.06571 * slow
            + 0.406 * stride
            + 0.09716 * extend
            + 1.335 * np.abs(bank)
        )
        lift -= 0.4891 * lean * stride - 0.5779 * swing * dip
        lift += arc * (0.2834 + 0.05977 * stride)
        turn = -0.3713 * steer - 0.02787 * pivot
        turn += dip * (0.4097 * yaw - 0.958 * steer) - 0.05073 * yaw * slow
        turn += 0.7286 * yaw * stride + 1.574 * bank * load
        turn += 1.19 * bank * retract + arc * (0.3915 * bank - 0.5252 * course)
        turn -= 0.05839 * drift * front
        balance = 0.2644 * yaw - 1.22 * reach - 0.0712 * ankle_rate
        balance -= 0.4619 * yaw * dip + back * (0.2418 * h2 + 0.04558 * drift)
        balance += 0.06006 * stride * skew + 0.7586 * bank * retract
        balance -= 0.03498 * drift * arc

        # The fore and aft feet can brace independently on landing.
        front_hip = 1.182 * yaw - 1.294 * bank + 0.2358 * wz + 0.2746 * steer
        front_hip -= 0.4121 * h4 - 0.2886 * h2 - 0.02065 * pivot
        front_hip -= 0.08409 * dh4 - 0.03761 * dh2
        front_hip += skew * (
            0.4554 - 0.279 * stride + 0.05837 * sweep - 0.1711 * extend
        )
        front_hip -= dip * (0.8692 * yaw + 0.2389 * vy + 0.2251 * wz)
        front_hip += front * (1.771 * bank - 0.04007 * drift)
        front_hip -= 1.724 * bank * stride + 1.915 * bank * nose_down
        front_hip += 2.99 * bank * load + 0.4409 * drift * crouch
        front_toe = 0.1828 + 0.04512 * slow + 1.845 * offset + 0.1953 * vz
        front_toe -= 1.801 * fore + 0.1719 * dk4 + 0.9478 * np.abs(bank)
        front_toe -= 0.4152 * rise + 1.224 * jump
        front_toe += dip * (0.204 * stride + 0.8782 * lean + 0.2183 * vz)
        front_toe += load * (0.448 * stride + 1.969 * lean)
        front_toe -= 7.099 * bank * skew
        front_toe += back * (0.1584 * stride + 0.8605 * lean)
        front_toe -= 1.951 * lean * front
        back_hip = 0.6869 * yaw + 0.1477 * wz - 0.2927 * h2 + 0.01457 * pivot
        back_hip += 0.02082 * dh4 - 0.07578 * dh2 - 1.375 * bank * back
        back_hip -= 0.06807 * yaw * slow + 0.02599 * sweep * skew
        back_hip -= crouch * (0.1392 * drift + 0.5772 * reach + 1.991 * bank)
        back_hip += 1.267 * bank * arc
        back_toe = 0.04311 * slow - 1.689 * offset + 0.2104 * stride
        back_toe -= 0.5568 * flex + 0.331 * fore + 1.711 * aft + 0.1763 * dk2
        back_toe -= 0.839 * np.abs(bank) - 0.05967 * retract
        back_toe -= dip * (
            1.209 * lean + 0.1529 * vz + 0.05704 * slow + 0.316 * swing
        )
        back_toe += swing * (0.4023 + 1.102 * lean) + 0.04694 * extend * load
        back_toe += 0.07905 * stride * nose_down - 1.686 * lean * crouch
        back_toe -= 0.1155 * stride * arc
        back_toe -= back * (0.1851 * stride + 1.522 * lean)
        back_toe += 0.6008 * lean * front

        # Motor order is 4, 1, 2, 3.
        torque = np.column_stack((
            front_hip,
            front_toe,
            turn + push,
            balance + lift,
            back_hip,
            back_toe,
            turn - push,
            balance - lift,
        ))
        action = np.tanh(torque)
        # A hard landing can launch the body above the healthy height.
        # Ease off as the torso approaches the ground, even at speed.
        compression = np.maximum(0, 0.43 - height - 0.022 * vz)
        cap = np.clip(0.72 + 0.034 * vx - 2 * compression, 0.48, 1)
        drive = [2, 3, 6, 7]
        action[:, drive] = np.clip(
            action[:, drive], -cap[:, None], cap[:, None]
        )
        return action

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # A flipped ant can stay within the healthy height range.
        upright = 1 - 2 * (obs[2] ** 2 + obs[3] ** 2) > 0.5
        return "finished" if upright and not terminated else "unhealthy"


class HalfCheetah(Heuristic):
    """Alternate hind and front leg support over a 300 ms gallop."""

    task = "HalfCheetah-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Correct each phase of the stride for load, pitch and joint speed."""
        z, pitch, rh, rk, rf, fh, fk, _ = obs[:, :8].T
        vx, vz, omega, drh, drk, drf, dfh, dfk, dff = obs[:, 8:].T
        # A tumble can leave the torso hinge a full turn from zero.
        # Estimate tilt 30 ms ahead, accounting for the opposing reaction
        # of the thighs and shins.
        pitch = pitch - 2 * np.pi * np.rint(pitch / (2 * np.pi))
        spin = omega + 0.074 * (drh + dfh) + 0.043 * (drk + dfk)
        lean = pitch + 0.03 * spin
        height = z + 0.08 + 0.0288 * vz
        # Compression at the two hips, about half a meter from the root.
        rear = np.maximum(0, -height - 0.516 * lean)
        front = np.maximum(0, -height + 0.516 * lean)
        slow = 15 - vx
        fast = np.clip((vx - 7) / 9, 0, 1)
        # Motor order is hind hip, knee, foot, then front hip, knee, foot.
        u = np.empty((6, len(obs)))
        phase = step % 6
        # Drive the rear foot, load the bent knee, then release the hip.
        if phase == 0:
            u[0] = 3.235 - 0.09454 * drk
            u[1] = 1.731
            u[2] = 0.156 * slow - 8.776 * height - 1.809 * vz - 0.08855 * dfh
            u[3] = -2.216 + 0.2147 * slow - 0.5394 * spin - 2.037 * fh
            u[3] += 1.228 * fk + 1.82 * fast
            u[4] = -2.601 + 1.741 * fk - 0.1622 * dfk
            u[5] = -0.6791 - 0.4969 * spin
        elif phase == 1:
            u[0] = 1.283 + 14.69 * lean + 3.644 * rh - 0.03625 * drk
            u[0] += 0.141 * dfh
            u[1] = -1.523 + 18.9 * height + 15.72 * lean + 1.442 * vz
            u[1] += 4.697 * rh
            u[2] = -7.678 * lean - 1.289 * vz + 2.953 * rh + 1.917 * fk
            u[2] += 0.07172 * drk - 14.46 * rear
            u[3] = 0.06444 * slow - 0.04291 * dfh + 0.5417 * fast
            u[4] = -0.0371 * slow + 15.92 * height + 5.35 * lean + 2.514 * rh
            u[4] -= 0.008464 * drf + 0.08238 * dfh + 0.1204 * dfk
            u[4] -= 0.07659 * dff + 15.47 * front + 1.474 * fast
            u[5] = -0.2247 * slow - 0.5563 * vz - 0.05852 * dfh - 0.1526 * dff
            u[5] -= 20.72 * front
        elif phase == 2:
            u[0] = -3.189 + 9.55 * height + 0.8561 * fast
            u[1] = -9.662 * height - 1.206 * vz + 1.308 * rh - 0.09982 * drh
            u[1] -= 0.07033 * drk
            u[2] = -17 * height - 2.641 * spin - 0.2209 * drh
            u[3] = 0.1695 * slow - 19.55 * height - 2.222 * rk - 3.643 * fh
            u[3] -= 0.1346 * dfh - 3.281 * fast
            u[4] = 1.565 + 9.01 * height - 0.1015 * dff
            u[5] = -0.08846 * slow + 1.071 * fh + 0.2262 * fk + 0.05974 * drh
            u[5] += 0.06801 * drf
        # Plant the front foot and extend it as the rear leg swings forward.
        elif phase == 3:
            u[0] = -0.2133 * slow + 5.325 * lean - 0.09568 * dfh
            u[0] -= 0.06141 * dfk
            u[1] = 0.09606 * slow - 18.7 * height - 0.5151 * spin
            u[1] -= 0.1266 * drk - 0.03823 * dff
            u[2] = -2.295 + 0.6633 * vz + 0.338 * spin - 0.06714 * dfh
            u[2] += 14.23 * rear
            u[3] = 2.835 - 0.1481 * slow - 9.835 * height + 4.936 * lean
            u[3] -= 0.1711 * dfh + 0.03095 * dfk
            u[4] = 1.111 - 0.05404 * slow + 20.81 * height - 11.49 * lean
            u[4] += 0.5741 * spin - 0.08108 * dfk + 32.58 * rear + 20.66 * front
            u[5] = 7.96 * lean + 0.412 * spin + 0.04751 * drh + 0.09868 * dfh
            u[5] += 16.62 * rear - 10.7 * front - 2.956 * fast
        elif phase == 4:
            u[0] = 2.064 + 9.349 * height - 0.4639 * vz
            u[1] = -2.806 + 0.3058 * slow - 18.72 * height + 1.07 * vz
            u[1] -= 0.5021 * spin - 0.08624 * dfh + 8.45 * front - 3.579 * fast
            u[2] = -0.1839 * slow + 28.52 * height + 0.4866 * vz
            u[2] += 0.4052 * spin + 1.372 * fh - 0.1937 * drh + 17.07 * rear
            u[3] = 1.142 - 37.01 * height + 17.15 * lean - 5.932 * fh
            u[3] -= 0.5855 * fk - 4.124 * rear
            u[4] = -0.123 * slow - 0.1491 * dfk + 6.299 * rear
            u[5] = 0.06974 - 0.02544 * dfk + 11.7 * rear - 10.58 * front
        else:
            u[0] = 5.484 + 17.47 * lean - 0.8835 * vz + 2.907 * rk - 2.188 * rf
            u[0] -= 0.1691 * drh + 0.1445 * drk - 9.288 * rear
            u[1] = -16.05 * height - 6.144 * lean - 1.885 * rk - 1.658 * fh
            u[1] -= 0.01697 * drh + 0.09005 * drk - 2.342 * fast
            u[2] = 0.0915 * slow + 24.72 * height + 5.791 * lean - 1.755 * vz
            u[2] -= 3.1 * rf
            u[3] = -13.29 * height + 6.436 * lean - 2.809 * fh
            u[4] = -5.084 + 0.1945 * slow + 19.5 * height - 4.108 * lean
            u[4] += 0.6037 * vz - 0.5706 * spin - 0.109 * dfk
            u[5] = -1.793 + 2.075 * height + 0.09102 * drh

        # Add feedback on vertical and pitching motion at running speed.
        u[0] -= fast * (5.276 * lean - 1.046 * vz)
        u[1] -= 0.2205 * vz * fast
        u[2] += 1.118 * vz * fast
        u[5] += fast * (0.8901 * vz + 0.4213 * spin)

        # Beyond the normal pitch excursion, use the rear hip to oppose
        # the tilt predicted at the end of the next 50 ms.
        tilt = pitch + 0.05 * spin
        tip = tilt - np.clip(tilt, -0.2, 0.2)
        u[0] += 3.986 * tip
        action = np.tanh(u.T)
        # A belly landing can stop the stride. Rock the legs to restart it.
        stuck = (z < -0.29) & (vx < 1.8)
        if stuck.any():
            push = np.array([-1, -1, -1, 0.4, 0.7, -0.8])
            action[stuck] = push if step % 4 == 0 else -push
        # Swing both legs together to roll off the back.
        flipped = np.abs(pitch) > 2.06
        if flipped.any():
            angle = step * 1.255 - 0.115 * omega[flipped, None]
            angle = angle + [-0.34, -1.61, 0.37, -1, -1, -0.62]
            action[flipped] = np.clip(5 * np.sin(angle), -1, 1)
        return action

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # The time limit runs even when the body has rolled onto its back.
        if np.cos(obs[1]) <= 0.5:
            return "flipped"
        return "finished" if obs[8] > 1 else "stalled"


class Walker2d(_Survival):
    """Time each stride from foot clearance and the motion of the other leg."""

    task = "Walker2d-v5"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Share pitch correction between the feet as they pass each other."""
        z, pitch = obs[:, :2].T
        vx, vz, spin = obs[:, 8:11].T
        # Stack the right and left legs. [::-1] selects the opposite leg.
        hip, knee, ankle = obs[:, 2:8].reshape(-1, 2, 3).T
        dh, dk, da = obs[:, 11:].reshape(-1, 2, 3).T
        height = z - 1.13
        lean = pitch + 0.04 * spin
        slow = 7 - vx

        # The lower of the heel and toe sets the support estimate. The
        # foot has a 6 cm radius. Both models use the same leg geometry.
        thigh = hip - pitch
        shin = thigh + knee
        reach = 0.45 * np.sin(thigh) + 0.50 * np.sin(shin)
        heel = (
            z
            - 0.20 * np.cos(pitch)
            - 0.45 * np.cos(thigh)
            - 0.50 * np.cos(shin)
        )
        gap = heel + 0.20 * np.minimum(0, np.sin(shin + ankle)) - 0.06
        load = np.clip(1 - 8 * gap, 0, 1)
        # One knee bends first to break symmetry. After 0.2 s, use the
        # foot separation and the predicted hip separation to time the stride.
        start = np.array([[1], [-1]]) * max(0, 1 - step / 25)
        lead = np.tanh(3 * (reach - reach[::-1]))
        advance = hip + 0.0375 * dh
        swing = np.tanh(2 * (advance - advance[::-1]))

        # Share pitch correction between the loaded and leading legs.
        drive = -2.989 * hip - 1.903 * knee - 0.103 * dk
        drive += 1.858 * knee[::-1] + 0.08134 * dk[::-1] - 0.02659 * da[::-1]
        drive -= 3.375 * reach[::-1]
        drive -= 0.9855 + 1.798 * pitch - 0.094 * slow + 0.1444 * spin
        drive += load * (1.104 + 0.1501 * dk - 1.854 * lean + 1.015 * vz)
        drive += load[::-1] * (1.782 * lean - 0.2242 * slow)
        drive += lead * (
            2.946 * lean
            - 2.43 * height
            - 0.1287 * vz
            + 1.06 * knee
            + 1.73 * ankle
        )
        drive += swing * (0.7989 + 0.9646 * knee - 1.047 * ankle)

        # Adjust knee bend to body height and foot support.
        bend = 1.277 * hip - 1.896 * knee + 1.035 * ankle - 0.2236 * dk
        bend -= 0.03687 * da
        bend -= 0.7231 * knee[::-1] + 0.3914 * ankle[::-1] - 0.2525 * dh[::-1]
        bend -= 4.462 * pitch - 0.2117 * slow + 0.2027 * vz + 0.1621 * spin
        bend -= 1.74 * start
        bend -= load * (
            0.7559
            + 1.422 * thigh
            - 0.3005 * ankle
            - 13.52 * height
            - 1.124 * lean
            - 0.8521 * vz
        )
        bend -= load[::-1] * (1.025 - 1.399 * lean)
        bend += lead * (
            1.698 * lean
            - 13.34 * height
            - 1.216 * vz
            - 0.4182 * slow
            + 0.9865 * knee
            + 1.061 * ankle
        )
        bend -= swing * (0.6197 + 0.3054 * ankle)

        # Use the opposite knee and the estimated load to time toe-off.
        toe = 0.6828 * knee + 0.06861 * dk - 0.07498 * da
        toe += 0.1718 * hip[::-1] + 1.827 * knee[::-1] - 0.01278 * dk[::-1]
        toe += 0.09559 * spin + 0.9042 * start
        toe -= load * (
            0.2436
            - 1.289 * ankle
            - 6.285 * height
            + 2.014 * lean
            - 0.6747 * vz
            - 0.3592 * slow
        )
        toe -= 0.1721 * slow * load[::-1]
        toe -= lead * (
            1.104
            - 1.02 * lean
            + 1.793 * height
            + 0.2928 * vz
            + 0.6044 * knee
            - 2.788 * ankle
        )
        toe += swing * (0.8552 - 1.055 * knee - 1.956 * ankle)
        return np.tanh(np.stack((drive, bend, toe)).T.reshape(-1, 6))
