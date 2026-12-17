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


class _Mujoco(Heuristic):
    """Share a controller between versions of the same Gymnasium task."""

    def __init__(self, version: str = "v5") -> None:
        self.task = f"{type(self).__name__}-{version}"

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "unhealthy" if terminated else "finished"


class Humanoid(_Mujoco):
    """Accelerate from walking to running while staying upright."""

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


class InvertedPendulum(_Mujoco):
    """Balance the pole and bring the cart back to the origin."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Apply linear feedback about the upright equilibrium."""
        x, angle, speed, spin = obs.T
        force = 0.72 * x + 7 * angle + 0.96 * speed + 1.11 * spin
        return np.clip(force[:, None], -3, 3)


class InvertedDoublePendulum(_Mujoco):
    """Stabilize both links while centering the cart."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Recover the two joint angles and apply upright feedback."""
        lower, upper = np.arctan2(obs[:, 1:3], obs[:, 3:5]).T
        speed, lower_rate, upper_rate = obs[:, 5:8].T
        force = -(0.14356 * obs[:, 0] + 0.25291 * speed)
        force -= 2.05959 * lower + 6.21395 * upper
        force -= 0.92724 * lower_rate + 0.91623 * upper_rate
        return np.clip(force[:, None], -1, 1)


class Reacher(_Mujoco):
    """Move the fingertip to the goal with a damped two-link servo."""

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


class Swimmer(_Mujoco):
    """Propagate a body wave down the two hinges and steer along +x."""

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


class Pusher(_Mujoco):
    """Approach from behind the puck, then push it into the goal disk."""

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


class HumanoidStandup(_Mujoco):
    """Rock onto the feet and alternate support to stay upright."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Blend the get-up sequence into upright balance on the two feet."""
        # Let the initial contacts settle before curling the knees and waist.
        t = step - 22
        if t < 0:
            return np.zeros((len(obs), 17))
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
        # Plant the swinging foot in the direction of drift. Distribute
        # the correction for torso tilt across the hips as in Humanoid.
        knee = 0.034847 - 0.99972 * np.maximum(
            0, -side * np.sin(phase + 0.077725)
        )
        hip = -0.14693 - 0.96159 * (pitch + q[1]) + 0.21506 * knee
        hip = hip - 0.89631 * swing * forward - 0.10248 * side * np.cos(phase)
        spread = -0.042446 + side * (
            0.38998 * swing * lateral - 1.5789 * (roll + q[0])
        )
        a = np.empty_like(q)
        a[0] = 2.1009 * (-0.48086 - q[1]) - 0.086 * dq[1]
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
            0.92919 * (pitch - 0.062297) + 0.068155 * wy,
        )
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


class Hopper(_Mujoco):
    """Use height and vertical velocity to time push-off and landing."""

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


class Ant(_Mujoco):
    """Turn a diagonal toward +x and bound on the two lateral legs."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Time the push from height and tilt and steer the front and rear hips."""
        height, w, x, y, z = obs[:, :5].T
        q, dq = obs[:, 5:13].T, obs[:, 19:27].T
        vx, vy, vz, wx, wy, wz = obs[:, 13:19].T
        yaw = (
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (z * z + y * y)) - np.pi / 4
        )
        # Rotate tilt and angular velocity into the diagonal running frame.
        r, b = 2 * (w * x + y * z), 2 * (w * y - x * z)
        roll, pitch = (r - b) / np.sqrt(2), (r + b) / np.sqrt(2)
        dr, dp = (wx - wy) / np.sqrt(2), (wx + wy) / np.sqrt(2)
        flight = np.maximum(0, height + 0.051 * np.maximum(0, vz) ** 2 - 0.72)
        side = np.array([[1], [-1]])
        # Joints are ordered 1, 2, 3, 4 but the motors start at leg 4.
        hip, ankle = q[[0, 4]], q[[1, 5]]
        strike = 4.988 - 9.235 * height - 0.2531 * vz
        strike = np.clip(
            strike
            + side
            * (-0.05856 * hip + 0.09321 * roll + 0.006171 * dr - 0.2317 * yaw),
            0,
            1,
        )
        extend = 8.95 - 16.81 * height - 0.1839 * vz
        extend = np.clip(
            extend + side * (0.1567 * hip - 1.175 * roll + 0.02493 * dr), 0, 1
        )
        # Sweep legs 1 and 3 backward on touchdown. Retract in flight.
        push = -0.5991 + 1.926 * strike - 0.3629 * extend + 0.01681 * vx
        push += 0.04577 * vz - 0.2662 * pitch + 0.02985 * dp
        turn = (
            0.0392 * yaw
            - 0.05882 * wz
            + strike * (0.6345 * yaw + 0.07834 * wz - 0.07044 * vy)
        )
        lift = 0.2495 + 1.059 * extend - 0.3742 * strike + 0.7471 * flight
        lift -= 0.0437 * vz + 0.01496 * vx
        level = (
            -0.4998 * roll
            + 0.01552 * dr
            - 0.5561 * yaw
            - 0.04967 * wz
            + 0.03574 * vy
        )
        level = (
            level + (0.01555 + 0.02117 * strike) * hip - 0.01105 * dq[[0, 4]]
        )
        a = np.empty_like(q)
        a[[2, 6]] = side * push + turn - 0.5211 * hip - 0.05633 * dq[[0, 4]]
        a[[3, 7]] = side * lift + level - 1.018 * ankle - 0.1385 * dq[[1, 5]]

        # Use the other diagonal for steering and pitch control.
        land = np.clip(5.45 - 9 * height + 0.1001 * vz, 0, 1)
        steer = 0.7558 * yaw + 0.2222 * wz + land * (-0.2996 * yaw - 0.164 * wz)
        spread = -0.005648 + land * (0.01248 + 0.09902 * vy + 0.05314 * dr)
        brace = (
            -0.06493
            - 0.1224 * land
            + 0.05574 * vz
            - 2.303 * flight
            + 0.1099 * extend
        )
        lean = -0.1536 * pitch - 0.01231 * dp + 0.01041 * vz - 0.01763 * strike
        a[[0, 4]] = (
            steer + side * spread - 0.3481 * q[[6, 2]] - 0.07626 * dq[[6, 2]]
        )
        a[[1, 5]] = side * brace + lean - 0.1017 * dq[[7, 3]]
        # A misaligned push can trip the foreleg and vault the torso.
        # Limit the impulse when turning or pitching toward the ground.
        turn = np.clip(4 * np.abs(yaw) - 1, 0, 1)
        tip = np.clip(6 * (pitch + 0.062 * dp - 0.06), 0, 1)
        hip_limit = 1 - 0.1668 * turn - 0.121 * tip
        ankle_limit = 1.049 + 0.0686 * turn - 0.1625 * tip
        a[[2, 6]] = np.clip(a[[2, 6]], -hip_limit, hip_limit)
        a[[3, 7]] = np.clip(a[[3, 7]], -ankle_limit, ankle_limit)
        return np.clip(a.T, -1, 1)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # A flipped ant can stay within the healthy height range.
        upright = 1 - 2 * (obs[2] ** 2 + obs[3] ** 2) > 0.5
        return "finished" if upright and not terminated else "unhealthy"


class HalfCheetah(_Mujoco):
    """Drive the six joints from the measured phase of the gallop."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Synchronize the legs while damping changes in pitch and height."""
        push = np.array([-1, -1, -1, 0.4, 0.7, -0.8])
        if step == 0:
            # Separate the legs for the first push.
            return np.tile(push, (len(obs), 1))
        z, pitch, rh, rk, _, fh, fk, _ = obs[:, :8].T
        vx, vz, omega, drh, drk, drf, dfh, dfk, _ = obs[:, 8:].T
        # A tumble can leave the root hinge a full turn from zero.
        pitch = pitch - 2 * np.pi * np.rint(pitch / (2 * np.pi))
        slow = np.clip(1 - vx / 17, 0, 1)
        # Rear and front hip separation and its change over the next 50 ms
        # form a phase plane. Knee flexion shifts the effective foot positions.
        spread = rh - fh - 0.5461 + 0.2205 * rk - 0.7314 * fk
        sweep = 0.05 * (drh - dfh + 0.6633 * drk - 1.078 * dfk)
        reach = rh + fh + 0.5 * (rk + fk) - 0.06
        c, s = spread - 0.1225 * sweep - 0.06083 * reach, 0.5178 * sweep
        length = np.sqrt(c * c + s * s + 1e-8)
        c, s = c / length, s / length

        # Compensate for the reaction of the thighs and shins on the torso.
        spin = 0.4 * (omega + 0.07062 * (drh + dfh) + 0.06442 * (drk + dfk))
        height = 10 * (z + 0.08 + 0.03546 * vz)
        lean = 6 * pitch + 1.705 * spin
        guard = lean - np.clip(lean, -1.3, 1.3)
        common = drh + dfh + 0.5 * (drk + dfk)
        c += 0.5 * np.tanh(
            0.1175 * height
            - 0.2241 * vz
            - 1.649 * (1 - slow)
            + 0.08912 * reach
            - 0.03652 * common
        )
        s += 0.5 * np.tanh(-0.0531 * lean + 0.1965 * spin - 0.06793 * (rk + fk))
        length = np.sqrt(c * c + s * s + 1e-8)
        c, s = c / length, s / length
        c2, s2 = c * c - s * s, 2 * c * s

        # Each joint has a cyclic drive, a speed correction and feedback
        # on torso tilt and ground clearance. The second harmonic permits
        # different responses in the push and recovery portions of a stride.
        rear_hip = 5.309 * s + 3.486 * c2
        rear_hip += 3.797 * slow * s + 0.8448 * reach - 1.673 * slow
        rear_hip += 0.4197 * guard - 1.225 * spin - 1.637 * vz
        rear_hip += height * (1.234 + 1.16 * c - 1.468 * s)
        rear_hip += lean * (1.554 * s + 1.363 * c2 + 0.2658 * s2)
        rear_hip -= 0.1051 * drk
        rear_knee = 2.794 - 0.99 * c - 1.18 * c2
        rear_knee += 0.8426 * spread - 0.146 * sweep - 3.159 * slow
        rear_knee += 1.595 * spin + 0.5599 * guard
        rear_knee += height * (-0.7012 + 1.476 * c + 2.92 * s)
        rear_knee += lean * (1.717 * c + 1.326 * s)
        rear_knee -= 1.929 * rk + 0.05592 * drk
        rear_foot = -1.012 * c
        rear_foot += 2.473 * sweep - 2.625 * slow
        rear_foot += 0.256 * pitch - 0.7394 * vz
        rear_foot += height * (2.383 + 0.7271 * c)
        rear_foot += lean * (-1.045 * c + 1.829 * s + 1.093 * s2)
        rear_foot += (
            3.491 * rk * c + 2.662 * rk * s + 0.03096 * drk - 0.03243 * drf
        )

        front_hip = 0.8168 * c - 0.6577 * s2
        front_hip += 0.4891 * slow - 0.5007 * sweep
        front_hip += 0.04422 * guard - 0.8241 * spin
        front_hip -= height * (1.142 + 1.11 * c + 0.7527 * s)
        front_hip += lean * (
            -0.3527 * c - 0.6039 * s + 0.2075 * c2 - 0.3074 * s2
        )
        front_hip -= 0.06317 * dfh + 0.02 * dfk
        front_knee = -0.895 + 3.755 * c + 0.417 * c2
        front_knee += 0.681 * slow + 0.1545 * sweep + 2.193 * reach
        front_knee += 0.4362 * guard
        front_knee -= height * (2.127 + 1.626 * c + 4.513 * s)
        front_knee += lean * (-0.7148 * s + 0.8464 * c2 + 0.1653 * s2)
        front_knee += 1.574 * fk - 2.343 * fk * c
        front_foot = -3.235 + 0.5551 * c - 5.767 * s + 2.036 * c2 - 0.09246 * s2
        front_foot += 0.5963 * slow * s - 0.7881 * spread + 0.519 * sweep
        front_foot -= 2.657 * pitch
        front_foot -= height * (0.5318 + 1.666 * s)
        front_foot -= 0.7582 * lean * s
        front_foot += 0.9191 * fk * c - 0.04169 * dfk
        action = np.tanh(
            np.column_stack((
                rear_hip,
                rear_knee,
                rear_foot,
                front_hip,
                front_knee,
                front_foot,
            ))
        )
        # A belly landing can stop the gait. Rock the legs to restart it.
        action[(z < -0.29) & (vx < 1.8)] = push if step % 4 == 0 else -push
        # On the back, swing both legs together to roll onto the feet.
        flipped = np.abs(pitch) > 2.06
        if flipped.any():
            phase = step * 1.255 - 0.115 * omega[flipped, None]
            phase = phase + [-0.34, -1.61, 0.37, -1, -1, -0.62]
            action[flipped] = np.clip(5 * np.sin(phase), -1, 1)
        return action

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # The time limit runs even when the body has rolled onto its back.
        if np.cos(obs[1]) <= 0.5:
            return "flipped"
        return "finished" if obs[8] > 1 else "stalled"


class Walker2d(_Mujoco):
    """Run on alternating legs, shifting support as the feet pass each other."""

    def __init__(self, version: str = "v5") -> None:
        """Set the cadence and push-off for the model's foot friction."""
        super().__init__(version)
        # v5 raises right foot friction from 0.9 to 1.9 to match the left.
        # The older walker slips if it pushes off as hard at the ankle.
        self.cadence, self.hip_bias, self.ankle_gain = (
            (0.19122, -0.74746, 0.68594)
            if version == "v5"
            else (0.18722, -1.0746, 0.45463)
        )

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Adjust the stride and brace the torso with the loaded hip."""
        z, pitch = obs[:, :2].T
        height = z - 1.25
        vx, vz, spin = obs[:, 8:11].T
        hip, knee, ankle = obs[:, 2:8].reshape(-1, 2, 3).T
        dh, dk, da = obs[:, 11:].reshape(-1, 2, 3).T

        # The legs share a clock with a half-stride offset. Correct it
        # for the speed of the torso and the time remaining to touchdown.
        phase = (
            self.cadence * step
            + 0.98686
            - 0.3558 * vx
            - 1.6033 * height
            - 0.3568 * vz
        )
        phase = np.stack((phase, phase + np.pi))
        c, s = np.cos(phase), np.sin(phase)
        span, sweep = hip - hip[::-1], dh - dh[::-1]
        support = np.clip(
            0.5 + 0.81266 * s - 1.4644 * c - 0.37852 * span + 0.019481 * sweep,
            0,
            1,
        )
        balance = (
            self.hip_bias - 0.47393 * vx + 0.55889 * height - 0.043825 * vz
        )
        balance -= 12.519 * pitch + 0.43566 * spin

        # Transfer the pitch correction between hips while accounting
        # for the momentum of each shin. Lift then extend the swing knee.
        drive = (
            balance * (1 + 1.722 * (support - 0.5)) + 0.21226 - 0.0098048 * vx
        )
        drive += (
            1.0522 * np.exp(-step / 55)
            + (0.72656 - 0.0059625 * vx) * c
            - (0.48987 + 0.039661 * vx) * s
        )
        drive -= 0.17769 * knee - 0.0099053 * dk + 2.247 * hip + 0.096093 * dh
        drive -= (
            0.27742 * span
            + 0.016091 * sweep
            + support * (0.49804 * height + 0.066898 * vz)
        )
        bend = (
            -1.37
            + (1.2093 - 0.034716 * vx) * s
            + (0.72793 + 0.06436 * vx) * c
            + 0.10778 * s * c
        )
        bend += 3.1803 * height - 0.25245 * vx - 0.11102 * vz
        bend -= 0.95558 * hip + 0.016223 * dh + 3.2488 * knee + 0.12976 * dk
        bend -= (
            0.071631 * span
            + 0.0051609 * sweep
            - support * (1.4176 * height - 0.091871 * vz)
        )

        # The shin's absolute angle sets the foot angle at touchdown.
        toe = (
            2.9726
            + (0.07519 + 0.19982 * vx) * s
            + (1.8452 + 0.029203 * vx) * c
            - 0.49821 * s * c
        )
        toe += 14.583 * height - 0.28463 * vx + 0.058353 * vz
        toe += (
            self.ankle_gain * (pitch - hip - knee)
            + 0.1301 * ankle
            - 0.012187 * da
        )
        toe -= 0.5599 * knee - 0.010207 * dk + 0.0553 * span - 0.018984 * sweep
        toe += support * (0.39127 * height + 0.18278 * vz)
        return np.clip(np.stack((drive, bend, toe)).T.reshape(-1, 6), -1, 1)
