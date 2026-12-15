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


class BipedalWalker(Heuristic):
    """Drive the hips and knees with pose, velocity and ground feedback."""

    task = "BipedalWalker-v3"
    # Columns drive the leading hip, leading knee, trailing hip and trailing
    # knee. The first fourteen sensors are in public observation order.
    _gains = np.array([
        # Operating point
        [1.5206, -1.73645, -0.33935, -2.58735],
        # Torso pitch, angular speed, forward speed, upward speed
        [3.863, -0.839, -0.33, 4.337],
        [18.35, -5.135, 1.865, -2.38],
        [-0.551, 1.995, 1.168, 1.921],
        [-1.422, -6.441, 2.511, -4.722],
        # Leading leg hip, hip speed, knee, knee speed, contact
        [-1.817, 0.386, 0.379, 0.707],
        [-0.2, -0.209, -0.1445, 0.183],
        [0.169, -1.65, 0.434, -0.71],
        [0.1715, -0.41, -0.2535, 0.244],
        [-0.68208, -0.31922, -0.104, -0.002],
        # Trailing leg in the same order
        [1.807, -0.92, -2.973, 1.658],
        [-0.573, 0.3275, 0.1785, -0.836],
        [0.535, -0.471, -0.89, -2.165],
        [-0.342, 0.2195, 0.2585, -0.4555],
        [0.037, -0.028, -0.09144, 0.09342],
        # Clearance under the body, nearby and farther ahead
        [-3.211, 1.542, 1.583, -1.582],
        [2.602, -0.288, -0.919, 2.194],
        [0.554, -1.808, -0.306, -2.088],
        # Loaded thighs, then loaded knees
        [0.86, 0.577, 0, 0],
        [0, 0, 0.231, 0.143],
        [-0.042, 0.203, 0, 0],
        [0, 0, 0.532, -0.313],
    ])
    _torque = 1 / np.array([1.884, 1.69, 2.524, 1])

    @staticmethod
    def _adjustments(obs: np.ndarray, depth: np.ndarray) -> np.ndarray:
        # Estimate the ground under the feet and farther along the path.
        local = depth[:, 1:4].min(axis=1)
        clearance = np.column_stack((
            np.minimum(local, depth[:, 0]),
            local,
            depth[:, 3:6].min(axis=1),
        ))
        return np.clip(5 * (clearance - 0.42), -1, 1)

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Drive each motor with feedback and limit the maximum torque."""
        # Project each lidar beam onto the vertical. Distances are fractions
        # of the maximum range. In each sector, low values mean high ground.
        depth = obs[:, 14:23] * (
            1,
            0.989,
            0.955,
            0.900,
            0.825,
            0.730,
            0.622,
            0.498,
            0.362,
        )
        # While a foot bears weight, push according to the thigh's world
        # angle and the bend of that knee.
        planted = obs[:, [8, 13]]
        thighs = planted * (obs[:, [4, 9]] + obs[:, :1])
        knees = planted * obs[:, [6, 11]]
        signals = np.column_stack((
            np.ones(len(obs)),
            obs[:, :14],
            self._adjustments(obs, depth),
            thighs,
            knees,
        ))
        command = signals @ self._gains
        return (command.clip(-1, 1) * self._torque).astype(np.float32)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if not terminated:
            return "timeout"
        return "fell" if reward == -100 else "finished"


class BipedalWalkerHardcore(BipedalWalker):
    """Adjust the joint feedback to lift, brace and land at changes in slope."""

    task = "BipedalWalkerHardcore-v3"
    _torque = np.ones(4)
    # Same motor order as BipedalWalker. Each block of eight pose gains
    # changes the feedback from the four joint angles, vertical speed,
    # tilt of the whole walker and the two foot contacts.
    _gains = np.array([
        # Operating point and 14 public motion sensors
        [1.74209, -2.81696, -1.45778, -4.15915],
        [1.928, -0.724, 3.108, 6.315],
        [10.71, -6.135, 24.04, 15.365],
        [-1.788, 4.678, -0.745, -0.374],
        [0.828, -4.215, 1.131, -10.368],
        [-1.07827, -0.83644, -0.42047, 2.10071],
        [0.674, -0.722, 0.066, 1.044],
        [-0.41322, -1.31284, -0.26542, -0.41094],
        [0.104, -0.358, 0.145, 0.404],
        [-0.47, -0.288, 0.302, -0.132],
        [2.02473, -0.70344, 0.12353, 1.63771],
        [1.041, -0.294, 0.018, 0.324],
        [-0.58122, 1.41916, -0.34342, -2.26394],
        [0.081, 0.002, 0.048, -0.139],
        [0.115, 0.138, -0.153, 0.048],
        # Flight, bracing, stride, reach and knee flexion
        [0.05, 0.176, 0.093, 0.013],
        [0.421, 0.206, 0.438, 0.077],
        [0.346, 0.557, 0.489, 0.081],
        [-0.987, -0.147, -0.218, 0.215],
        [1.083, -0.313, -0.073, -0.488],
        [0.298, 0.207, -0.097, 0.434],
        [0.382, -0.012, -0.331, 0.299],
        # Clearance, steps, distant rises, drop, pit and low clearance
        [0.113, 0.132, 0.176, -0.782],
        [-0.66, 0.158, -0.429, -0.272],
        [0.431, -0.843, -0.042, 0.735],
        [-0.078, -0.138, 0.079, 0.532],
        [-1.207, 0.737, -0.492, 0.148],
        [-0.075, 0.153, 0.255, 0.246],
        [0.101, -0.669, 0.069, -0.202],
        [0.404, -0.554, -0.186, 0.043],
        [-0.095, -0.237, -1.266, -0.016],
        # Depth differences between adjacent beams
        [0.062, -0.213, -0.112, -1.101],
        [-0.642, 0.057, -0.161, -0.829],
        [-0.855, 0.317, -0.149, -0.811],
        [-0.21, -0.288, -0.277, -0.684],
        [0.22, -0.206, -0.097, -0.666],
        [0.017, -0.063, -0.103, -0.404],
        [0.072, -0.09, -0.068, -0.075],
        # Pose gains when bracing
        [-0.584, 0.183, -0.272, -1.303],
        [-1.809, -0.634, 0.527, -0.834],
        [1.813, 0.529, -0.971, -0.762],
        [-0.133, -0.924, 0.297, -0.731],
        [-1.256, -0.123, 1.324, -0.286],
        [-1.407, 0.732, -0.434, -0.729],
        [-2.607, 0.48, 0.264, 0.329],
        [0.343, -0.277, -0.057, 0.062],
        # Reaching forward
        [0.411, -0.409, -0.397, -0.146],
        [-0.809, 0.153, -0.393, 0.594],
        [0.175, 2.055, -0.72, 0.678],
        [-1.078, -1.096, 0.975, 0.121],
        [0.491, 0.458, -0.981, 0.526],
        [0.012, -0.747, 0.485, -0.068],
        [0.901, -0.589, 0.212, 0.011],
        [0.18, -0.018, 0.4, -0.32],
        # With both feet off the ground
        [0.925, -0.005, 0.088, -0.041],
        [0.524, -0.092, -0.328, 0.869],
        [-0.172, -0.095, -0.601, -0.154],
        [0.088, -0.048, -0.538, 0.434],
        [-0.313, 0.252, -0.141, 0.854],
        [1.279, -0.506, -0.737, 0.125],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        # High or low above ground
        [-1.004, 0.815, 0.629, -0.64],
        [1.727, -1.266, 0.339, -0.704],
        [-1.111, -0.632, -0.553, 0.847],
        [-0.446, -0.417, -0.129, 0.208],
        [0.869, -0.267, 0.103, -0.227],
        [-0.824, -0.526, -0.179, 0.227],
        [-0.648, -0.341, 0.068, 0.383],
        [0.355, -0.247, -0.007, 0.007],
        # Close to a raised surface
        [-1.514, -0.651, 0.614, 0.589],
        [1.793, 0.473, -0.483, -1.043],
        [1.274, 0.254, -0.769, 0.177],
        [-0.33, -0.82, 0.804, -1.059],
        [-1.764, 0.661, 1.01, 0.26],
        [0.284, -0.386, -0.709, -0.925],
        [-0.92, 0.858, -0.17, 0.222],
        [-0.227, -0.072, 0.423, 0.12],
        # Approaching a step
        [-1.492, 0.355, -0.621, -0.248],
        [-0.651, -0.047, 0.474, 0.076],
        [0.914, 0.069, 0.93, 0.774],
        [0.019, 0.113, 0.041, 0.907],
        [0.298, 0.275, 0.126, 1.071],
        [-0.574, -0.545, 0.285, -0.132],
        [-0.667, 0.195, -0.095, -0.014],
        [-0.074, 0.12, 0.015, -0.402],
        # Crossing a drop
        [-0.829, -0.246, -0.06, 0.275],
        [1.812, -1.087, 0.603, -0.045],
        [-1.797, 0.095, -0.465, 0.528],
        [0.547, -0.56, -0.72, -0.712],
        [0.68, -1.277, -0.467, 0.011],
        [-0.298, 0.333, 0.404, -0.08],
        [0.005, 0.219, 0.097, -0.067],
        [-0.431, -0.038, 0.257, 0.097],
        # Loaded thighs, then loaded knees
        [-0.192, 0.581, -0.333, 0.431],
        [0.905, -0.326, 0.717, 0.92],
        [0.066, 0.29, -0.225, 1.049],
        [0.769, -0.025, 0.377, 1.766],
    ])

    @staticmethod
    def _adjustments(obs: np.ndarray, depth: np.ndarray) -> np.ndarray:
        tilt, spin, _, vy = obs[:, :4].astype(np.float64).T
        hip, hip_rate, knee, knee_rate, contact = (
            obs[:, 4:14].reshape(-1, 2, 5).astype(np.float64).transpose(2, 0, 1)
        )
        # Estimate whole-body balance from the torso and both swinging legs.
        # Undo the public velocity scales to predict tilt 130 ms ahead.
        pitch = tilt + 0.21 * hip.sum(1) + 0.06 * knee.sum(1)
        rate = 25 * spin + 0.84 * hip_rate.sum(1) + 0.36 * knee_rate.sum(1)
        brace = np.clip(4 * (0.5 - pitch - 0.13 * rate), 0, 1)
        # Equal-length leg segments put the foot halfway between their
        # angles. Knees are observed with a +1 offset. Hip offsets are ±.05.
        foot = tilt[:, None] + hip + 0.5 * knee - [0.55, 0.45]
        stride = np.clip(1.7 * (foot[:, 0] - foot[:, 1] - 0.2), -1, 1)
        reach = np.clip(2 * foot, -1, 1)
        tuck = np.clip(3 * (-0.32 - knee), 0, 1)
        air = (1 - contact[:, 0]) * (1 - contact[:, 1])

        here = depth[:, 0]
        near = depth[:, 1:3].min(1)
        mid = depth[:, 3:5].min(1)
        far = depth[:, 5:8].min(1)
        height = np.minimum.reduce([here, near, mid])
        # Detect steps in successive sectors. Limit the depth of the pit
        # used as a baseline when looking for its far edge.
        base = np.minimum(here, 0.50)
        rise = np.column_stack((
            base - near,
            np.minimum(base, near) - mid,
            np.minimum(height, 0.50) - far,
        ))
        steps = np.clip(10 * (rise - 0.024), 0, 1)
        tall = np.clip(10 * (rise[:, 2] - 0.112), 0, 1)
        distant = np.clip(10 * (0.36 - depth[:, 8]), 0, 1)
        drop = np.clip(8 * (depth[:, 1:5].max(1) - here - 0.04), 0, 1)
        pit = np.clip(8 * (here - 0.47), 0, 1)
        low = np.clip(10 * (0.374 - height), 0, 1)
        clearance = np.clip(7 * (here - 0.42), -1, 1)
        edges = np.clip(6 * np.diff(depth[:, :8], axis=1), -1, 1)

        # Blend the gain adjustments continuously as a foot plants or the
        # body moves from an approach to the top of an obstacle.
        pose = np.column_stack((
            hip[:, 0] - 0.5,
            knee[:, 0] + 0.12,
            hip[:, 1] + 0.28,
            knee[:, 1] + 0.12,
            3 * vy,
            3 * (pitch - 0.49),
            contact,
        ))
        weights = np.column_stack((
            brace,
            reach[:, 0],
            air,
            clearance,
            low,
            steps[:, 1:].sum(1),
            drop,
        ))
        response = weights[:, :, None] * pose[:, None, :]
        return np.column_stack((
            air,
            brace,
            stride,
            reach,
            tuck,
            clearance,
            steps,
            tall,
            distant,
            drop,
            pit,
            low,
            edges,
            response.reshape(len(obs), -1),
        ))


class CarRacing(Heuristic):
    """Drive from the road and instrument panel in the default RGB image."""

    task = "CarRacing-v3"
    # Sample arcs around the car after the camera's initial zoom. The
    # viewport is wider than it is tall but the observation is square.
    _angles = np.arange(-32, 33) * 0.05
    _radii = np.array([18, 27, 42, 57])[:, None]
    _cols = (47.95 + 0.8 * _radii * np.sin(_angles)).astype(int)
    _rows = (71.95 - _radii * np.cos(_angles)).astype(int)

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Follow the gray road, slowing down for tight turns and skids."""
        if step < 20:
            return np.tile(np.array([0, 1, 0], np.float32), (len(obs), 1))
        samples = obs[:, self._rows, self._cols, :2].astype(np.int16)
        red, green = samples[..., 0], samples[..., 1]
        road = (red >= 100) & (red <= 115) & (abs(red - green) <= 3)
        # Continue the previous arc's heading to ignore adjacent bends.
        angles = []
        heading = np.zeros(len(obs))
        for arc, cone in enumerate((1.6, 0.91, 0.71, 0.71)):
            visible = road[:, arc] & (
                abs(self._angles - heading[:, None]) < cone + 1e-4
            )
            count = visible.sum(axis=1)
            heading = np.divide(
                (visible * self._angles).sum(axis=1),
                count,
                out=heading.copy(),
                where=count > 0,
            )
            angles.append(heading)
        near, mid, aim, far = angles

        # Lengths of the white speed bar and the two signed steering and
        # yaw bars. Their scales include the downsampling to 96 pixels.
        speed = obs[:, 84:94, 13, 0].sum(axis=1) / (255 * 0.048)
        panel = obs[:, 88].astype(np.float64) / 255
        steer = (panel[:, 48:60, 1].sum(1) - panel[:, 30:48, 1].sum(1)) / 24
        yaw = (panel[:, 72:84, 0].sum(1) - panel[:, 60:72, 0].sum(1)) / 1.92
        turn = (
            1.164 * aim
            - 0.209 * mid
            + 0.009 * near
            - 0.0267 * yaw
            - 0.3542 * steer
        )
        bend = (
            np.maximum(abs(mid), 1.292 * abs(far - mid))
            - 0.766 * abs(aim - near)
            + 0.03263 * abs(yaw)
            + 0.2467 * abs(near)
        )
        target = np.minimum(
            127.7, 32.8 + 124.45 / (1 + 4.298 * np.maximum(0, bend))
        )
        error = 0.0667 * (target - speed)
        gas = np.clip(error - 0.082, 0, 1) / (1 + 0.079 * yaw**2)
        brake = 0.57 * np.clip(-error - 0.2476, 0, 1)
        return np.column_stack((turn.clip(-1, 1), gas, brake)).astype(
            np.float32
        )

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if not terminated:
            return "timeout"
        return "off_track" if reward == -100 else "finished"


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
