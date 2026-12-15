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
    # Columns drive the hip and knee of leg 1, then the hip and knee of leg 2.
    # The first fourteen sensors are in public observation order.
    _gains = np.array([
        # Operating point
        [1.5206, -1.73645, -0.33935, -2.58735],
        # Torso pitch, angular speed, forward speed, upward speed
        [3.863, -0.839, -0.33, 4.337],
        [18.35, -5.135, 1.865, -2.38],
        [-0.551, 1.995, 1.168, 1.921],
        [-1.422, -6.441, 2.511, -4.722],
        # Leg 1 hip, hip speed, knee, knee speed, contact
        [-1.817, 0.386, 0.379, 0.707],
        [-0.2, -0.209, -0.1445, 0.183],
        [0.169, -1.65, 0.434, -0.71],
        [0.1715, -0.41, -0.2535, 0.244],
        [-0.68208, -0.31922, -0.104, -0.002],
        # Leg 2 in the same order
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

    def _drive(self, obs: np.ndarray) -> np.ndarray:
        # Vertical projections approximate cos(0.15 * beam index). Distances
        # are fractions of the maximum range. Low depths mean high ground.
        down = (1, 0.989, 0.955, 0.9, 0.825, 0.73, 0.622, 0.498, 0.362)
        depth = obs[:, 14:23] * down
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
        return (signals @ self._gains).clip(-1, 1)

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Drive each joint up to its maximum useful torque on mild terrain."""
        return (self._drive(obs) * self._torque).astype(np.float32)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if not terminated:
            return "timeout"
        return "fell" if reward == -100 else "finished"


class BipedalWalkerHardcore(BipedalWalker):
    """Adjust the joint feedback to lift, brace and land at changes in slope."""

    task = "BipedalWalkerHardcore-v3"
    # The columns control the same motors as in BipedalWalker. From
    # "Bracing" onward, each gait adjustment has ten rows in pose order.
    # The corresponding weight in _adjustments scales the entire block.
    _gains = np.array([
        # Operating point and 14 public sensors
        [2.55437, -2.96967, -0.64859, -2.79554],
        [0.529, -0.053, 1.52, 4.695],
        [5.3, -2.37, 12.59, 13.66],
        [-1.9, 3.854, -0.541, -0.862],
        [-0.396, -5.217, 1.23, -8.838],
        [-1.60805, -0.03293, -0.5539, 2.17932],
        [0.325, -0.694, -0.07, 0.935],
        [-1.1163, -0.98098, -0.0954, -0.10948],
        [-0.046, -0.443, 0.018, 0.404],
        [-0.111, -0.425, 0.474, -0.538],
        [2.45695, -1.53393, 0.0841, 1.05532],
        [0.736, -0.152, -0.222, 0.238],
        [0.0567, 0.73402, -0.3734, -1.73148],
        [0.07, 0.047, -0.102, -0.104],
        [-0.244, -0.038, 0.005, -0.165],
        # Flight, bracing, stride, reach and knee flexion
        [-0.104, 0.065, 0.016, -0.022],
        [0.118, 0.064, 0.323, 0.146],
        [0.284, 0.013, 0.209, 0.166],
        [-0.911, 0.002, -0.301, 0.056],
        [0.748, -0.554, -0.311, -0.207],
        [0.211, 0.068, -0.096, 0.434],
        [0.38, 0.151, -0.238, 0.195],
        # Clearance, steps, distant rises, drop, pit and low clearance
        [-0.048, 0.58, 0.125, -0.659],
        [-0.625, -0.046, -0.253, -0.174],
        [0.435, -0.903, 0.123, 0.567],
        [-0.473, -0.058, 0.129, 0.45],
        [-0.746, 0.392, -0.155, 0.048],
        [0.013, 0.081, 0.132, 0.117],
        [0.011, -0.599, -0.024, -0.51],
        [0.648, -0.634, -0.226, 0.147],
        [0.256, 0.017, -1.208, 0.096],
        # Depth change between successive rays
        [0.153, -0.139, -0.194, -0.76],
        [-0.427, 0.065, -0.14, -0.574],
        [-0.941, 0.175, -0.138, -0.606],
        [-0.208, -0.243, -0.264, -0.492],
        [0.067, -0.361, -0.12, -0.537],
        [-0.008, -0.188, -0.107, -0.405],
        [-0.072, -0.166, -0.068, -0.168],
        # Anticipated foot placement
        [0.153, 0.052, 0.129, -0.176],
        [-0.024, -0.08, 0.213, -0.065],
        # Bracing
        [-0.458, 0.298, 0.129, -1.081],
        [-2.057, -0.401, 0.074, -1.116],
        [1.703, 0.505, -0.734, -0.115],
        [0.626, -0.285, 0.02, 0.523],
        [-1.104, 0.453, 0.939, -1.063],
        [-0.717, -0.012, -0.716, -0.34],
        [-2.713, 0.859, 0.242, 0.204],
        [0.137, 0.064, -0.412, -0.117],
        [-0.818, -0.332, 0.431, 0.588],
        [-1.042, 0.932, -0.611, -1.067],
        # Reaching
        [0.452, -0.727, -0.25, -0.142],
        [-0.226, -0.178, -0.458, 0.64],
        [-0.345, 2.573, -0.819, 0.753],
        [-0.979, -0.352, 0.762, -0.067],
        [-0.064, 0.681, -0.699, 0.61],
        [-0.091, -0.499, 0.238, -0.112],
        [0.718, -0.558, -0.022, 0.128],
        [0.647, -0.01, 0.274, -0.246],
        [-0.057, 0.349, -0.363, -0.417],
        [0.342, -1.104, 0.242, -0.077],
        # Airborne
        [0.553, -0.234, 0.065, -0.052],
        [0.067, -0.013, -0.033, 0.431],
        [-0.486, 0.338, -0.796, -0.008],
        [0.191, -0.136, -0.472, 0.549],
        [-0.15, 0.454, -0.519, 0.455],
        [1.238, -0.44, -0.373, 0.213],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1.123, -0.053, 0.07, 1.241],
        [0.422, 0.006, -0.71, 0.226],
        # Ground clearance
        [-1.239, 1.061, 0.638, -0.267],
        [1.989, -0.346, -0.061, -0.005],
        [-1.607, 0.139, -0.679, 0.698],
        [-0.333, -0.485, -0.102, -0.835],
        [1.245, 0.245, -0.214, 0.698],
        [-1.027, -0.287, -0.422, -0.014],
        [-0.41, 0.002, 0.034, 0.023],
        [0.458, -0.187, -0.058, 0.098],
        [0.581, 0.112, 0.562, 0.367],
        [0.562, -0.951, 0.483, 0.67],
        # Climbing
        [-1.487, -1.194, 0.362, -0.254],
        [2.713, -0.247, -0.955, -0.605],
        [0.965, 1.369, -0.456, 1.12],
        [-0.826, -1.165, 0.59, -0.278],
        [-1.822, 1.359, 0.972, -0.15],
        [-0.938, -0.027, -0.372, -0.402],
        [-0.38, 0.239, -0.118, -0.058],
        [0.576, -0.09, 0.09, 0.034],
        [0.605, 0.474, 0.016, -0.85],
        [0.27, 0.467, -0.489, 0.059],
        # Approaching a ledge
        [-1.842, 0.391, -0.137, -0.16],
        [-0.673, -0.12, 0.366, -0.059],
        [0.932, -0.147, 0.352, 0.884],
        [-0.362, 0.303, 0.152, 0.367],
        [-0.172, 0.212, 0.164, 0.434],
        [0.043, -0.325, 0.046, -0.157],
        [-0.579, 0.422, -0.023, -0.178],
        [0.093, 0.01, -0.225, -0.071],
        [0.061, 0.117, -0.904, -0.952],
        [0.398, -0.339, 0.667, 0.255],
        # Landing
        [-1.077, -0.288, 0.173, -0.348],
        [1.849, -1.18, 0.138, -0.121],
        [-1.683, 0.841, -0.552, 0.494],
        [0.18, -0.188, -0.446, -0.627],
        [1.126, -0.769, -0.634, -0.642],
        [-0.755, -0.055, 0.436, -0.337],
        [-0.044, 0.067, 0.047, 0.091],
        [-0.29, 0.034, 0.138, 0.106],
        [0.883, 0.086, 0.236, -0.529],
        [0.664, -0.079, 0.315, 0.497],
        # Swing of leg 1
        [-0.387, 0.002, -0.174, 0.234],
        [-0.01, -0.172, -0.054, -0.231],
        [-0.097, -0.44, 0.271, 0.036],
        [-0.113, -0.171, 0.004, -0.108],
        [0.34, 0.209, -0.005, -0.502],
        [-0.435, -0.071, 0.004, 0.094],
        [-0.047, 0.043, 0.1, -0.21],
        [0.035, -0.012, -0.132, 0.142],
        [0.051, 0.123, -0.053, -0.322],
        [-0.222, 0.051, -0.183, -0.226],
        # Swing of leg 2
        [-0.278, -0.08, 0.077, 0.047],
        [-0.068, 0.034, -0.188, -0.07],
        [0.327, -0.115, -0.042, -0.039],
        [0.008, -0.116, 0.148, -0.055],
        [-0.004, -0.043, -0.128, -0.371],
        [-0.234, -0.223, -0.059, 0.011],
        [-0.021, -0.039, -0.026, 0.037],
        [0.056, -0.018, -0.063, -0.035],
        [-0.175, 0.302, 0.074, 0.047],
        [0.434, 0.088, -0.701, 0.087],
        # Loaded thighs and knees
        [-0.613, 0.74, -0.325, 0.621],
        [1.183, 0.04, -0.034, 1.196],
        [-0.174, 0.297, 0.038, 0.862],
        [0.179, 0.026, 0.352, 1.208],
    ])

    @staticmethod
    def _adjustments(obs: np.ndarray, depth: np.ndarray) -> np.ndarray:
        tilt, spin, vx, vy = obs[:, :4].T
        hip, hip_rate, knee, knee_rate, contact = (
            obs[:, 4:14].reshape(-1, 2, 5).transpose(2, 0, 1)
        )
        # Estimate whole-body balance from the torso and both swinging legs.
        # Undo the public velocity scales to predict tilt 142 ms ahead.
        pitch = tilt + 0.21 * hip.sum(1) + 0.06 * knee.sum(1)
        rate = 25 * spin + 0.84 * hip_rate.sum(1) + 0.36 * knee_rate.sum(1)
        brace = np.clip(4 * (0.507 - pitch - 0.142 * rate), 0, 1)
        # Equal-length leg segments put the foot halfway between their
        # angles. Knees are observed with a +1 offset. Hip offsets are ±.05.
        foot = tilt[:, None] + hip + 0.5 * knee - [0.55, 0.45]
        stride = np.clip(1.7 * (foot[:, 0] - foot[:, 1] - 0.2), -1, 1)
        reach = np.clip(2 * foot, -1, 1)
        tuck = np.clip(3 * (-0.32 - knee), 0, 1)
        air = (1 - contact[:, 0]) * (1 - contact[:, 1])

        # Where will each foot be pointing in another 82 ms?
        foot_speed = 25 * spin[:, None] + 4 * hip_rate + 3 * knee_rate
        placement = foot + 0.082 * foot_speed - [0.168, -0.296]
        landing = np.clip(2 * placement, -1, 1)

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
            vx - 0.57,
            5 * spin,
        ))
        weights = np.column_stack((
            brace,
            reach[:, 0],
            air,
            clearance,
            low,
            steps[:, 1:].sum(1),
            drop,
            landing,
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
            landing,
            response.reshape(len(obs), -1),
        ))

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Ease the torque as a joint approaches its commanded speed."""
        obs = obs.astype(np.float64)
        command = self._drive(obs)
        # The joint rates in the observation are already in units of the
        # nominal motor speed. Keep full torque for a change of direction.
        speed = obs[:, [5, 7, 10, 12]] * np.sign(command)
        coast = np.clip(7 * (speed - 0.753), 0, 1)
        return (command * (1 - coast * [0.689, 0.461, 0.797, 0.561])).astype(
            np.float32
        )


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
