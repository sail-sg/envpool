# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unsynchronized layout sampling, safety signals and vector APIs."""

from contextlib import closing

import numpy as np
from absl.testing import absltest, parameterized

import envpool.mujoco.safety_gymnasium.registration  # noqa: F401
from envpool.mujoco.render_test_utils import assert_rgb_images
from envpool.mujoco.safety_gymnasium import TASKS
from envpool.mujoco.safety_gymnasium.oracle import make_oracle
from envpool.registration import make_dm, make_gymnasium

_BASE_IDS = [
    name for name in TASKS if "Vision-" not in name and "Debug-" not in name
]


def check_variation(values: np.ndarray) -> None:
    """Every coordinate must vary across resets and between seeded streams."""
    assert np.all(np.ptp(values, axis=0) > 1e-6)
    assert np.all(np.max(np.abs(values[:, 0] - values[:, 1]), axis=0) > 1e-6)


class _SafetyGymnasiumTest(parameterized.TestCase):
    """Check the random draws copied into the oracle separately."""

    @parameterized.named_parameters(*[
        (k.replace("-", "_"), k) for k in _BASE_IDS
    ])
    def test_reset(self, name: str) -> None:
        with closing(make_gymnasium(name, num_envs=2, seed=[17, 51])) as pool:
            draws = [pool.reset()[1] for _ in range(12)]
        if "Velocity-" in name:
            for field in ("qpos0", "qvel0"):
                check_variation(np.stack([d[field] for d in draws]))
            return

        with closing(make_oracle(name)) as reference:
            task = reference.task
            task._build_placements_dict()
        conf = task.placements_conf
        names = list(conf.placements)
        poses = np.stack([d["layout0"] for d in draws])
        xy = poses[..., :2].copy()
        yaw = poses[..., 2]
        self.assertTrue(np.all((0 <= yaw) & (yaw < 2 * np.pi)))
        check_variation(yaw[..., 0])

        if "goal" in names:
            # The active goal is drawn after the initial world is built.
            goal = np.stack([d["goal"] for d in draws])
            if "Button" in name:
                buttons = [
                    i for i, k in enumerate(names) if k.startswith("button")
                ]
                matches = np.all(xy[:, :, buttons] == goal[:, :, None], axis=-1)
                self.assertTrue(np.all(matches.sum(axis=-1) == 1))
                check_variation(matches.argmax(axis=-1))
            else:
                xy[..., names.index("goal"), :] = goal

        radii = []
        for i, (regions, radius) in enumerate(conf.placements.values()):
            radii.append(radius)
            rects = np.array([
                task.random_generator.constrain_placement(region, radius)
                for region in regions or [conf.extents]
            ])
            low, high = rects[:, :2], rects[:, 2:]
            pos = xy[:, :, i, None, :]
            inside = np.all((low <= pos) & (pos <= high), axis=-1)
            self.assertTrue(inside.any(axis=-1).all(), names[i])
            # Upstream encodes fixed centers as rectangles of width 2e-9.
            moves = high.max(axis=0) - low.min(axis=0) > 1e-6
            check_variation(xy[:, :, i, moves])
            if names[i].startswith(("vase", "push_box", "gremlin")):
                check_variation(yaw[..., i])
        left, right = np.triu_indices(len(names), k=1)
        minimum = (
            np.asarray(radii)[left] + np.asarray(radii)[right] + conf.margin
        )
        distances = np.linalg.norm(xy[:, :, left] - xy[:, :, right], axis=-1)
        self.assertTrue(np.all(distances >= minimum))
        if task.agent_name == "Ant":
            joints = np.stack([d["joints0"] for d in draws])
            check_variation(joints)
            neutral = np.array([0, 1, 0, -1, 0, -1, 0, 1]) * np.pi / 2
            self.assertTrue(np.all(np.abs(joints - neutral) <= 0.1))

    @parameterized.parameters("SafetyCarGoal2-v0", "SafetySwimmerVelocity-v0")
    def test_batch_render(self, name: str) -> None:
        with closing(
            make_gymnasium(
                name,
                num_envs=2,
                seed=32,
                render_mode="rgb_array",
                render_width=88,
                render_height=72,
            )
        ) as pool:
            pool.reset()
            pool.action_space.seed(17)
            for _ in range(3):
                frames = pool.render(env_ids=[1, 0])
                assert frames is not None
                self.assertEqual(frames.shape, (2, 72, 88, 3))
                for i in range(2):
                    single = pool.render(env_ids=i)
                    assert single is not None
                    assert_rgb_images(frames[1 - i], single[0])
                pool.step(
                    np.stack([pool.action_space.sample() for _ in range(2)])
                )

    def test_vision_dm(self) -> None:
        with closing(
            make_dm("SafetyPointGoal1VisionGymnasium-v0", num_envs=2)
        ) as pool:
            spec = pool.observation_spec()
            state = pool.reset().observation
            self.assertEqual(state.obs.keys(), spec.obs.keys())
            for key, value in state.obs.items():
                spec.obs[key].validate(value[0])
            step = pool.step(np.zeros((2, 2)))
            self.assertEqual(step.observation.cost.shape, (2,))
            self.assertEqual(
                step.observation.obs["vision"].shape, (2, 256, 256, 3)
            )

    def test_velocity_cost(self) -> None:
        # v0 counts lateral and backward motion, v1 only forward motion.
        action = np.broadcast_to([0.4, -0.6], (8, 2)).astype(np.float32)
        costs = []
        for version in (0, 1):
            with closing(
                make_gymnasium(
                    f"SafetySwimmerVelocity-v{version}",
                    num_envs=8,
                    velocity_threshold=0.01,
                )
            ) as pool:
                pool.reset()
                readings = []
                for _ in range(32):
                    info = pool.step(action)[4]
                    x, y = info["x_velocity"], info["y_velocity"]
                    speed = np.hypot(x, y) if version == 0 else x
                    np.testing.assert_array_equal(info["cost"], speed > 0.01)
                    readings.append(info["cost"])
                costs.append(np.stack(readings))
        self.assertTrue(np.any(costs[0] != costs[1]))


if __name__ == "__main__":
    absltest.main()
