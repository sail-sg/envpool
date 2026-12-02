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
"""Render tests for Box2D environments."""

import gymnasium as gym
import numpy as np
from absl.testing import absltest, parameterized

import envpool.box2d.registration  # noqa: F401
from envpool.box2d.oracle import prepare_box2d_import
from envpool.python.render_test_utils import (
    check_render_batch,
    render_array,
    zero_action,
)
from envpool.registration import make_gym

_RENDER_STEPS = 3
_TASK_IDS = (
    "CarRacing-v2",
    "CarRacing-v3",
    "BipedalWalker-v3",
    "BipedalWalkerHardcore-v3",
    "LunarLander-v2",
    "LunarLander-v3",
    "LunarLanderContinuous-v2",
    "LunarLanderContinuous-v3",
)

prepare_box2d_import()


class Box2DRenderTest(parameterized.TestCase):
    """Render regression tests for Box2D environments."""

    @parameterized.parameters(
        "CarRacing-v3", "BipedalWalker-v3", "LunarLander-v3"
    )
    def test_batched_render(self, task_id: str) -> None:
        """Each slot must match its frame in the batch."""
        env = make_gym(
            task_id,
            num_envs=2,
            render_mode="rgb_array",
            render_width=64,
            render_height=48,
        )
        try:
            check_render_batch(env, 48, 64)
        finally:
            env.close()

    def test_render_succeeds_for_multiple_steps_for_all_tasks(self) -> None:
        """Every Box2D task should render repeatedly across several steps."""
        for task_id in _TASK_IDS:
            with self.subTest(task_id=task_id):
                env = make_gym(
                    task_id,
                    num_envs=1,
                    seed=0,
                    render_mode="rgb_array",
                )
                try:
                    env.reset()
                    for step_idx in range(_RENDER_STEPS):
                        frame = render_array(env)[0]
                        frame_again = render_array(env)[0]
                        self.assertEqual(frame.dtype, np.uint8)
                        self.assertEqual(frame.ndim, 3)
                        self.assertEqual(frame.shape[-1], 3)
                        np.testing.assert_array_equal(frame, frame_again)
                        self.assertGreater(
                            int(frame.max()) - int(frame.min()), 0
                        )
                        if step_idx + 1 < _RENDER_STEPS:
                            env.step(zero_action(env.action_space, 1))
                finally:
                    env.close()

    def test_bipedal_walker_render_matches_official_ground_profile(
        self,
    ) -> None:
        """BipedalWalker renders should preserve the official ground profile."""
        for task_id in ("BipedalWalker-v3", "BipedalWalkerHardcore-v3"):
            with self.subTest(task_id=task_id):
                env = make_gym(
                    task_id,
                    num_envs=1,
                    seed=0,
                    render_mode="rgb_array",
                    render_width=600,
                    render_height=400,
                )
                oracle = gym.make(task_id, render_mode="rgb_array")
                try:
                    env.reset()
                    oracle.reset(seed=0)
                    frame = render_array(env)[0].astype(np.int16)
                    expected = np.asarray(oracle.render(), dtype=np.int16)
                    lower_band = slice(-96, None)
                    diff = np.abs(
                        frame[lower_band] - expected[lower_band]
                    ).mean()
                    agent_crop = np.abs(
                        frame[100:320, :220] - expected[100:320, :220]
                    ).mean()
                    self.assertLess(diff, 40.0)
                    self.assertLess(agent_crop, 15.0)
                finally:
                    env.close()
                    oracle.close()


if __name__ == "__main__":
    absltest.main()
