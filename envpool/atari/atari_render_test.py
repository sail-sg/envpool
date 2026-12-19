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
"""Render tests for Atari environments."""

from contextlib import closing
from typing import Any

import numpy as np
from absl.testing import absltest

import envpool.atari.registration as reg
from envpool.python.render_test_utils import (
    check_render_batch,
    render_array,
    zero_action,
)
from envpool.registration import make_dm, make_gym

_TASK_IDS = tuple(
    f"{''.join(piece.capitalize() for piece in game.split('_'))}-v5"
    for game in reg.atari_game_list
)
_RAW_RGB: dict[str, Any] = {
    "render_mode": "rgb_array",
    "gray_scale": False,
    "stack_num": 1,
    "img_height": 210,
    "img_width": 160,
}


class AtariRenderTest(absltest.TestCase):
    """Render regression tests for Atari environments."""

    def test_render_matches_unpooled_observation_for_all_tasks(self) -> None:
        """Compare the two views at 210 lines, including on taller games."""
        for task_id in _TASK_IDS:
            with (
                self.subTest(task_id=task_id),
                closing(
                    make_gym(
                        task_id, frame_skip=1, render_height=210, **_RAW_RGB
                    )
                ) as env,
            ):
                obs, _ = env.reset()
                action = zero_action(env.action_space, 1)
                for step in range(3):
                    if step:
                        obs = env.step(action)[0]
                    frame = render_array(env)
                    self.assertEqual(frame.shape, (1, 210, 160, 3))
                    self.assertEqual(frame.dtype, np.uint8)
                    np.testing.assert_array_equal(
                        frame, obs.transpose(0, 2, 3, 1), strict=True
                    )

    def test_final_screen_and_discount_at_the_time_limit(self) -> None:
        """FIRE for one frame or until game-over on the last allowed step."""
        for continuous, fire in (
            (False, np.array([1], np.int32)),
            (True, np.array([[0, 0, 1]], np.float32)),
        ):
            for skip, game_over in ((1, False), (25_000, True)):
                options: dict[str, Any] = {
                    "seed": 0,
                    "continuous": continuous,
                    "frame_skip": skip,
                    "max_episode_steps": 1,
                }
                with (
                    self.subTest(continuous=continuous, skip=skip),
                    closing(make_dm("Pong-v5", **options)) as dm,
                    closing(make_gym("Pong-v5", **_RAW_RGB, **options)) as gym,
                ):
                    gym.reset()
                    dm.reset()
                    obs, _, terminated, truncated, info = gym.step(fire)
                    ts = dm.step(fire)
                    self.assertEqual(terminated[0], game_over)
                    self.assertTrue(truncated[0])
                    self.assertEqual(info["terminated"][0], game_over)
                    self.assertTrue(ts.last()[0])
                    self.assertEqual(ts.discount[0], float(not game_over))
                    self.assertEqual(ts.observation.terminated[0], game_over)
                    np.testing.assert_array_equal(
                        obs.transpose(0, 2, 3, 1), render_array(gym)
                    )
                    _, _, terminated, truncated, info = gym.step(fire)
                    ts = dm.step(fire)
                    self.assertFalse(terminated[0] or truncated[0])
                    self.assertEqual(info["elapsed_step"][0], 0)
                    self.assertTrue(ts.first()[0])
                    self.assertEqual(ts.discount[0], 1)

    def test_native_render_batch(self) -> None:
        """A batch of Adventure games should keep the native 250 rows."""
        with closing(
            make_gym("Adventure-v5", num_envs=2, render_mode="rgb_array")
        ) as env:
            check_render_batch(env, 250, 160)


if __name__ == "__main__":
    absltest.main()
