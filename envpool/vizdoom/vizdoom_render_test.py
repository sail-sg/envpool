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
"""Render tests for VizDoom environments."""

import gc
import tempfile
from contextlib import chdir, closing

import numpy as np
from absl.testing import absltest

import envpool.vizdoom.registration as reg
from envpool.python.render_test_utils import render_array, zero_action
from envpool.registration import make_gym

_TASK_IDS = tuple(
    sorted(
        f"{''.join(piece.capitalize() for piece in game.split('_'))}-v1"
        for game in reg._vizdoom_game_list()
    )
)
_RENDER_STEPS = 3


class VizdoomRenderTest(absltest.TestCase):
    """Render regression tests for VizDoom environments."""

    def _expected_frame(self, obs: np.ndarray) -> np.ndarray:
        if obs.shape[0] == 1:
            gray = obs[0]
            return np.repeat(gray[:, :, np.newaxis], 3, axis=2)
        return obs.transpose(1, 2, 0)

    def test_render_matches_screen_buffer_for_multiple_steps(
        self,
    ) -> None:
        """All bundled scenarios should render their current screen buffer."""
        for task_id in _TASK_IDS:
            with (
                self.subTest(task_id=task_id),
                tempfile.TemporaryDirectory() as directory,
                chdir(directory),
            ):
                with closing(
                    make_gym(
                        task_id,
                        render_mode="rgb_array",
                        render_width=320,
                        render_height=240,
                        use_combined_action=True,
                        stack_num=1,
                        img_width=320,
                        img_height=240,
                    )
                ) as env:
                    obs, _ = env.reset()
                    for step_idx in range(_RENDER_STEPS):
                        if step_idx:
                            obs = env.step(zero_action(env.action_space, 1))[0]
                        frame = render_array(env)
                        self.assertEqual(frame.shape, (1, 240, 320, 3))
                        self.assertEqual(frame.dtype, np.uint8)
                        np.testing.assert_array_equal(
                            frame[0], self._expected_frame(obs[0])
                        )
                        np.testing.assert_array_equal(frame, render_array(env))
                del env
                gc.collect()


if __name__ == "__main__":
    absltest.main()
