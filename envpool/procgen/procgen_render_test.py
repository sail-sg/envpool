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
"""Render tests for Procgen environments."""

from contextlib import closing

import numpy as np
from absl.testing import absltest

import envpool.procgen.registration  # noqa: F401
from envpool.python.seed_test_utils import registered_task_ids
from envpool.registration import make_gymnasium


class _ProcgenRenderTest(absltest.TestCase):
    def test_render_matches_obs(self) -> None:
        """Select both individual and reversed slots from the channel-last buffer."""
        for task in registered_task_ids("envpool.procgen"):
            with (
                self.subTest(task=task),
                closing(
                    make_gymnasium(
                        task,
                        num_envs=2,
                        render_mode="rgb_array",
                        channel_first=False,
                    )
                ) as env,
            ):
                obs, _ = env.reset()
                for step in range(3):
                    if step:
                        obs = env.step(np.array([7, 8], dtype=np.int32))[0]
                    self.assertEqual(obs.shape, (2, 64, 64, 3))
                    self.assertEqual(obs.dtype, np.uint8)
                    np.testing.assert_array_equal(
                        env.render([1, 0]), obs[::-1], strict=True
                    )
                    np.testing.assert_array_equal(
                        env.render(), obs[:1], strict=True
                    )
                    np.testing.assert_array_equal(
                        env.render(1), obs[1:], strict=True
                    )


if __name__ == "__main__":
    absltest.main()
