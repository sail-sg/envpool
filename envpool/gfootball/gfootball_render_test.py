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
"""Render API tests for EnvPool gfootball."""

from contextlib import closing

from absl.testing import absltest

import envpool.gfootball.registration  # noqa: F401
from envpool.registration import make_gymnasium


class _GfootballRenderTest(absltest.TestCase):
    def test_render_unsupported(self) -> None:
        for mode in ("rgb_array", "human"):
            with closing(
                make_gymnasium(
                    "gfootball/academy_empty_goal_close-v1", render_mode=mode
                )
            ) as pool:
                pool.reset()
                with self.assertRaisesRegex(
                    RuntimeError, "render not implemented"
                ):
                    pool.render()


if __name__ == "__main__":
    absltest.main()
