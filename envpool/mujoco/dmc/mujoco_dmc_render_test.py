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
"""Compare dm_control frames and batched native camera selection."""

from contextlib import closing

import numpy as np
from absl.testing import absltest, parameterized

from envpool.mujoco.oracle import configure_mujoco_package_shared_lib
from envpool.mujoco.render_oracle import configure_linux_mujoco_gl
from envpool.mujoco.render_test_utils import assert_rgb_images
from envpool.python.glfw_context import preload_windows_gl_dlls

configure_mujoco_package_shared_lib(include_linux=True)
preload_windows_gl_dlls(strict=True)
configure_linux_mujoco_gl()

from envpool.mujoco.dmc.oracle import load_oracle, reset_oracle
from envpool.mujoco.dmc.registration import dmc_mujoco_envs, task_id
from envpool.mujoco.dmc.render_oracle import (
    activate_oracle_context,
    configure_macos_dm_control_renderer,
)
from envpool.registration import make_dm, make_gymnasium

configure_macos_dm_control_renderer()

_RENDER = dict(render_mode="rgb_array", render_width=96, render_height=72)


class _MujocoDmcRenderTest(parameterized.TestCase):
    def test_swimmer_skybox_covers_pixel_view(self) -> None:
        with closing(
            make_gymnasium(
                "SwimmerSwimmer15-v1",
                seed=0,
                from_pixels=True,
                render_width=80,
                render_height=64,
            )
        ) as env:
            pixels, _ = env.reset()
            # The skybox and lit scene fill the view. A shared GL backend
            # can expose the black clear color in both native and oracle RGB.
            self.assertTrue(pixels.any(axis=1).all(), "hole in Swimmer view")

    def test_rgb_array_render_is_batch_consistent(self) -> None:
        with closing(
            make_gymnasium("WalkerWalk-v1", num_envs=2, seed=0, **_RENDER)
        ) as env:
            env.reset()
            for step in range(3):
                if step:
                    env.step(np.zeros((2, *env.action_space.shape)))
                frames = env.render([1, 0])
                assert frames is not None
                self.assertEqual(frames.shape, (2, 72, 96, 3))
                self.assertGreater(
                    np.abs(frames[0].astype(np.int16) - frames[1]).mean(), 1
                )
                assert_rgb_images(frames[1:], env.render())
                assert_rgb_images(frames[:1], env.render(1))

    @parameterized.named_parameters(
        (f"{d}_{t}", d, t) for d, t, _ in dmc_mujoco_envs
    )
    def test_render_matches_official(self, domain: str, task: str) -> None:
        name = task_id(domain, task)
        with (
            closing(make_dm(name, seed=0, **_RENDER)) as env,
            closing(load_oracle(domain, task)) as oracle,
        ):
            spec = oracle.action_spec()
            for step in range(4):
                if step in (0, 3):
                    reset_oracle(oracle, env.reset(), domain, task)
                else:
                    action = np.full(spec.shape, (step - 1) * 0.2)
                    oracle.step(action)
                    env.step(action[None])
                # The close camera makes stale terrain and visible range
                # sensor rays easy to distinguish after regeneration.
                camera = 2 if task == "escape" and step == 3 else -1
                frames = env.render(camera_id=camera)
                assert frames is not None
                self.assertEqual(frames.shape, (1, 72, 96, 3))
                self.assertGreater(int(frames.max()), int(frames.min()))
                activate_oracle_context(oracle)
                expected = oracle.physics.render(
                    height=72, width=96, camera_id=camera
                )
                assert_rgb_images(frames[0], expected, f"{name}, step {step}")


if __name__ == "__main__":
    absltest.main()
