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
"""Shared GL bootstrap for the pinned dm_control render oracle."""

import platform
from functools import cache
from typing import Any

import mujoco
from dm_control import _render
from dm_control._render import base as dm_control_render_base
from dm_control._render import executor as dm_control_render_executor

from envpool.mujoco.render_oracle import configure_macos_mujoco_renderer


def activate_oracle_context(official: Any) -> None:
    """Restore GL state after another renderer ran on the same thread."""
    # DMC caches the current context in Python, but EnvPool's C++ renderer can
    # unbind it (CGL/WGL) or replace its framebuffer. Use DMC's executor so this
    # also respects EGL's dedicated rendering thread.
    gl = official.physics.contexts.gl
    with gl.make_current() as context:
        context.call(gl._platform_make_current)
        context.call(
            mujoco.mjr_setBuffer,
            mujoco.mjtFramebuffer.mjFB_OFFSCREEN,
            official.physics.contexts.mujoco.ptr,
        )


@cache
def configure_macos_dm_control_renderer() -> None:
    """Run the shared CGL context on dm_control's render executor."""
    if platform.system() != "Darwin":
        return

    configure_macos_mujoco_renderer()

    class _CglContext(dm_control_render_base.ContextBase):
        def __init__(self, max_width: int, max_height: int):
            super().__init__(
                max_width,
                max_height,
                dm_control_render_executor.PassthroughRenderExecutor,
            )

        def _platform_init(self, max_width: int, max_height: int) -> None:
            self._context = mujoco.GLContext(max_width, max_height)

        def _platform_make_current(self) -> None:
            self._context.make_current()

        def _platform_free(self) -> None:
            self._context.free()

    _render.Renderer = _CglContext
    _render.BACKEND = "cgl"
    _render.USING_GPU = True
