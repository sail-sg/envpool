# Copyright 2021 Garena Online Private Limited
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
"""EnvPool package for efficient RL environment simulation."""

import sys

from envpool.python.glfw_context import preload_windows_gl_dlls

# Prepend the Mesa userspace stack before loading MuJoCo bindings so Windows
# native WGL code resolves the bundled OpenGL DLLs instead of the system 1.1
# fallback available on GitHub-hosted runners.
preload_windows_gl_dlls()

import envpool.entry  # noqa: F401
from envpool import crafter as craftax
from envpool.python.protocol import (
    DMEnvPool,
    EnvPool,
    EnvSpec,
    GymnasiumEnvPool,
)
from envpool.registration import (
    list_all_envs,
    make,
    make_dm,
    make_gym,
    make_gymnasium,
    make_spec,
    register,
)

# Keep the original Craftax imports on the same bindings and registrations.
sys.modules["envpool.craftax"] = craftax
sys.modules["envpool.craftax.registration"] = craftax.registration
sys.modules["envpool.craftax.craftax_envpool"] = craftax.craftax_envpool

__version__ = "1.2.9"
__all__ = [
    "register",
    "make",
    "make_dm",
    "make_gym",
    "make_gymnasium",
    "make_spec",
    "list_all_envs",
    "EnvSpec",
    "EnvPool",
    "DMEnvPool",
    "GymnasiumEnvPool",
]
