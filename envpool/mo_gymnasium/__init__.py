# Copyright 2026 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native MO-Gymnasium environments."""

from typing import Any

import gymnasium as gym

from envpool.python.api import py_env
from envpool.python.env_spec import EnvSpecMixin
from envpool.python.glfw_context import preload_windows_gl_dlls

from .catalog import TASKS

# Bazel family tests can load these extensions before envpool/__init__.py.
preload_windows_gl_dlls(strict=True)

import envpool.mo_gymnasium.mo_gymnasium_envpool as _native
from envpool.mujoco.mujoco_gym_envpool import (
    _MOReacherEnvPool,
    _MOReacherEnvSpec,
)

MOReacherEnvSpec, MOReacherDMEnvPool, MOReacherGymnasiumEnvPool = py_env(
    _MOReacherEnvSpec, _MOReacherEnvPool
)

for _prefix in {pool for pool, _ in TASKS.values() if "-" not in pool} - {
    "MOReacher"
}:
    for _cls in py_env(
        getattr(_native, f"_{_prefix}EnvSpec"),
        getattr(_native, f"_{_prefix}EnvPool"),
    ):
        globals()[_cls.__name__] = _cls


def _bottle_space(self: Any) -> gym.spaces.Dict:
    # The oracle declares MultiBinary but returns counts when bottles pile up.
    space = EnvSpecMixin.observation_space.__get__(self)
    space["bottles_dropped"] = gym.spaces.MultiBinary(self.config.size - 2)
    return space


globals()["BreakableBottlesEnvSpec"].observation_space = property(_bottle_space)
