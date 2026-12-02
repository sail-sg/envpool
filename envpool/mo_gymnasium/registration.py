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
"""Register MO tasks using the scalar pool and its defaults wherever possible."""

import os

import envpool.box2d.registration  # noqa: F401
import envpool.classic_control.registration  # noqa: F401
import envpool.highway.registration  # noqa: F401
import envpool.mujoco.gym.registration  # noqa: F401
from envpool.registration import (
    asset_base_path,
    package_base_path,
    register,
    registry,
)

from .catalog import TASKS

for task, (pool, config) in TASKS.items():
    if config.get("multi_objective"):
        module, spec, defaults = registry.specs[pool]
        register(
            task_id=task,
            import_path=module,
            spec_cls=spec,
            dm_cls=registry.envpools[pool]["dm"][1],
            gymnasium_cls=registry.envpools[pool]["gymnasium"][1],
            **(defaults | config),
        )
    else:
        if pool == "MOSuperMarioBros":
            rom = "_roms/super-mario-bros-pixel.nes"
            root = asset_base_path("gym_super_mario_bros", rom)
            config = {**config, "rom_path": os.path.join(root, rom)}
        register(
            task_id=task,
            import_path="envpool.mo_gymnasium",
            spec_cls=pool + "EnvSpec",
            dm_cls=pool + "DMEnvPool",
            gymnasium_cls=pool + "GymnasiumEnvPool",
            base_path=package_base_path,
            **config,
        )
