# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Register the public Safety-Gymnasium IDs and their five-result aliases."""

from envpool.registration import asset_base_path, package_base_path, register

from . import TASKS

_gym_assets = asset_base_path("envpool_assets", "mujoco/assets_gym")

for task, (prefix, config) in TASKS.items():
    register(
        task_id=task,
        aliases=(task.replace("-", "Gymnasium-"),),
        import_path="envpool.mujoco.safety_gymnasium",
        spec_cls=f"{prefix}EnvSpec",
        dm_cls=f"{prefix}DMEnvPool",
        gymnasium_cls=f"{prefix}GymnasiumEnvPool",
        base_path=_gym_assets if "Velocity-" in task else package_base_path,
        **config,
    )
