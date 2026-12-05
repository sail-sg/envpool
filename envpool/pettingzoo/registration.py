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
"""Register the pinned PettingZoo catalog and its original namespaced IDs."""

from envpool.registration import register

from .catalog import TASKS

for alias, task_id in TASKS.items():
    register(
        task_id=task_id,
        aliases=(alias,),
        import_path="envpool.pettingzoo",
        spec_cls="PettingZooEnvSpec",
        dm_cls="PettingZooDMEnvPool",
        gymnasium_cls="PettingZooGymnasiumEnvPool",
        task=alias,
    )
