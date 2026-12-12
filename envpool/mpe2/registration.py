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
"""Register all scenarios from the pinned MPE2 source package."""

from envpool.registration import register

from .mpe2_envpool import TASKS

_PREVIOUS = {
    "simple_formation": 1,
    "simple_line": 1,
    "simple_spread": 3,
    "simple_tag": 3,
}


def _register(task: str, task_id: str, *aliases: str) -> None:
    register(
        task_id=task_id,
        aliases=aliases,
        import_path="envpool.mpe2",
        spec_cls="MPE2EnvSpec",
        dm_cls="MPE2DMEnvPool",
        gymnasium_cls="MPE2GymnasiumEnvPool",
        task=task,
        max_episode_steps=25,
    )


for name, task_id, alias in TASKS:
    title, version = task_id.rsplit("-v", 1)
    previous = _PREVIOUS.get(name)
    _register(
        task_id if previous else name, task_id, alias, f"mpe/{name}-v{version}"
    )
    if previous:
        _register(name, f"{title}-v{previous}", f"mpe2/{name}_v{previous}")
