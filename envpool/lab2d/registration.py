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
"""Register Lab2D games, Melting Pot substrates and evaluation scenarios."""

from envpool.registration import register

from . import INDEX

for family, games in (
    ("Lab2D", INDEX["levels"]),
    ("MeltingPot", INDEX["substrates"]),
    ("MeltingPot", INDEX["scenarios"]),
):
    for name in games:
        task = f"{family}/{name}"
        register(
            task_id=task,
            import_path="envpool.lab2d",
            spec_cls="Lab2DEnvSpec",
            dm_cls="Lab2DDMEnvPool",
            gymnasium_cls="Lab2DGymnasiumEnvPool",
            task=task,
        )
