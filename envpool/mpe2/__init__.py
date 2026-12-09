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
"""Native MPE2 environments with discrete or continuous player actions."""

from envpool.python.api import action_modes, py_env

from .mpe2_envpool import (
    TASKS,
    _MPE2ContinuousEnvPool,
    _MPE2ContinuousEnvSpec,
    _MPE2DiscreteEnvPool,
    _MPE2DiscreteEnvSpec,
)

MPE2EnvSpec, MPE2DMEnvPool, MPE2GymnasiumEnvPool = action_modes(
    "continuous_actions",
    {
        False: py_env(_MPE2DiscreteEnvSpec, _MPE2DiscreteEnvPool),
        True: py_env(_MPE2ContinuousEnvSpec, _MPE2ContinuousEnvPool),
    },
)

__all__ = ["TASKS", "MPE2EnvSpec", "MPE2DMEnvPool", "MPE2GymnasiumEnvPool"]
