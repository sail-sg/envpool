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

"""Native multiplayer tasks from JaxMARL."""

import envpool.jaxmarl.jaxmarl_envpool as native

from envpool.python.api import action_modes, py_env

SwitchEnvSpec, SwitchDMEnvPool, SwitchGymnasiumEnvPool = py_env(
    native._SwitchEnvSpec, native._SwitchEnvPool
)
CoinsEnvSpec, CoinsDMEnvPool, CoinsGymnasiumEnvPool = py_env(
    native._CoinsEnvSpec, native._CoinsEnvPool
)
OvercookedEnvSpec, OvercookedDMEnvPool, OvercookedGymnasiumEnvPool = py_env(
    native._OvercookedEnvSpec, native._OvercookedEnvPool
)
OvercookedV2EnvSpec, OvercookedV2DMEnvPool, OvercookedV2GymnasiumEnvPool = (
    py_env(native._OvercookedV2EnvSpec, native._OvercookedV2EnvPool)
)
StormEnvSpec, StormDMEnvPool, StormGymnasiumEnvPool = py_env(
    native._StormEnvSpec, native._StormEnvPool
)
StormPairEnvSpec, StormPairDMEnvPool, StormPairGymnasiumEnvPool = py_env(
    native._StormPairEnvSpec, native._StormPairEnvPool
)
StormMatrixEnvSpec, StormMatrixDMEnvPool, StormMatrixGymnasiumEnvPool = py_env(
    native._StormMatrixEnvSpec, native._StormMatrixEnvPool
)


SmaxEnvSpec, SmaxDMEnvPool, SmaxGymnasiumEnvPool = action_modes(
    "action_type",
    {
        "discrete": py_env(native._SmaxEnvSpec, native._SmaxEnvPool),
        "continuous": py_env(
            native._ContinuousSmaxEnvSpec, native._ContinuousSmaxEnvPool
        ),
    },
)
NavEnvSpec, NavDMEnvPool, NavGymnasiumEnvPool = action_modes(
    "act_type",
    {
        "Continuous": py_env(native._NavEnvSpec, native._NavEnvPool),
        "Discrete": py_env(
            native._DiscreteNavEnvSpec, native._DiscreteNavEnvPool
        ),
    },
)
