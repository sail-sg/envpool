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

from typing import Any

import envpool.jaxmarl.jaxmarl_envpool as native

from envpool.mpe2 import MPE2DMEnvPool, MPE2EnvSpec, MPE2GymnasiumEnvPool
from envpool.python.api import py_env

__all__ = ["MPE2DMEnvPool", "MPE2EnvSpec", "MPE2GymnasiumEnvPool"]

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


def _action_modes(field: str, **modes: Any) -> tuple[Any, Any, Any]:
    """Select the native action dtype with the upstream configuration key."""

    class Spec:
        gen_config = next(iter(modes.values()))[0].gen_config

        def __new__(cls, config: Any) -> Any:
            mode = getattr(config, field)
            if mode not in modes:
                raise ValueError(f"{field} must be one of {tuple(modes)}")
            return modes[mode][0](config)

    def dm(spec: Any) -> Any:
        return modes[getattr(spec.config, field)][1](spec)

    def gymnasium(spec: Any) -> Any:
        return modes[getattr(spec.config, field)][2](spec)

    return Spec, dm, gymnasium


SmaxEnvSpec, SmaxDMEnvPool, SmaxGymnasiumEnvPool = _action_modes(
    "action_type",
    discrete=py_env(native._SmaxEnvSpec, native._SmaxEnvPool),
    continuous=py_env(
        native._ContinuousSmaxEnvSpec, native._ContinuousSmaxEnvPool
    ),
)
NavEnvSpec, NavDMEnvPool, NavGymnasiumEnvPool = _action_modes(
    "act_type",
    Continuous=py_env(native._NavEnvSpec, native._NavEnvPool),
    Discrete=py_env(native._DiscreteNavEnvSpec, native._DiscreteNavEnvPool),
)
