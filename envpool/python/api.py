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
"""Api wrapper layer for EnvPool."""

from collections.abc import Callable
from typing import Any, cast

from .dm_envpool import DMEnvPoolMeta
from .env_spec import EnvSpecMeta
from .gymnasium_envpool import GymnasiumEnvPoolMeta
from .protocol import DMEnvPool, EnvPool, EnvSpec, GymnasiumEnvPool

_Bindings = tuple[type[EnvSpec], type[DMEnvPool], type[GymnasiumEnvPool]]


def py_env(
    envspec: type[EnvSpec],
    envpool: type[EnvPool],
    *,
    spec_attrs: dict[str, Any] | None = None,
    pool_attrs: dict[str, Any] | None = None,
) -> _Bindings:
    """Build the spec and both pool classes with independent namespaces."""
    # remove the _ prefix added when registering cpp class via pybind
    spec_name = envspec.__name__[1:]
    pool_name = envpool.__name__[1:]
    return (
        cast(
            type[EnvSpec],
            EnvSpecMeta(spec_name, (envspec,), dict(spec_attrs or {})),
        ),
        cast(
            type[DMEnvPool],
            DMEnvPoolMeta(
                pool_name.replace("EnvPool", "DMEnvPool"),
                (envpool,),
                dict(pool_attrs or {}),
            ),
        ),
        cast(
            type[GymnasiumEnvPool],
            GymnasiumEnvPoolMeta(
                pool_name.replace("EnvPool", "GymnasiumEnvPool"),
                (envpool,),
                dict(pool_attrs or {}),
            ),
        ),
    )


def action_modes(
    field: str, modes: dict[str | bool, _Bindings]
) -> tuple[
    type, Callable[[EnvSpec], DMEnvPool], Callable[[EnvSpec], GymnasiumEnvPool]
]:
    """Select typed bindings by a config field, using the first mode's defaults."""

    class Spec:
        gen_config = next(iter(modes.values()))[0].gen_config

        def __new__(cls, config: Any) -> Any:
            mode = getattr(config, field)
            if mode not in modes:
                raise ValueError(f"{field} must be one of {tuple(modes)}")
            return modes[mode][0](config)

    def dm(spec: EnvSpec) -> DMEnvPool:
        return modes[getattr(spec.config, field)][1](spec)

    def gymnasium(spec: EnvSpec) -> GymnasiumEnvPool:
        return modes[getattr(spec.config, field)][2](spec)

    return Spec, dm, gymnasium
