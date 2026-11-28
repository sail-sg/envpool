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

"""Native Safety-Gymnasium tasks with named views of Vision observations."""

import json
from functools import cached_property
from math import prod
from pathlib import Path
from typing import Any

import dm_env
import gymnasium
import numpy as np

from envpool.python.api import py_env
from envpool.python.glfw_context import preload_windows_gl_dlls

preload_windows_gl_dlls(strict=True)

import envpool.mujoco.safety_gymnasium.safety_gymnasium_envpool as _native

TASKS = json.loads(
    (Path(__file__).parent / "scenes" / "registry.json").read_text()
)

for _prefix in {prefix for prefix, _ in TASKS.values()}:
    for _cls in py_env(
        getattr(_native, f"_{_prefix}EnvSpec"),
        getattr(_native, f"_{_prefix}EnvPool"),
    ):
        globals()[_cls.__name__] = _cls


def _layout(spec: Any) -> list[tuple[str, tuple[int, ...], slice]]:
    offset = 0
    fields = []
    for name, shape in _native._layout(spec.config.task_name):
        end = offset + prod(shape)
        fields.append((name, tuple(shape), slice(offset, end)))
        offset = end
    return fields


def _unpack(spec: Any, sensors: np.ndarray, pixels: np.ndarray) -> dict:
    obs = {
        name: sensors[:, part].reshape((-1, *shape))
        for name, shape, part in spec._layout
    }
    obs["vision"] = pixels
    return obs


def _vision_wrappers(spec: Any, dm: Any, gym: Any) -> None:
    get_spec = spec.observation_spec
    to_dm = dm._to
    to_gym = gym._to

    def observation_spec(self: Any) -> Any:
        state = get_spec(self)
        sensors = state.obs.sensors
        fields = {
            name: dm_env.specs.BoundedArray(
                shape,
                sensors.dtype,
                sensors.minimum[part].reshape(shape),
                sensors.maximum[part].reshape(shape),
                name=name,
            )
            for name, shape, part in self._layout
        }
        fields["vision"] = state.obs.vision
        return state._replace(obs=fields)

    def observation_space(self: Any) -> gymnasium.spaces.Dict:
        return gymnasium.spaces.Dict([
            (
                name,
                gymnasium.spaces.Box(
                    np.broadcast_to(field.minimum, field.shape),
                    np.broadcast_to(field.maximum, field.shape),
                    dtype=field.dtype,
                ),
            )
            for name, field in self.observation_spec().obs.items()
        ])

    def unpack_dm(self: Any, *args: Any, **kwargs: Any) -> dm_env.TimeStep:
        step = to_dm(self, *args, **kwargs)
        obs = step.observation.obs
        fields = _unpack(self.spec, obs.sensors, obs.vision)
        return step._replace(observation=step.observation._replace(obs=fields))

    def unpack_gym(self: Any, *args: Any, **kwargs: Any) -> tuple:
        obs, *rest = to_gym(self, *args, **kwargs)
        raw = obs["obs"]
        return _unpack(self.spec, raw["sensors"], raw["vision"]), *rest

    spec._layout = cached_property(_layout)
    spec._layout.__set_name__(spec, "_layout")
    spec.observation_spec = observation_spec
    spec.observation_space = property(observation_space)
    dm._to = unpack_dm
    gym._to = unpack_gym


_vision_wrappers(
    globals()["VisionEnvSpec"],
    globals()["VisionDMEnvPool"],
    globals()["VisionGymnasiumEnvPool"],
)
