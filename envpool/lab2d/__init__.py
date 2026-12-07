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
"""Bindings for Lab2D levels and games built with Melting Pot."""

import json
from functools import cache, lru_cache
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

from envpool.python.api import py_env

_ROOT = Path(__file__).parent


def _read(name: str) -> Any:
    with ZipFile(_ROOT / "presets.zip") as archive:
        return json.loads(archive.read(name))


INDEX = _read("index")


@lru_cache(maxsize=8)
def _level(name: str, players: int, roles: tuple[str, ...]) -> Any:
    from .lab2d_envpool import Level

    if not roles:
        game, _, variant = name.partition(":")
        settings = {"levelName": game}
        if INDEX["levels"][name] > 1:
            settings["numPlayers"] = str(players)
        if variant:
            settings["simulation.mapName"] = variant
        return Level(str(_ROOT), players, [settings], [], [], {})
    game_config = _read(name)
    for preset in game_config["presets"]:
        if roles == tuple(preset["roles"]):
            return Level(
                str(_ROOT),
                players,
                preset["variants"],
                preset["maps"],
                game_config["actions"],
                {
                    k: k in INDEX["permitted"]
                    for k in game_config["observations"]
                },
            )
    raise ValueError(f"No published role assignment {roles} for {name}")


def _record(level: Any, substrate: bool, scenario: bool) -> np.dtype:
    fields = []
    for name, dtype, shape in level.fields:
        prefix, key = name.split(".", 1)
        if prefix == "1" or key in ("STEPS", "LAYER"):
            if scenario and key not in INDEX["permitted"]:
                key = f"info:background.{key}"
            else:
                key = f"obs:{key}"
        else:
            key = f"info:{name}"
        fields.append((key, dtype, tuple(shape)))
    if substrate:
        fields.append(("obs:COLLECTIVE_REWARD", "f8", ()))
    return np.dtype(fields, align=True)


@cache
def _api(record: np.dtype) -> tuple[Any, Any, Any]:
    """Expose each typed Lua channel as a view into a single native buffer."""
    from .lab2d_envpool import _Lab2DEnvPool, _Lab2DEnvSpec

    names = record.names or ()
    keys = [*_Lab2DEnvSpec._state_keys[:-1], *names]
    fields: list[tuple] = []
    for name in names:
        field = record[name]
        dtype = field.base
        limits = np.finfo(dtype) if dtype.kind == "f" else np.iinfo(dtype)
        fields.append((
            dtype,
            [-1, *field.shape],
            (limits.min, limits.max),
            ([], []),
            False,
        ))

    def state_spec(self: Any) -> tuple:
        return (*_Lab2DEnvSpec._state_spec.__get__(self)[:-1], *fields)

    def recv(self: Any) -> list[np.ndarray]:
        state = _Lab2DEnvPool._recv(self)
        data = state.pop().view(record).reshape(-1)
        return [*state, *(data[k] for k in names)]

    def xla(self: Any) -> None:
        raise RuntimeError(
            "Lab2D's runtime-defined observations do not support XLA"
        )

    return py_env(
        _Lab2DEnvSpec,
        _Lab2DEnvPool,
        spec_attrs={
            "_state_keys": keys,
            "_state_spec": property(state_spec),
            "_record": record,
        },
        pool_attrs={"_state_keys": keys, "_recv": recv, "_xla": xla},
    )


class Lab2DEnvSpec:
    """Resolve role assignments and player counts before creating the native spec."""

    @staticmethod
    def gen_config(task: str, **kwargs: Any) -> tuple[np.dtype, Any]:
        """Select an upstream level, substrate or scenario."""
        family, name = task.split("/")
        roles: tuple[str, ...] = ()
        bots = []
        if family == "Lab2D":
            players = kwargs.pop("num_players", 1)
            capacity = INDEX["levels"][name]
            if not 1 <= players <= capacity:
                raise ValueError(f"{task} supports 1 to {capacity} players")
        else:
            scenario = INDEX["scenarios"].get(name)
            if scenario is None:
                roles = tuple(kwargs.pop("roles", INDEX["substrates"][name]))
            else:
                roles = tuple(scenario["roles"])
                bots = scenario["bots"]
                name = scenario["substrate"]
            players = len(roles)
            if not players or players != kwargs.pop("num_players", players):
                raise ValueError("num_players must match the number of roles")
        if kwargs.setdefault("max_num_players", players) < players:
            raise ValueError("max_num_players must accommodate all players")
        level = _level(name, players, roles)
        record = _record(level, bool(roles), bool(bots))
        steps = min(
            kwargs.pop("max_episode_steps", level.horizon), level.horizon
        )
        return record, _api(record)[0].gen_config(
            task=task,
            num_players=players,
            level=level,
            roles=roles,
            bots=bots,
            max_episode_steps=steps,
            **kwargs,
        )

    def __new__(cls, config: tuple[np.dtype, Any]) -> Any:
        """Construct the native spec for the game's observation layout."""
        record, values = config
        return _api(record)[0](values)


def Lab2DDMEnvPool(spec: Any) -> Any:
    """Create the matching dm_env pool."""
    return _api(spec._record)[1](spec)


def Lab2DGymnasiumEnvPool(spec: Any) -> Any:
    """Create the matching Gymnasium pool."""
    return _api(spec._record)[2](spec)
