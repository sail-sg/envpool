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
"""Native PettingZoo games, using EnvPool's multiplayer API."""

from functools import cache
from pathlib import Path
from typing import Any

from envpool.python.api import py_env
from envpool.registration import asset_base_path

from . import catalog

TASKS = catalog.TASKS | {
    "classic/go-v5": "PettingZoo/Classic/Go-v5",
    "sisl/multiwalker-v9": "PettingZoo/SISL/Multiwalker-v9",
    "sisl/pursuit-v5": "PettingZoo/SISL/Pursuit-v5",
}

_CYCLES = {
    "atari": 100_000,
    "rps": 15,
    "cooperative_pong": 900,
    "knights_archers_zombies": 900,
    "pistonball": 125,
    "multiwalker": 500,
    "pursuit": 500,
}


@cache
def _api(name: str) -> tuple[Any, Any, Any]:
    import envpool.pettingzoo.pettingzoo_envpool as native

    return py_env(
        getattr(native, f"_{name}EnvSpec"),
        getattr(native, f"_{name}EnvPool"),
    )


def _atari_config(name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    options = getattr(catalog, name)(**kwargs)
    game = options.pop("game")
    if options["mode_num"] is None:
        options["mode_num"] = -1
    root = options.pop("auto_rom_install_path", None)
    if root is None:
        base = Path(asset_base_path("envpool_assets", "atari/roms"))
        paths = (base / "atari/roms", base / "pettingzoo/roms")
    else:
        paths = (Path(root), Path(root) / "roms", Path(root) / "ROM" / game)
    for path in paths:
        rom = path / f"{game}.bin"
        if rom.is_file():
            return {**options, "rom_path": str(rom)}
    raise FileNotFoundError(f"Missing multiplayer Atari ROM: {game}.bin")


class PettingZooEnvSpec:
    """Resolve upstream task options before creating the typed native spec."""

    @staticmethod
    def gen_config(task: str, **kwargs: Any) -> tuple[str, Any]:
        """Select the native pool and apply the upstream cycle limit."""
        family, name = task.split("/")
        name = name.split("-")[0]
        pool = TASKS[task].split("/")[-1].split("-")[0]
        if family == "atari":
            kwargs = _atari_config(name, kwargs)
            name, pool = "atari", "Atari"
        elif name in {"leduc_holdem", "texas_holdem", "texas_holdem_no_limit"}:
            pool = "Poker"
        elif (
            name == "pursuit"
            and (size := kwargs.get("center_box_size")) is not None
        ):
            if task == "sisl/pursuit-v5":
                raise TypeError("center_box_size requires Pursuit-v6")
            if (
                not isinstance(size, tuple)
                or len(size) != 2
                or any(type(v) is not int for v in size)
            ):
                raise TypeError("center_box_size must be a pair of integers")
        elif name == "pistonball" and not kwargs.get("continuous", True):
            pool = "DiscretePistonball"
        elif (
            name == "knights_archers_zombies"
            and kwargs.get("obs_method") == "image"
        ):
            pool = "ImageKnightsArchersZombies"
        if name in _CYCLES:
            cycles = kwargs.pop("max_cycles", _CYCLES[name])
            kwargs.setdefault("max_episode_steps", cycles)
        return pool, _api(pool)[0].gen_config(task=task, **kwargs)

    def __new__(cls, config: tuple[str, Any]) -> Any:
        """Construct the selected native spec."""
        pool, values = config
        return _api(pool)[0](values)


def PettingZooDMEnvPool(spec: Any) -> Any:
    """Create the matching dm_env pool."""
    return _api(type(spec).__name__.removesuffix("EnvSpec"))[1](spec)


def PettingZooGymnasiumEnvPool(spec: Any) -> Any:
    """Create the matching Gymnasium pool."""
    return _api(type(spec).__name__.removesuffix("EnvSpec"))[2](spec)
