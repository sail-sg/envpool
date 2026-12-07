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
"""Export Lab2D settings from the pinned game builders at wheel build time."""

import ast
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zipfile import ZIP_LZMA, ZipFile, ZipInfo

import dmlab2d
from meltingpot.configs import scenarios, substrates
from meltingpot.configs.substrates import coins
from meltingpot.utils.substrates import builder
from ml_collections import config_dict


def lab2d_levels() -> dict[str, int]:
    """Find built-in games and named maps with their player spawn capacity."""
    root = Path(dmlab2d.__file__).parent / "lib/game_scripts/levels"
    levels = {}
    for script in sorted(root.glob("*/init.lua")):
        name = script.parent.name
        levels[name] = 1
        maps = script.with_name("maps.lua")
        if not maps.exists():
            continue
        for variant, layout in re.findall(
            r"(?:(?:maps|LAYOUTS)\.(\w+)|local _DEFAULT_LAYOUT) = \[\[(.*?)\]\]",
            maps.read_text(encoding="utf-8"),
            flags=re.DOTALL,
        ):
            key = name if variant in ("", "default") else f"{name}:{variant}"
            # The built-in multiplayer games have 20 player palettes.
            levels[key] = min(20, layout.count("P"))
    return levels


def settings(config: Any, roles: tuple[str, ...]) -> dict[str, str]:
    """Use the same avatar construction and Lua key conversion as upstream."""
    level = config_dict.ConfigDict(
        config.lab2d_settings_builder(config=config, roles=roles)
    ).unlock()
    builder.apply_prefab_overrides(level)
    builder.maybe_build_and_add_avatar_objects(level)
    level.levelName = f"{level.levelDirectory}/{level.levelName}"
    level.levelDirectory = "."
    return builder.parse_python_settings_for_dmlab2d(level)


def coin_variants(
    config: Any, roles: tuple[str, ...]
) -> tuple[list[dict[str, str]], list[str]]:
    """Enumerate the independent build-time choices. Each match samples once."""
    variants = []
    for colors in itertools.permutations(coins.COIN_PALETTES, 2):
        with patch.object(coins.random, "sample", return_value=colors):
            variant = settings(config, roles)
        del variant["simulation.map"]
        variants.append(variant)
    maps = []
    for width in range(config.min_width, config.max_width + 1):
        for height in range(config.min_height, config.max_height + 1):
            with patch.object(
                coins.random, "randint", side_effect=[width, height]
            ):
                maps.append(
                    coins.get_ascii_map(
                        config.min_width,
                        config.max_width,
                        config.min_height,
                        config.max_height,
                    )
                )
    return variants, maps


def write(archive: ZipFile, name: str, value: Any) -> None:
    """Use a fixed archive timestamp and stable mapping order."""
    archive.writestr(
        ZipInfo(name),
        json.dumps(value, sort_keys=True, separators=(",", ":")),
        compress_type=ZIP_LZMA,
    )


def generate(archive: ZipFile, scenario_py: Path) -> None:
    """Store one copy of each role configuration shared by multiple scenarios."""
    configs = scenarios.SCENARIO_CONFIGS
    defaults = {}
    for name in sorted(substrates.SUBSTRATES):
        config = substrates.get_config(name)
        defaults[name] = tuple(config.default_player_roles)
        assignments = {s.roles for s in configs.values() if s.substrate == name}
        presets = []
        for roles in sorted(assignments | {defaults[name]}):
            if name == "coins":
                variants, maps = coin_variants(config, roles)
            else:
                variants, maps = [settings(config, roles)], []
            presets.append(dict(roles=roles, variants=variants, maps=maps))
        write(
            archive,
            name,
            dict(
                presets=presets,
                actions=[dict(a) for a in config.action_set],
                observations=config.individual_observation_names,
            ),
        )

    # Read the literal without the Python scenario wrappers at wheel build time.
    module = ast.parse(scenario_py.read_text(encoding="utf-8"))
    permitted = next(
        ast.literal_eval(node.value.args[0])
        for node in module.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "PERMITTED_OBSERVATIONS"
        and isinstance(node.value, ast.Call)
    )
    write(
        archive,
        "index",
        dict(
            levels=lab2d_levels(),
            substrates=defaults,
            scenarios={
                name: dict(
                    substrate=s.substrate,
                    roles=s.roles,
                    bots=[
                        [] if focal else sorted(s.bots_by_role[role])
                        for role, focal in zip(s.roles, s.is_focal, strict=True)
                    ],
                )
                for name, s in configs.items()
            },
            permitted=sorted(permitted),
        ),
    )


if __name__ == "__main__":
    with ZipFile(sys.argv[1], "w") as output:
        generate(output, Path(sys.argv[2]))
