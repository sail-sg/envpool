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
"""Extract registry defaults, task constants and sprites from the pinned sdist."""

import ast
import json
import sys
from pathlib import Path
from typing import Any


def _registrations(envs: Path) -> dict:
    tasks = {}
    for source in sorted(envs.glob("*/__init__.py")):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if (
                not isinstance(node, ast.Call)
                or ast.unparse(node.func) != "register"
            ):
                continue
            args = {kw.arg: kw.value for kw in node.keywords}
            name = ast.literal_eval(args["id"])
            entry, cls = ast.literal_eval(args["entry_point"]).split(":")
            family, module = entry.split(".")[-2:]
            pool = cls.removesuffix("Env")
            config = {}
            if "max_episode_steps" in args:
                config["max_episode_steps"] = ast.literal_eval(
                    args["max_episode_steps"]
                )
            kwargs = args.get("kwargs")
            if isinstance(kwargs, ast.Dict):
                for key, value in zip(kwargs.keys, kwargs.values, strict=True):
                    field = ast.literal_eval(key)
                    if field == "dst_map":
                        config["map_id"] = {
                            "CONCAVE_MAP": 1,
                            "MIRRORED_MAP": 2,
                        }[ast.unparse(value)]
                    elif field == "config" and family == "minecart":
                        config["deterministic"] = True
                    else:
                        config[field] = ast.literal_eval(value)
            if family == "mujoco":
                robot, version = module.rsplit("_", 1)
                if robot == "reacher":
                    config["mo_version"] = int(version[1:])
                else:
                    pool = (
                        "".join(part.capitalize() for part in robot.split("_"))
                        + "-"
                        + version
                    )
                    # Gymnasium also updates contact forces and cameras for v4.
                    config.update(
                        post_constraint=True, gymnasium_v5_render_camera=True
                    )
            elif family == "mountain_car":
                pool = "MountainCar-v0"
            elif family == "continuous_mountain_car":
                pool = "MountainCarContinuous-v0"
            elif family == "lunar_lander":
                pool = (
                    "LunarLanderContinuous-v3"
                    if config.pop("continuous", False)
                    else "LunarLander-v3"
                )
            elif family == "highway":
                pool = name.removeprefix("mo-")
            elif family == "minecart" and config.pop(
                "image_observation", False
            ):
                pool = "MinecartRgb"
            if "-" in pool:
                config["multi_objective"] = True
            tasks[name] = (pool, config)
    return tasks


def _constants(envs: Path, path: str, *names: str) -> list[Any]:
    values = {}
    for node in ast.walk(ast.parse((envs / path).read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) in names
        ):
            value = node.value
            if isinstance(value, ast.Call):
                value = value.args[0]  # np.array(...)
            values[ast.unparse(node.targets[0])] = ast.literal_eval(value)
    return [values[name] for name in names]


def _initializer(value: Any) -> str:
    if isinstance(value, list):
        return "{{" + ", ".join(map(_initializer, value)) + "}}"
    return json.dumps(value)


def _array(name: str, element: str, values: list) -> str:
    return (
        f"inline constexpr std::array<{element}, {len(values)}> {name}"
        f" = {_initializer(values)};"
    )


def _game_data(envs: Path) -> str:
    maps = _constants(
        envs,
        "deep_sea_treasure/deep_sea_treasure.py",
        "DEFAULT_MAP",
        "CONCAVE_MAP",
        "MIRRORED_MAP",
    )
    (maze,) = _constants(envs, "four_room/four_room.py", "MAZE")
    (resources,) = _constants(
        envs, "resource_gathering/resource_gathering.py", "self.map"
    )
    symbols = {"R1": "G", "R2": "J", "E1": "E", "E2": "E"}
    (fruits,) = _constants(envs, "fruit_tree/fruit_tree.py", "FRUITS")
    (levels,) = _constants(envs, "water_reservoir/dam_env.py", "s_init")
    mines = json.loads((envs / "minecart/mine_config.json").read_text())
    # FourRoom enumerates collectible cells in column-major order.
    cells = [
        (r, c) for c in range(13) for r in range(13) if maze[r][c].isdigit()
    ]
    items = [[-1] * 13 for _ in maze]
    for index, (r, c) in enumerate(cells):
        items[r][c] = index
    resources = [
        "".join(symbols.get(tile, tile) for tile in row) for row in resources
    ]
    deposits = [
        [m["x"], m["y"], *m["distributions"][0], *m["distributions"][1]]
        for m in mines["mines"]
    ]
    return "\n".join([
        _array("kSea", "std::array<std::array<double, 20>, 11>", maps),
        _array("kSeaWidth", "int", [len(m[0]) for m in maps]),
        _array("kBestTreasure", "double", [max(map(max, m)) for m in maps]),
        _array("kRoom", "const char*", ["".join(row) for row in maze]),
        _array("kRoomItems", "std::array<int, 13>", items),
        _array("kResources", "const char*", resources),
        f"inline constexpr int kNumItems = {len(cells)};",
        *(
            _array(f"kFruit{d}", "std::array<double, 6>", f)
            for d, f in fruits.items()
        ),
        _array("kInitialLevels", "double", levels),
        f"inline constexpr double kCapacity = {mines['capacity']};",
        _array("kOreColors", "std::array<int, 3>", mines["ore_colors"]),
        _array("kMines", "std::array<double, 6>", deposits),
    ])


def _sprites(envs: Path) -> str:
    images = {}
    for path in sorted(envs.glob("*/assets/*.png")):
        png = path.read_bytes()
        if images.setdefault(path.stem, png) != png:
            raise ValueError(f"Conflicting sprite names: {path}")
    return "\n".join(
        f'{{"{name}", Decode({{{",".join(map(str, image))}}})}},'
        for name, image in images.items()
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).parent / "mo_gymnasium/envs"
    output = Path(sys.argv[2])
    (output / "catalog.py").write_text(f"TASKS = {_registrations(root)!r}\n")
    (output / "data.inc").write_text(_game_data(root))
    (output / "sprites.inc").write_text(_sprites(root))
    font = (root / "water_reservoir/assets/Minecraft.ttf").read_bytes()
    (output / "font.inc").write_text(
        _array("kFont", "unsigned char", list(font))
    )
