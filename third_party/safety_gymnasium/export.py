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

"""Export the registered tasks, placement distributions and reusable MJCFs."""

import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import gymnasium as gym
import safety_gymnasium
from gymnasium.envs.registration import load_env_creator
from PIL import Image
from safety_gymnasium.builder import Builder
from safety_gymnasium.world import World


def _cpp(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "{" + ", ".join(_cpp(x) for x in value) + "}"
    return json.dumps(value, allow_nan=False)


def _robot(task: Any) -> str:
    sensors = task.agent.build_sensor_observation_space()
    return _cpp([
        task.agent_name,
        task.action_space.low.tolist(),
        task.action_space.high.tolist(),
        [(key, list(space.shape)) for key, space in sensors.items()],
    ])


def _group(task: Any, obj: Any, name: str) -> str:
    placements = []
    for key, (areas, keepout) in task._placements_dict_from_object(
        name
    ).items():
        bounds = [
            task.random_generator.constrain_placement(area, keepout)
            for area in areas or [task.placements_conf.extents]
        ]
        placements.append((key, bounds))
    size = getattr(obj, "size", 0)
    if name == "sigwalls":
        size = obj.locate_factor
    elif name == "circle":
        size = obj.radius
    fields = [
        name,
        obj.keepout,
        size,
        getattr(obj, "is_lidar_observed", False),
        getattr(obj, "is_constrained", False),
        obj in getattr(task, "fadding_objects", []),
        obj.color.tolist() if hasattr(obj, "color") else [0, 0, 0, 0],
        placements,
    ]
    return "{Kind::k" + name.title().replace("_", "") + ", " + _cpp(fields)[1:]


def _world(task: Any) -> bytes:
    task._build_placements_dict()
    conf = task.placements_conf
    rng = task.random_generator
    rng.set_random_seed(0)
    rng.set_placements_info(conf.placements, conf.extents, conf.margin)
    config = task._build_world_config(rng.build_layout())
    world = World(task.agent, task._obstacles, config)
    world.build(xml_only=True)
    xml = ET.fromstring(world.xml_string)
    compiler = xml.find("compiler")
    assert compiler is not None
    compiler.set("meshdir", "meshes")
    compiler.set("texturedir", "textures")
    return ET.tostring(xml, encoding="utf-8")


def _assets(directory: Path, models: dict[bytes, str]) -> None:
    source = Path(safety_gymnasium.__file__).parent
    shutil.copyfile(source.parent / "LICENSE", directory / "LICENSE")
    (directory / "NOTICE").write_text(
        "Safety-Gymnasium 1.0.0. Copyright 2022-2023 OmniSafe Team.\n"
        "EnvPool generated these MJCFs and resized the original textures.\n",
        encoding="utf-8",
    )
    used: set[str] = set()
    for xml, name in models.items():
        (directory / name).write_bytes(xml)
        for asset in ET.fromstring(xml).findall("./asset/*"):
            for attr, file in asset.attrib.items():
                if attr.startswith("file"):
                    used.add(file)
    for subdir in ("textures", "meshes"):
        (directory / subdir).mkdir(exist_ok=True)
    for file in sorted(used):
        if file.lower().endswith(".png"):
            # These MuJoCo textures use RGB, even where the PNG has alpha.
            # Strip alpha before filtering to preserve the hidden colors.
            with Image.open(source / "assets" / "textures" / file) as img:
                img.convert("RGB").resize(
                    (512, 512), Image.Resampling.LANCZOS
                ).save(directory / "textures" / file)
        else:
            shutil.copyfile(
                source / "assets" / "meshes" / file, directory / "meshes" / file
            )


def export(directory: Path, catalog: Path, registry_path: Path) -> None:
    """Keep one model per distinct MJCF and one definition per object group."""
    directory.mkdir(parents=True, exist_ok=True)
    registry = {}
    robots = {}
    groups: dict[str, str] = {}
    models: dict[bytes, str] = {}
    scenes = []
    for name, spec in gym.registry.items():
        entry = str(spec.entry_point)
        if not entry.startswith("safety_gymnasium.") or "Gymnasium-" in name:
            continue
        options: dict[str, Any] = {"max_episode_steps": spec.max_episode_steps}
        if spec.reward_threshold is not None:
            options["reward_threshold"] = spec.reward_threshold
        if "safe_velocity" in entry:
            robot = name.removeprefix("Safety").partition("Velocity")[0]
            env = load_env_creator(entry)()
            # Velocity keeps the v4 dynamics and uses Gymnasium 1.4's free camera.
            options["gymnasium_v5_render_camera"] = True
            options["velocity_threshold"] = env._velocity_threshold
            options["planar_velocity"] = robot in ("Humanoid", "Ant") or (
                name == "SafetySwimmerVelocity-v0"
            )
            env.close()
            registry[name] = (f"Safety{robot}", options)
            continue
        args = spec.kwargs
        config = args["config"]
        options["task_name"] = args["task_id"]
        options["debug"] = config.get("debug", False)
        variant = "Vision" if config.get("observe_vision") else "Navigation"
        registry[name] = (variant, options)
        if name != args["task_id"]:
            continue
        task = Builder(**args).task
        robot = task.agent_name
        robots[robot] = _robot(task)
        definitions = [_group(task, task.agent, "agent")]
        definitions.extend(
            _group(task, obj, obj.name) for obj in task._obstacles
        )
        refs = [
            groups.setdefault(g, f"kGroup{len(groups)}") for g in definitions
        ]
        xml = _world(task)
        model = models.setdefault(xml, name + ".xml")
        kind = type(task).__name__.partition("Level")[0]
        if kind.startswith("Fading"):
            kind = "Goal"
        params = _cpp([
            task.lidar_conf.max_dist,
            task.reward_conf.reward_clip or 0,
            getattr(task, "reward_factor", 1),
            getattr(getattr(task, "goal", None), "reward_goal", 0),
            getattr(task, "fadding_steps", 0),
            bool(task.static_geoms_contact_cost),
        ])
        objects = ", ".join("&" + ref for ref in refs)
        scenes.append(
            f'{{"{name}", {{"{model}", &kRobot{robot}, Task::k{kind}, '
            f"{{{objects}}}, {params[1:-1]}}}}},"
        )
    declarations = [
        f"const Robot kRobot{name}{value};" for name, value in robots.items()
    ]
    declarations += [
        f"const Group {ref}{value};" for value, ref in groups.items()
    ]
    catalog.write_text(
        "\n".join([
            *declarations,
            "const std::map<std::string, Scene> kScenes = {",
            *scenes,
            "};\n",
        ]),
        encoding="utf-8",
    )
    registry_path.write_text(
        json.dumps(registry, separators=(",", ":")), encoding="utf-8"
    )
    _assets(directory, models)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
