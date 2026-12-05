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
"""Extract the public IDs and Atari cartridge settings from PettingZoo."""

import ast
import sys
from pathlib import Path

from third_party.sprites import write_sprites


def atari_settings(path: Path) -> str:
    """Keep the upstream keyword-to-mode mapping, without importing the env."""
    nodes = ast.parse(path.read_text(encoding="utf-8")).body
    factory = next(
        n
        for n in nodes
        if isinstance(n, ast.FunctionDef) and n.name == "raw_env"
    )
    # Each factory computes the cartridge settings, then discovers the name
    # and version by globbing the package directory. The registry provides both.
    body = [
        n
        for n in nodes
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)
    ]
    for stmt in factory.body:
        if (
            isinstance(stmt, ast.Assign)
            and ast.unparse(stmt.targets[0]) == "name"
        ):
            break
        if isinstance(stmt, ast.Assert):
            body.extend(
                ast.parse(
                    f"if not ({ast.unparse(stmt.test)}): raise ValueError({ast.unparse(stmt.msg)})"
                ).body
            )
        else:
            body.append(stmt)
    end = factory.body[-1]
    assert isinstance(end, ast.Return) and isinstance(end.value, ast.Call)
    call = end.value
    assert ast.unparse(call.func) == "BaseAtariEnv"
    call.func = ast.Name(id="dict", ctx=ast.Load())
    call.keywords = [kw for kw in call.keywords if kw.arg != "env_name"]
    factory.body = [*body, end]
    factory.name = path.stem
    factory.returns = None
    return ast.unparse(factory)


def generate(registry: Path, output: Path) -> None:
    """Generate the catalog from the pinned distribution at build time."""
    tasks = {}
    settings = []
    for stmt in ast.parse(registry.read_text(encoding="utf-8")).body:
        if not isinstance(stmt, ast.Assign):
            continue
        field = ast.unparse(stmt.targets[0])
        if not field.endswith("_envs"):
            continue
        group = field[1:-5]
        for versioned, _ in ast.literal_eval(stmt.value):
            name, version = versioned.rsplit("_", 1)
            alias = f"{group}/{name}-{version}"
            family = "SISL" if group == "sisl" else group.title()
            title = {"tictactoe": "TicTacToe", "rps": "RPS"}.get(
                name, name.title().replace("_", "")
            )
            tasks[alias] = f"PettingZoo/{family}/{title}-{version}"
            if group == "atari":
                path = registry.parents[1] / group / name / f"{name}.py"
                settings.append(atari_settings(path))
    output.write_text(
        "# Generated from Farama Foundation PettingZoo (MIT).\n"
        "from __future__ import annotations\nimport warnings\n\n"
        f"TASKS = {tasks!r}\n\n" + "\n\n".join(settings) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    registry, output = Path(sys.argv[1]), Path(sys.argv[2])
    generate(registry, output / "catalog.py")
    root = registry.parents[1]
    write_sprites(
        (
            path
            for path in root.rglob("*.png")
            if path.stem
            not in {
                "GoBoard",
                "Card",
                "ChipOrange",
                "ChipPink",
                "ChipYellow",
                "background",
            }
        ),
        root / "classic/rps/font/Minecraft.ttf",
        output,
    )
