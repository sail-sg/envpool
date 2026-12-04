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

"""Extract Crafter registrations and map its named fields to Classic state."""

import ast
import sys
from pathlib import Path

import yaml


def main() -> None:
    """Read the pinned registration and game data without importing the game."""
    entry, data, out = map(Path, sys.argv[1:])
    tasks = {}
    for node in ast.walk(ast.parse(entry.read_text())):
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "gym.register"
        ):
            args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
            tasks[args["id"]] = (
                args["max_episode_steps"],
                args["kwargs"]["reward"],
            )
    (out / "crafter_catalog.py").write_text(f"CRAFTER_TASKS = {tasks!r}\n")

    config = yaml.safe_load(data.read_text())
    fields = {}
    for item in config["items"]:
        prefix = (
            "player_"
            if item in ("health", "food", "drink", "energy")
            else "inventory."
        )
        fields[f"inventory.{item}"] = f"player.{prefix}{item}"
    for name in config["achievements"]:
        fields[f"achievements.{name}"] = (
            f"counts[classic::achievement::{name.upper()}]"
        )
    specs = ",\n".join(
        f'"info:{name}"_.Bind(Spec<int>({{}}))' for name in fields
    )
    writes = "\n".join(
        f'out["info:{name}"_] = static_cast<int>({value});'
        for name, value in fields.items()
    )
    blocks = []
    for index, name in enumerate(config["materials"], 1):
        block = "CRAFTING_TABLE" if name == "table" else name.upper()
        blocks.append(f"  ids[classic::block::{block}] = {index};")
    ids = "\n".join(blocks)
    (
        out / "crafter_info.h"
    ).write_text(f"""// Generated from Crafter 1.8.3 (MIT).
#ifndef ENVPOOL_CRAFTER_CRAFTER_INFO_H_
#define ENVPOOL_CRAFTER_CRAFTER_INFO_H_
#include <array>
#include <cstdint>
namespace craftax {{
inline constexpr auto kCrafterMaterialIds = [] {{
  std::array<std::uint8_t, classic::block::COUNT> ids{{}};
{ids}
  return ids;
}}();
inline auto CrafterInfoSpec() {{ return MakeDict({specs}); }}
template <typename State>
void WriteCrafterInfo(State& out, const Player& player, const CrafterCounts& counts) {{
{writes}
}}
}}  // namespace craftax
#endif  // ENVPOOL_CRAFTER_CRAFTER_INFO_H_
""")


if __name__ == "__main__":
    main()
