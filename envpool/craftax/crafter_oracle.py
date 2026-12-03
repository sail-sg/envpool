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

"""Set up the official Crafter game from a native reset."""

from typing import Any
from unittest.mock import patch

import crafter
import numpy as np
from crafter import objects


def can_explore(info: dict[str, Any], steps: int = 1) -> bool:
    """Stay out of combat while moving at most one tile from this position."""
    grid = info["semantic"][0]
    hostile = np.argwhere((grid == 15) | (grid == 16))
    distance = np.abs(hostile - info["player_pos"][0]).sum(1)
    # Hostiles move one tile per turn and can shoot from five tiles away.
    return bool(np.all(distance > steps + 1 + 5))


def reset_exploration(
    env: Any, steps: int = 1
) -> tuple[np.ndarray, dict[str, Any]]:
    """Find a safe starting position before the first population update."""
    for _ in range(64):
        obs, info = env.reset()
        if can_explore(info, steps):
            return obs, info
    raise RuntimeError("No starting position away from hostile creatures")


def sync_creatures(env: Any, grid: np.ndarray) -> None:
    """Align free-roaming creatures during exploration away from combat."""
    species = (objects.Cow, objects.Zombie, objects.Skeleton)
    world = env._world
    for obj in world.objects:
        if isinstance(obj, species):
            world.remove(obj)
    for x, y in np.argwhere((grid >= 14) & (grid <= 16)):
        cls = species[grid[x, y] - 14]
        args = () if cls is objects.Cow else (env._player,)
        world.add(cls(world, (x, y), *args))


def reset_oracle(env: Any, info: dict[str, Any]) -> np.ndarray:
    """Copy initial terrain (including covered tiles) and creature locations."""

    def populate(world: Any, player: Any) -> None:
        world._mat_map[:] = info["materials"][0]
        sync_creatures(env, info["semantic"][0])

    with patch.object(crafter.worldgen, "generate_world", populate):
        return env.reset()
