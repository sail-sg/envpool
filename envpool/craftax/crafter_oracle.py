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

"""Align Crafter from a native world, without copying subsequent game state."""

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import crafter
import numpy as np
from crafter import objects


class _Chunk(set[Any]):
    """Give uniform despawn choices a spatial order instead of memory addresses."""

    def __iter__(self) -> Iterator[Any]:
        return iter(sorted(super().__iter__(), key=lambda obj: tuple(obj.pos)))


class _Inputs:
    """Exogenous draws for one tick. Crafter still selects and applies events."""

    draws: Iterator[float]
    night = 32

    def uniform(self, low: int = 0, high: int = 1, size: Any = None) -> Any:
        if size is not None:
            # Independent night noise is tested using both ends of its range.
            assert (low, high) == (32, 127)
            return np.full(size, self.night)
        value = next(self.draws)
        assert low <= value < high
        return value

    def randint(self, low: int, high: int) -> int:
        value = next(self.draws)
        assert low <= value < high and int(value) == value
        return int(value)


def reset_oracle(env: Any, info: dict[str, Any]) -> np.ndarray:
    """Copy initial terrain (including covered tiles) and creature locations."""

    def populate(world: Any, player: Any) -> None:
        world._mat_map[:] = info["materials"][0]
        world.random = _Inputs()
        world._chunks.default_factory = _Chunk
        for key, group in world.chunks.items():
            world._chunks[key] = _Chunk(group)
        grid = info["semantic"][0]
        for x, y in np.argwhere(grid > 13):
            cls = (objects.Cow, objects.Zombie, objects.Skeleton)[
                grid[x, y] - 14
            ]
            args = () if cls is objects.Cow else (player,)
            world.add(cls(world, (x, y), *args))

    with patch.object(crafter.worldgen, "generate_world", populate):
        return env.reset()


def step_oracle(env: Any, action: int, info: dict[str, Any]) -> Any:
    """Independently update the previous oracle state using the same action."""
    draws = info["draws"][0]
    rng = env._world.random
    rng.draws = iter(draws[1 : 1 + int(draws[0])])
    rng.night = 32
    # Only grass has a stochastic drop. Crafter also draws for guaranteed
    # drops, which can use the player's original sampler.
    player = env._player
    ground, _ = env._world[player.pos + player.facing]
    with patch.object(
        player, "random", rng if ground == "grass" else player.random
    ):
        result = env.step(action)
    assert next(rng.draws, None) is None
    rng.night = 127
    return result
