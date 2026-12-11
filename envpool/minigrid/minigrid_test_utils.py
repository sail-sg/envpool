# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Transfer native MiniGrid layouts to the upstream step and render oracles."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.world_object import WorldObj

from envpool.minigrid import decode_mission


def mission_from_obs(obs: dict[str, np.ndarray]) -> str:
    """Decode the first environment's mission."""
    mission = obs["mission"]
    return cast(
        str, decode_mission(mission if mission.ndim == 1 else mission[0])
    )


def debug_state(env: Any, env_id: int = 0) -> Any:
    """Read one native state without advancing the pool."""
    return env.debug_states([env_id])[0]


def _decode_obj(type_idx: int, color_idx: int, state: int) -> WorldObj | None:
    return WorldObj.decode(int(type_idx), int(color_idx), int(state))


def _rebuild_grid(debug_state: Any) -> Grid:
    width = int(debug_state.width)
    height = int(debug_state.height)
    grid = Grid(width, height)
    shape = (width, height, 3)
    grid_data = np.asarray(debug_state.grid, dtype=np.uint8).reshape(shape)
    contains_data = np.asarray(
        debug_state.grid_contains, dtype=np.uint8
    ).reshape(shape)
    for x in range(width):
        for y in range(height):
            obj = _decode_obj(*grid_data[x, y])
            if obj is not None:
                contains = _decode_obj(*contains_data[x, y])
                if contains is not None:
                    obj.contains = contains
                obj.init_pos = (x, y)
                obj.cur_pos = (x, y)
            grid.set(x, y, obj)
    return grid


def _rebuild_carrying(debug_state: Any) -> WorldObj | None:
    if not debug_state.has_carrying:
        return None
    carrying = _decode_obj(
        int(debug_state.carrying_type),
        int(debug_state.carrying_color),
        int(debug_state.carrying_state),
    )
    assert carrying is not None
    if debug_state.carrying_has_contains:
        contains = _decode_obj(
            int(debug_state.carrying_contains_type),
            int(debug_state.carrying_contains_color),
            int(debug_state.carrying_contains_state),
        )
        if contains is not None:
            carrying.contains = contains
    return carrying


def _load_layout(env: Any, state: Any) -> None:
    env.grid = _rebuild_grid(state)
    env.agent_pos = tuple(state.agent_pos)
    env.agent_dir = int(state.agent_dir)


def _reset_wfc(oracle: gym.Env, state: Any, seed: int | None) -> None:
    # MiniGrid 3.3.0 wheels omit the WFC pattern PNGs. Supply the native
    # layout only during this reset. WFCEnv still computes the initial
    # observation, transitions, rewards and frames.
    env = cast(Any, oracle.unwrapped)

    def load_grid(width: int, height: int) -> None:
        _load_layout(env, state)
        env.mission = env._gen_mission()

    with patch.object(env, "_gen_grid", load_grid):
        oracle.reset(seed=seed)


def restore_scene(env: Any, state: Any, elapsed_step: int) -> None:
    """Restore the visible state shared by MiniGrid and BabyAI."""
    _load_layout(env, state)
    env.mission = state.mission
    env.carrying = _rebuild_carrying(state)
    env.step_count = int(elapsed_step)


def sync_scene(
    oracle: gym.Env, state: Any, elapsed_step: int, *, seed: int | None = None
) -> None:
    """Reset at episode boundaries and restore the scene for stepping or rendering."""
    if elapsed_step == 0:
        if state.env_name == "wfc":
            _reset_wfc(oracle, state, seed)
            return
        oracle.reset(seed=seed)
    restore_scene(oracle.unwrapped, state, elapsed_step)
