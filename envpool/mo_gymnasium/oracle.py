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
"""Pinned MO-Gymnasium oracle, shared with the render comparisons."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

from envpool.mujoco.oracle import (
    configure_mujoco_package_shared_lib,
    set_initial_state,
)
from envpool.mujoco.render_oracle import (
    activate_viewer,
    close_oracle,
    configure_gymnasium_renderer,
)

configure_mujoco_package_shared_lib(include_linux=True)
configure_gymnasium_renderer()

import gymnasium as gym
import mo_gymnasium
import numpy as np
from scipy.stats import norm

import envpool.mo_gymnasium.registration  # noqa: F401
from envpool.box2d.oracle import lunar_draws, prepare_box2d_import
from envpool.highway.highway_oracle_util import sync_highway
from envpool.registration import make_gymnasium

prepare_box2d_import()

# Reach the diagonal mine, fill the cart and steer back to the depot.
MINE_TRIP = [3, 3, 5, 5, 5, 5, 4, 0, 0] + [2] * 4 + [3] + [2, 1] * 7


@contextmanager
def paired_envs(name: str, **kwargs: Any) -> Iterator[tuple[Any, Any]]:
    """Create two reproducible native streams and one independent oracle."""
    mode = None if name == "fishwood-v0" else "rgb_array"
    options = (
        {"width": 256, "height": 256} if name.endswith(("-v4", "-v5")) else {}
    )
    pool = make_gymnasium(
        name,
        num_envs=2,
        seed=[3, 3],
        render_mode=mode,
        **{f"render_{k}": v for k, v in options.items()},
        **kwargs,
    )
    with ExitStack() as stack:
        stack.callback(pool.close)
        if name.startswith("mo-ant-") and "use_contact_force" in kwargs:
            key = (
                "use_contact_forces"
                if name.endswith("-v4")
                else "include_cfrc_ext_in_observation"
            )
            kwargs[key] = kwargs.pop("use_contact_force")
        env = mo_gymnasium.make(name, render_mode=mode, **options, **kwargs)
        if options:
            stack.callback(close_oracle, env.unwrapped)
        else:
            stack.callback(env.close)
        yield pool, env


def reset_pair(
    pool: Any, env: Any
) -> tuple[tuple[Any, dict], tuple[Any, dict]]:
    """Transfer initial random state. The oracle computes subsequent transitions."""
    base = env.unwrapped
    obs, info = pool.reset()
    if "terrain_heights" in info:
        with lunar_draws(env, info, reset=True):
            expected, extra = env.reset()
    elif "rotations" in info:
        with patch("numpy.random.randint", side_effect=info["rotations"][0]):
            expected, extra = env.reset(seed=9)
            env.render()  # Mine sprites initialize lazily in vector mode.
    else:
        expected, extra = env.reset(seed=9)
    if "qvel0" in info:
        qpos = info["qpos0"][0] if "qpos0" in info else base.data.qpos.copy()
        set_initial_state(base, qpos, info["qvel0"][0])
        expected = base._get_obs()
        extra = base._get_reset_info()
    elif hasattr(base, "road"):
        sync_highway(env, pool)
        expected = base.observation_type.observe()
        extra = base._info(expected)
    elif "mountaincar" in env.spec.id:
        # Rounding the initial position can accumulate over several swings.
        base.state[0] = info["position"][0]
        expected = base.state.astype(expected.dtype)
    elif env.spec.id == "water-reservoir-v0":
        base.state = obs[0].copy()
        expected = base.state
    return (obs, info), (expected, extra)


def step_oracle(env: Any, action: Any, info: dict[str, Any]) -> Any:
    """Synchronize exogenous draws before the oracle applies the task rules."""
    base = env.unwrapped
    if "draw" in info:
        draw = info["draw"][0]
        with patch.object(base, "_np_random") as random:
            random.random.return_value = draw
            random.normal.return_value = [draw]
            result = env.step(action)
            assert len(random.method_calls) == int(draw != -1)
            return result
    if "noise" in info and action == 0:
        # SciPy still applies each mine's mean and scale. The oracle clips,
        # packs and sells the ores independently.
        with patch.object(
            type(norm), "_rvs", side_effect=info["noise"][0].flat
        ):
            return env.step(action)
    if "last_dispersion" in info:
        with lunar_draws(env, info):
            return env.step(action)
    return env.step(action)


def action_for(name: str, env: Any, obs: Any, step: int) -> Any:
    """Exercise collection, collisions, sales and terminal rewards."""
    if name.startswith("mo-mountaincar"):
        direction = 1 if obs[0, 1] >= 0 else -1
        if step % 19 == 0:
            direction = 0
        if "continuous" in name:
            return np.array([direction * 0.9], dtype=np.float32)
        return direction + 1
    if name.startswith("mo-lunar-lander") and env.unwrapped.continuous:
        from gymnasium.envs.box2d.lunar_lander import heuristic

        return np.asarray(heuristic(env, obs[0]), dtype=np.float32)
    if name == "water-reservoir-v0":
        scale = 1 if env.unwrapped.normalized_action else 100
        return np.array([scale * (step % 8) / 7], dtype=np.float32)
    if isinstance(env.action_space, gym.spaces.Box):
        return env.action_space.sample()
    if name.startswith("deep-sea-"):
        return 0 if step == 0 else 3 if step <= 6 else 1
    if name.startswith("mo-highway"):
        return [1, 3, 3, 0, 1, 4, 2][step % 7]
    if name.startswith("minecart"):
        return MINE_TRIP[step % len(MINE_TRIP)]
    if name == "mo-supermario-v0":
        # Run right and jump through a coin block and onto a Goomba.
        return 131 if step >= 69 and (step - 69) % 49 <= 10 else 130
    if name == "four-room-v0":
        path = (
            [2] * 2
            + [1] * 7
            + [0] * 2
            + [1] * 5
            + [2] * 5
            + [3] * 5
            + [1] * 3
            + [2] * 7
            + [1] * 2
        )
        return path[step % len(path)]
    if name == "resource-gathering-v0":
        return [3, 3, 0, 0, 0, 0, 2, 2, 1, 1, 1, 1][step % 12]
    if name == "breakable-bottles-v0":
        distance = env.unwrapped.size - 1
        path = [0] * distance + [2, 2] + [1] * distance
        if env.unwrapped.unbreakable_bottles:
            path[distance + 4 : distance + 4] = [0, 2, 1]
        return path[step % len(path)]
    return int(env.action_space.sample())


def render_pair(pool: Any, env: Any) -> tuple[np.ndarray, np.ndarray]:
    """Use the same camera and dimensions for both renderers."""
    frames = pool.render([0, 1])
    if hasattr(env.unwrapped, "mujoco_renderer"):
        activate_viewer(env.unwrapped)
    return frames, env.render()
