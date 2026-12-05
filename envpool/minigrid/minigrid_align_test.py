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
"""Alignment tests for the C++ MiniGrid backend."""

from __future__ import annotations

from contextlib import closing
from typing import Any, cast

import gymnasium as gym
import numpy as np
from absl.testing import absltest
from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT
from minigrid.core.grid import Grid
from minigrid.core.world_object import WorldObj
from minigrid.minigrid_env import MiniGridEnv as UpstreamMiniGridEnv

import envpool.minigrid.registration  # noqa: F401
from envpool.minigrid.minigrid_test_utils import (
    debug_state,
    mission_from_obs,
    sync_scene,
)
from envpool.registration import list_all_envs, make_gymnasium


def _obj_at(grid: Grid, pos: tuple[int, int]) -> WorldObj | None:
    if pos[0] < 0 or pos[1] < 0:
        return None
    return grid.get(*pos)


def _matching_carrying_obj(
    env: Any, target_type: int, target_color: int
) -> WorldObj | None:
    carrying = cast(WorldObj | None, env.carrying)
    if carrying is None:
        return None
    if carrying.type != IDX_TO_OBJECT[target_type]:
        return None
    if carrying.color != IDX_TO_COLOR[target_color]:
        return None
    return carrying


def _patch_env_state(
    oracle: gym.Env,
    debug_state: Any,
    elapsed_step: int,
    *,
    seed: int | None = None,
) -> None:
    sync_scene(oracle, debug_state, elapsed_step, seed=seed)
    env = cast(Any, oracle.unwrapped)
    if env.carrying is not None:
        env.carrying.init_pos = None
        env.carrying.cur_pos = np.array([-1, -1])

    env_name = debug_state.env_name
    if env_name == "dynamic_obstacles":
        obstacles = []
        obstacle_positions = list(debug_state.obstacle_positions)
        for i in range(0, len(obstacle_positions), 2):
            obj = _obj_at(
                env.grid,
                (int(obstacle_positions[i]), int(obstacle_positions[i + 1])),
            )
            assert obj is not None
            obstacles.append(obj)
        env.obstacles = obstacles
    elif env_name == "fetch":
        env.targetType = IDX_TO_OBJECT[int(debug_state.target_type)]
        env.targetColor = IDX_TO_COLOR[int(debug_state.target_color)]
    elif env_name == "goto_door":
        env.target_pos = tuple(debug_state.target_pos)
        env.target_color = IDX_TO_COLOR[int(debug_state.target_color)]
    elif env_name == "goto_object":
        env.targetType = IDX_TO_OBJECT[int(debug_state.target_type)]
        env.target_pos = tuple(debug_state.target_pos)
        env.target_color = IDX_TO_COLOR[int(debug_state.target_color)]
    elif env_name == "put_near":
        env.move_type = IDX_TO_OBJECT[int(debug_state.move_type)]
        env.moveColor = IDX_TO_COLOR[int(debug_state.move_color)]
        env.move_pos = tuple(debug_state.move_pos)
        env.target_type = IDX_TO_OBJECT[int(debug_state.target_type)]
        env.target_color = IDX_TO_COLOR[int(debug_state.target_color)]
        env.target_pos = tuple(debug_state.target_pos)
    elif env_name == "red_blue_door":
        red_door = None
        blue_door = None
        for x in range(env.grid.width):
            for y in range(env.grid.height):
                obj = env.grid.get(x, y)
                if obj is None or obj.type != "door":
                    continue
                if obj.color == "red":
                    red_door = obj
                elif obj.color == "blue":
                    blue_door = obj
        env.red_door = red_door
        env.blue_door = blue_door
    elif env_name == "memory":
        env.success_pos = tuple(debug_state.success_pos)
        env.failure_pos = tuple(debug_state.failure_pos)
    elif env_name == "unlock":
        env.door = None
        for x in range(env.grid.width):
            for y in range(env.grid.height):
                obj = env.grid.get(x, y)
                if obj is not None and obj.type == "door":
                    env.door = obj
                    break
            if env.door is not None:
                break
    elif env_name in {
        "unlock_pickup",
        "blocked_unlock_pickup",
        "key_corridor",
        "obstructed_maze_1dlhb",
        "obstructed_maze_full",
        "obstructed_maze_full_v1",
    }:
        env.obj = _obj_at(env.grid, tuple(debug_state.target_pos))
        if env.obj is None:
            env.obj = _matching_carrying_obj(
                env,
                int(debug_state.target_type),
                int(debug_state.target_color),
            )


def _step_dynamic_obstacles(
    env: Any, pre_state: Any, post_state: Any, act: int
) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
    front_cell = env.grid.get(*env.front_pos)
    not_clear = front_cell is not None and front_cell.type != "goal"

    old_positions = list(pre_state.obstacle_positions)
    new_positions = list(post_state.obstacle_positions)
    assert len(old_positions) == len(new_positions)
    assert len(old_positions) == len(env.obstacles) * 2

    for idx, obstacle in enumerate(env.obstacles):
        old_pos = (int(old_positions[2 * idx]), int(old_positions[2 * idx + 1]))
        new_pos = (int(new_positions[2 * idx]), int(new_positions[2 * idx + 1]))
        if new_pos != old_pos:
            env.grid.set(old_pos[0], old_pos[1], None)
            env.grid.set(new_pos[0], new_pos[1], obstacle)
            obstacle.init_pos = new_pos
            obstacle.cur_pos = new_pos

    obs, reward, terminated, truncated, info = UpstreamMiniGridEnv.step(
        env, act
    )
    if act == env.actions.forward and not_clear:
        reward = -1
        terminated = True
    return obs, float(reward), bool(terminated), bool(truncated), info


class _MiniGridEnvPoolAlignTest(absltest.TestCase):
    def minigrid_task_ids(self) -> list[str]:
        task_ids = sorted(
            task_id
            for task_id in list_all_envs()
            if task_id.startswith("MiniGrid-")
        )
        upstream_ids = {
            task_id
            for task_id in gym.envs.registry
            if task_id.startswith("MiniGrid-")
        }
        self.assertEqual(set(task_ids), upstream_ids)
        return task_ids

    def check_spec(
        self, spec0: gym.spaces.Space, spec1: gym.spaces.Space
    ) -> None:
        self.assertEqual(spec0.dtype, spec1.dtype)
        if isinstance(spec0, gym.spaces.Discrete):
            assert isinstance(spec1, gym.spaces.Discrete)
            self.assertEqual(spec0.n, spec1.n)
        elif isinstance(spec0, gym.spaces.Box):
            assert isinstance(spec1, gym.spaces.Box)
            np.testing.assert_allclose(spec0.low, spec1.low)
            np.testing.assert_allclose(spec0.high, spec1.high)

    def _check_observation(self, obs0: dict, obs1: dict) -> None:
        np.testing.assert_array_equal(obs0["direction"], obs1["direction"][0])
        np.testing.assert_array_equal(obs0["image"], obs1["image"][0])
        self.assertEqual(obs0["mission"], mission_from_obs(obs1))

    def run_align_check(self, task_id: str) -> None:
        with (
            closing(gym.make(task_id)) as env0,
            closing(make_gymnasium(task_id, num_envs=1, seed=0)) as env1,
        ):
            obs_space0 = cast(Any, env0.observation_space)
            self.check_spec(
                obs_space0["direction"], env1.observation_space["direction"]
            )
            self.check_spec(
                obs_space0["image"], env1.observation_space["image"]
            )
            self.check_spec(env0.action_space, env1.action_space)

            obs1_reset, info1_reset = env1.reset()
            post_state = debug_state(env1)
            _patch_env_state(
                env0, post_state, int(info1_reset["elapsed_step"][0]), seed=0
            )
            self._check_observation(
                cast(Any, env0.unwrapped).gen_obs(), obs1_reset
            )

            done0 = False
            for _ in range(env1.config["max_episode_steps"]):
                act = env0.action_space.sample()
                pre_state = post_state
                obs1, rew1, term1, trunc1, info1 = env1.step(np.array([act]))
                post_state = debug_state(env1)
                if done0:
                    _patch_env_state(
                        env0, post_state, int(info1["elapsed_step"][0])
                    )
                    self._check_observation(
                        cast(Any, env0.unwrapped).gen_obs(), obs1
                    )
                    done0 = bool(term1[0] or trunc1[0])
                    continue

                if pre_state.env_name == "dynamic_obstacles":
                    obs0, rew0, term0, trunc0, _ = _step_dynamic_obstacles(
                        cast(Any, env0.unwrapped), pre_state, post_state, act
                    )
                else:
                    obs0, rew0, term0, trunc0, _ = cast(Any, env0.step(act))
                self._check_observation(obs0, obs1)
                np.testing.assert_allclose(
                    float(rew0), float(rew1[0]), rtol=1e-6
                )
                # EnvPool's gymnasium wrapper maps timeout steps to
                # `terminated=False, truncated=True` via `done & ~trunc`.
                self.assertEqual(bool(term0 and not trunc0), bool(term1[0]))
                self.assertEqual(bool(trunc0), bool(trunc1[0]))
                np.testing.assert_array_equal(
                    np.asarray(cast(Any, env0.unwrapped).agent_pos),
                    info1["agent_pos"][0],
                )
                _patch_env_state(
                    env0, post_state, int(info1["elapsed_step"][0])
                )
                done0 = bool(term0 or trunc0)

    def test_registered_minigrid_envs(self) -> None:
        for task_id in self.minigrid_task_ids():
            with self.subTest(task_id=task_id):
                print(f"align {task_id}", flush=True)
                self.run_align_check(task_id)


if __name__ == "__main__":
    absltest.main()
