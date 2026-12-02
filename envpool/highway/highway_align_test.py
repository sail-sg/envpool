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
"""Alignment tests for the C++ Highway backend."""

from __future__ import annotations

from typing import Any, cast

import gymnasium as gym
import numpy as np
from absl.testing import absltest

from envpool.highway.highway_oracle_util import (
    make_straight_road_oracle,
    straight_road_config,
    sync_highway,
)
from envpool.registration import make_gymnasium

_ALIGN_ACTIONS = (1, 3, 3, 2, 1, 1, 0, 4, 4, 1, 2, 1)
_TRAFFIC_ALIGN_ACTIONS = (1, 3, 3, 4)
_ALIGN_STEPS = 96
_TRAFFIC_ALIGN_STEPS = 8

_STRAIGHT_ROAD_ALIGN_CONFIGS: tuple[
    tuple[str, str, str, dict[str, Any]], ...
] = (
    ("highway_v0_no_traffic", "Highway-v0", "highway-v0", {}),
    (
        "highway_v0_two_lane_left_ego",
        "Highway-v0",
        "highway-v0",
        {"lanes_count": 2, "initial_lane_id": 0},
    ),
    (
        "highway_v0_two_hz_policy",
        "Highway-v0",
        "highway-v0",
        {"lanes_count": 4, "initial_lane_id": 2, "policy_frequency": 2},
    ),
    (
        "highway_fast_v0_no_traffic",
        "HighwayFast-v0",
        "highway-fast-v0",
        {
            "duration": 200,
            "simulation_frequency": 5,
            "lanes_count": 3,
            "initial_lane_id": 1,
        },
    ),
    (
        "duration_ends_before_step_limit",
        "HighwayFast-v0",
        "highway-fast-v0",
        {"duration": 2, "policy_frequency": 2, "max_episode_steps": 5},
    ),
)

_TRAFFIC_ALIGN_CONFIGS: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    (
        "highway_v0_default_traffic",
        "Highway-v0",
        "highway-v0",
        {
            "lanes_count": 4,
            "vehicles_count": 50,
            "initial_lane_id": -1,
            "duration": 40,
            "simulation_frequency": 15,
            "policy_frequency": 1,
            "ego_spacing": 2.0,
            "other_vehicles_check_collisions": True,
        },
    ),
    (
        "highway_fast_v0_default_traffic",
        "HighwayFast-v0",
        "highway-fast-v0",
        {
            "lanes_count": 3,
            "vehicles_count": 20,
            "initial_lane_id": -1,
            "duration": 30,
            "simulation_frequency": 5,
            "policy_frequency": 1,
            "ego_spacing": 1.5,
            "other_vehicles_check_collisions": False,
        },
    ),
)


def _assert_scalar_matches_float32(
    test_case: absltest.TestCase, actual: Any, expected: float
) -> None:
    test_case.assertEqual(np.asarray(actual).dtype, np.dtype(np.float32))
    np.testing.assert_array_equal(actual, np.float32(expected))


class _HighwayAlignTest(absltest.TestCase):
    def test_space_matches_upstream(self) -> None:
        oracle = gym.make("highway-v0")
        env = make_gymnasium("Highway-v0")
        try:
            self.assertEqual(
                env.observation_space.shape, oracle.observation_space.shape
            )
            assert isinstance(env.action_space, gym.spaces.Discrete)
            assert isinstance(oracle.action_space, gym.spaces.Discrete)
            self.assertEqual(env.action_space.n, oracle.action_space.n)
        finally:
            oracle.close()
            env.close()

    def assert_controlled_vehicle_aligns_with_upstream(
        self,
        task_id: str,
        oracle_env_id: str,
        config: dict[str, Any],
    ) -> None:
        env = make_gymnasium(task_id, num_envs=1, seed=7, **config)
        oracle = make_straight_road_oracle(oracle_env_id, config)
        try:
            obs, _ = env.reset()
            oracle.reset(seed=123)
            sync_highway(oracle, env)
            np.testing.assert_array_equal(
                obs[0],
                cast(Any, oracle.unwrapped).observation_type.observe(),
            )

            for step in range(_ALIGN_STEPS):
                action = _ALIGN_ACTIONS[step % len(_ALIGN_ACTIONS)]
                (
                    oracle_obs,
                    oracle_rew,
                    oracle_term,
                    oracle_trunc,
                    oracle_info,
                ) = oracle.step(action)
                obs, rew, term, trunc, info = env.step(
                    np.asarray([action], dtype=np.int64)
                )
                np.testing.assert_array_equal(obs[0], oracle_obs)
                _assert_scalar_matches_float32(self, rew[0], float(oracle_rew))
                self.assertEqual(bool(term[0]), oracle_term)
                self.assertEqual(bool(trunc[0]), oracle_trunc)
                _assert_scalar_matches_float32(
                    self, info["speed"][0], oracle_info["speed"]
                )
                self.assertEqual(
                    bool(info["crashed"][0]), oracle_info["crashed"]
                )
                if bool(oracle_term) or bool(oracle_trunc):
                    break

                sync_highway(oracle, env)
        finally:
            env.close()
            oracle.close()

    def test_controlled_vehicle_aligns_with_upstream_configs(
        self,
    ) -> None:
        for (
            name,
            task_id,
            oracle_env_id,
            overrides,
        ) in _STRAIGHT_ROAD_ALIGN_CONFIGS:
            with self.subTest(name=name):
                self.assert_controlled_vehicle_aligns_with_upstream(
                    task_id,
                    oracle_env_id,
                    straight_road_config(**overrides),
                )

    def test_default_traffic_aligns_from_patched_reset_state(
        self,
    ) -> None:
        for name, task_id, oracle_env_id, config in _TRAFFIC_ALIGN_CONFIGS:
            with self.subTest(name=name):
                env = make_gymnasium(
                    task_id,
                    num_envs=1,
                    seed=0,
                    render_mode="rgb_array",
                    **config,
                )
                oracle = make_straight_road_oracle(oracle_env_id, config)
                try:
                    obs, _ = env.reset()
                    oracle.reset(seed=0)
                    sync_highway(oracle, env)
                    np.testing.assert_array_equal(
                        obs[0],
                        cast(Any, oracle.unwrapped).observation_type.observe(),
                    )

                    for step in range(_TRAFFIC_ALIGN_STEPS):
                        action = _TRAFFIC_ALIGN_ACTIONS[
                            step % len(_TRAFFIC_ALIGN_ACTIONS)
                        ]
                        (
                            oracle_obs,
                            oracle_rew,
                            oracle_term,
                            oracle_trunc,
                            oracle_info,
                        ) = oracle.step(action)
                        obs, rew, term, trunc, info = env.step(
                            np.asarray([action], dtype=np.int64)
                        )

                        np.testing.assert_array_equal(obs[0], oracle_obs)
                        _assert_scalar_matches_float32(
                            self, rew[0], float(oracle_rew)
                        )
                        self.assertEqual(bool(term[0]), oracle_term)
                        self.assertEqual(bool(trunc[0]), oracle_trunc)
                        _assert_scalar_matches_float32(
                            self, info["speed"][0], oracle_info["speed"]
                        )
                        self.assertEqual(
                            bool(info["crashed"][0]), oracle_info["crashed"]
                        )
                        if bool(oracle_term) or bool(oracle_trunc):
                            break
                finally:
                    env.close()
                    oracle.close()


if __name__ == "__main__":
    absltest.main()
