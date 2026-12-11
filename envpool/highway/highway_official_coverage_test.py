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
"""Coverage tests for the upstream highway-env task registry."""

from __future__ import annotations

from contextlib import closing
from typing import Any, cast

import gymnasium as gym
from absl.testing import absltest
from gymnasium import spaces

from envpool.highway.highway_oracle_util import random_road_oracle
from envpool.registration import make_gymnasium


def _registered_highway_ids() -> set[str]:
    return {
        env_id
        for env_id, spec in gym.envs.registry.items()
        if isinstance(spec.entry_point, str)
        and spec.entry_point.startswith("highway_env.")
    }


def _make_oracle(official_id: str) -> Any:
    constructor_kwargs: dict[str, Any] = {}
    if official_id.startswith("intersection-"):
        constructor_kwargs["config"] = {
            "initial_vehicle_count": 0,
            "spawn_probability": 0.0,
        }
    try:
        wrapper = gym.make(
            official_id, render_mode="rgb_array", **constructor_kwargs
        )
    except TypeError:
        wrapper = gym.make(official_id, **constructor_kwargs)
    env = cast(Any, wrapper.unwrapped)
    if official_id.startswith("intersection-"):
        env.configure(env.default_config())
    env.configure({"offscreen_rendering": True, "render_agent": True})
    env.render_mode = "rgb_array"
    return env


def _assert_space_compatible(
    test_case: absltest.TestCase,
    envpool_space: spaces.Space[Any],
    official_space: spaces.Space[Any],
) -> None:
    if isinstance(official_space, spaces.Tuple):
        assert isinstance(envpool_space, type(official_space[0]))
        test_case.assertEqual(envpool_space.shape, official_space[0].shape)
        test_case.assertEqual(envpool_space.dtype, official_space[0].dtype)
    elif isinstance(official_space, spaces.Dict):
        assert isinstance(envpool_space, spaces.Dict)
        test_case.assertEqual(envpool_space.keys(), official_space.keys())
        for key, official_subspace in official_space.items():
            _assert_space_compatible(
                test_case, envpool_space[key], official_subspace
            )
    else:
        test_case.assertIsInstance(envpool_space, type(official_space))
        test_case.assertEqual(envpool_space.shape, official_space.shape)
        test_case.assertEqual(envpool_space.dtype, official_space.dtype)


class _HighwayOfficialCoverageTest(absltest.TestCase):
    def test_every_upstream_id_resets_with_matching_spaces(self) -> None:
        official_ids = _registered_highway_ids()
        self.assertNotEmpty(official_ids)
        for task in sorted(official_ids):
            with (
                self.subTest(task=task),
                closing(make_gymnasium(task, seed=0)) as env,
            ):
                obs, _ = env.reset()
                self.assertIsNotNone(obs)
                with closing(
                    random_road_oracle(env)
                    if task == "random-road-v0"
                    else _make_oracle(task)
                ) as oracle:
                    _assert_space_compatible(
                        self, env.observation_space, oracle.observation_space
                    )
                    if task == "random-road-v0":
                        self.assertEqual(env.action_space, oracle.action_space)
                        self.assertEqual(
                            env.observation_space, oracle.observation_space
                        )


if __name__ == "__main__":
    absltest.main()
