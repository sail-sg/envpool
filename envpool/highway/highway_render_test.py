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
"""Render tests for Highway environments."""

from __future__ import annotations

from typing import Any

import numpy as np
from absl.testing import absltest

from envpool.highway.highway_oracle_util import (
    make_straight_road_oracle,
    straight_road_config,
    sync_highway,
)
from envpool.python.render_test_utils import check_render_batch, render_array
from envpool.registration import make_gymnasium

_RENDER_MATCH_ACTIONS = (1, 3, 3, 4)
_RENDER_MATCH_CASES = (
    (
        "highway_v0_no_traffic",
        "Highway-v0",
        "highway-v0",
        {"vehicles_count": 0, "initial_lane_id": 1},
        _RENDER_MATCH_ACTIONS,
    ),
    (
        "highway_fast_v0_no_traffic",
        "HighwayFast-v0",
        "highway-fast-v0",
        {
            "vehicles_count": 0,
            "initial_lane_id": 1,
            "duration": 30,
            "simulation_frequency": 5,
            "lanes_count": 3,
        },
        _RENDER_MATCH_ACTIONS,
    ),
    (
        "highway_v0_two_lane_no_traffic",
        "Highway-v0",
        "highway-v0",
        {"vehicles_count": 0, "lanes_count": 2, "initial_lane_id": 0},
        _RENDER_MATCH_ACTIONS,
    ),
    (
        "highway_v0_small_traffic",
        "Highway-v0",
        "highway-v0",
        {"vehicles_count": 6, "lanes_count": 3, "initial_lane_id": 1},
        (),
    ),
)


class _HighwayRenderTest(absltest.TestCase):
    def test_render_is_batch_consistent_and_state_invariant(self) -> None:
        env = make_gymnasium(
            "Highway-v0",
            num_envs=2,
            seed=0,
            render_mode="rgb_array",
            render_width=120,
            render_height=64,
        )
        try:
            idle = np.ones(2, dtype=np.int64)
            check_render_batch(env, 64, 120, action=idle)
        finally:
            env.close()

    def assert_render_matches_upstream_bitwise(
        self,
        task_id: str,
        oracle_env_id: str,
        config: dict[str, Any],
        actions: tuple[int, ...],
    ) -> None:
        env = make_gymnasium(
            task_id,
            num_envs=1,
            seed=0,
            render_mode="rgb_array",
            **config,
        )
        oracle = make_straight_road_oracle(
            oracle_env_id, straight_road_config(**config)
        )
        try:
            env.reset()
            oracle.reset(seed=0)

            for action in (None, *actions):
                if action is not None:
                    env.step(np.asarray([action], dtype=np.int64))
                sync_highway(oracle, env)

                frame = render_array(env)[0]
                expected = np.asarray(oracle.render(), dtype=np.uint8)
                self.assertEqual(frame.shape, expected.shape)
                np.testing.assert_array_equal(frame, expected)
        finally:
            env.close()
            oracle.close()

    def test_multi_step_render_matches_upstream_bitwise(self) -> None:
        for (
            name,
            task_id,
            oracle_env_id,
            overrides,
            actions,
        ) in _RENDER_MATCH_CASES:
            with self.subTest(name=name):
                self.assert_render_matches_upstream_bitwise(
                    task_id,
                    oracle_env_id,
                    straight_road_config(**overrides),
                    actions,
                )


if __name__ == "__main__":
    absltest.main()
