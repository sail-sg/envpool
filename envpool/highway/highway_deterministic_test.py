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
"""Determinism tests for Highway environments."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import numpy as np
from absl.testing import absltest

import envpool.highway.registration  # noqa: F401
from envpool.python.envpool import debug_states
from envpool.python.seed_test_utils import (
    check_seeded_resets,
    registered_task_ids,
)
from envpool.registration import make_dm, make_gymnasium

_ALL_TASKS = registered_task_ids("envpool.highway")


def _traffic_state(env: Any) -> np.ndarray:
    # Occupancy grids can hide different positions within the same cell.
    return np.array(
        [
            [(v.x, v.y, v.heading, v.speed) for v in state.vehicles]
            for state in debug_states(env)
        ],
        dtype=object,
    )


def _assert_tree_equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree_equal(actual[key], expected[key])
        return
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, expected, strict=True)


class _HighwayDeterministicTest(absltest.TestCase):
    def _check_replay(self, task_id: str, **kwargs: Any) -> None:
        check_seeded_resets(self, task_id, extra_state=_traffic_state, **kwargs)
        options = dict(
            num_envs=2, num_threads=1, seed=7, render_mode="rgb_array", **kwargs
        )
        with (
            closing(make_gymnasium(task_id, **options)) as env0,
            closing(make_gymnasium(task_id, **options)) as env1,
        ):
            obs, info = env0.reset()
            _assert_tree_equal(obs, env1.reset()[0])
            space = env0.action_space
            space.seed(7)
            players = len(info["players"]["env_id"])
            for step in range(32):
                if step in (0, 2, 7):
                    np.testing.assert_array_equal(env0.render(), env1.render())
                action = np.array([space.sample() for _ in range(players)])
                for actual, expected in zip(
                    env0.step(action), env1.step(action), strict=True
                ):
                    _assert_tree_equal(actual, expected)

    def test_highway_config_variants(self) -> None:
        self._check_replay(
            "Highway-v0", max_episode_steps=4, observation_vehicles_count=1
        )
        self._check_replay(
            "Highway-v0",
            lanes_count=2,
            vehicles_count=8,
            initial_lane_id=0,
        )
        self._check_replay(
            "Highway-v0",
            lanes_count=4,
            vehicles_count=8,
            initial_lane_id=2,
            simulation_frequency=10,
            policy_frequency=2,
        )
        self._check_replay(
            "HighwayFast-v0",
            lanes_count=5,
            vehicles_count=12,
            initial_lane_id=-1,
            vehicles_density=0.5,
        )

    def test_render_requires_reset(self) -> None:
        for task in ("Highway-v0", "RandomRoad-v0"):
            with closing(make_gymnasium(task, render_mode="rgb_array")) as env:
                with self.assertRaisesRegex(RuntimeError, "reset"):
                    env.render()
                with self.assertRaisesRegex(RuntimeError, "reset"):
                    debug_states(env)

    def test_generated_layout_and_parking_seed(self) -> None:
        with (
            closing(make_gymnasium("RandomRoad-v0", num_envs=4)) as env,
            closing(
                make_gymnasium("random-road-v0", num_envs=4, parking_seed=13)
            ) as other,
        ):
            lengths = set()
            bends = set()
            changed = [False, False]
            for _ in range(4):
                env.reset()
                other.reset()
                for a, b in zip(
                    debug_states(env), debug_states(other), strict=True
                ):
                    path = [(s.end_x, s.end_y) for s in a.road_lanes]
                    self.assertEqual(
                        path, [(s.end_x, s.end_y) for s in b.road_lanes]
                    )
                    lengths.add(len(path))
                    bends.add(np.sign(path[0][1]))
                    for i, (p, q) in enumerate(
                        zip(a.road_objects, b.road_objects, strict=True)
                    ):
                        changed[i] |= (p.x, p.y) != (q.x, q.y)
            self.assertGreater(len(lengths), 1)
            self.assertEqual(bends, {-1, 1})
            self.assertTrue(all(changed))

    def test_lane_keeping_limit(self) -> None:
        # Gymnasium wraps the upstream task in a 200-step TimeLimit.
        for kwargs, limit in (
            ({}, 200),
            ({"policy_frequency": 1, "max_episode_steps": 22}, 22),
        ):
            with closing(make_dm("LaneKeeping-v0", **kwargs)) as env:
                action = np.zeros((1, 1), np.float32)
                initial = env.reset().observation.reference_state
                for step in range(1, limit + 1):
                    ts = env.step(action)
                    self.assertEqual(bool(ts.last()[0]), step == limit)
                self.assertEqual(ts.discount[0], 1)
                # Passing the straight lane's end changes the target heading.
                self.assertNotAlmostEqual(
                    initial[0, 1, 0], ts.observation.reference_state[0, 1, 0]
                )
                reset = env.step(action)
                self.assertTrue(reset.first()[0])
                np.testing.assert_array_equal(
                    reset.observation.reference_state, initial
                )

    def test_invalid_continuous_action_rejects_whole_batch(self) -> None:
        for task in ("Racetrack-v0", "Parking-v0"):
            with closing(make_gymnasium(task, num_envs=2)) as env:
                env.reset()
                actions = np.zeros((2, *env.action_space.shape), np.float32)
                for invalid in (np.nan, -np.inf, np.inf):
                    actions[1, -1] = invalid
                    with self.assertRaisesRegex(ValueError, "finite"):
                        env.step(actions)
                actions[1, -1] = 0
                env.step(actions)
                self.assertEqual(
                    [s.elapsed_step for s in debug_states(env)], [1, 1]
                )

    def test_all_registered_highway_tasks_are_deterministic(self) -> None:
        for task_id in _ALL_TASKS:
            with self.subTest(task_id=task_id):
                self._check_replay(task_id)


if __name__ == "__main__":
    absltest.main()
