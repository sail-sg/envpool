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
    np.testing.assert_array_equal(actual, expected)


def _step(env: Any, task_id: str, action: np.ndarray, num_envs: int) -> Any:
    if task_id.startswith("IntersectionMultiAgent"):
        return env.step(action, np.arange(num_envs, dtype=np.int32))
    return env.step(action)


class _HighwayDeterministicTest(absltest.TestCase):
    def run_deterministic_check(
        self,
        task_id: str,
        num_envs: int = 4,
        num_steps: int = 300,
        **kwargs: Any,
    ) -> None:
        env0 = make_gymnasium(task_id, num_envs=num_envs, seed=0, **kwargs)
        env1 = make_gymnasium(task_id, num_envs=num_envs, seed=0, **kwargs)
        env2 = make_gymnasium(task_id, num_envs=num_envs, seed=1, **kwargs)
        try:
            rng = np.random.default_rng(123)
            env0.reset()
            env1.reset()
            env2.reset()
            for _ in range(num_steps):
                action = rng.integers(0, env0.action_space.n, size=num_envs)
                obs0, rew0, term0, trunc0, info0 = env0.step(action)
                obs1, rew1, term1, trunc1, info1 = env1.step(action)
                obs2, rew2, term2, trunc2, info2 = env2.step(action)

                np.testing.assert_allclose(obs0, obs1)
                np.testing.assert_allclose(rew0, rew1)
                np.testing.assert_array_equal(term0, term1)
                np.testing.assert_array_equal(trunc0, trunc1)
                np.testing.assert_allclose(info0["speed"], info1["speed"])

                self.assertFalse(np.allclose(obs0, obs2))
                self.assertTrue(np.all(np.isfinite(obs0)))
                self.assertTrue(np.all(np.isfinite(obs2)))
        finally:
            env0.close()
            env1.close()
            env2.close()

    def test_highway(self) -> None:
        self.run_deterministic_check("Highway-v0")
        self.run_deterministic_check("Highway-v0", max_episode_steps=4)

    def test_highway_fast(self) -> None:
        self.run_deterministic_check("HighwayFast-v0")

    def test_highway_config_variants(self) -> None:
        self.run_deterministic_check(
            "Highway-v0",
            num_steps=120,
            lanes_count=2,
            vehicles_count=8,
            initial_lane_id=0,
        )
        self.run_deterministic_check(
            "Highway-v0",
            num_steps=120,
            lanes_count=4,
            vehicles_count=8,
            initial_lane_id=2,
            simulation_frequency=10,
            policy_frequency=2,
        )
        self.run_deterministic_check(
            "HighwayFast-v0",
            num_steps=120,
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
        for kwargs, limit in (({}, 200), ({"max_episode_steps": 2}, 2)):
            with closing(make_dm("LaneKeeping-v0", **kwargs)) as env:
                action = np.zeros((1, 1), np.float32)
                env.reset()
                for step in range(1, limit + 1):
                    ts = env.step(action)
                    self.assertEqual(bool(ts.last()[0]), step == limit)
                self.assertEqual(ts.discount[0], 1)
                self.assertTrue(env.step(action).first()[0])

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
                check_seeded_resets(self, task_id, extra_state=_traffic_state)
                multi = task_id.startswith("IntersectionMultiAgent")
                num_envs = 1 if multi else 3
                env0 = make_gymnasium(
                    task_id, num_envs=num_envs, seed=7, render_mode="rgb_array"
                )
                env1 = make_gymnasium(
                    task_id, num_envs=num_envs, seed=7, render_mode="rgb_array"
                )
                with closing(env0), closing(env1):
                    obs0, _ = env0.reset()
                    obs1, _ = env1.reset()
                    _assert_tree_equal(obs0, obs1)
                    space = env0.action_space
                    space.seed(7)
                    for step in range(32):
                        if step in (0, 2, 7):
                            np.testing.assert_array_equal(
                                env0.render(), env1.render()
                            )
                        action = np.array([
                            space.sample()
                            for _ in range(2 if multi else num_envs)
                        ])
                        step0 = _step(env0, task_id, action, num_envs)
                        step1 = _step(env1, task_id, action, num_envs)
                        for actual, expected in zip(step0, step1, strict=True):
                            _assert_tree_equal(actual, expected)


if __name__ == "__main__":
    absltest.main()
