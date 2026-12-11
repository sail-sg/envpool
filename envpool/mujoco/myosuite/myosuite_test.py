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
"""Registry, smoke, and determinism tests for native MyoSuite envs."""

from __future__ import annotations

import unittest
from typing import Any, cast

import numpy as np
from absl.testing import absltest

import envpool.mujoco.myosuite.registration as myosuite_registration
from envpool.mujoco.myosuite.oracle import run_oracle_probe, shard_slice
from envpool.mujoco.myosuite.tasks import MYOSUITE_TASKS
from envpool.python.seed_test_utils import (
    check_action_replay,
    check_seeded_resets,
)
from envpool.registration import list_all_envs, make_gymnasium, make_spec

_TASKS = tuple(MYOSUITE_TASKS)
_TASK_IDS = tuple(task["id"] for task in _TASKS)
_DETERMINISM_STEPS = 16
_INFO_KEYS = {
    "task_id",
    "sparse",
    "solved",
    "oracle_numpy2_broken",
    "model_nq",
    "model_nv",
    "model_na",
}


_SHARDED_TASKS = _TASKS[shard_slice("TEST")]


class MyoSuiteTest(absltest.TestCase):
    """Validate registration, runtime surface, and determinism."""

    def test_generated_registry_matches_official_surface(self) -> None:
        """Generated metadata must cover all pinned official MyoSuite IDs."""
        self.assertLen(_TASKS, 398)
        self.assertEqual(
            tuple(myosuite_registration.myosuite_task_ids),
            _TASK_IDS,
        )
        registered = set(list_all_envs())
        for task in _SHARDED_TASKS:
            task_id = task["id"]
            alias = f"MyoSuite/{task_id}"
            with self.subTest(task_id=task_id):
                self.assertIn(task_id, registered)
                self.assertIn(alias, registered)
                spec = make_spec(task_id)
                alias_spec = make_spec(alias)
                self.assertEqual(
                    spec.observation_space.shape, (task["obs_dim"],)
                )
                self.assertEqual(spec.action_space.shape, (task["action_dim"],))
                self.assertEqual(
                    spec.config.max_episode_steps,
                    task["max_episode_steps"],
                )
                self.assertEqual(
                    alias_spec.observation_space.shape,
                    spec.observation_space.shape,
                )
                self.assertEqual(
                    alias_spec.action_space.shape,
                    spec.action_space.shape,
                )

    def test_default_opponent_policies(self) -> None:
        """Random reset positions must not conceal a frozen NPC policy."""
        moves = {
            "myoChallengeChaseTagP1-v0": True,
            "myoChallengeChaseTagP2eval-v0": True,
            "myoChallengeSoccerP1-v0": False,  # Upstream intentionally stationary.
            "myoChallengeSoccerP2-v0": True,
        }
        for task in _SHARDED_TASKS:
            task_id = task["id"]
            if task_id not in moves:
                continue
            with self.subTest(task_id=task_id):
                moved = False
                for seed in range(8):
                    env = make_gymnasium(task_id, num_envs=1, seed=seed)
                    try:
                        _, info = env.reset()
                        initial = info["mocap_pos"].copy()
                        action = np.zeros((1, task["action_dim"]), np.float32)
                        for _ in range(16):
                            _, _, terminated, truncated, info = env.step(action)
                            moved |= not np.array_equal(
                                initial, info["mocap_pos"]
                            )
                            if terminated[0] or truncated[0]:
                                break
                    finally:
                        env.close()
                self.assertEqual(moved, moves[task_id], f"{task_id} NPC policy")

    def test_reference_surface_is_deterministic(self) -> None:
        """Replay the same seed and require the oracle's reset randomization."""
        report = run_oracle_probe(
            ["--mode", "reset_randomization"],
            tuple(task["id"] for task in _SHARDED_TASKS),
        )
        tasks = cast(dict[str, dict[str, Any]], report["tasks"])
        rng = np.random.default_rng(123)
        for task in _SHARDED_TASKS:
            task_id = task["id"]
            with self.subTest(task_id=task_id):
                fields = {
                    key: cast(
                        tuple[bool | None, bool | None, bool | None],
                        tuple(True if flag else None for flag in flags),
                    )
                    for key, flags in tasks[task_id].items()
                }
                # Each randomized physical field must vary. Pose noise must
                # not hide a frozen goal, terrain, mass, or friction setting.
                check_seeded_resets(
                    self,
                    task_id,
                    info_keys=tuple(key for key in fields if key != "obs"),
                    expected=cast(
                        tuple[bool | None, bool | None, bool | None],
                        tuple(
                            True
                            if any(flags[i] for flags in fields.values())
                            else None
                            for i in range(3)
                        ),
                    ),
                    field_expectations=fields,
                )
                actions = rng.uniform(
                    -1.0,
                    1.0,
                    size=(_DETERMINISM_STEPS, 2, task["action_dim"]),
                ).astype(np.float32)
                check_action_replay(self, task_id, actions, _INFO_KEYS)


if __name__ == "__main__":
    unittest.main()
