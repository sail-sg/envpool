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
"""Smoke and determinism tests for native MetaWorld v3 tasks."""

from __future__ import annotations

import numpy as np
from absl.testing import absltest

import envpool.mujoco.metaworld.registration as metaworld_registration
from envpool.python.seed_test_utils import (
    check_action_replay,
    check_seeded_resets,
)
from envpool.registration import list_all_envs, make_gymnasium, make_spec

_TASK_IDS = tuple(metaworld_registration.metaworld_v3_task_ids)
_DETERMINISM_STEPS = 128
_INFO_KEYS = {
    "success",
    "near_object",
    "grasp_success",
    "grasp_reward",
    "in_place_reward",
    "obj_to_target",
    "unscaled_reward",
    "task_id",
}


class MetaWorldTest(absltest.TestCase):
    """Smoke and determinism tests for native MetaWorld tasks."""

    def test_all_v3_tasks_are_registered(self) -> None:
        """Every v3 task should be registered with the shared space contract."""
        registered = set(list_all_envs())
        for task_id in _TASK_IDS:
            with self.subTest(task_id=task_id):
                self.assertTrue(task_id.startswith("MetaWorld/"), task_id)
                self.assertNotIn("_", task_id)
                self.assertNotIn("Meta-World/", task_id)
                self.assertIn(task_id, registered)
                spec = make_spec(task_id)
                self.assertEqual(spec.observation_space.shape, (39,))
                self.assertEqual(spec.observation_space.dtype, np.float64)
                self.assertEqual(spec.action_space.shape, (4,))
                self.assertEqual(spec.config.max_episode_steps, 500)

    def test_unknown_task_name_fails_fast(self) -> None:
        """Overriding task_name with an unknown task should fail at construction."""
        with self.assertRaisesRegex(
            RuntimeError, "Unknown MetaWorld task_name: missing-v3"
        ):
            make_gymnasium(
                "MetaWorld/Reach-v3",
                task_name="missing-v3",
                num_envs=1,
            )

    def test_all_v3_tasks_are_deterministic(self) -> None:
        """Replay the same seed and randomize poses or hidden reset goals."""
        rng = np.random.default_rng(123)
        actions = rng.uniform(
            -1.0,
            1.0,
            size=(_DETERMINISM_STEPS, 2, 4),
        ).astype(np.float32)
        for task_id in _TASK_IDS:
            with self.subTest(task_id=task_id):
                # Partially observable tasks may only change the hidden goal.
                check_seeded_resets(self, task_id, info_keys=("target0",))
                check_action_replay(self, task_id, actions, _INFO_KEYS)


if __name__ == "__main__":
    absltest.main()
