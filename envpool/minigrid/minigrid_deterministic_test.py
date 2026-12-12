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
"""Determinism checks for the C++ MiniGrid backend."""

import re
from contextlib import closing
from typing import Any

import numpy as np
from absl.testing import absltest

import envpool.minigrid.registration  # noqa: F401
from envpool.python.seed_test_utils import check_seeded_resets
from envpool.registration import list_all_envs, make_dm, make_gym, make_spec


def _max_episode_steps(task_id: str) -> int:
    return int(make_spec(task_id).config.max_episode_steps)


class _MiniGridEnvPoolDeterministicTest(absltest.TestCase):
    def test_goal_on_last_step(self) -> None:
        task = "MiniGrid-Empty-5x5-v0"
        options: dict[str, Any] = {
            "num_envs": 2,
            "agent_start_pos": (2, 3),
            "max_episode_steps": 1,
        }
        with (
            closing(make_gym(task, **options)) as gym,
            closing(make_dm(task, **options)) as dm,
        ):
            gym.reset()
            dm.reset()
            action = np.array([0, 2])  # Turn away or step into the goal.
            _, reward, terminated, truncated, _ = gym.step(action)
            np.testing.assert_array_equal(terminated, [False, True])
            self.assertTrue(truncated.all())
            self.assertGreater(reward[1], reward[0])
            ts = dm.step(action)
            self.assertTrue(ts.last().all())
            np.testing.assert_array_equal(ts.discount, [1, 0])

    def minigrid_task_ids(self) -> list[str]:
        task_ids = sorted(
            task_id
            for task_id in list_all_envs()
            if task_id.startswith("MiniGrid-")
        )
        return task_ids

    def obs_from_reset(
        self,
        reset_out: tuple[dict[str, np.ndarray], dict[str, np.ndarray]]
        | dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        if isinstance(reset_out, tuple):
            return reset_out[0]
        return reset_out

    def assert_obs_equal(
        self,
        obs0: dict[str, np.ndarray],
        obs1: dict[str, np.ndarray],
    ) -> None:
        for key in obs0:
            np.testing.assert_array_equal(
                obs0[key], obs1[key], err_msg=f"obs[{key}]"
            )

    def run_deterministic_check(
        self,
        task_id: str,
        num_envs: int = 4,
        total: int | None = None,
        action_seed: int = 1,
        **kwargs: Any,
    ) -> None:
        if total is None:
            total = _max_episode_steps(task_id)
        env0 = make_gym(task_id, num_envs=num_envs, seed=0, **kwargs)
        env1 = make_gym(task_id, num_envs=num_envs, seed=0, **kwargs)
        act_space = env0.action_space
        act_space.seed(action_seed)
        try:
            self.assert_obs_equal(
                self.obs_from_reset(env0.reset()),
                self.obs_from_reset(env1.reset()),
            )
            for _ in range(total):
                action = np.array([act_space.sample() for _ in range(num_envs)])
                obs0, rew0, term0, trunc0, info0 = env0.step(action)
                obs1, rew1, term1, trunc1, info1 = env1.step(action)
                self.assert_obs_equal(obs0, obs1)
                np.testing.assert_allclose(rew0, rew1)
                np.testing.assert_array_equal(term0, term1)
                np.testing.assert_array_equal(trunc0, trunc1)
                np.testing.assert_array_equal(
                    info0["elapsed_step"], info1["elapsed_step"]
                )
                np.testing.assert_array_equal(
                    info0["agent_pos"], info1["agent_pos"]
                )
        finally:
            env0.close()
            env1.close()

    def run_different_seed_check(
        self,
        task_id: str,
        num_envs: int = 4,
        total: int | None = None,
        action_seed: int = 1,
        expect_different: bool = True,
        **kwargs: Any,
    ) -> None:
        check_seeded_resets(
            self,
            task_id,
            expected=(expect_different, expect_different, expect_different),
            **kwargs,
        )
        if total is None:
            total = _max_episode_steps(task_id)
        env0 = make_gym(task_id, num_envs=num_envs, seed=0, **kwargs)
        env1 = make_gym(task_id, num_envs=num_envs, seed=1, **kwargs)
        act_space = env0.action_space
        act_space.seed(action_seed)
        try:
            obs0 = self.obs_from_reset(env0.reset())
            obs1 = self.obs_from_reset(env1.reset())
            differs = any(
                not np.array_equal(obs0[key], obs1[key]) for key in obs0
            )
            for _ in range(total):
                action = np.array([act_space.sample() for _ in range(num_envs)])
                obs0, rew0, term0, trunc0, _ = env0.step(action)
                obs1, rew1, term1, trunc1, _ = env1.step(action)
                differs = (
                    differs
                    or any(
                        not np.array_equal(obs0[key], obs1[key]) for key in obs0
                    )
                    or not np.allclose(rew0, rew1)
                    or not np.array_equal(term0, term1)
                    or not np.array_equal(trunc0, trunc1)
                )
                if differs:
                    break
            self.assertEqual(differs, expect_different, task_id)
        finally:
            env0.close()
            env1.close()

    def test_registered_minigrid_envs_same_seed(self) -> None:
        for task_id in self.minigrid_task_ids():
            with self.subTest(task_id=task_id):
                self.run_deterministic_check(task_id)

    def test_registered_minigrid_envs_different_seed(self) -> None:
        for task_id in self.minigrid_task_ids():
            fixed = bool(
                re.fullmatch(r"MiniGrid-Empty-\d+x\d+-v0", task_id)
            ) or task_id.startswith("MiniGrid-DistShift")
            # These generators deliberately fix the walls, agent, and goal.
            with self.subTest(task_id=task_id):
                self.run_different_seed_check(
                    task_id, expect_different=not fixed
                )


if __name__ == "__main__":
    absltest.main()
