# Copyright 2022 Garena Online Private Limited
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
"""Unit tests for Mujoco gym v5 environments alignment."""

from contextlib import closing
from typing import Any

from envpool.mujoco.oracle import (
    configure_mujoco_package_shared_lib,
    set_initial_state,
)

# Share the pinned engine so contact-rich rollouts can be compared to the end.
configure_mujoco_package_shared_lib(include_linux=True)

import gymnasium as gym
import numpy as np
from absl.testing import absltest

import envpool.mujoco.gym.registration  # noqa: F401
from envpool.heuristic_test_utils import check_heuristic, check_spaces
from envpool.mujoco.gym.heuristic import Humanoid
from envpool.python.protocol import GymnasiumStepReturn, InfoDict
from envpool.registration import make_gymnasium


class _MujocoGymAlignTest(absltest.TestCase):
    @staticmethod
    def _reset_oracle(oracle: Any, obs: np.ndarray, info: InfoDict) -> None:
        oracle.reset()
        set_initial_state(oracle.unwrapped, info["qpos0"][0], info["qvel0"][0])
        np.testing.assert_allclose(
            obs[0], oracle.unwrapped._get_obs(), atol=1e-6
        )

    def _check_step(
        self, oracle: Any, action: np.ndarray, native: GymnasiumStepReturn
    ) -> float:
        obs, reward, term, trunc, info = native
        o, r, terminated, truncated, expected = oracle.step(action)
        np.testing.assert_allclose(obs[0], o, atol=1e-6)
        np.testing.assert_allclose(reward[0], r, atol=5e-7)
        self.assertEqual(term[0], terminated)
        self.assertEqual(trunc[0], truncated)
        if oracle.spec.id == "Humanoid-v5":
            np.testing.assert_allclose(
                info["x_velocity"][0], expected["x_velocity"], atol=1e-6
            )
            self.assertEqual(
                info["reward_alive"][0], expected["reward_survive"]
            )
        return float(r)

    def run_align_check(self, task: str, **options: Any) -> None:
        with (
            closing(gym.make(task, **options)) as oracle,
            closing(make_gymnasium(task, **options)) as pool,
        ):
            check_spaces(oracle, pool)
            for seed in range(5):
                oracle.action_space.seed(seed)
                self._reset_oracle(oracle, *pool.reset())
                while True:
                    action = oracle.action_space.sample()
                    native = pool.step(np.array([action]))
                    self._check_step(oracle, action, native)
                    if native[2][0] or native[3][0]:
                        break

    def test_ant(self) -> None:
        self.run_align_check("Ant-v5")
        self.run_align_check(
            "Ant-v5",
            max_episode_steps=100,
            terminate_when_unhealthy=False,
            exclude_current_positions_from_observation=False,
        )

    def test_half_cheetah(self) -> None:
        self.run_align_check("HalfCheetah-v5")

    def test_hopper(self) -> None:
        self.run_align_check("Hopper-v5")
        self.run_align_check(
            "Hopper-v5",
            terminate_when_unhealthy=False,
            exclude_current_positions_from_observation=False,
        )

    def test_humanoid(self) -> None:
        count = 32
        velocity_sum = np.zeros(count + 1)

        def record_velocity(info: InfoDict) -> None:
            velocity_sum[info["env_id"]] += info["x_velocity"]

        episodes = check_heuristic(
            Humanoid(),
            count,
            self._reset_oracle,
            self._check_step,
            record_info=record_velocity,
        )
        self.assertGreaterEqual(np.mean([e.score for e in episodes]), 9200)
        self.assertGreaterEqual(
            sum(e.outcome == "finished" and e.steps == 1000 for e in episodes),
            30,
        )
        # Drop the extra copy of seed 0 and give each episode equal weight.
        speeds = velocity_sum[1:] / [e.steps for e in episodes]
        self.assertGreaterEqual(speeds.mean(), 3.8)

    def test_humanoid_fall(self) -> None:
        # Release all motors. Replay the fall with root positions included
        # and termination disabled, so we also see the next unhealthy step.
        task = "Humanoid-v5"
        options = {
            "terminate_when_unhealthy": False,
            "exclude_current_positions_from_observation": False,
        }
        with (
            closing(make_gymnasium(task, seed=0)) as default,
            closing(make_gymnasium(task, seed=0, **options)) as keep_going,
            closing(gym.make(task, **options)) as oracle,
        ):
            check_spaces(oracle, keep_going)
            default.reset()
            self._reset_oracle(oracle, *keep_going.reset())
            action = np.zeros((1, *default.action_space.shape))
            for _ in range(default.config["max_episode_steps"]):
                obs, reward, term, trunc, info = default.step(action)
                native = keep_going.step(action)
                self._check_step(oracle, action[0], native)
                np.testing.assert_array_equal(obs, native[0][:, 2:])
                np.testing.assert_array_equal(reward, native[1])
                self.assertFalse(trunc[0] or native[2][0])
                self.assertEqual(term[0], obs[0, 0] <= 1)
                if term[0]:
                    self.assertEqual(info["reward_alive"][0], 0)
                    self._check_step(oracle, action[0], keep_going.step(action))
                    break
            else:
                self.fail("Humanoid never fell")

    def test_humanoid_standup(self) -> None:
        self.run_align_check("HumanoidStandup-v5")

    def test_inverted_double_pendulum(self) -> None:
        self.run_align_check("InvertedDoublePendulum-v5")

    def test_inverted_pendulum(self) -> None:
        self.run_align_check("InvertedPendulum-v5")

    def test_pusher(self) -> None:
        self.run_align_check("Pusher-v5")

    def test_reacher(self) -> None:
        self.run_align_check("Reacher-v5")

    def test_swimmer(self) -> None:
        self.run_align_check("Swimmer-v5")

    def test_walker2d(self) -> None:
        self.run_align_check("Walker2d-v5")
        self.run_align_check(
            "Walker2d-v5",
            max_episode_steps=100,
            terminate_when_unhealthy=False,
            exclude_current_positions_from_observation=False,
        )


if __name__ == "__main__":
    absltest.main()
