# Copyright 2021 Garena Online Private Limited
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
"""Unit tests for classic control environments."""

from contextlib import closing
from typing import Any, cast

import gymnasium as gym
import numpy as np
from absl.testing import absltest

import envpool.classic_control.registration  # noqa: F401
from envpool.classic_control.heuristic import CartPole, MountainCar
from envpool.heuristic_test_utils import check_heuristic, check_spaces
from envpool.python.protocol import GymnasiumStepReturn, InfoDict
from envpool.python.seed_test_utils import check_seeded_resets
from envpool.registration import make_gym


class _ClassicControlEnvPoolTest(absltest.TestCase):
    def run_deterministic_check(self, task_id: str) -> None:
        check_seeded_resets(self, task_id)
        with (
            closing(make_gym(task_id, num_envs=4, seed=0)) as left,
            closing(make_gym(task_id, num_envs=4, seed=0)) as right,
        ):
            if task_id != "Pendulum-v0":  # no longer registered in Gymnasium
                with closing(gym.make(task_id)) as oracle:
                    check_spaces(oracle, left)
            np.testing.assert_array_equal(left.reset()[0], right.reset()[0])
            space = left.action_space
            space.seed(0)
            eps = np.finfo(np.float32).eps
            low = left.observation_space.low - eps
            high = left.observation_space.high + eps
            done = np.zeros(4, dtype=bool)
            resets = np.zeros(4, dtype=int)
            for _ in range(2 * (left.config["max_episode_steps"] + 1)):
                action = np.asarray([space.sample() for _ in range(4)])
                a, b = left.step(action), right.step(action)
                for actual, expected in zip(a[:4], b[:4], strict=True):
                    np.testing.assert_array_equal(actual, expected)
                obs, _, term, trunc, info = a
                self.assertTrue(((low <= obs) & (obs <= high)).all())
                np.testing.assert_array_equal(info["elapsed_step"] == 0, done)
                resets += done
                done = term | trunc
                if (resets >= 2).all():
                    break
            self.assertTrue((resets >= 2).all(), task_id)

    @staticmethod
    def _reset_oracle(oracle: Any, obs: np.ndarray, info: InfoDict) -> None:
        oracle.reset()
        if oracle.spec.id.startswith("MountainCar"):
            oracle.unwrapped.state[0] = info["position"][0]
        else:
            oracle.unwrapped.state = obs[0].astype(np.float64)

    def _check_step(
        self, oracle: Any, action: Any, native: GymnasiumStepReturn
    ) -> float:
        obs, reward, term, trunc, info = native
        o, r, terminated, truncated, _ = oracle.step(action)
        # Continuous MountainCar rounds its state to float32 at each Gym
        # step. Over 999 steps the position can drift by a few millionths.
        np.testing.assert_allclose(obs[0], o, atol=1e-5)
        np.testing.assert_allclose(reward[0], r)
        self.assertEqual(term[0], terminated)
        self.assertEqual(trunc[0], truncated)
        # The unstable pole amplifies rounding of its float32 observation.
        # Compare before reinitializing the next second of open-loop motion.
        if (
            oracle.spec.id == "CartPole-v1"
            and info["elapsed_step"][0] % 50 == 0
        ):
            oracle.unwrapped.state = obs[0].astype(np.float64)
        return float(r)

    def test_cartpole(self) -> None:
        check_seeded_resets(self, "CartPole-v1")
        for episode in check_heuristic(
            CartPole(), 4, self._reset_oracle, self._check_step
        ):
            self.assertEqual(episode.outcome, "balanced")
            self.assertEqual(episode.steps, 500)
            self.assertEqual(episode.score, 500)

    def test_cartpole_episode_ends(self) -> None:
        check_seeded_resets(self, "CartPole-v0")
        policy = CartPole()
        with closing(make_gym("CartPole-v0", num_envs=3, seed=[0] * 3)) as pool:
            obs, _ = pool.reset()
            ended = np.zeros(3, dtype=bool)
            reset = np.zeros(3, dtype=bool)
            for step in range(1, 201):
                # Drop one pole, balance one beyond the end of the track
                # and keep the third upright through v0's shorter time limit.
                target = obs.copy()
                if not ended[1]:
                    target[1, 0] -= 3
                action = policy(target, step - 1)
                if not ended[0]:
                    action[0] = 0
                obs, reward, term, trunc, info = pool.step(action)
                np.testing.assert_array_equal(info["elapsed_step"] == 0, reset)
                np.testing.assert_array_equal(reward, ~reset)
                np.testing.assert_array_equal(
                    trunc, [False, False, step == 200]
                )
                if term[0]:
                    self.assertGreater(abs(obs[0, 2]), np.pi / 15)
                    self.assertLess(abs(obs[0, 0]), 2.4)
                if term[1]:
                    self.assertGreater(abs(obs[1, 0]), 2.4)
                    self.assertLess(abs(obs[1, 2]), np.pi / 15)
                self.assertFalse((term & ended).any())
                ended |= term
                reset = term
            np.testing.assert_array_equal(ended, [True, True, False])

    def test_cartpole_gymnasium_vector_wrapper(self) -> None:
        num_envs = 4
        env = make_gym("CartPole-v1", num_envs=num_envs)
        self.assertEqual(env.num_envs, num_envs)
        self.assertTrue(env.is_vector_env)
        self.assertIs(env.single_observation_space, env.observation_space)
        self.assertIs(env.single_action_space, env.action_space)
        if hasattr(gym, "vector") and hasattr(gym.vector, "VectorEnv"):
            self.assertIsInstance(env, gym.vector.VectorEnv)

        vector_wrappers = getattr(gym.wrappers, "vector", None)
        normalize_observation = getattr(
            vector_wrappers, "NormalizeObservation", None
        )
        if normalize_observation is None:
            normalize_observation = gym.wrappers.NormalizeObservation
        wrapped = cast(Any, normalize_observation)(env)
        try:
            obs, _ = wrapped.reset()
            if hasattr(wrapped, "num_envs"):
                self.assertEqual(wrapped.num_envs, num_envs)
            if hasattr(wrapped, "is_vector_env"):
                self.assertTrue(wrapped.is_vector_env)
            self.assertEqual(
                obs.shape, (num_envs, *env.single_observation_space.shape)
            )
            obs, rew, term, trunc, _ = wrapped.step(
                np.zeros(num_envs, dtype=np.int32)
            )
            self.assertEqual(
                obs.shape, (num_envs, *env.single_observation_space.shape)
            )
            self.assertEqual(rew.shape, (num_envs,))
            self.assertEqual(term.shape, (num_envs,))
            self.assertEqual(trunc.shape, (num_envs,))
        finally:
            wrapped.close()

    def test_pendulum(self) -> None:
        for task_id in ("Pendulum-v0", "Pendulum-v1"):
            self.run_deterministic_check(task_id)

    def test_pendulum_speed_limit(self) -> None:
        for version in (0, 1):
            with closing(
                make_gym(f"Pendulum-v{version}", num_envs=4, seed=10)
            ) as env:
                obs, _ = env.reset()
                for _ in range(200):
                    torque = np.copysign(2, obs[:, 2:])
                    prev = np.arctan2(obs[:, 1], obs[:, 0])
                    obs = env.step(torque)[0]
                    hit = np.abs(obs[:, 2]) == 8
                    if hit.any():
                        angle = np.arctan2(obs[:, 1], obs[:, 0])
                        delta = (angle - prev + np.pi) % (2 * np.pi) - np.pi
                        if version == 1:
                            np.testing.assert_allclose(
                                delta[hit], 0.05 * obs[hit, 2], atol=1e-6
                            )
                        else:
                            self.assertTrue((np.abs(delta[hit]) > 0.4).all())
                        break
                else:
                    self.fail("Pendulum did not reach the speed limit")

    def test_mountain_car(self) -> None:
        check_seeded_resets(self, "MountainCar-v0")
        episodes = check_heuristic(
            MountainCar(), 64, self._reset_oracle, self._check_step
        )
        for episode in episodes:
            self.assertEqual(episode.outcome, "summit")
            self.assertEqual(episode.score, -episode.steps)
        self.assertGreaterEqual(np.mean([e.score for e in episodes]), -100)

    def test_mountain_car_neutral_and_timeout(self) -> None:
        task = "MountainCar-v0"
        with (
            closing(gym.make(task)) as oracle,
            closing(make_gym(task, seed=0)) as pool,
        ):
            self._reset_oracle(oracle, *pool.reset())
            # The policy never uses neutral. Release the throttle before
            # building enough momentum to reach the goal.
            for action in [2, 0] + [1] * 198:
                native = pool.step(np.array([action]))
                self._check_step(oracle, action, native)
            self.assertFalse(native[2][0])
            self.assertTrue(native[3][0])

    def test_continuous_mountain_car(self) -> None:
        task = "MountainCarContinuous-v0"
        self.run_deterministic_check(task)
        with closing(gym.make(task)) as oracle, closing(make_gym(task)) as pool:
            for i in range(10):
                oracle.action_space.seed(i)
                self._reset_oracle(oracle, *pool.reset())
                while True:
                    action = oracle.action_space.sample()
                    native = pool.step(np.array([action]))
                    self._check_step(oracle, action, native)
                    if native[2][0] or native[3][0]:
                        break

    def test_continuous_mountain_car_wall(self) -> None:
        name = "MountainCarContinuous-v0"
        with (
            closing(make_gym(name)) as default,
            closing(make_gym(name, stop_at_left_wall=False)) as sliding,
        ):
            obs, _ = default.reset()
            np.testing.assert_array_equal(obs, sliding.reset()[0])
            for _ in range(200):
                action = np.copysign(1, obs[:, 1:])
                obs = default.step(action)[0]
                other = sliding.step(action)[0]
                if obs[0, 0] == np.float32(-1.2):
                    self.assertEqual(other[0, 0], obs[0, 0])
                    self.assertEqual(obs[0, 1], 0)
                    self.assertLess(other[0, 1], 0)
                    return
                np.testing.assert_array_equal(obs, other)
            self.fail("Trajectory missed the left wall")

    def test_acrobot(self) -> None:
        self.run_deterministic_check("Acrobot-v1")


if __name__ == "__main__":
    absltest.main()
