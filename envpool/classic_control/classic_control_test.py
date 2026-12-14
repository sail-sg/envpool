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
from typing import Any, cast, no_type_check

import gymnasium as gym
import numpy as np
from absl.testing import absltest

import envpool.classic_control.registration  # noqa: F401
from envpool.classic_control.heuristic import CartPole, MountainCar
from envpool.python.seed_test_utils import check_seeded_resets
from envpool.registration import make_gym


class _ClassicControlEnvPoolTest(absltest.TestCase):
    @no_type_check
    def run_space_check(self, env0: gym.Env, env1: Any) -> None:
        """Check if envpool.observation_space == gym.make().observation_space."""
        obs0, obs1 = env0.observation_space, env1.observation_space
        np.testing.assert_allclose(obs0.low, obs1.low)
        np.testing.assert_allclose(obs0.high, obs1.high)

    def run_deterministic_check(self, task_id: str) -> None:
        check_seeded_resets(self, task_id)
        with (
            closing(make_gym(task_id, num_envs=4, seed=0)) as left,
            closing(make_gym(task_id, num_envs=4, seed=0)) as right,
        ):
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

    def run_align_check(self, env0: gym.Env, env1: Any, reset_fn: Any) -> None:
        for i in range(10):
            env0.action_space.seed(i)
            reset_fn(env0, env1)
            d0 = False
            while not d0:
                a = env0.action_space.sample()
                o0, r0, term0, trunc0, _ = env0.step(a)
                d0 = np.logical_or(term0, trunc0)
                o1, r1, term1, trunc1, _ = env1.step(
                    np.array([a]), np.array([0])
                )
                np.testing.assert_allclose(o0, o1[0], atol=1e-4)
                np.testing.assert_allclose(np.asarray(r0), r1[0])
                self.assertEqual(term0, term1[0])
                self.assertEqual(trunc0, trunc1[0])

    def test_cartpole(self) -> None:
        env0 = gym.make("CartPole-v1")
        env1 = make_gym("CartPole-v1")
        self.run_space_check(env0, env1)
        for task_id in ("CartPole-v0", "CartPole-v1"):
            self.run_deterministic_check(task_id)

    def test_cartpole_score(self) -> None:
        for episode in CartPole().evaluate(range(4)):
            self.assertEqual(episode.outcome, "balanced")
            self.assertEqual(episode.score, 500)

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
        env0 = gym.make("Pendulum-v1")
        env1 = make_gym("Pendulum-v1")
        self.run_space_check(env0, env1)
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
        self.run_deterministic_check("MountainCar-v0")
        self.run_deterministic_check("MountainCarContinuous-v0")

        @no_type_check
        def reset_fn(env0: gym.Env, env1: Any) -> None:
            env0.reset()
            _, info = env1.reset()
            env0.unwrapped.state[0] = info["position"][0]

        env0 = gym.make("MountainCar-v0")
        env1 = make_gym("MountainCar-v0")
        self.run_space_check(env0, env1)
        self.run_align_check(env0, env1, reset_fn)

        env0 = gym.make("MountainCarContinuous-v0")
        env1 = make_gym("MountainCarContinuous-v0")
        self.run_space_check(env0, env1)
        self.run_align_check(env0, env1, reset_fn)

    def test_mountain_car_score(self) -> None:
        episodes = MountainCar().evaluate(range(64))
        for episode in episodes:
            self.assertEqual(episode.outcome, "summit")
            self.assertEqual(episode.score, -episode.steps)
        self.assertGreaterEqual(np.mean([e.score for e in episodes]), -100)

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

        env0 = gym.make("Acrobot-v1")
        env1 = make_gym("Acrobot-v1")
        self.run_space_check(env0, env1)


if __name__ == "__main__":
    absltest.main()
