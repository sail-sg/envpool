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
"""Score and replay Gymnasium MuJoCo controllers, including failure paths."""

from contextlib import closing, nullcontext
from dataclasses import replace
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
from envpool.heuristic import Heuristic
from envpool.heuristic_test_utils import check_heuristic, check_spaces
from envpool.mujoco.gym import heuristic as policies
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
        self,
        oracle: Any,
        action: np.ndarray,
        native: GymnasiumStepReturn,
        *,
        pre_step_reward: float | None = None,
    ) -> float:
        obs, reward, term, trunc, info = native
        o, r, terminated, truncated, expected = oracle.step(action)
        if pre_step_reward is not None:
            r = pre_step_reward
        np.testing.assert_allclose(obs[0], o, atol=1e-6)
        np.testing.assert_allclose(reward[0], r, atol=5e-7)
        self.assertEqual(term[0], terminated)
        self.assertEqual(trunc[0], truncated)
        if "x_velocity" in info:
            np.testing.assert_allclose(
                info["x_velocity"][0], expected["x_velocity"], atol=1e-6
            )
        if oracle.spec.id == "Humanoid-v5":
            self.assertEqual(
                info["reward_alive"][0], expected["reward_survive"]
            )
        if oracle.spec.id == "Ant-v4" and oracle.spec.kwargs.get(
            "use_contact_forces"
        ):
            # Gymnasium v4 overwrites reward_ctrl with the contact penalty.
            np.testing.assert_allclose(
                info["reward_contact"][0], expected["reward_ctrl"]
            )
            np.testing.assert_allclose(
                info["reward_ctrl"][0], -oracle.unwrapped.control_cost(action)
            )
        return float(r)

    def check_run(
        self,
        policy: Heuristic,
        score: float,
        *,
        outcome: str = "finished",
        count: int = 8,
        misses: int = 0,
        speed: float = 0,
    ) -> None:
        velocity_sum = np.zeros(count + 1)

        def record_velocity(info: InfoDict) -> None:
            velocity_sum[info["env_id"]] += info["x_velocity"]

        # Gymnasium 1.4 only registers migration stubs for v2/v3. Run
        # those natively and use the same task's v4 time limit.
        name, version = policy.task.rsplit("-", 1)
        historical = version in ("v2", "v3")
        spec = gym.spec(f"{name}-v4" if historical else policy.task)
        with self.subTest(task=policy.task):
            episodes = check_heuristic(
                policy,
                count,
                reset_oracle=None if historical else self._reset_oracle,
                check_step=None if historical else self._check_step,
                record_info=record_velocity if speed else None,
            )
            lengths = [e.steps for e in episodes]
            limit = spec.max_episode_steps
            successes = np.array([
                e.outcome == outcome and e.steps == limit for e in episodes
            ])
            returns = [e.score for e in episodes]
            if isinstance(policy, policies.InvertedPendulum):
                self.assertEqual(returns, [score] * count)
            else:
                self.assertGreaterEqual(np.mean(returns), score, episodes)
            if speed:
                # Drop the duplicate seed and give each episode equal weight.
                speeds = velocity_sum[1:] / lengths
                self.assertGreaterEqual(speeds.mean(), speed, speeds)
                if isinstance(policy, policies.HalfCheetah):
                    # The time limit also runs when a leg jams. A last-step
                    # burst of speed cannot make up for a stationary episode.
                    self.assertGreater(min(returns), 0, episodes)
                    successes &= speeds > 12
            self.assertGreaterEqual(sum(successes), count - misses, episodes)

    def test_solutions(self) -> None:
        # Older versions of these tasks share the successful trajectories.
        # Check the different survival bonuses on actual falls below.
        self.check_run(policies.InvertedPendulum(), 1000)
        self.check_run(policies.InvertedDoublePendulum(), 9359)
        self.check_run(policies.Swimmer(), 370, speed=0.37)
        self.check_run(
            policies.HalfCheetah(), 13_500, count=16, misses=1, speed=13.8
        )
        self.check_run(policies.Hopper(), 3650, speed=2.65)
        # v5 has equal friction on both feet. The legacy runner can slip.
        self.check_run(policies.Walker2d(), 6800, count=16, misses=1, speed=5.9)
        self.check_run(
            policies.Walker2d("v4"), 6550, count=32, misses=4, speed=5.7
        )
        for version in ("v3", "v4", "v5"):
            self.check_run(
                policies.Ant(version), 6000, count=32, misses=4, speed=5.6
            )
            self.check_run(
                policies.Humanoid(version), 9200, count=32, misses=2, speed=3.8
            )
        for version in ("v2", "v4", "v5"):
            self.check_run(
                policies.HumanoidStandup(version),
                390_000,
                outcome="standing",
                count=16,
                misses=1,
            )
        for version in ("v4", "v5"):
            self.check_run(
                policies.Reacher(version), -4, outcome="reached", count=32
            )
        self.check_run(
            policies.Pusher(), -28, outcome="pushed", count=32, misses=6
        )

    def test_original_pusher(self) -> None:
        # V2 and v4 share the original model. Gymnasium refuses to create
        # v4 on MuJoCo 3, so use v5 with that XML and evaluate its reward
        # before stepping. This checks our engine only (Gymnasium #950).
        reference = replace(
            gym.spec("Pusher-v5"), kwargs={"xml_file": "pusher.xml"}
        )
        count = 8
        nearest = np.full(count + 1, np.inf)

        def check(
            oracle: Any, action: np.ndarray, native: GymnasiumStepReturn
        ) -> float:
            reward, parts = oracle.unwrapped._get_rew(action)
            obs, _, _, _, info = native
            for key in ("reward_dist", "reward_near", "reward_ctrl"):
                weight = 0.1 if key == "reward_ctrl" else 1
                np.testing.assert_allclose(weight * info[key][0], parts[key])
            gap = np.linalg.norm(obs[:, 14:17] - obs[:, 17:20], axis=1)
            np.minimum(nearest, gap, out=nearest)
            return self._check_step(
                oracle, action, native, pre_step_reward=reward
            )

        episodes = check_heuristic(
            policies.Pusher("v4"),
            count,
            self._reset_oracle,
            check,
            reference=reference,
        )
        self.assertTrue(all(e.steps == 100 for e in episodes))
        self.assertGreaterEqual(np.mean([e.score for e in episodes]), -36)
        # The arm reaches the puck. Pushing it into the goal remains unsolved.
        self.assertLess(nearest.max(), 0.08)

    def test_historical_contacts(self) -> None:
        # The earliest versions leave the 84 contact forces at zero.
        # Turn them on for Ant-v4 as well and check through touchdown.
        for policy in (
            policies.Ant("v3"),
            policies.Humanoid("v3"),
            policies.HumanoidStandup("v2"),
        ):
            task = type(policy)("v4").task
            ant = isinstance(policy, policies.Ant)
            options = {"use_contact_force": True} if ant else {}
            with (
                self.subTest(task=policy.task),
                closing(make_gymnasium(policy.task)) as legacy,
                closing(make_gymnasium(task, **options)) as current,
                (
                    closing(gym.make(task, use_contact_forces=True))
                    if ant
                    else nullcontext()
                ) as oracle,
            ):
                obs, _ = legacy.reset()
                initial = current.reset()
                if oracle is not None:
                    check_spaces(oracle, current)
                    self._reset_oracle(oracle, *initial)
                contact = False
                for step in range(80):
                    action = policy(obs, step)
                    obs, r, term, trunc, _ = legacy.step(action)
                    native = current.step(action)
                    state, reward, terminated, truncated, info = native
                    np.testing.assert_array_equal(obs[:, :-84], state[:, :-84])
                    np.testing.assert_array_equal(obs[:, -84:], 0)
                    contact |= bool(state[:, -84:].any())
                    if oracle is not None:
                        self._check_step(oracle, action[0], native)
                        reward = reward - info["reward_contact"]
                    elif isinstance(policy, policies.HumanoidStandup):
                        reward = reward - info["reward_impact"]
                    np.testing.assert_allclose(r, reward, rtol=2e-7, atol=1e-7)
                    self.assertEqual(term[0], terminated[0])
                    self.assertEqual(trunc[0], truncated[0])
                self.assertTrue(contact)

    def test_unhealthy(self) -> None:
        # Keep going with root positions included. Check the first unhealthy
        # transition and the next step that the default rollout never sees.
        options = {
            "terminate_when_unhealthy": False,
            "exclude_current_positions_from_observation": False,
        }
        for task, root in (
            ("Ant-v5", 2),
            ("Hopper-v5", 1),
            ("Humanoid-v5", 2),
            ("Walker2d-v5", 1),
        ):
            with (
                self.subTest(task=task),
                closing(make_gymnasium(task, seed=0)) as default,
                closing(make_gymnasium(task, seed=0, **options)) as keep_going,
                closing(gym.make(task, **options)) as oracle,
            ):
                check_spaces(oracle, keep_going)
                default.reset()
                self._reset_oracle(oracle, *keep_going.reset())
                action = np.zeros((1, *default.action_space.shape))
                for step in range(200):
                    if task == "Ant-v5":
                        # Squat then spring above the healthy height range.
                        sign = 1 if step // 12 % 2 == 0 else -1
                        action[0, 1::2] = [sign, sign, -sign, -sign]
                    obs, reward, term, trunc, _ = default.step(action)
                    native = keep_going.step(action)
                    self._check_step(oracle, action[0], native)
                    np.testing.assert_array_equal(obs, native[0][:, root:])
                    np.testing.assert_array_equal(reward, native[1])
                    self.assertFalse(trunc[0] or native[2][0])
                    self.assertEqual(
                        term[0], not oracle.get_wrapper_attr("is_healthy")
                    )
                    if term[0]:
                        self._check_step(
                            oracle, action[0], keep_going.step(action)
                        )
                        break
                else:
                    self.fail(f"{task} stayed healthy")

    def test_pendulum_failure(self) -> None:
        # v5 loses the survival bonus on a fall. The old versions pay it.
        for task in ("InvertedPendulum", "InvertedDoublePendulum"):
            for version in ("v4", "v5"):
                name = f"{task}-{version}"
                with (
                    self.subTest(task=name),
                    closing(make_gymnasium(name)) as pool,
                    closing(gym.make(name)) as oracle,
                ):
                    self._reset_oracle(oracle, *pool.reset())
                    action = pool.action_space.high
                    for _ in range(20):
                        native = pool.step(action[None])
                        self._check_step(oracle, action, native)
                        if native[2][0]:
                            break
                    else:
                        self.fail(f"{name} stayed balanced")


if __name__ == "__main__":
    absltest.main()
