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

from collections.abc import Iterator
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
        pre_step_reward: tuple[float, InfoDict] | None = None,
    ) -> float:
        obs, reward, term, trunc, info = native
        o, r, terminated, truncated, expected = oracle.step(action)
        if pre_step_reward is not None:
            r, expected = pre_step_reward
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
        if oracle.spec.id in ("Ant-v5", "Pusher-v5"):
            for key, value in expected.items():
                if key.startswith("reward_"):
                    np.testing.assert_allclose(info[key][0], value, err_msg=key)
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

        def record_velocity(step: GymnasiumStepReturn) -> None:
            info = step[-1]
            velocity_sum[info["env_id"]] += info["x_velocity"]

        with self.subTest(task=policy.task):
            episodes = check_heuristic(
                policy,
                count,
                self._reset_oracle,
                self._check_step,
                record_step=record_velocity if speed else None,
            )
            lengths = [e.steps for e in episodes]
            limit = gym.spec(policy.task).max_episode_steps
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
        self.check_run(policies.InvertedPendulum(), 1000)
        self.check_run(policies.InvertedDoublePendulum(), 9359)
        self.check_run(policies.Swimmer(), 370, speed=0.37)
        self.check_run(
            policies.HalfCheetah(), 13_500, count=16, misses=1, speed=13.8
        )
        self.check_run(policies.Hopper(), 3650, speed=2.65)
        self.check_run(policies.Walker2d(), 6800, count=16, misses=1, speed=5.9)
        self.check_run(policies.Ant(), 6000, count=32, misses=4, speed=5.6)
        self.check_run(policies.Humanoid(), 9200, count=32, misses=2, speed=3.8)
        self.check_run(
            policies.HumanoidStandup(),
            390_000,
            outcome="standing",
            count=16,
            misses=1,
        )
        self.check_run(policies.Reacher(), -4, outcome="reached", count=32)
        self.check_run(
            policies.Pusher(), -28, outcome="pushed", count=32, misses=6
        )

    def _reset_pair(self, pool: Any, oracle: Any) -> np.ndarray:
        check_spaces(oracle, pool)
        obs, info = pool.reset()
        self._reset_oracle(oracle, obs, info)
        return obs

    def _transitions(
        self, pool: Any, oracle: Any, policy: Heuristic
    ) -> Iterator[tuple[np.ndarray, GymnasiumStepReturn]]:
        obs = self._reset_pair(pool, oracle)
        for step in range(pool.config["max_episode_steps"]):
            action = policy(obs, step)
            native = pool.step(action)
            yield action, native
            obs, _, term, trunc, _ = native
            if term[0] or trunc[0]:
                return
        self.fail("Episode ran past the time limit")

    def test_original_pusher(self) -> None:
        # Gymnasium blocks v4 on MuJoCo 3 (#950). Use v5 with the
        # original XML and measure its reward before the step.
        with (
            closing(make_gymnasium("Pusher-v4")) as pool,
            closing(gym.make("Pusher-v5", xml_file="pusher.xml")) as oracle,
        ):
            get_reward = oracle.get_wrapper_attr("_get_rew")
            ctrl_weight = oracle.get_wrapper_attr("_reward_control_weight")
            nearest = np.inf
            for action, native in self._transitions(
                pool, oracle, policies.Pusher()
            ):
                reward, parts = get_reward(action[0])
                # v4 reports the control term before weighting.
                parts["reward_ctrl"] /= ctrl_weight
                self._check_step(
                    oracle, action[0], native, pre_step_reward=(reward, parts)
                )
                obs = native[0]
                gap = np.linalg.norm(obs[0, 14:17] - obs[0, 17:20])
                nearest = min(nearest, float(gap))
            self.assertLess(nearest, 0.08)

    def test_reacher_v4(self) -> None:
        # v4 returns the z displacement and rewards pre-step distance.
        with (
            closing(make_gymnasium("Reacher-v4")) as pool,
            closing(gym.make("Reacher-v4")) as oracle,
        ):
            for action, native in self._transitions(
                pool, oracle, policies.Reacher()
            ):
                self._check_step(oracle, action[0], native)

    def test_ant_v5_hidden_contacts(self) -> None:
        # A positive lower bound makes the world body's zero forces
        # contribute to the penalty, even before any foot touches down.
        low = 0.5
        with (
            closing(
                make_gymnasium(
                    "Ant-v5", use_contact_force=False, contact_force_min=low
                )
            ) as pool,
            closing(
                gym.make(
                    "Ant-v5",
                    include_cfrc_ext_in_observation=False,
                    contact_force_range=(low, 1),
                )
            ) as oracle,
        ):
            for action, native in self._transitions(
                pool, oracle, policies.Ant()
            ):
                self._check_step(oracle, action[0], native)
                if (oracle.get_wrapper_attr("contact_forces") > low).any():
                    break
            else:
                self.fail("No contact force exceeded the clip minimum")

    def test_historical_contacts(self) -> None:
        # Compare v4 to Gymnasium through touchdown and the final step.
        # Earlier IDs share v4's physics but leave contact forces at zero.
        for policy, old in (
            (policies.Ant(), "Ant-v3"),
            (policies.Humanoid(), "Humanoid-v3"),
            (policies.HumanoidStandup(), "HumanoidStandup-v2"),
        ):
            task = old.rsplit("-", 1)[0] + "-v4"
            ant = isinstance(policy, policies.Ant)
            options = {"use_contact_force": True} if ant else {}
            gym_options = {"use_contact_forces": True} if ant else {}
            with (
                self.subTest(task=old),
                closing(make_gymnasium(old)) as legacy,
                closing(make_gymnasium(task, **options)) as pool,
                closing(gym.make(task, **gym_options)) as oracle,
            ):
                legacy.reset()
                contact = False
                for action, native in self._transitions(pool, oracle, policy):
                    self._check_step(oracle, action[0], native)
                    obs, r, term, trunc, _ = legacy.step(action)
                    state, reward, terminated, truncated, info = native
                    np.testing.assert_array_equal(obs[:, :-84], state[:, :-84])
                    np.testing.assert_array_equal(obs[:, -84:], 0)
                    contact |= bool(state[:, -84:].any())
                    if ant:
                        reward = reward - info["reward_contact"]
                    elif isinstance(policy, policies.HumanoidStandup):
                        reward = reward - info["reward_impact"]
                    np.testing.assert_allclose(r, reward, rtol=2e-7, atol=1e-7)
                    self.assertEqual(term[0], terminated[0])
                    self.assertEqual(trunc[0], truncated[0])
                self.assertTrue(contact)

    def test_unhealthy(self) -> None:
        keep_going = {
            "terminate_when_unhealthy": False,
            "exclude_current_positions_from_observation": False,
        }
        for name in ("Ant", "Hopper", "Humanoid", "Walker2d"):
            # v4 still pays a survival bonus on the fall. Walker2d-v4
            # also has less friction on its right foot.
            for version, options in ((4, {}), (5, {}), (5, keep_going)):
                task = f"{name}-v{version}"
                with (
                    self.subTest(task=task, options=options),
                    closing(make_gymnasium(task, seed=0, **options)) as pool,
                    closing(gym.make(task, **options)) as oracle,
                ):
                    self._reset_pair(pool, oracle)
                    action = np.zeros((1, *pool.action_space.shape))
                    for step in range(200):
                        if name == "Ant":
                            # Squat then spring above the healthy height range.
                            sign = 1 if step // 12 % 2 == 0 else -1
                            action[0, 1::2] = [sign, sign, -sign, -sign]
                        native = pool.step(action)
                        self._check_step(oracle, action[0], native)
                        if not oracle.get_wrapper_attr("is_healthy"):
                            _, _, term, trunc, _ = native
                            if not (term[0] or trunc[0]):
                                # Check the first step after the fall too.
                                self._check_step(
                                    oracle, action[0], pool.step(action)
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
                    self._reset_pair(pool, oracle)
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
