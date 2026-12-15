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
"""Score Toy Text solutions and check their transitions against Gymnasium."""

from contextlib import closing
from typing import Any, cast
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from absl.testing import absltest, parameterized
from gymnasium.envs.toy_text import blackjack

import envpool.toy_text.registration  # noqa: F401
from envpool.heuristic_test_utils import check_heuristic
from envpool.python.protocol import GymnasiumStepReturn, InfoDict
from envpool.python.seed_test_utils import (
    check_seeded_resets,
    check_seeded_rollouts,
    registered_task_ids,
)
from envpool.registration import make_dm, make_gymnasium
from envpool.toy_text.heuristic import (
    Blackjack,
    Catch,
    CliffWalking,
    CliffWalkingSlippery,
    FrozenLake,
    FrozenLake8x8,
    NChain,
    Taxi,
)


class _ToyTextEnvTest(parameterized.TestCase):
    @parameterized.named_parameters([
        (task_id.replace("-", "_"), task_id)
        for task_id in registered_task_ids("envpool.toy_text")
    ])
    def test_seed_determinism(self, task_id: str) -> None:
        """Distinguish random resets, stochastic steps, and fixed dynamics."""
        if task_id in {"CliffWalking-v0", "CliffWalking-v1"}:
            check_seeded_resets(self, task_id, expected=(False, False, False))
        elif task_id.startswith((
            "FrozenLake",
            "NChain",
            "CliffWalkingSlippery",
        )):
            check_seeded_resets(self, task_id, expected=(None, None, None))
            check_seeded_rollouts(self, task_id)
        else:
            check_seeded_resets(self, task_id)

    def test_catch(self) -> None:
        for run in check_heuristic(Catch(), 8):
            self.assertEqual(
                (run.outcome, run.score, run.steps), ("caught", 1, 9)
            )

        with closing(make_dm("Catch-v0", num_envs=4)) as pool:
            obs = pool.reset().observation.obs
            # Move away from the ball to check misses, wall clamping and LAST.
            action = np.where(obs[:, 0].argmax(1) < 2, 2, 0)
            for t in range(9):
                ts = pool.step(action)
                np.testing.assert_array_equal(ts.last(), t == 8)
                np.testing.assert_array_equal(ts.reward, -1 if t == 8 else 0)
            np.testing.assert_array_equal(ts.discount, 0)
            np.testing.assert_array_equal(ts.observation.obs[:, -1].sum(1), 2)

    def test_catch_render(self) -> None:
        rows, cols = 4, 3
        with closing(
            make_gymnasium(
                "Catch-v0",
                height=rows,
                width=cols,
                num_envs=3,
                render_mode="rgb_array",
            )
        ) as env:
            obs, _ = env.reset()
            for t in range(rows):
                if t:
                    obs = env.step(np.arange(3))[0]
                frames = env.render(env_ids=[2, 0])
                assert frames is not None
                self.assertEqual(frames.shape, (2, rows * 40, cols * 40, 3))
                self.assertEqual(frames.dtype, np.uint8)
                cells = frames.reshape(2, rows, 40, cols, 40, 3)
                np.testing.assert_array_equal(
                    (cells < 255).any(axis=(2, 4, 5)), obs[[2, 0]]
                )

    def _reset_grid(self, ref: Any, obs: np.ndarray, info: InfoDict) -> None:
        start, _ = ref.reset()
        self.assertTrue((ref.unwrapped.initial_state_distrib[obs] > 0).all())
        if "action_mask" in info:
            ref.unwrapped.s = int(obs[0])
            np.testing.assert_array_equal(
                info["action_mask"][0], ref.unwrapped.action_mask(obs[0])
            )
        else:
            self.assertEqual(obs[0], start)
        self.assertEqual(info["prob"][0], 1)

    def _check_grid(
        self, ref: Any, action: int, native: GymnasiumStepReturn
    ) -> float:
        obs, reward, term, trunc, info = native
        base = ref.unwrapped
        if "action_mask" in info:
            np.testing.assert_array_equal(
                info["action_mask"][0], base.action_mask(obs[0])
            )
        transitions = base.P[base.s][int(action)]
        if len(transitions) == 1:
            o, r, t, b, extra = ref.step(int(action))
            self.assertEqual(
                (obs[0], reward[0], term[0], trunc[0]), (o, r, t, b)
            )
            self.assertEqual(info["prob"][0], extra["prob"])
            return float(r)
        # Slip streams differ. Check the sampled outcome before moving the
        # reference to that square for the next lookup.
        for p, o, r, t in transitions:
            if (obs[0], reward[0], term[0], info["prob"][0]) == (
                o,
                r,
                t,
                np.float32(p),
            ):
                base.s = o
                return float(r)
        raise AssertionError((base.s, action, obs[0], reward[0], transitions))

    def test_taxi(self) -> None:
        policy = Taxi()
        runs = check_heuristic(policy, 16, self._reset_grid, self._check_grid)
        for run in runs:
            self.assertEqual(run.outcome, "delivered")
            self.assertEqual(run.score, 21 - run.steps)
            self.assertLessEqual(run.steps, 18)
        self.assertGreater(np.mean([run.score for run in runs]), 5.5)

    def test_taxi_v4_rainy_transitions(self) -> None:
        options: dict[str, Any] = {"is_rainy": True, "rainy_probability": 0.5}
        with (
            closing(make_gymnasium("Taxi-v4", **options)) as env,
            closing(gym.make("Taxi-v4", **options)) as ref,
        ):
            self._reset_grid(ref, *env.reset())
            for step in range(128):
                action = step % 6
                state = env.step(np.array([action]))
                self._check_grid(ref, action, state)
                if state[2][0] or state[3][0]:
                    self._reset_grid(ref, *env.reset())

    def test_taxi_v4_fickle_passenger_changes_destination_once(self) -> None:
        env = make_gymnasium(
            "Taxi-v4", fickle_passenger=True, fickle_probability=1.0
        )
        self.addCleanup(env.close)
        ref = gym.make("Taxi-v4")
        self.addCleanup(ref.close)
        decode = cast(Any, ref.unwrapped).decode
        obs, info = env.reset()
        previous_destination = decode(obs[0])[3]
        policy = Taxi()
        for step in range(10):
            action = policy(obs, step, action_mask=info["action_mask"])
            obs, _, terminated, truncated, info = env.step(action)
            assert not terminated[0] and not truncated[0]
            if action[0] == 4:
                break
        assert decode(obs[0])[2:] == (4, previous_destination)

        first_move = np.flatnonzero(info["action_mask"][0][:4])[0]
        obs, _, terminated, truncated, info = env.step(
            np.asarray([first_move], dtype=np.int32)
        )
        assert not terminated[0] and not truncated[0]
        new_destination = decode(obs[0])[3]
        assert new_destination != previous_destination

        second_move = np.flatnonzero(info["action_mask"][0][:4])[0]
        obs, *_ = env.step(np.asarray([second_move], dtype=np.int32))
        assert decode(obs[0])[3] == new_destination

    def test_nchain(self) -> None:
        position = slips = 0

        def check(_: Any, action: int, native: GymnasiumStepReturn) -> float:
            nonlocal position, slips
            obs, reward, _, _, _ = native
            returned = obs[0] == 0
            self.assertEqual(obs[0], 0 if returned else min(position + 1, 4))
            expected = 2 if returned else 10 if position == 4 else 0
            self.assertEqual(reward[0], expected)
            slips += int(action != returned)
            position = obs[0]
            return expected

        runs = check_heuristic(NChain(), 12, check_step=check)
        self.assertAlmostEqual(slips / runs[0].steps, 0.2, delta=0.06)
        for run in runs:
            self.assertEqual((run.outcome, run.steps), ("horizon", 1000))
            self.assertGreater(run.score, 2000)
        # The chain pays 10 repeatedly until a slip returns us to the start.
        self.assertAlmostEqual(
            np.mean([r.score for r in runs]), 3665.83, delta=400
        )

    def test_cliffwalking(self) -> None:
        runs = check_heuristic(
            CliffWalking(), 4, self._reset_grid, self._check_grid
        )
        for run in runs:
            self.assertEqual(
                (run.outcome, run.steps, run.score), ("goal", 13, -13)
            )
        with closing(
            make_gymnasium("CliffWalking-v0", max_episode_steps=14)
        ) as pool:
            # Falling sends the walker back to the start without ending the game.
            pool.reset()
            obs, r, term, trunc, _ = pool.step(np.array([1]))
            self.assertEqual(
                (obs[0], r[0], term[0], trunc[0]), (36, -100, False, False)
            )
            policy = CliffWalking("CliffWalking-v0")
            for t in range(13):
                obs, r, term, trunc, _ = pool.step(policy(obs, t))
            self.assertEqual(
                (obs[0], r[0], term[0], trunc[0]), (47, -1, True, True)
            )

    def test_slippery_cliff(self) -> None:
        runs = check_heuristic(
            CliffWalkingSlippery(), 32, self._reset_grid, self._check_grid
        )
        for run in runs:
            self.assertEqual(run.outcome, "goal")
            # No falls, even with slips.
            self.assertEqual(run.score, -run.steps)
        self.assertLess(np.mean([run.steps for run in runs]), 82)

    @parameterized.parameters((FrozenLake(), 0.50), (FrozenLake8x8(), 0.72))
    def test_lake(self, policy: FrozenLake, minimum: float) -> None:
        runs = check_heuristic(policy, 32, self._reset_grid, self._check_grid)
        for run in runs:
            self.assertEqual(run.score, float(run.outcome == "goal"))
            if run.outcome == "timeout":
                self.assertEqual(run.steps, policy.horizon)
        self.assertGreaterEqual(np.mean([run.score for run in runs]), minimum)

    @parameterized.parameters(
        (FrozenLake(), 0.74419029),
        (FrozenLake8x8(), 0.91322015),
        (CliffWalkingSlippery(), -64.70917591),
        (Taxi(), 7.93),
    )
    def test_expected_score(
        self, policy: FrozenLake | CliffWalkingSlippery | Taxi, expected: float
    ) -> None:
        # Integrate the policy over the official transitions, including rare
        # outcomes that might be missed in a small sampled batch.
        with closing(gym.make(policy.task)) as ref:
            base = cast(Any, ref.unwrapped)
            states = np.arange(base.observation_space.n)
            inputs = {}
            if isinstance(policy, Taxi):
                inputs["action_mask"] = np.stack([
                    base.action_mask(s) for s in states
                ])
            table = np.zeros((len(states), base.action_space.n, 3, 4))
            for state, row in base.P.items():
                for action, branches in row.items():
                    table[state, action, : len(branches)] = branches
            p, dest, reward, end = np.moveaxis(table, -1, 0)
            dest = dest.astype(int)
            value = np.zeros(len(states))
            assert ref.spec is not None
            # The unlimited cliff game converges to within 1e-8 by 512 steps.
            for t in reversed(range(ref.spec.max_episode_steps or 512)):
                acts = policy(states, t, **inputs)
                idx = (states, acts)
                value = (
                    p[idx] * (reward[idx] + (1 - end[idx]) * value[dest[idx]])
                ).sum(1)
            self.assertAlmostEqual(
                float(base.initial_state_distrib @ value), expected, places=7
            )

    def test_dry_lake(self) -> None:
        with (
            closing(
                make_gymnasium(
                    "FrozenLake-v1", is_slippery=False, max_episode_steps=6
                )
            ) as pool,
            closing(
                gym.make(
                    "FrozenLake-v1", is_slippery=False, max_episode_steps=6
                )
            ) as ref,
        ):
            # First enter a hole. Then reach the goal exactly at the step limit.
            for path in ([1, 2], [1, 1, 2, 1, 2, 2]):
                self._reset_grid(ref, *pool.reset())
                for action in path:
                    self._check_grid(ref, action, pool.step(np.array([action])))

    def test_blackjack(self) -> None:
        def deal(ref: Any, obs: np.ndarray, info: InfoDict) -> None:
            with patch.object(
                blackjack, "draw_card", side_effect=info["cards"][0].tolist()
            ):
                state, _ = ref.reset()
            np.testing.assert_array_equal(obs[0], state)

        def check(ref: Any, action: int, native: GymnasiumStepReturn) -> float:
            obs, reward, term, trunc, info = native
            seen = len(ref.unwrapped.dealer) + len(ref.unwrapped.player)
            draws = info["cards"][0][seen:].tolist()
            with patch.object(
                blackjack, "draw_card", side_effect=draws
            ) as draw:
                state, r, t, b, _ = ref.step(int(action))
            self.assertEqual(draw.call_count, len(draws))
            np.testing.assert_array_equal(obs[0], state)
            self.assertEqual((reward[0], term[0], trunc[0]), (r, t, b))
            return float(r)

        runs = check_heuristic(Blackjack(), 128, deal, check)
        pay = {"won": 1, "draw": 0, "lost": -1, "bust": -1}
        self.assertEqual({run.outcome for run in runs}, set(pay))
        for run in runs:
            self.assertEqual(run.score, pay[run.outcome])
        self.assertAlmostEqual(
            np.mean([r.score for r in runs]), -0.0431, delta=0.23
        )

    def test_blackjack_ace(self) -> None:
        with closing(
            make_gymnasium(
                "Blackjack-v1", num_envs=64, num_threads=2, max_episode_steps=1
            )
        ) as pool:
            obs, info = pool.reset()
            cards = np.stack(info["cards"])
            self.assertTrue(((1 <= cards) & (cards <= 10)).all())
            self.assertAlmostEqual(np.mean(cards == 10), 4 / 13, delta=0.12)
            total, dealer, soft = obs.T
            obs, reward, term, trunc, info = pool.step(
                np.ones(len(obs), dtype=int)
            )
            new_total, upcard, usable = obs.T
            draw = np.stack(info["cards"])[:, -1]
            self.assertTrue(((draw >= 1) & (draw <= 10)).all())
            raw = total - 10 * soft + draw
            np.testing.assert_array_equal(
                usable, ((soft != 0) | (draw == 1)) & (raw <= 11)
            )
            np.testing.assert_array_equal(new_total, raw + 10 * usable)
            np.testing.assert_array_equal(upcard, dealer)
            np.testing.assert_array_equal(term, new_total > 21)
            self.assertTrue(trunc.all())
            np.testing.assert_array_equal(reward, -term.astype(int))
            self.assertTrue(((soft == 1) & (usable == 0)).any())


if __name__ == "__main__":
    absltest.main()
