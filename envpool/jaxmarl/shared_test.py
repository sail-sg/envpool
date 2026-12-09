# Copyright 2026 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check JaxMARL-specific observations and rules on the shared engines."""

from contextlib import closing
from typing import Any
from unittest.mock import patch

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from absl.testing import absltest, parameterized

import envpool.jaxmarl.registration  # noqa: F401
import envpool.mpe2.registration  # noqa: F401
import envpool.pettingzoo.registration  # noqa: F401
from envpool.registration import make_gymnasium


def facmac_step(env: Any) -> Any:
    """Condition the oracle search on the same random candidate pool."""

    @jax.jit
    def step(state: Any, actions: Any, candidates: Any) -> Any:
        def uniform(
            key: Any, shape: tuple, *, minval: float, maxval: float
        ) -> Any:
            assert shape == (100,) and minval == 0 and maxval in (1, 2)
            return candidates[:, int(maxval) - 1]

        # Trace the upstream prey policy unchanged, including its candidate
        # scores, rejection tests and joint effects on the physical world.
        with patch.object(jax.random, "uniform", uniform):
            return env.step_env.__wrapped__(
                env, jax.random.key(5), state, actions
            )

    return step


class _SharedTest(parameterized.TestCase):
    @parameterized.parameters(
        *(t for t in jaxmarl.registered_envs if t.startswith("MPE_"))
    )
    def test_particles(self, name: str) -> None:
        oracle = jaxmarl.make(name)
        key = jax.random.key(9)
        facmac, crypto = "facmac" in name, "crypto" in name
        kwargs = {}
        if facmac or crypto:
            task = "JaxMARL/" + name
        else:
            task = "mpe2/" + name.removeprefix("MPE_")
            kwargs = dict(
                max_episode_steps=26,
                continuous_actions="world_comm" in name,
                landmark_range=1.0,
            )
        rng = np.random.default_rng(76)
        with closing(make_gymnasium(task, **kwargs)) as pool:
            obs, info = pool.reset()
            _, state = oracle.reset(key)
            width = 10 + oracle.dim_c
            records = width * oracle.num_entities
            snapshot = info["snapshot"][0]
            pos = snapshot[:records].reshape(-1, width)[:, :2]
            goals = snapshot[records : records + oracle.num_agents].astype(
                np.int32
            )
            state = state.replace(p_pos=jnp.asarray(pos, jnp.float32))
            if crypto:
                goal, private = obs[1].reshape(2, 4)
                state = state.replace(
                    goal_colour=jnp.asarray(goal),
                    private_key=jnp.asarray(private),
                )
            elif "reference" in name:
                state = state.replace(goal=jnp.asarray(goals[::-1]))
            elif hasattr(state, "goal") and state.goal is not None:
                state = state.replace(goal=jnp.asarray(goals[0]))
            expected = oracle.get_obs(state)
            step = facmac_step(oracle) if facmac else None
            draws = []
            sizes = info["players"]["action_size"]
            for t in range(27):
                # MPE2 integrates in float64, JaxMARL in float32. Compare
                # the complete rollout including collisions and role padding.
                for i, agent in enumerate(oracle.agents):
                    size = info["players"]["obs_size"][i]
                    np.testing.assert_allclose(
                        obs[i, :size], expected[agent], atol=5e-5
                    )
                    np.testing.assert_array_equal(obs[i, size:], 0)
                if t == 26:
                    break
                if pool.config["continuous_actions"]:
                    actions = rng.random(
                        (len(obs), max(sizes)), dtype=np.float32
                    )
                    joint = {
                        a: actions[i, : sizes[i]]
                        for i, a in enumerate(oracle.agents)
                    }
                else:
                    actions = rng.integers(sizes, dtype=np.int32)
                    joint = dict(zip(oracle.agents, actions, strict=True))
                obs, r, term, trunc, info = pool.step(actions)
                if step is not None:
                    candidates = (
                        info["snapshot"][0, -200:].reshape(-1, 2).astype("f")
                    )
                    draws.append(candidates)
                    expected, state, rewards, dones, _ = step(
                        state, joint, candidates
                    )
                else:
                    expected, state, rewards, dones, _ = oracle.step_env(
                        key, state, joint
                    )
                np.testing.assert_allclose(
                    r, [rewards[a] for a in oracle.agents], atol=1e-4
                )
                self.assertFalse(term[0])
                self.assertEqual(trunc[0], bool(dones["__all__"]))
            self.assertTrue(trunc[0])
            if draws:
                samples = np.concatenate(draws) / [1, 2]
                self.assertTrue(((samples >= 0) & (samples <= 1)).all())
                np.testing.assert_allclose(samples.mean(0), 0.5, atol=0.04)
                np.testing.assert_allclose(
                    samples.std(0), 1 / np.sqrt(12), atol=0.025
                )
                self.assertLess(abs(np.corrcoef(samples.T)[0, 1]), 0.10)
            if facmac or "tag" in name or "world_comm" in name:
                resets = np.stack([
                    pool.reset()[1]["snapshot"][0, :records] for _ in range(192)
                ])
                xy = resets.reshape(-1, oracle.num_entities, width)[:, :, :2]
                self.assertTrue(np.all(np.abs(xy) <= 1))
                self.assertTrue(np.all(np.ptp(xy, axis=0) > 1))
                # Each coordinate should reach beyond MPE2's default range.
                # The chance of missing that tail is 0.9**192 per coordinate.
                np.testing.assert_array_less(
                    0.9, np.abs(xy[:, oracle.num_agents :]).max(axis=0)
                )

    def test_private_keys(self) -> None:
        with closing(
            make_gymnasium("JaxMARL/MPE_simple_crypto_v3", num_envs=32)
        ) as pool:
            roles = pool.reset()[0].reshape(32, 3, -1)
            secrets = roles[:, 1].reshape(32, 2, 4)
            np.testing.assert_array_equal(secrets.sum(axis=2), 255)
            self.assertSetEqual(
                set(map(tuple, secrets.argmax(2))),
                {(0, 0), (0, 1), (1, 0), (1, 1)},
            )

    def test_hanabi_belief(self) -> None:
        oracle = jaxmarl.make("hanabi")
        key = jax.random.key(1)
        rng = np.random.default_rng(89)
        with closing(
            make_gymnasium(
                "PettingZoo/Classic/Hanabi-v5", observation_type="v0_belief"
            )
        ) as pool:
            for strategy in ("random", "play", "discard"):
                obs, info = pool.reset()
                cards = np.eye(25, dtype=np.int32).reshape(-1, 5, 5)
                draws = info["snapshot"][0].astype(int).tolist()
                reserve = (
                    np
                    .asarray(oracle.get_full_deck())
                    .reshape(-1, 25)
                    .argmax(1)
                    .tolist()
                )
                for card in draws:
                    reserve.remove(card)
                deck = cards[draws + reserve]
                expected, state = oracle.reset_from_deck(jnp.asarray(deck))
                for _ in range(101):
                    np.testing.assert_allclose(
                        obs, [expected[a] for a in oracle.agents], atol=1e-7
                    )
                    if state.done:
                        self.assertFalse(info["players"]["action_mask"].any())
                        break
                    seat = int(info["current_player"][0])
                    mask = info["players"]["action_mask"][seat]
                    available = oracle.get_legal_moves(state)[
                        oracle.agents[seat]
                    ]
                    np.testing.assert_array_equal(mask, available[:-1])
                    if strategy == "play":
                        # Playing every turn ends the game with cards to spare.
                        move = oracle.hand_size
                    elif strategy == "discard":
                        # Alternate hints and discards to run out of cards.
                        move = 0 if mask[0] else np.flatnonzero(mask)[-1]
                    else:
                        move = rng.choice(np.flatnonzero(mask))
                    obs, r, term, trunc, info = pool.step(np.array([move]))
                    drawn = int(info["snapshot"][0, 0])
                    if drawn >= 0:
                        reserve.remove(drawn)
                        remaining = np.asarray(state.deck).copy()
                        remaining[int(state.num_cards_dealt) :] = cards[
                            [drawn, *reserve]
                        ]
                        state = state.replace(deck=jnp.asarray(remaining))
                    actions = {
                        a: move if i == seat else 20
                        for i, a in enumerate(oracle.agents)
                    }
                    expected, state, rewards, dones, _ = oracle.step_env(
                        key, state, actions
                    )
                    np.testing.assert_array_equal(r, rewards["__all__"])
                    self.assertEqual(
                        int(state.num_cards_dealt), len(deck) - len(reserve)
                    )
                    self.assertEqual(term[0], bool(dones["__all__"]))
                    self.assertFalse(trunc[0])
                else:
                    self.fail("Hanabi game did not end")


if __name__ == "__main__":
    absltest.main()
