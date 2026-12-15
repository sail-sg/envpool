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

"""Check a scored rollout against a duplicate seed and a Gymnasium oracle."""

from collections.abc import Callable
from contextlib import closing
from typing import Any

import gymnasium as gym
import numpy as np

from envpool.heuristic import Episode, Heuristic
from envpool.python.protocol import (
    GymnasiumResetReturn,
    GymnasiumStepReturn,
    InfoDict,
)
from envpool.registration import make_dm, make_gymnasium


def check_spaces(oracle: Any, pool: Any) -> None:
    """Compare the public spaces, allowing for MuJoCo's double controls."""
    assert pool.observation_space == oracle.observation_space
    actual, expected = pool.action_space, oracle.action_space
    if isinstance(expected, gym.spaces.Box):
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual.low, expected.low)
        np.testing.assert_allclose(actual.high, expected.high)
    else:
        assert actual == expected


def check_pair(state: GymnasiumResetReturn | GymnasiumStepReturn) -> None:
    """Compare two synchronous single-player slots including semantic info."""
    *fields, info = state
    np.testing.assert_array_equal(info["env_id"][:2], [0, 1])
    for field in fields:
        np.testing.assert_array_equal(field[0], field[1])
    for key, values in info.items():
        if key not in ("env_id", "players"):
            np.testing.assert_array_equal(values[0], values[1], err_msg=key)


def check_heuristic(
    policy: Heuristic,
    count: int,
    reset_oracle: Callable[[Any, np.ndarray, InfoDict], None],
    check_step: Callable[[Any, Any, GymnasiumStepReturn], float],
) -> list[Episode]:
    """Score randomized starts once each and replay seed 0 in Gymnasium."""
    seeds = [0, *range(count)]
    short_limit = 8
    with (
        closing(
            make_gymnasium(
                policy.task, num_envs=len(seeds), num_threads=4, seed=seeds
            )
        ) as pool,
        closing(gym.make(policy.task)) as oracle,
        closing(
            make_dm(policy.task, seed=1, max_episode_steps=short_limit)
        ) as dm,
    ):
        check_spaces(oracle, pool)
        space = pool.action_space
        initial = pool.reset()
        obs, info = initial
        check_pair(initial)
        assert np.any(obs[2:] != obs[0])
        reset_oracle(oracle, obs, info)
        np.testing.assert_array_equal(dm.reset().observation.obs[0], obs[2])
        limit = pool.config["max_episode_steps"]
        step = 0
        oracle_return = 0.0

        def advance(action: np.ndarray, ids: np.ndarray) -> GymnasiumStepReturn:
            nonlocal step, oracle_return
            step += 1
            assert step <= limit
            assert action.shape == (len(ids), *space.shape)
            if isinstance(space, gym.spaces.Box):
                assert ((space.low <= action) & (action <= space.high)).all()
            else:
                assert np.issubdtype(action.dtype, np.integer)
                assert (
                    (space.start <= action) & (action < space.start + space.n)
                ).all()
            native = pool.step(action, ids)
            state, reward, terminated, truncated, info = native
            assert np.isfinite(state).all() and np.isfinite(reward).all()
            np.testing.assert_array_equal(info["env_id"], ids)
            np.testing.assert_array_equal(info["elapsed_step"], step)
            np.testing.assert_array_equal(truncated, step == limit)
            if ids[0] == 0:
                check_pair(native)
                np.testing.assert_array_equal(action[0], action[1])
                oracle_return += check_step(oracle, action[0], native)
            # Replay seed 1 in a different pool and slot. A shorter time
            # limit must preserve the final transition and allow bootstrapping.
            if step <= short_limit:
                assert ids[2] == 2 and not terminated[2]
                ts = dm.step(action[2:3])
                np.testing.assert_array_equal(ts.observation.obs[0], state[2])
                assert ts.reward[0] == reward[2]
                assert ts.last()[0] == (step == short_limit)
                assert ts.discount[0] == 1
            return native

        episodes = policy._rollout(seeds, initial, advance)
        assert episodes[0] == episodes[1]
        # Native per-step rewards are float32, even for float64 physics.
        np.testing.assert_allclose(
            episodes[1].score, oracle_return, rtol=1e-6, atol=1e-4
        )
        # Explicitly reset one copy. Stepping the other finished slots must
        # reset them without losing the first observation or applying an action.
        explicit, _ = pool.reset(np.array([0]))
        ids = np.arange(1, len(seeds))
        again, reward, terminated, truncated, info = pool.step(
            policy(obs[1:], 0), ids
        )
        np.testing.assert_array_equal(info["env_id"], ids)
        np.testing.assert_array_equal(again[:1], explicit)
        assert not (terminated | truncated).any()
        assert not info["elapsed_step"].any() and not reward.any()
        assert np.any(again[0] != obs[0])
        action = policy(np.repeat(explicit, 2, axis=0), 0)
        check_pair(pool.step(action, np.array([0, 1])))
        return episodes[1:]
