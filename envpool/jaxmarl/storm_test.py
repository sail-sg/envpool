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

"""STORM games with native spawns and independently evaluated moves and zaps."""

from contextlib import closing
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from absl.testing import absltest, parameterized
from jaxmarl.environments.storm.storm_env import STEP

import envpool.jaxmarl.registration  # noqa: F401
from envpool.python.render_test_utils import render_array
from envpool.registration import make_gymnasium


def players(name: str, state: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read player poses and stocks without using observation encoders."""
    if name == "storm":
        return np.asarray(state.agent_positions), np.asarray(
            state.agent_inventories
        )
    if name == "storm_2p":
        return np.array([state.red_pos, state.blue_pos]), np.array([
            state.red_inventory,
            state.blue_inventory,
        ])
    return np.asarray(state.agent_locs), np.asarray(state.agent_invs)


def initial(name: str, state: Any, info: dict) -> Any:
    """Place the oracle's players and coins at the sampled reset locations."""
    grid = np.zeros_like(state.grid)
    pose = jnp.asarray(info["pose"], dtype=grid.dtype)
    coins = info["coins"][0]
    first, second = (jnp.asarray(c[:, :2], dtype=grid.dtype) for c in coins)
    matrix = name == "storm_np"
    grid[tuple(pose[:, :2].T)] = np.arange(len(pose)) + (5 if matrix else 1)
    grid[tuple(first.T)] = 9 if name == "storm" else 3
    grid[tuple(second.T)] = 10 if name == "storm" else 4
    state = state.replace(grid=jnp.asarray(grid))
    if name == "storm":
        np.testing.assert_array_equal(first, state.coin_coop)
        np.testing.assert_array_equal(second, state.coin_defect)
        return state.replace(
            agent_positions=pose,
            coin_timer_coop=jnp.array(coins[0, :, 2]),
            coin_timer_defect=jnp.array(coins[1, :, 2]),
        )
    if name == "storm_2p":
        np.testing.assert_array_equal(first, state.red_coins)
        np.testing.assert_array_equal(second, state.blue_coins)
        np.testing.assert_array_equal(pose[:, :2].sum(0), 7)
        return state.replace(red_pos=pose[0], blue_pos=pose[1])
    return state.replace(agent_locs=pose, red_coins=first, blue_coins=second)


def duel(name: str, state: Any, reverse: bool) -> np.ndarray:
    """Collect one resource each, then meet face to face on adjacent cells."""
    pose, inv = players(name, state)
    grid = np.asarray(state.grid)
    moves = np.full(2, 3 if name == "storm_np" else 4, dtype=np.int32)
    directions = np.asarray(STEP)[:, :2]
    both = inv.any(axis=1).all()
    for i, (x, y, d) in enumerate(pose):
        if not both and inv[i].any():
            continue
        delta = pose[1 - i, :2] - [x, y]
        adjacent = np.abs(delta).sum() == 1
        if not both:
            targets = np.argwhere(
                np.isin(grid, (9, 10) if name == "storm" else (3, 4))
            )
            offsets = targets - [x, y]
            # Pick a nearest coin whose first step is not blocked.
            for target in offsets[np.argsort(np.abs(offsets).sum(1))]:
                if not target.any():
                    return moves
                direction = (directions @ target).argmax()
                if not np.array_equal(directions[direction], delta):
                    delta = target
                    break
        direction = (directions @ delta).argmax()
        if direction != d:
            moves[i] = 1 if (d - direction) % 4 == 1 else 0
            return moves
        if not (both and adjacent):
            moves[i] = 2
            return moves
    if name == "storm":
        moves[:] = 3
    else:
        moves[int(reverse)] = 4 if name == "storm_np" else 3
    return moves


def compare_obs(name: str, actual: Any, expected: Any) -> None:
    """Stack seats along the leading dimension used by EnvPool."""
    if name == "storm":
        expected = dict(expected, inventory=expected["inventory"].T)
    elif name == "storm_2p":
        expected = {k: np.stack([x[k] for x in expected]) for k in actual}
    jax.tree.map(
        lambda a, b: np.testing.assert_array_equal(
            a, np.asarray(b), strict=True
        ),
        actual,
        expected,
    )


class _StormTest(parameterized.TestCase):
    def test_grid_contest_with_first_seat(self) -> None:
        with closing(
            make_gymnasium(
                "JaxMARL/storm", num_agents=3, num_envs=256, num_threads=2
            )
        ) as pool:
            _, info = pool.reset()
            poses = info["pose"].reshape(-1, 3, 3)
            # Face the first two players across one vacant cell.
            selected = np.all(poses[:, :2, :2] == [[0, 0], [0, 2]], axis=(1, 2))
            moves = np.full(poses.shape[:2], 4)
            for _ in range(3):
                moves[:, :2] = np.where(poses[:, :2, 2] == [0, 2], 4, 0)
                *_, info = pool.step(moves.ravel())
                poses = info["pose"].reshape(-1, 3, 3)
            moves[:, :2] = 2
            *_, info = pool.step(moves.ravel())
            columns = info["pose"].reshape(-1, 3, 3)[selected, :2, 1]
            # Both move or both stay in upstream's pairwise vote with seat 0.
            self.assertSetEqual(set(map(tuple, columns)), {(0, 2), (1, 1)})

    @parameterized.parameters(
        ("storm", 2),
        ("storm_2p", 2),
        ("storm_np", 2),
        ("storm", 8),
        ("storm_np", 16),
    )
    def test_matches(self, name: str, n: int) -> None:
        crowd = name == "storm_np" and n > 2
        # Keep multiplayer interactions visible until the round ends. The
        # two-player duels exercise the usual five-step timeout and respawn.
        options = {"freeze_penalty": 152} if crowd else {}
        oracle = jaxmarl.make(name, num_agents=n, **options)
        advance = jax.jit(oracle.step_env)
        observe = jax.jit(oracle.get_obs)
        rng = np.random.default_rng(71)
        key = jax.random.key(9)
        _, empty = oracle.reset(key)
        timers = []
        with closing(
            make_gymnasium(
                "JaxMARL/" + name,
                num_agents=n,
                seed=23,
                render_mode="rgb_array",
                **options,
            )
        ) as pool:
            for game in range(3 if n == 2 else 1):
                obs, info = pool.reset()
                state = initial(name, empty, info)
                compare_obs(name, obs, observe(state))
                strike = None
                for t in range(1, 153):
                    _, inv = players(name, state)
                    if game and strike is None:
                        moves = duel(name, state, game == 2)
                    else:
                        # Long games exercise collection, view rotation, beams,
                        # collisions and the horizon. Short games force combat.
                        choices = (
                            3
                            if crowd or inv.any(axis=1).sum() >= 2
                            else oracle.num_actions
                        )
                        moves = rng.integers(choices, size=n, dtype=np.int32)
                        if crowd:
                            # A single zapper avoids stochastic ties.
                            moves[t % n] = rng.integers(4, 8)
                    obs, rew, term, trunc, info = pool.step(moves)
                    reset = t == 152 or (strike and t == strike + 5)
                    # A contested move has multiple legal winners. Match the
                    # stochastic branch by pose, then check every output.
                    for seed in range(48):
                        expected, next_state, r, d, data = advance(
                            jax.random.key(seed), state, moves
                        )
                        if reset or np.array_equal(
                            info["pose"], players(name, next_state)[0]
                        ):
                            break
                    else:
                        self.fail(f"illegal movement at {t}")
                    np.testing.assert_allclose(rew, np.asarray(r), atol=1e-6)
                    self.assertFalse(term[0])
                    self.assertEqual(trunc[0], bool(d["__all__"]))
                    self.assertEqual(info["inner_episode_done"][0], t == 152)
                    if name == "storm_np":
                        np.testing.assert_allclose(
                            info["coin_ratio"][0], data["coin_ratio"], atol=1e-7
                        )
                    if t == 152:
                        self.assertTrue(trunc[0])
                        self.assertEqual(game, 0)
                        compare_obs(
                            name, obs, observe(initial(name, next_state, info))
                        )
                        break
                    if reset:
                        self.assertTrue(game)
                        self.assertFalse(np.any(players(name, next_state)[1]))
                        if name != "storm_np":
                            np.testing.assert_array_equal(obs["inventory"], 0)
                        break
                    compare_obs(name, obs, expected)
                    if name == "storm":
                        # Verify the entire countdown and its effect on the
                        # board before replacing only freshly drawn timers.
                        old = np.array([
                            state.coin_timer_coop,
                            state.coin_timer_defect,
                        ])
                        new = info["coins"][0, :, :, 2]
                        np.testing.assert_array_equal(
                            new[old > 1], old[old > 1] - 1
                        )
                        timers.extend(new[old == 1].tolist())
                        next_state = next_state.replace(
                            coin_timer_coop=jnp.asarray(new[0]),
                            coin_timer_defect=jnp.asarray(new[1]),
                        )
                    state = next_state
                    if game and strike is None:
                        freeze = (
                            state.agent_freezes
                            if name == "storm"
                            else state.freeze
                        )
                        if np.asarray(freeze).max() > 0:
                            strike = t
                    if game == 1 and (t == 2 or strike == t):
                        # Upstream draws its progress bars with int8(255), an
                        # overflow error on NumPy 2. Compare the board and
                        # inventory at the real state with the clock hidden.
                        ref = oracle.render(state.replace(step=0))[:-64]
                        frame = render_array(pool)[0, :-64]
                        err = np.abs(frame.astype(float) - ref)
                        tile = err.reshape(-1, 32, 10, 32, 3).mean((1, 3, 4))
                        self.assertLess(tile.max(), 8)
        if name == "storm":
            self.assertSetEqual(set(timers), set(range(3, 10)))
        jax.clear_caches()


if __name__ == "__main__":
    absltest.main()
