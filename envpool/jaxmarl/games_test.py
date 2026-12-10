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

"""Action-driven comparisons for the repeated coin game and switch riddle."""

from contextlib import closing

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from absl.testing import absltest, parameterized

import envpool.jaxmarl.registration  # noqa: F401
from envpool.python.render_test_utils import render_array
from envpool.registration import make_gymnasium


class _GamesTest(parameterized.TestCase):
    def test_coin_locations(self) -> None:
        with closing(make_gymnasium("JaxMARL/coin_game", num_envs=16)) as pool:
            boards = np.concatenate([
                pool.reset()[0][::2].reshape(16, 9, 4) for _ in range(10)
            ])
        np.testing.assert_array_equal(boards.sum(axis=1), 1)
        # Both players and both coins can reach every cell and can overlap.
        cells = boards.argmax(axis=1)
        i, j = np.triu_indices(4, 1)
        self.assertTrue((boards.sum(axis=0) > 0).all())
        self.assertTrue((cells[:, i] == cells[:, j]).any(axis=0).all())

    def test_switch_riddle(self) -> None:
        key = jax.random.key(0)
        oracle = jaxmarl.make("switch_riddle")
        outcomes = set()
        with closing(make_gymnasium("JaxMARL/switch_riddle")) as pool:
            for game in range(32):
                _, state = oracle.reset(key)
                obs, _ = pool.reset()
                t = 0
                while True:
                    # The occupant is freshly sampled. Everything else,
                    # including the bulb and visit history, stays independent.
                    (seat,) = np.flatnonzero(obs[:, 0])
                    state = state.replace(agent_in_room=jnp.int32(seat))
                    expected = np.array(list(oracle.get_obs(state).values()))
                    np.testing.assert_array_equal(obs, expected, strict=True)
                    if state.done:
                        break
                    moves = np.full(3, 2)
                    moves[seat] = 2 if t == game % 7 else t % 2
                    obs, rew, term, trunc, _ = pool.step(moves)
                    _, state, r, d, _ = oracle.step_env(
                        key, state, dict(zip(oracle.agents, moves, strict=True))
                    )
                    np.testing.assert_array_equal(rew, list(r.values()))
                    self.assertEqual(term[0], moves[seat] == 2)
                    self.assertEqual(
                        bool(term[0] or trunc[0]), bool(d["__all__"])
                    )
                    if state.done:
                        outcomes.add(int(rew[0]))
                    t += 1
            self.assertSetEqual(outcomes, {-1, 0, 1})

    @parameterized.parameters(False, True)
    def test_coins(self, relative: bool) -> None:
        kwargs = (
            dict(
                cnn=True,
                egocentric=True,
                shared_rewards=True,
                payoff_matrix=[[2, 1, -3], [4, 3, -2]],
            )
            if relative
            else {}
        )
        oracle = jaxmarl.make("coin_game", **kwargs)
        key = jax.random.key(8)
        _, state = oracle.reset(key)
        rng = np.random.default_rng(7)
        names = ("red_pos", "blue_pos", "red_coin_pos", "blue_coin_pos")
        with closing(
            make_gymnasium(
                "JaxMARL/coin_game", render_mode="rgb_array", **kwargs
            )
        ) as pool:
            obs, _ = pool.reset()
            redraw = np.ones(4, dtype=bool)
            for t in range(101):
                board = obs[0].reshape(9, 4)
                cells = np.stack(divmod(board.argmax(0), 3), axis=1)
                if relative:
                    cells = (cells - 1 + np.asarray(state.red_pos)) % 3
                # Share only those locations that were resampled. In
                # particular, never replace a player move or stationary coin.
                state = state.replace(**{
                    names[i]: jnp.asarray(cells[i], jnp.int32)
                    for i in np.flatnonzero(redraw)
                })
                expected = np.array(list(oracle.get_obs(state).values()))
                np.testing.assert_array_equal(obs, expected, strict=True)
                if not relative and t % 19 == 0:
                    image = render_array(pool)[0].reshape(3, 120, 3, 120, 3)
                    for p, channel in enumerate((0, 2)):
                        occupied = (image[..., channel] > image[..., 1]).any(
                            axis=(1, 3)
                        )
                        coords = board[:, p::2].any(-1).reshape(3, 3)
                        np.testing.assert_array_equal(occupied, coords.T[::-1])
                if t == 100:
                    break
                moves = rng.integers(5, size=2)
                obs, rew, term, trunc, info = pool.step(moves)
                _, nxt, r, d, data = oracle.step_env(
                    key, state, dict(zip(oracle.agents, moves, strict=True))
                )
                np.testing.assert_array_equal(rew, list(r.values()))
                self.assertFalse(term[0])
                self.assertEqual(trunc[0], bool(d["__all__"]))
                reset = bool(data["inner_episode_done"])
                self.assertEqual(info["inner_episode_done"][0], reset)
                redraw[:] = reset
                for i, coin in enumerate(
                    (state.red_coin_pos, state.blue_coin_pos), 2
                ):
                    redraw[i] |= any(
                        np.array_equal(p, coin)
                        for p in (nxt.red_pos, nxt.blue_pos)
                    )
                state = nxt
            self.assertTrue(trunc[0])


if __name__ == "__main__":
    absltest.main()
