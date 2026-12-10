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

"""Step-level SMAX alignment including both sides of asymmetric battles."""

from contextlib import closing
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jaxmarl.environments.smax.heuristic_enemy_smax_env import (
    HeuristicEnemySMAX,
)
from jaxmarl.environments.smax.smax_env import MAP_NAME_TO_SCENARIO, SMAX, State
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import envpool.jaxmarl.registration  # noqa: F401
from envpool.python.render_test_utils import render_array
from envpool.registration import make_gymnasium


def initial(oracle: Any, world: np.ndarray) -> Any:
    """Transfer only spawn positions and, for generated maps, the roster."""
    n = oracle.num_agents
    types = oracle.scenario
    if oracle.smacv2_unit_type_generation:
        types = jnp.asarray(world[-n:], jnp.uint8)
    elif types is None:
        types = jnp.zeros(n, jnp.uint8)
    return State(
        step=jnp.int32(0),
        done=jnp.bool_(False),
        unit_positions=jnp.asarray(world[: 10 * n].reshape(n, 10)[:, 1:3]),
        unit_alive=jnp.ones(n, dtype=bool),
        unit_teams=oracle.teams.astype(jnp.float32),
        unit_types=types,
        unit_health=oracle.unit_type_health[types],
        unit_weapon_cooldowns=jnp.zeros(n),
        prev_movement_actions=jnp.zeros((n, 2)),
        prev_attack_actions=jnp.zeros(n, jnp.int32),
    )


def headings(offsets: np.ndarray) -> np.ndarray:
    """Cardinal move toward each target, in SMAX action order."""
    x, y = offsets.T
    return np.argmax([y, x, -y, -x], axis=0)


def fight(oracle: Any, state: Any, masks: np.ndarray) -> np.ndarray:
    """Engage the nearest living opponent or focus fire on an available target."""
    pos = np.asarray(state.unit_positions)
    dead = ~np.asarray(state.unit_alive)
    teams = np.arange(len(pos)) >= oracle.num_allies
    offsets = pos[None] - pos[:, None]
    distances = np.linalg.norm(offsets, axis=-1)
    distances[(teams[:, None] == teams[None]) | dead[None]] = np.inf
    move = headings(offsets[np.arange(len(pos)), distances.argmin(axis=1)])
    can_fire = masks[:, 5:].any(axis=1)
    return np.where(
        dead, 4, np.where(can_fire, 5 + masks[:, 5:].argmax(axis=1), move)
    ).astype("i")


def battle_frame(env: Any, state: Any) -> np.ndarray:
    """Draw the last tick of the action, in the same coordinates as EnvPool."""
    fig = Figure(figsize=(8, 8), dpi=80)
    FigureCanvasAgg(fig)
    actions = dict(
        zip(env.agents, np.asarray(state.prev_attack_actions), strict=True)
    )
    im = env.init_render(
        fig.add_axes((0, 0, 1, 1)), (None, state, actions), 7, int(state.step)
    )
    return np.asarray(im.get_array())[..., :3]


def simulator(oracle: Any) -> Any:
    """Compile both the observations and a transition with shared shot timers."""
    agents = oracle.agents
    width = max(oracle.num_ally_actions, oracle.num_enemy_actions)

    @jax.jit
    def observe(state: Any) -> Any:
        obs = oracle.get_obs(state)
        mask = oracle.get_avail_actions(state)
        return (
            jnp.stack([obs[a] for a in agents]),
            oracle.get_world_state(state),
            jnp.stack([
                jnp.pad(mask[a], (0, width - mask[a].size)) for a in agents
            ]),
        )

    @jax.jit
    def advance(state: Any, actions: Any, cooldown: Any) -> Any:
        _, nxt, rewards, dones, _ = oracle.step_env(
            jax.random.key(7), state, dict(zip(agents, actions, strict=True))
        )
        # Each unit fires at most once in eight ticks. The oracle decides
        # who fires and computes all damage before we sync just the sampled
        # timers. Ordinary cooldown decay and every other field stay independent.
        timer = nxt.unit_weapon_cooldowns
        fired = (timer > state.unit_weapon_cooldowns - 0.49) & nxt.unit_alive
        nxt = nxt.replace(
            unit_weapon_cooldowns=jnp.where(fired, cooldown, timer)
        )
        return (
            nxt,
            jnp.stack([rewards[a] for a in agents]),
            dones["__all__"],
            jnp.where(fired, timer - cooldown, 0),
        )

    return observe, advance


class _SmaxTest(parameterized.TestCase):
    @parameterized.parameters(
        *(
            k
            for k, v in MAP_NAME_TO_SCENARIO.items()
            if v.smacv2_unit_type_generation
        )
    )
    def test_generated_rosters_and_formations(self, name: str) -> None:
        team = MAP_NAME_TO_SCENARIO[name].num_allies
        with closing(
            make_gymnasium(f"JaxMARL/SMAX/{name}", num_envs=4, seed=31)
        ) as pool:
            worlds = np.stack([
                pool.reset()[1]["world_state"] for _ in range(16)
            ])
        types = worlds[..., -2 * team :].reshape(16, 4, 2, team)
        np.testing.assert_array_equal(types[:, :, 0], types[:, :, 1])
        self.assertSetEqual(set(types.ravel()), set(range(6)))
        pos = worlds[..., : 20 * team].reshape(16, 4, 2, team, 10)[..., 1:3]
        for component in (pos, types):
            self.assertTrue(np.any(component[1:] != component[:1]))
            self.assertTrue(np.any(component[:, 1:] != component[:, :1]))
        # Half the games start mirrored around x=16, the rest have one
        # team in the center surrounded by the other. Collision separation
        # preserves reflection up to rounding.
        mirror = pos[:, :, 0] * [-1, 1] + [32, 0]
        reflected = np.all(np.abs(pos[:, :, 1] - mirror) < 1e-3, axis=(-2, -1))
        self.assertGreater(reflected.sum(), 8)
        self.assertLess(reflected.sum(), 56)

    @parameterized.parameters("", *MAP_NAME_TO_SCENARIO)
    def test_battles(self, name: str) -> None:
        opponent = HeuristicEnemySMAX(scenario=MAP_NAME_TO_SCENARIO.get(name))
        oracle = opponent._env
        observe, advance = simulator(oracle)
        choose = jax.jit(opponent.get_enemy_actions)
        key = jax.random.key(9)
        memory = opponent.get_enemy_policy_initial_state(key)
        for mode in ("SMAX", "HeuristicEnemySMAX"):
            task = "JaxMARL/" + mode + ("/" + name if name else "")
            with (
                self.subTest(task=task),
                closing(
                    make_gymnasium(task, seed=21, render_mode="rgb_array")
                ) as pool,
            ):
                obs, info = pool.reset()
                n = oracle.num_agents
                p = len(obs)
                state = initial(oracle, info["world_state"][0])
                for step in range(102):
                    expected, world, mask = map(np.asarray, observe(state))
                    np.testing.assert_array_equal(
                        info["players"]["terminated"], ~state.unit_alive[:p]
                    )
                    np.testing.assert_array_equal(
                        info["players"]["action_mask"], mask[:p]
                    )
                    np.testing.assert_allclose(
                        info["world_state"][0], world, atol=1e-4
                    )
                    np.testing.assert_allclose(obs, expected[:p], atol=2e-5)
                    if name == "2s3z" and p == n and step in (0, 6, 10):
                        frames = (
                            render_array(pool)[0],
                            battle_frame(oracle, state),
                        )
                        # Compare each team's visible disks independently
                        # of the white background and font rasterization.
                        for channel in (1, 2):
                            a, b = [
                                im[..., channel].astype(float) - im[..., 0] > 45
                                for im in frames
                            ]
                            self.assertGreater(
                                (a & b).sum(), 0.65 * (a | b).sum()
                            )
                    if bool(state.done):
                        break
                    # Dense, repeated collisions amplify tiny float32
                    # position differences. After comparing all outputs,
                    # rebase living positions every 24 simulation ticks.
                    if step and step % 3 == 0:
                        pos = info["world_state"][0, : 10 * n].reshape(n, 10)[
                            :, 1:3
                        ]
                        state = state.replace(
                            unit_positions=jnp.where(
                                state.unit_alive[:, None],
                                pos,
                                state.unit_positions,
                            )
                        )
                    actions = fight(oracle, state, mask)
                    obs, rew, term, trunc, info = pool.step(actions[:p])
                    if p < n:
                        enemy = info["enemy_action"][0]
                        # With multiple visible allies, pursuit can choose
                        # any of them. All other decisions are deterministic,
                        # including the headings of dead units seen in conic views.
                        picks, memory = choose(key, memory, expected[p:])
                        allies = expected[p:, :-10].reshape(n - p, n - 1, 13)[
                            :, -p:
                        ]
                        for move, agent, targets in zip(
                            enemy, opponent.enemy_agents, allies, strict=True
                        ):
                            ref = int(picks[agent])
                            visible = targets[targets[:, 0] > 0, 1:3]
                            if ref < 4 and len(visible) > 1:
                                self.assertIn(move, headings(visible))
                            else:
                                self.assertEqual(move, ref)
                        actions[p:] = enemy
                    timer = info["world_state"][0, 3 : 10 * n : 10]
                    state, rewards, done, jitter = advance(
                        state, actions, timer
                    )
                    self.assertLessEqual(np.max(np.abs(jitter)), 3 / 16 + 1e-5)
                    np.testing.assert_allclose(
                        rew, np.asarray(rewards)[:p], atol=1e-6
                    )
                    self.assertEqual(bool(term[0] or trunc[0]), bool(done))
                    self.assertEqual(trunc[0], step == 100)
                else:
                    self.fail("battle did not end")
        jax.clear_caches()

    def test_uninterrupted_heuristic(self) -> None:
        """One visible target leaves the built-in policy no ambiguous choices."""
        options = dict(
            num_allies=1,
            num_enemies=1,
            enemy_shoots=False,
            walls_cause_death=False,
        )
        oracle = HeuristicEnemySMAX(**options)
        key = jax.random.key(97)
        _, state = oracle.reset(key)
        with closing(
            make_gymnasium("JaxMARL/HeuristicEnemySMAX", **options)
        ) as pool:
            _, info = pool.reset()
            state = state.replace(
                state=initial(oracle._env, info["world_state"][0])
            )
            for step in range(101):
                move = (step // 4) % 4
                expected, state, rewards, dones, _ = oracle.step_env(
                    key, state, {"ally_0": move}
                )
                obs, r, term, trunc, info = pool.step(np.array([move]))
                np.testing.assert_allclose(
                    obs[0], expected["ally_0"], atol=2e-5
                )
                np.testing.assert_allclose(
                    info["world_state"][0], expected["world_state"], atol=1e-4
                )
                np.testing.assert_array_equal(r, [rewards["ally_0"]])
                self.assertFalse(term[0])
                self.assertEqual(trunc[0], bool(dones["__all__"]))
            self.assertTrue(trunc[0])

    def test_continuous_duel(self) -> None:
        options = dict(
            num_allies=1,
            num_enemies=1,
            action_type="continuous",
            observation_type="conic",
            use_self_play_reward=True,
            see_enemy_actions=False,
        )
        oracle = SMAX(**options)
        observe, advance = simulator(oracle)
        with closing(make_gymnasium("JaxMARL/SMAX", **options)) as pool:
            obs, info = pool.reset()
            state = initial(oracle, info["world_state"][0])
            for t in range(101):
                ref, _, mask = observe(state)
                np.testing.assert_allclose(obs, ref, atol=2e-5)
                if state.done:
                    break
                # Use probability endpoints to exercise both decoder
                # branches independently of the oracle's random sequence.
                actions = np.array(
                    [[1, 1, 0.8, 0], [1, 1, 0.8, 0.5]], np.float32
                )
                if mask[0, 5]:
                    actions[0] = [t % 2, 0, 0, 0]
                    # Return fire early. A unit killed while shooting hides
                    # its freshly sampled timer in the world state.
                    actions[1] = (
                        [1, 0, 0, 0] if ref[1, -10] >= 0.8 else [0, 1, 0, 0]
                    )
                obs, rew, term, trunc, info = pool.step(actions)
                state, r, done, jitter = advance(
                    state, actions, info["world_state"][0, [3, 13]]
                )
                self.assertLessEqual(np.max(np.abs(jitter)), 3 / 16 + 1e-5)
                np.testing.assert_array_equal(rew, r)
                self.assertEqual(term[0], bool(done))
                self.assertFalse(trunc[0])
            np.testing.assert_array_equal(rew, [1, -1])

    def test_shot_intervals(self) -> None:
        with closing(
            make_gymnasium(
                "JaxMARL/SMAX",
                num_allies=1,
                num_enemies=1,
                num_envs=256,
                num_threads=2,
            )
        ) as pool:
            _, info = pool.reset()
            for _ in range(7):
                ready = info["players"]["action_mask"][:, 5].reshape(-1, 2)
                moves = np.where(ready, 4, [1, 3])
                *_, info = pool.step(moves.ravel())
            self.assertTrue(info["players"]["action_mask"][:, 5].all())
            *_, info = pool.step(np.full(512, 5))
            world = info["world_state"]
            np.testing.assert_allclose(world[:, [0, 10]], 0.8)
            # Both marines fire at tick 0. Undo the next seven ticks of
            # decay. Upstream samples a uniform offset in [-1, 2) ticks.
            jitter = (world[:, [3, 13]] - 0.61) * 16 + 7
            self.assertGreaterEqual(jitter.min(), -1.00001)
            self.assertLessEqual(jitter.max(), 2.00001)
            np.testing.assert_allclose(jitter.mean(), 0.5, atol=0.16)
            np.testing.assert_allclose(jitter.std(), 3 / np.sqrt(12), atol=0.08)
            self.assertLess(abs(np.corrcoef(jitter.T)[0, 1]), 0.25)


if __name__ == "__main__":
    absltest.main()
