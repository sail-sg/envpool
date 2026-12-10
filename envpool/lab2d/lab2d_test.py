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
"""Compare the native joint games with the pinned Lab2D and Melting Pot APIs."""

import itertools
import os
from collections import deque
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import dmlab2d
import numpy as np
from absl.testing import absltest, parameterized
from meltingpot import substrate
from meltingpot.configs import scenarios
from meltingpot.configs.substrates import coins
from meltingpot.scenario import PERMITTED_OBSERVATIONS
from meltingpot.utils.policies.policy import Policy
from meltingpot.utils.scenarios.scenario import build_scenario
from meltingpot.utils.substrates import builder

import envpool.lab2d as lab2d
import envpool.lab2d.registration  # noqa: F401
from envpool.lab2d import INDEX
from envpool.lab2d.policies import ScenarioBots
from envpool.python.seed_test_utils import (
    check_seeded_resets,
    check_seeded_rollouts,
    registered_task_ids,
)
from envpool.registration import make_dm, make_gymnasium, make_spec

_SCENARIOS = scenarios.SCENARIO_CONFIGS


def _rollout_tasks() -> list[str]:
    presets = {(s.substrate, s.roles): key for key, s in _SCENARIOS.items()}
    for name in substrate.SUBSTRATES:
        roles = tuple(substrate.get_config(name).default_player_roles)
        presets[name, roles] = name
    return [f"Lab2D/{name}" for name in INDEX["levels"]] + [
        f"MeltingPot/{name}" for name in sorted(presets.values())
    ]


def _reset(oracle: Any, seed: int) -> Any:
    # Both drivers call the same engine. Transfer the native start seed,
    # leaving the upstream environment to simulate every subsequent frame.
    start = dmlab2d.Lab2d.start
    with patch.object(
        dmlab2d.Lab2d,
        "start",
        lambda game, episode, **kw: start(game, episode, int(seed)),
    ):
        return oracle.reset()


def _substrate(name: str, roles: tuple[str, ...], obs: Any) -> Any:
    """Synchronize only build-time randomness before calling the official API."""
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                builder,
                "builder",
                partial(builder.builder, env_seed=int(obs.seeds[0, 0])),
            )
        )
        # Lab2D accepts a path relative to its runfiles root on every platform.
        root = Path(substrate.__file__).parent.parent
        path = Path(os.path.relpath(root, builder._DMLAB2D_ROOT)).as_posix()
        stack.enter_context(patch.object(builder, "_MELTINGPOT_ROOT", path))
        if name == "coins":
            colors, layout = obs.variant[0]
            config = substrate.get_config(name)
            pair = list(itertools.permutations(coins.COIN_PALETTES, 2))[colors]
            x, y = divmod(layout, config.max_height - config.min_height + 1)
            stack.enter_context(
                patch.object(coins.random, "sample", return_value=pair)
            )
            stack.enter_context(
                patch.object(
                    coins.random,
                    "randint",
                    side_effect=[
                        int(config.min_width + x),
                        int(config.min_height + y),
                    ],
                )
            )
        return substrate.build(name, roles=roles)


class _Bot(Policy):
    """Give both drivers an identical recurrent, observation-dependent policy."""

    def __init__(self, n: int) -> None:
        self.n = n

    def initial_state(self) -> int:
        return 0

    def step(self, timestep: Any, prev_state: int) -> tuple[int, int]:
        obs = timestep.observation
        if "READY_TO_SHOOT" in obs:
            assert isinstance(obs["READY_TO_SHOOT"], np.ndarray)
        value = int(obs["RGB"][0, 0, 0]) + int(obs["WORLD.RGB"][0, 0, 1])
        # Seats using the same policy still have different view histories.
        action = (value + prev_state) % self.n
        return action, action + 1

    def close(self) -> None:
        pass


def _equal(a: np.ndarray, b: np.ndarray, label: str = "") -> None:
    if a.dtype != b.dtype or not np.array_equal(a, b):
        np.testing.assert_array_equal(a, b, strict=True, err_msg=label)


class _Lab2DTest(parameterized.TestCase):
    """Check channels, controls, rewards and world views over whole episodes."""

    def test_registry(self) -> None:
        levels = Path(dmlab2d.__file__).parent / "lib/game_scripts/levels"
        self.assertSetEqual(
            {p.parent.name for p in levels.glob("*/init.lua")},
            {name for name in INDEX["levels"] if ":" not in name},
        )
        expected = {
            f"MeltingPot/{k}" for k in substrate.SUBSTRATES | _SCENARIOS.keys()
        }
        expected.update(f"Lab2D/{k}" for k in INDEX["levels"])
        self.assertSetEqual(set(registered_task_ids("envpool.lab2d")), expected)

    @parameterized.parameters(*_rollout_tasks())
    def test_seeded_rollouts(self, task: str) -> None:
        # Stress the game with identical controls across seeds once per
        # role assignment. test_meltingpot and make_test check each scenario
        # separately, including its seat-specific policy choices.
        check_seeded_resets(
            self,
            task,
            render_mode="rgb_array",
            extra_state=lambda pool: pool.render([0, 1]),
            field_expectations={"obs": (True,) * 3},
            min_resets=3,
        )
        check_seeded_rollouts(self, task)

    def test_factory_delivery(self) -> None:
        # Use the shipped Lua scripts with one active hopper and a blue cube
        # on the input tile. Its two dispensed apples must both be edible.
        settings = lab2d._read("factory_commons__either_or")["presets"][0][
            "variants"
        ][0]
        settings["simulation.map"] = (
            "_____\n!lt |\n!O# |\n! z |\n! x |\n!   |\n_____"
        )
        settings["simulation.charPrefabMap.O.list.3"] = "blue_cube_live"
        settings[
            "simulation.prefabs.hopper_indicator_blue_cube.components.1.kwargs.initialState"
        ] = "blue_cube_indicator"
        raw = dmlab2d.Lab2d(str(lab2d._ROOT), settings)
        seats = range(1, 4)
        env = dmlab2d.Environment(raw, [f"{p}.REWARD" for p in seats], seed=1)
        self.addCleanup(env.close)
        env.reset()
        rng = np.random.default_rng(123)
        reward = 0
        for i in range(250):
            action = {
                f"{p}.move": rng.integers(5) if i >= 20 else 0 for p in seats
            }
            reward += sum(env.step(action).observation.values())
        self.assertEqual(reward, 2)

    def test_coins_layout_and_palette(self) -> None:
        task = "MeltingPot/coins_0"
        config = substrate.get_config("coins")
        palettes = list(itertools.permutations(coins.COIN_PALETTES, 2))
        ids = np.arange(32, dtype=np.int32)
        env: Any = make_gymnasium(
            task, num_envs=len(ids), num_threads=4, render_mode="rgb_array"
        )
        _, first = env.reset()
        # The map is padded with black, so its non-black outer walls measure
        # the dimensions selected by the builder independently of spawn pose.
        worlds = env.render(ids)
        _equal(env.render([2, 0, 1]), worlds[[2, 0, 1]])
        colors, maps = first["variant"].T
        widths, heights = np.divmod(
            maps, config.max_height - config.min_height + 1
        )
        for choices in (colors, widths, heights):
            self.assertGreater(len(set(choices)), 3)
        for i, image in enumerate(worlds):
            self.assertEqual(
                image[0].any(axis=1).sum(),
                (widths[i] + config.min_width + 2) * 8,
            )
            self.assertEqual(
                image[:, 0].any(axis=1).sum(),
                (heights[i] + config.min_height + 2) * 8,
            )
            visible = {
                name
                for name, palette in coins.COIN_PALETTES.items()
                if (image == palette["*"][:3]).all(axis=-1).any()
            }
            self.assertSetEqual(visible, set(palettes[colors[i]]))
        _, second = env.reset()
        _equal(first["variant"], second["variant"])

    def test_batched_scenario(self) -> None:
        env: Any = make_dm(
            "MeltingPot/coins_0", num_envs=2, seed=7, max_episode_steps=3
        )
        n = env.action_spec().num_values

        class CountingBot(_Bot):
            def __init__(self, name: str) -> None:
                self.bot_id = env.config["bots"][1].index(name)

            def step(self, timestep: Any, prev_state: int) -> tuple[int, int]:
                return self.bot_id + prev_state, prev_state + 1

        ts = env.reset()
        for invalid in (-1, n):
            with self.assertRaises(ValueError):
                env.step(np.full(4, invalid, np.int32))
        with ScenarioBots(env, CountingBot) as bots:
            with self.assertRaises(ValueError):
                bots.actions(ts, np.array([1]))
            step = np.zeros(2, np.int32)
            for i in range(10):
                _equal(ts.first(), step == 0)
                _equal(ts.last(), step == 3)
                np.testing.assert_array_equal(
                    ts.discount, np.repeat(step != 0, 2)
                )
                focal = np.where(ts.last(), -1, i % n)
                if i == 1:
                    with self.assertRaises(ValueError):
                        bots.actions(ts, np.array([1, -1]))
                    # A failure in the second match must not advance the first.
                    for failure in (ValueError, (n, 4)):
                        with (
                            patch.object(
                                CountingBot,
                                "step",
                                side_effect=[(0, 4), failure],
                            ),
                            self.assertRaises(ValueError),
                        ):
                            bots.actions(ts, focal)
                action = bots.actions(ts, focal)
                ids = ts.observation.players.bot_id[1::2]
                _equal(action[1::2], np.where(ts.last(), 0, ids + step))
                step = (step + 1) % 4
                if i == 4:
                    # After both auto-reset, advance match 0 and reset match 1
                    # again. Their bots must keep separate recurrent states.
                    env.send(action[:2], np.array([0], np.int32))
                    ts = env.reset(np.array([1], np.int32))
                    step[1] = 0
                else:
                    ts = env.step(action)

    def test_invalid_action_and_short_limit(self) -> None:
        with self.assertRaises(ValueError):
            make_spec("Lab2D/pushbox", num_players=2)
        with self.assertRaises(ValueError):
            make_spec("MeltingPot/coins", roles=["default"])
        env: Any = make_gymnasium(
            "Lab2D/clean_up", num_players=2, max_episode_steps=1
        )
        obs, _ = env.reset()
        self.assertTrue(all(v.flags.aligned for v in obs.values()))
        action = np.zeros((2, 4), np.int32)
        with self.assertRaises(ValueError):
            env.step(action + 5)
        _, _, terminated, truncated, _ = env.step(action)
        self.assertFalse(terminated[0])
        self.assertTrue(truncated[0])

    @parameterized.parameters(*INDEX["levels"])
    def test_levels(self, name: str) -> None:
        game, _, variant = name.partition(":")
        players = min(3, INDEX["levels"][name])
        env: Any = make_gymnasium(
            f"Lab2D/{name}", num_players=players, render_mode="rgb_array"
        )
        settings = {"levelName": game}
        if variant:
            settings["simulation.mapName"] = variant
        if players > 1:
            settings["numPlayers"] = str(players)
        raw = dmlab2d.Lab2d(builder._DMLAB2D_ROOT, settings)
        ref = dmlab2d.Environment(raw, raw.observation_names())
        self.addCleanup(ref.close)
        obs, info = env.reset()
        ts = _reset(ref, info["seeds"][0, 1])
        prefixes = (
            [f"{p + 1}." for p in range(players)] if players > 1 else [""]
        )
        names = [
            prefix + key
            for prefix in prefixes
            for key in env.config["level"].controls
        ]
        self.assertCountEqual(names, ref.action_spec())
        env.action_space.seed(13)
        for step in itertools.count():
            if step in (0, 1, 20) or ts.last():
                _equal(env.render()[0], ts.observation["WORLD.RGB"])
            for key, value in ts.observation.items():
                prefix, channel = key.split(".")
                if prefix.isdecimal():
                    if channel == "REWARD":
                        continue
                    index = int(prefix) - 1
                    _equal(obs[channel][index], value, key)
                elif channel in obs:
                    if channel != "RGB" or players == 1:
                        _equal(obs[channel][0], value, key)
                else:
                    if channel == "TEXT":
                        value = np.frombuffer(value.item(), dtype=np.uint8)
                    _equal(info[prefix][channel][0], value, key)
            if ts.last():
                break
            action = np.stack([env.action_space.sample() for _ in prefixes])
            obs, reward, terminated, truncated, info = env.step(action)
            ts = ref.step(dict(zip(names, action.ravel(), strict=True)))
            self.assertEqual(terminated[0], ts.last())
            self.assertFalse(truncated[0])
            expected = (
                [ts.observation[k + "REWARD"] for k in prefixes]
                if players > 1
                else [ts.reward]
            )
            _equal(reward, np.asarray(expected, np.float32))

    @parameterized.parameters(*sorted(substrate.SUBSTRATES | _SCENARIOS.keys()))
    def test_meltingpot(self, name: str) -> None:
        config = _SCENARIOS.get(name)
        game = config.substrate if config else name
        roles = (
            config.roles
            if config
            else tuple(substrate.get_config(game).default_player_roles)
        )
        copies = 2 if config else 1
        ids = list(range(copies))
        env: Any = make_dm(
            f"MeltingPot/{name}",
            num_envs=copies,
            seed=[42] * copies,
            render_mode="rgb_array",
        )
        actual = env.reset()
        ref = _substrate(game, roles, actual.observation)
        full: deque[Any] = deque(maxlen=1)
        ref.observables().timestep.subscribe(full.append)
        n = ref.action_spec()[0].num_values
        self.assertEqual(env.action_spec().num_values, n)
        self.assertEqual(tuple(env.config["roles"]), roles)
        focal = np.ones(len(roles), bool)
        if config:
            focal = np.asarray(config.is_focal)
            rosters = env.config["bots"]
            for p, role in enumerate(roles):
                self.assertCountEqual(
                    rosters[p], () if focal[p] else config.bots_by_role[role]
                )
            bots = ScenarioBots(env, lambda _: _Bot(n))
            self.addCleanup(bots.close)
            ref = build_scenario(
                substrate=ref,
                bots={
                    key: _Bot(n)
                    for key in set().union(*config.bots_by_role.values())
                },
                bots_by_role=config.bots_by_role,
                roles=roles,
                is_focal=config.is_focal,
                permitted_observations=PERMITTED_OBSERVATIONS,
            )
        self.addCleanup(ref.close)
        fields = {
            k[4:] for k in env.spec.state_array_spec if k.startswith("obs:")
        }
        rng = np.random.default_rng(42)
        # Play substrates to termination. Replay two episodes for every
        # scenario, including each seat's bot and its recurrent state.
        # The oracle advances the init seed independently on the next reset.
        for episode, limit in enumerate((32 if config else None, 16)):
            if episode:
                actual = env.reset()
            ts = _reset(ref, actual.observation.seeds[0, 1])
            players = actual.observation.players
            np.testing.assert_array_equal(
                players.id, np.tile(np.arange(len(roles)), copies)
            )
            np.testing.assert_array_equal(
                players.bot_id < 0, np.tile(focal, copies)
            )
            if config:
                _equal(
                    players.bot_id[: len(roles)], players.bot_id[len(roles) :]
                )
            self.assertSetEqual(fields, set(ts.observation[0]) - {"WORLD.RGB"})

            for step in itertools.count():
                _equal(actual.observation.players.bot_id, players.bot_id)
                self.assertTrue(np.all(actual.step_type == ts.step_type))
                self.assertTrue(np.all(actual.discount == ts.discount))
                _equal(
                    actual.reward,
                    np.tile(np.asarray(full[0].reward, np.float32), copies),
                )
                for key in full[0].observation[0]:
                    if key == "WORLD.RGB":
                        if step in (0, 1, 32, limit) or ts.last():
                            for image in env.render(ids):
                                _equal(image, full[0].observation[0][key])
                        continue
                    expected = np.asarray([
                        seat[key] for seat in full[0].observation
                    ])
                    if key in fields:
                        value = getattr(actual.observation, key)
                    else:
                        value = getattr(actual.observation.background, key)
                        expected[focal] = 0
                    for match in range(copies):
                        begin = match * len(roles)
                        _equal(value[begin : begin + len(roles)], expected, key)
                if ts.last() or step == limit:
                    break
                action = rng.integers(
                    n, size=np.count_nonzero(focal), dtype=np.int32
                )
                actual = env.step(
                    bots.actions(actual, np.tile(action, copies))
                    if config
                    else action
                )
                ts = ref.step(action)


if __name__ == "__main__":
    absltest.main()
