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
"""Registry, batched play and unsynchronized seed checks across PettingZoo."""

from contextlib import closing
from typing import Any

import numpy as np
import pettingzoo
from absl.testing import absltest
from envpool.pettingzoo.catalog import TASKS

import envpool.pettingzoo.registration  # noqa: F401
from envpool.python.seed_test_utils import (
    check_seeded_resets,
    registered_task_ids,
)
from envpool.registration import make_gymnasium


class _PettingZooTest(absltest.TestCase):
    def test_registry(self) -> None:
        self.assertCountEqual(
            TASKS,
            [
                task
                for task in pettingzoo.aec_registry
                if not task.startswith("mpe/")
            ],
        )
        self.assertCountEqual(
            envpool.pettingzoo.TASKS.values(),
            registered_task_ids("envpool.pettingzoo"),
        )

    def test_batched_rollouts(self) -> None:
        for alias, task in TASKS.items():
            with (
                self.subTest(task=task),
                closing(
                    make_gymnasium(
                        task,
                        num_envs=2,
                        # Multi-Agent ALE and Hanabi normally interpret
                        # 0 and -1 respectively as requests for entropy.
                        seed=[0, -1],
                        num_threads=2,
                        render_mode="rgb_array",
                    )
                ) as pool,
                closing(
                    make_gymnasium(
                        alias,
                        num_envs=2,
                        seed=[-1, 0],
                        num_threads=1,
                        render_mode="rgb_array",
                    )
                ) as other,
            ):
                self._play(pool, other, alias)

    def _play(self, pool: Any, other: Any, alias: str) -> None:
        """Recreate both seeded streams in reverse order via the alias."""

        def check_reversed(actual: np.ndarray, expected: np.ndarray) -> None:
            np.testing.assert_array_equal(
                actual,
                np.roll(expected, len(expected) // 2, axis=0),
                strict=True,
            )

        rng = np.random.default_rng(19)
        n = pool.config["max_num_players"]
        parallel = alias in pettingzoo.parallel_registry
        varied = False
        for _ in range(2):
            obs, info = pool.reset()
            target, ref_info = other.reset()
            self.assertEqual("current_player" in info, not parallel)
            self.assertLen(obs, 2 * n)
            for i in range(41):
                if i in (0, 21, 40):
                    frame = pool.render([1, 0])
                    self.assertEqual(frame.dtype, np.uint8)
                    self.assertEqual((len(frame), frame.shape[-1]), (2, 3))
                    np.testing.assert_array_equal(frame, other.render([0, 1]))
                check_reversed(obs, target)
                for key, value in info["players"].items():
                    if key != "env_id":
                        check_reversed(value, ref_info["players"][key])
                if not parallel:
                    check_reversed(
                        info["current_player"], ref_info["current_player"]
                    )
                varied |= not np.array_equal(obs[:n], obs[n:])
                if i == 40:
                    break
                if parallel:
                    shape = (n, *pool.action_space.shape)
                    if hasattr(pool.action_space, "n"):
                        a = rng.integers(
                            pool.action_space.n, size=shape, dtype=np.int32
                        )
                    else:
                        a = rng.uniform(-1, 1, shape).astype(np.float32)
                    actions = np.concatenate([a, a])
                else:
                    masks = info["players"]["action_mask"].reshape(2, n, -1)
                    current = info["current_player"]
                    legal = masks[np.arange(2), current]
                    actions = np.array(
                        [
                            rng.choice(np.flatnonzero(row)) if row.any() else 0
                            for row in legal
                        ],
                        np.int32,
                    )
                result = pool.step(actions)
                other_step = other.step(
                    actions if parallel else actions[::-1].copy()
                )
                obs, info = result[0], result[-1]
                target, ref_info = other_step[0], other_step[-1]
                for actual, expected in zip(
                    result[1:4], other_step[1:4], strict=True
                ):
                    check_reversed(actual, expected)
        # Both games start with identical pixels or entities. Serves and
        # zombie spawns have to change a real trajectory with identical controls.
        if alias.startswith((
            "butterfly/cooperative_pong-",
            "butterfly/knights_archers_zombies-",
        )):
            self.assertTrue(varied)

    def test_action_batches(self) -> None:
        with closing(
            make_gymnasium("classic/tictactoe-v3", num_envs=2)
        ) as pool:
            pool.reset()
            with self.assertRaises(ValueError):
                pool.step(np.array([4], np.int32))
            with self.assertRaises(ValueError):
                pool.step(np.array([4, 9], np.int32))
            result = pool.step(np.array([4, 7], np.int32))
            np.testing.assert_array_equal(result[-1]["current_player"], [1, 1])

        with closing(
            make_gymnasium("butterfly/pistonball-v6", render_mode="rgb_array")
        ) as pool:
            with self.assertRaisesRegex(RuntimeError, "reset before rendering"):
                pool.render()
            pool.reset()
            with self.assertRaises(ValueError):
                pool.step(np.zeros((1, 1), np.float32))
            valid = np.zeros((pool.config["n_pistons"], 1), np.float32)
            with self.assertRaises(ValueError):
                pool.step(np.full_like(valid, np.nan))
            pool.step(valid)
            with self.assertRaises(ValueError):
                pool.step(valid[:, :0])

        with closing(
            make_gymnasium(
                "classic/rps-v2",
                num_envs=2,
                max_num_players=3,
                render_mode="rgb_array",
            )
        ) as pool:
            pool.reset()
            actions = np.array([0, 1, 2, 2], np.int32)
            pool.step(actions)
            with self.assertRaises(ValueError):
                pool.step(-actions)
            for ids in ([0, 1, 1, 1], [0, 0, 1], [0, 0, 1, 2]):
                with self.assertRaises(ValueError):
                    pool.step({
                        "players.env_id": np.array(ids, np.int32),
                        "players.action": actions,
                    })
            # Preserve player order within each interleaved match. RPS
            # shows the other player's move in each observation.
            obs, *_ = pool.step({
                "players.env_id": np.array([1, 0, 1, 0], np.int32),
                "players.action": actions,
            })
            np.testing.assert_array_equal(obs, [2, 1, 2, 0])

            for ids in ([0, 2], [1, 1]):
                with self.assertRaises(ValueError):
                    pool.reset(np.array(ids, np.int32))
            one = np.array([1], np.int32)
            _, info = pool.reset(one)
            np.testing.assert_array_equal(info["players"]["env_id"], [1, 1])
            obs, *_ = pool.step(actions[:2], one)
            np.testing.assert_array_equal(obs, [1, 0])
            pool.send(actions[:2], one)
            with self.assertRaises(ValueError):
                pool.send(actions)
            with self.assertRaisesRegex(RuntimeError, "recv before rendering"):
                pool.render([0, 1])
            self.assertLen(pool.render([0]), 1)
            pool.send(actions[2:], np.array([0], np.int32))
            obs, *_, info = pool.recv()
            np.testing.assert_array_equal(info["env_id"], [1, 0])
            np.testing.assert_array_equal(obs, [1, 0, 2, 2])

    def test_atari_ram(self) -> None:
        # These cartridges use the ALE seed before it becomes visible in RGB.
        for task in TASKS:
            game = task.split("/")[1].split("-")[0]
            if game in {
                "combat_plane",
                "combat_tank",
                "ice_hockey",
                "maze_craze",
                "space_war",
                "surround",
                "entombed_cooperative",
                "entombed_competitive",
            }:
                check_seeded_resets(
                    self,
                    task,
                    obs_type="ram",
                    expected=(True, not game.startswith("entombed"), True),
                )

    def test_hidden_state(self) -> None:
        """Sample fresh native starts without any oracle state transfer."""
        for task in (
            "classic/leduc_holdem-v4",
            "classic/texas_holdem-v4",
            "classic/texas_holdem_no_limit-v6",
            "classic/hanabi-v5",
            "butterfly/pistonball-v6",
            "butterfly/cooperative_pong-v6",
            "sisl/pursuit-v6",
            "sisl/multiwalker-v10",
        ):
            with (
                self.subTest(task=task),
                closing(
                    make_gymnasium(task, num_envs=16, num_threads=1, seed=23)
                ) as pool,
            ):
                resets = [pool.reset()[1] for _ in range(12)]
                draws = np.stack([info["snapshot"] for info in resets])
                samples = draws.reshape(-1, draws.shape[-1])
                if "holdem" in task:
                    blinds = np.stack([
                        info["current_player"] for info in resets
                    ])
                    self.assertEqual(np.unique(blinds).size, 2)
                    self.assertEqual(
                        bool(np.any(blinds[1:] != blinds[0])),
                        "no_limit" not in task,
                    )
                    cards = 6 if "leduc" in task else 52
                    self.assertTrue(
                        np.all(np.diff(np.sort(samples), axis=1) > 0)
                    )
                    self.assertGreaterEqual(
                        len(np.unique(samples[:, 0])), cards * 0.8
                    )
                elif "hanabi" in task:
                    self.assertTrue(np.all((samples >= 0) & (samples < 25)))
                    # Three ones and a single five in each color.
                    counts = np.bincount(samples.astype(int).ravel() % 5)
                    np.testing.assert_allclose(
                        counts / counts.sum(),
                        [0.3, 0.2, 0.2, 0.2, 0.1],
                        atol=0.04,
                    )
                elif "pistonball" in task:
                    self.assertTrue(
                        np.all(
                            np.abs(samples[:, :3] - [770, 410, 0])
                            <= [30, 15, 6 * np.pi]
                        )
                    )
                    self.assertTrue(
                        np.isin(samples[:, 3:], np.arange(463, 492, 4)).all()
                    )
                elif "pong" in task:
                    np.testing.assert_allclose(
                        np.linalg.norm(samples, axis=1), 9
                    )
                    angles = np.degrees(np.arctan2(*np.abs(samples.T[::-1])))
                    self.assertTrue(np.all((10 <= angles) & (angles <= 65)))
                    self.assertLen(np.unique(np.sign(samples), axis=0), 4)
                elif "pursuit" in task:
                    cut = 2 * pool.config["n_pursuers"]
                    draws = draws[:, :, : -pool.config["n_evaders"]]
                    for team in (draws[..., :cut], draws[..., cut:]):
                        positions = team.reshape(len(samples), -1, 2)
                        sep = np.abs(
                            positions[:, :, None] - positions[:, None, :]
                        ).sum(axis=-1)
                        self.assertTrue(
                            np.all(
                                sep[:, ~np.eye(positions.shape[1], dtype=bool)]
                                > 1
                            )
                        )
                else:
                    # All walkers are initialized with the same seeded impulse,
                    # including on later resets. Terrain and sensors are fresh.
                    self.assertTrue(np.all(draws[:, :, 0] == draws[0, :, 0]))
                    self.assertGreater(np.ptp(draws[0, :, 0]), 5)
                    self.assertTrue(np.all(np.abs(draws[:, :, 0]) <= 5))
                    # Two exterior walkers each have one missing neighbor.
                    noise = samples[:, -7 * pool.config["n_walkers"] : -4]
                    np.testing.assert_allclose(
                        noise.std(axis=0), 0.001, atol=0.00025
                    )
                    # Skip the impulse and 21 flat starting terrain points.
                    draws = draws[:, :, 22:-4]
                # Check every independent component across slots and resets.
                self.assertTrue(np.all(np.ptp(draws, axis=0).max(axis=0) > 0))
                self.assertTrue(np.all(np.ptp(draws, axis=1).max(axis=0) > 0))


if __name__ == "__main__":
    absltest.main()
