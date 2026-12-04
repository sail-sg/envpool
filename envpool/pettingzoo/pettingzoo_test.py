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
        self.assertCountEqual(TASKS, pettingzoo.aec_registry)
        self.assertCountEqual(
            TASKS.values(), registered_task_ids("envpool.pettingzoo")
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
                        num_threads=1,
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
                self.assertTrue(
                    np.array_equal(
                        obs.reshape(2, -1), target.reshape(2, -1)[::-1]
                    )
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
                    np.testing.assert_array_equal(
                        current, ref_info["current_player"][::-1]
                    )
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
                    np.testing.assert_array_equal(
                        actual.reshape(2, -1), expected.reshape(2, -1)[::-1]
                    )
                for key in ("id", "terminated", "truncated"):
                    np.testing.assert_array_equal(
                        info["players"][key].reshape(2, n),
                        ref_info["players"][key].reshape(2, n)[::-1],
                    )
        # Both games start with identical pixels or entities. Serves and
        # zombie spawns have to change a real trajectory with identical controls.
        if alias.startswith((
            "butterfly/cooperative_pong-",
            "butterfly/knights_archers_zombies-",
        )):
            self.assertTrue(varied)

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
            "sisl/pursuit-v5",
            "sisl/multiwalker-v9",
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
                    for team in (samples[:, :16], samples[:, 16:76]):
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
                    draws = draws[:, :, :76]
                else:
                    # All walkers are initialized with the same seeded impulse,
                    # including on later resets. Terrain and sensors are fresh.
                    self.assertTrue(np.all(draws[:, :, 0] == draws[0, :, 0]))
                    self.assertGreater(np.ptp(draws[0, :, 0]), 5)
                    self.assertTrue(np.all(np.abs(draws[:, :, 0]) <= 5))
                    noise = samples[:, -21:-4]
                    np.testing.assert_allclose(
                        noise.std(axis=0), 0.001, atol=0.00025
                    )
                    draws = draws[:, :, 22:-4]
                # Check every independent component across slots and resets.
                self.assertTrue(np.all(np.ptp(draws, axis=0).max(axis=0) > 0))
                self.assertTrue(np.all(np.ptp(draws, axis=1).max(axis=0) > 0))


if __name__ == "__main__":
    absltest.main()
