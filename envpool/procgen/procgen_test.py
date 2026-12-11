# Copyright 2023 Garena Online Private Limited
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
"""Unit tests for Procgen environments."""

import os
from contextlib import closing

import numpy as np
from absl.testing import absltest, parameterized

from envpool.procgen.registration import distribution, procgen_game_config
from envpool.python.seed_test_utils import (
    check_seeded_resets,
    check_seeded_rollouts,
)
from envpool.registration import make_dm, make_gymnasium

_TASKS = [
    (f"{game.capitalize()}{distribution[mode]}-v0", game, mode)
    for game, _, modes in procgen_game_config
    for mode in modes
]


class _ProcgenEnvPoolTest(parameterized.TestCase):
    def test_deterministic(self) -> None:
        for name, _, mode in _TASKS:
            with self.subTest(task=name):
                varies = mode != 20  # Exploration fixes one level per game.
                check_seeded_resets(self, name, expected=(varies,) * 3)
                check_seeded_rollouts(self, name, expect_different=varies)

    def test_time_limit(self) -> None:
        with closing(make_dm("JumperMemory-v0", max_episode_steps=2)) as pool:
            pool.reset()
            action = np.array([4])
            self.assertTrue(pool.step(action).mid())
            last = pool.step(action)
            self.assertTrue(last.last())
            self.assertEqual(last.discount[0], 1)
            self.assertTrue(pool.step(action).first())

    def check_frame(self, obs: np.ndarray, frame: np.ndarray) -> None:
        image = obs.transpose(0, 2, 3, 1)
        self.assertEqual(image.shape, frame.shape)
        self.assertEqual(image.dtype, frame.dtype)
        # Both paths use the same Qt. Allow a small mean rasterization error.
        self.assertLessEqual(np.abs(image.astype(np.int16) - frame).mean(), 0.1)

    @parameterized.parameters(*_TASKS, ("CoinrunEasy-v0", "coinrun", 0, True))
    def test_oracle(
        self,
        name: str,
        game: str,
        mode: int,
        sequential: bool = False,
    ) -> None:
        # The pinned Procgen and gym3 sources are only needed in Bazel tests.
        from procgen.env import ProcgenGym3Env

        # Fix the level, not the RNG sequence. Exploration chooses its own level.
        levels = {} if mode == 20 else {"num_levels": 1, "start_level": 0}
        pool = make_gymnasium(name, use_sequential_levels=sequential, **levels)
        self.addCleanup(pool.close)
        with closing(
            ProcgenGym3Env(
                num=1,
                env_name=game,
                distribution_mode=distribution[mode].lower(),
                resource_root=os.path.join(
                    pool.config["base_path"], "procgen", "assets", ""
                ),
                use_sequential_levels=sequential,
                num_threads=0,
                rand_seed=17,
                **levels,
            )
        ) as ref:
            obs, info = pool.reset()
            _, frame, _ = ref.observe()
            self.assertEqual(
                info["level_seed"][0], ref.get_info()[0]["level_seed"]
            )
            self.check_frame(obs, frame["rgb"])
            limit = pool.config["max_episode_steps"]
            rng = np.random.default_rng(0)
            won = False
            for step in range(limit):
                # Run and jump to the coin. Exercise both ways of ending a level.
                act = (
                    (7, 8, 8)[step % 3]
                    if name == "CoinrunEasy-v0"
                    else rng.integers(15)
                )
                action = np.array([act], dtype=np.int32)
                obs, reward, term, trunc, info = pool.step(action)
                ref.act(action)
                expected, frame, first = ref.observe()
                prev = ref.get_info()[0]
                self.assertAlmostEqual(reward[0], expected[0])
                self.assertEqual(
                    info["prev_level_complete"][0], prev["prev_level_complete"]
                )
                self.assertEqual(
                    info["prev_level_seed"][0], prev["prev_level_seed"]
                )
                # gym3 exposes a single episode boundary. A natural ending
                # can coincide with EnvPool's time limit.
                self.assertEqual(trunc[0], step + 1 == limit)
                self.assertEqual(term[0] or trunc[0], first[0])
                if prev["prev_level_complete"]:
                    won = True
                    self.assertEqual(term[0], not sequential)
                if first[0]:
                    # gym3 has already reset. EnvPool returns the terminal
                    # transition first and resets on the next step.
                    self.assertEqual(
                        info["level_seed"][0], prev["prev_level_seed"]
                    )
                    obs, reward, term, trunc, info = pool.step(action)
                    self.assertFalse(term[0] or trunc[0])
                    self.assertEqual(reward[0], 0)
                self.assertEqual(info["level_seed"][0], prev["level_seed"])
                self.check_frame(obs, frame["rgb"])
                if first[0] or (won and not prev["prev_level_complete"]):
                    break
            if not sequential:
                self.assertTrue(first[0])
            if name == "CoinrunEasy-v0":
                self.assertTrue(won)


if __name__ == "__main__":
    absltest.main()
