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
"""Exact step and display comparisons with the official multiplayer ALE."""

from pathlib import Path
from typing import Any

import numpy as np
from absl.testing import absltest
from envpool.pettingzoo.catalog import TASKS

from envpool.pettingzoo.oracle import check_frame, check_step, pair
from envpool.registration import make_spec


class _AtariTest(absltest.TestCase):
    def _play(self, task: str, cycles: int, **kwargs: Any) -> None:
        with pair(task, max_cycles=cycles, **kwargs) as (native, oracle):
            obs, info = native.reset()
            expected, _ = oracle.reset(seed=native.config["seed"])
            agents = oracle.possible_agents
            rng = np.random.default_rng(154)
            for step in range(cycles + 1):
                if step in (0, 17, cycles):
                    check_frame(native, oracle)
                np.testing.assert_array_equal(
                    obs, np.stack(list(expected.values())), strict=True
                )
                if step == cycles:
                    break
                actions = rng.integers(
                    native.action_space.n, size=len(agents), dtype=np.int32
                )
                result = native.step(actions)
                expected, rewards, term, trunc, _ = oracle.step({
                    a: actions[i]
                    for i, a in enumerate(agents)
                    if a in oracle.agents
                })
                check_step(result, oracle, rewards, term, trunc)
                obs = result[0][[agents.index(a) for a in expected]]
                if all(term.values()):
                    check_frame(native, oracle)
                    np.testing.assert_array_equal(
                        obs, np.stack(list(expected.values()))
                    )
                    break

    def test_cartridges(self) -> None:
        for task in TASKS:
            if task.startswith("atari/"):
                with self.subTest(task=task):
                    self._play(task, 360)

    def test_invalid_rom(self) -> None:
        folder = Path(self.create_tempdir().full_path)
        (folder / "pong.bin").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "pong.bin"):
            make_spec("atari/pong-v3", auto_rom_install_path=str(folder))

    def test_modes(self) -> None:
        self._play("atari/pong-v3", 3600, obs_type="ram")
        self._play(
            "atari/foozpong-v3", 250, num_players=2, obs_type="grayscale_image"
        )
        self._play(
            "atari/pong-v3",
            250,
            game_version="soccer",
            num_players=4,
            full_action_space=True,
        )
        self._play(
            "atari/combat_plane-v2",
            250,
            game_version="jet",
            guided_missile=False,
        )


if __name__ == "__main__":
    absltest.main()
