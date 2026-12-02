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

"""Compare both Crafter tasks with the pinned official 1.8.3 implementation."""

from typing import Any

import crafter
import numpy as np
from absl.testing import absltest, parameterized

import envpool.craftax.registration  # noqa: F401
from envpool.craftax.crafter_oracle import reset_oracle, step_oracle
from envpool.registration import make_gymnasium


class CrafterAlignTest(parameterized.TestCase):
    """Compare full episodes after sharing only the initial map and random inputs."""

    def _check_frame(
        self,
        env: Any,
        ref: Any,
        frame: np.ndarray,
        lower: np.ndarray,
        info: dict[str, Any],
    ) -> None:
        np.testing.assert_array_equal(frame, env.render())
        np.testing.assert_array_equal(info["materials"][0], ref._world._mat_map)
        np.testing.assert_array_equal(info["semantic"][0], ref._sem_view())
        np.testing.assert_array_equal(
            info["player_pos"][0], ref._player.pos, strict=True
        )
        for field in ("inventory", "achievements"):
            self.assertEqual(
                {k: v[0] for k, v in info[field].items()},
                getattr(ref._player, field),
            )
        # Night illumination adds independent uniform noise. Compare against
        # its pixel-wise envelope. The two integer levels cover interpolating
        # the sprite and compositing it before vs. after uint8 quantization.
        upper = ref.render() if ref._world.daylight < 0.5 else lower
        self.assertEqual(frame.dtype, lower.dtype)
        self.assertEqual(frame[0].shape, lower.shape)
        np.testing.assert_allclose(
            frame[0], np.clip(frame[0], lower, upper), rtol=0, atol=2
        )

    @parameterized.parameters("CrafterReward-v1", "CrafterNoReward-v1")
    def test_episode(self, task_id: str) -> None:
        """Exercise both reward modes, death, truncation and asymmetric images."""
        rng = np.random.default_rng(84)
        # A tiny grass world has no mobs. Gather saplings, plant one, sleep
        # across the night, then try to harvest both before and after ripening.
        farm = [5] * 52 + [10] + [6] * 278 + [5] * 80
        for kwargs, actions in (
            ({}, rng.integers(17, size=512)),
            (
                dict(area=(29, 47), view=(8, 11), size=(73, 112)),
                rng.integers(17, size=73),
            ),
            (dict(area=(3, 3), size=72, view=9), farm),
        ):
            limit = len(actions)
            env = make_gymnasium(
                task_id,
                num_envs=1,
                seed=42,
                render_mode="rgb_array",
                max_episode_steps=limit,
                **kwargs,
            )
            self.addCleanup(env.close)
            ref = crafter.Env(
                seed=9,
                length=limit,
                reward=task_id == "CrafterReward-v1",
                **kwargs,
            )
            obs, info = env.reset()
            self._check_frame(env, ref, obs, reset_oracle(ref, info), info)
            for tick, action in enumerate(actions, 1):
                obs, rewards, term, trunc, info = env.step(
                    np.array([action], np.int32)
                )
                pixels, reward, done, expected = step_oracle(
                    ref, int(action), info
                )
                self._check_frame(env, ref, obs, pixels, info)
                self.assertEqual(term[0], not expected["discount"])
                self.assertEqual(trunc[0], tick == limit)
                self.assertEqual(term[0] or trunc[0], done)
                self.assertEqual(info["discount"][0], expected["discount"])
                # The public reward is float32, including sums of 1 and tenths.
                self.assertAlmostEqual(rewards[0], reward, delta=1e-7)
                self.assertAlmostEqual(
                    info["reward"][0], expected["reward"], delta=1e-7
                )
                if done:
                    break
            self.assertTrue(done)

    def test_world_generation(self) -> None:
        """Check the fields copied at reset against independent upstream worlds."""

        def features(tiles: np.ndarray, grid: np.ndarray) -> np.ndarray:
            # Include spatial structure so shuffling the same tiles cannot pass.
            borders = sum(
                np.count_nonzero(np.diff(tiles, axis=d)) for d in (0, 1)
            )
            return np.r_[
                np.bincount(tiles.ravel(), minlength=11)[1:11],
                np.bincount(grid.ravel(), minlength=17)[14:17],
                borders,
            ]

        ref = crafter.Env(seed=520)
        samples = []
        for _ in range(24):
            ref.reset()
            samples.append(features(ref._world._mat_map, ref._sem_view()))
        expected = np.array(samples)

        env = make_gymnasium("CrafterReward-v1", num_envs=8, seed=928)
        self.addCleanup(env.close)
        worlds = []
        x, y = np.indices(ref._world.area) - 32
        dist2 = x * x + y * y
        active = np.abs(x) + np.abs(y) < 18
        moves = np.zeros(5, np.int64)
        dx, dy = np.array([[0, -1, 1, 0, 0], [0, 0, 0, -1, 1]])
        for _ in range(32):
            _, info = env.reset()
            for tiles, grid in zip(
                info["materials"], info["semantic"], strict=True
            ):
                self.assertEqual(grid[32, 32], 13)
                self.assertEqual(tiles[32, 32], 2)
                self.assertTrue(np.all((tiles == 2)[grid == 14]))
                self.assertTrue(np.all(dist2[grid == 14] > 9))
                self.assertTrue(np.all(dist2[grid == 15] > 100))
                self.assertTrue(np.all(np.isin(tiles[grid == 15], (2, 4, 5))))
                self.assertTrue(np.all(tiles[grid == 16] == 4))
                worlds.append(features(tiles, grid))
            # Observe the first free move of isolated cows. No other object
            # can enter a candidate cell, and no spawn is due on this turn.
            before = info["semantic"]
            *_, after = env.step(np.zeros(8, np.int32))
            for i, u, v in np.argwhere((before == 14) & active):
                local = before[i, u - 2 : u + 3, v - 2 : v + 3]
                cells = (i, u + dx, v + dy)
                if (
                    np.count_nonzero(local >= 13) == 1
                    and np.isin(before[cells][1:], (2, 4, 5)).all()
                ):
                    moved = after["semantic"][cells] == 14
                    self.assertEqual(moved.sum(), 1)
                    moves += moved
        # A cow stays with probability 1/2 and otherwise moves uniformly.
        prob = np.array([0.5, 0.125, 0.125, 0.125, 0.125])
        n = moves.sum()
        np.testing.assert_array_less(
            np.abs(moves - n * prob), 5 * np.sqrt(n * prob * (1 - prob))
        )
        actual = np.array(worlds)
        self.assertTrue(np.all(actual.std(0) > 0))
        # Compare independent sample means within five standard errors.
        error = np.sqrt(
            expected.var(0) / len(expected) + actual.var(0) / len(actual)
        )
        np.testing.assert_array_less(
            np.abs(expected.mean(0) - actual.mean(0)), 5 * error
        )

    def test_random_events(self) -> None:
        """Exercise drops and illumination without sharing any oracle inputs."""
        env = make_gymnasium(
            "CrafterReward-v1", area=(3, 3), num_envs=32, seed=856
        )
        self.addCleanup(env.close)
        env.reset()
        for _ in range(100):
            _, _, _, _, info = env.step(np.full(32, 5, np.int32))
        # Each use of Do on grass has a 10% chance of yielding a sapling.
        # Count successful events, as inventory saturates at nine.
        drops = info["achievements"]["collect_sapling"]
        self.assertGreater(drops.std(), 0)
        self.assertAlmostEqual(drops.sum(), 320, delta=5 * np.sqrt(320 * 0.9))
        for _ in range(110):
            obs, *_ = env.step(np.zeros(32, np.int32))
        # At midnight the outer corners see the noise through a half-strength
        # red channel. Uniform [32, 127) gives mean ~40, standard deviation ~14.
        corner = obs[:, :6, :6, 0]
        self.assertAlmostEqual(corner.mean(), 40, delta=3)
        self.assertAlmostEqual(corner.std(), 14, delta=3)


if __name__ == "__main__":
    absltest.main()
