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
from unittest.mock import patch

import crafter
import numpy as np
from absl.testing import absltest, parameterized

import envpool.crafter.registration  # noqa: F401
from envpool.crafter.crafter_oracle import (
    reset_exploration,
    reset_oracle,
    sync_creatures,
)
from envpool.python.seed_test_utils import check_seeded_resets
from envpool.registration import make_gymnasium


def _craft_route(grid: np.ndarray) -> list[int]:
    """Find three reachable trees along the player's row or column."""
    vertical = grid.shape[0] == 2
    line = grid[1] if vertical else grid[:, 1]
    center = len(line) // 2
    for step, move in ((-1, 3 if vertical else 1), (1, 4 if vertical else 2)):
        actions = []
        for tile in line[center + step :: step]:
            if tile == 6:  # Face the tree, then chop it.
                actions.extend([move, 5])
                if actions.count(5) == 3:
                    return actions + [8, 11]
            elif tile not in (2, 4, 5):
                break
            actions.append(move)
    return []


class CrafterAlignTest(parameterized.TestCase):
    """Compare independent episodes from a shared starting state."""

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
        upper = lower
        if ref._world.daylight < 0.5:
            # Bound only the renderer. Game updates use Crafter's own RNG.
            with patch.object(ref._world, "random") as lighting:
                lighting.uniform.return_value = np.array(32)
                lower = ref.render()
                lighting.uniform.return_value = np.array(127)
                upper = ref.render()
        self.assertEqual(frame.dtype, lower.dtype)
        self.assertEqual(frame[0].shape, lower.shape)
        np.testing.assert_allclose(
            frame[0], np.clip(frame[0], lower, upper), rtol=0, atol=2
        )

    def _games(
        self, task_id: str, limit: int, **kwargs: Any
    ) -> tuple[Any, Any]:
        env = make_gymnasium(
            task_id,
            num_envs=1,
            seed=42,
            render_mode="rgb_array",
            max_episode_steps=limit,
            **kwargs,
        )
        self.addCleanup(env.close)
        return env, crafter.Env(
            seed=9, length=limit, reward=task_id == "CrafterReward-v1", **kwargs
        )

    def _start(
        self, env: Any, ref: Any, obs: np.ndarray, info: dict[str, Any]
    ) -> None:
        self._check_frame(env, ref, obs, reset_oracle(ref, info), info)

    def _play(
        self,
        env: Any,
        ref: Any,
        actions: list[int] | np.ndarray,
        *,
        explore: bool = False,
    ) -> None:
        for action in actions:
            obs, rewards, term, trunc, info = env.step(
                np.array([action], np.int32)
            )
            pixels, reward, done, expected = ref.step(int(action))
            if explore:
                # Population is conserved before the first rebalance.
                # Check each species before aligning just the positions.
                native = info["semantic"][0]
                official = expected["semantic"]
                self.assertCountEqual(
                    native[native > 13], official[official > 13]
                )
                sync_creatures(ref, native)
                pixels = ref.render()
            self._check_frame(env, ref, obs, pixels, info)
            self.assertEqual(term[0], not expected["discount"])
            self.assertEqual(trunc[0], ref._step == ref._length)
            self.assertEqual(term[0] or trunc[0], done)
            self.assertEqual(info["discount"][0], expected["discount"])
            # The public reward is float32, including sums of 1 and tenths.
            self.assertAlmostEqual(rewards[0], reward, delta=1e-7)
            self.assertAlmostEqual(
                info["reward"][0], expected["reward"], delta=1e-7
            )
            if done:
                return
        self.fail("Episode did not finish")

    def test_exploration(self) -> None:
        """Stay within one tile of spawn until the first population update."""
        actions = [1, 2, 3, 4] * 2 + [1]
        env, ref = self._games("CrafterReward-v1", len(actions))
        self._start(env, ref, *reset_exploration(env, len(actions)))
        self._play(env, ref, actions, explore=True)

    @parameterized.parameters(
        ("CrafterReward-v1", 512, dict(area=(2, 23))),
        (
            "CrafterNoReward-v1",
            73,
            dict(area=(19, 2), view=(8, 11), size=(73, 112)),
        ),
    )
    def test_crafting(
        self, task_id: str, limit: int, kwargs: dict[str, Any]
    ) -> None:
        """Chop three trees, place a table and make a pickaxe before free play."""
        env, ref = self._games(task_id, limit, **kwargs)
        # A two-cell strip is too small for cows or zombies to spawn. Avoid
        # existing creatures and enough path tiles for a skeleton to spawn.
        for _ in range(1024):
            obs, info = env.reset()
            grid = info["semantic"][0]
            if grid.max() > 13 or np.count_nonzero(grid == 4) >= 6:
                continue
            route = _craft_route(grid)
            if route:
                break
        else:
            self.fail("No clear route to three trees")
        self._start(env, ref, obs, info)
        # Move and rest after crafting. Further mining can open paths for
        # skeletons to spawn, and Do on grass gives random saplings.
        actions = np.random.default_rng(84).choice(
            [0, 1, 2, 3, 4, 6], size=limit
        )
        actions[: len(route)] = route
        self._play(env, ref, actions)
        self.assertGreaterEqual(ref._player.achievements["collect_wood"], 3)
        self.assertGreaterEqual(ref._player.achievements["place_table"], 1)
        self.assertGreaterEqual(ref._player.inventory["wood_pickaxe"], 1)

    def test_farming(self) -> None:
        """Plant a sapling, harvest it and continue to death."""
        gather = 52
        actions = [10] + [6] * 278 + [5] * 80
        env, ref = self._games(
            "CrafterNoReward-v1",
            gather + len(actions),
            area=(3, 3),
            size=72,
            view=9,
        )
        for _ in range(64):
            self._start(env, ref, *env.reset())
            for _ in range(gather):
                *_, info = env.step(np.array([5], np.int32))
                ref.step(5)
            count = int(info["achievements"]["collect_sapling"][0])
            if count and ref._player.inventory["sapling"]:
                break
        else:
            self.fail("No saplings collected")
        # Only this inventory item and its counter are aligned before planting.
        ref._player.achievements["collect_sapling"] = count
        ref._player.inventory["sapling"] = int(info["inventory"]["sapling"][0])
        self._play(env, ref, actions)
        self.assertEqual(ref._player.achievements["eat_plant"], 1)
        self.assertEqual(ref._player.health, 0)

    @parameterized.named_parameters(("zombie", 15), ("skeleton", 16))
    def test_hostile_contact(self, kind: int) -> None:
        """Compare damage on contact turns, independently of random approach times."""
        env, ref = self._games("CrafterReward-v1", 18, area=(1, 25), size=18)
        zombie = kind == 15
        # Zombie cooldown advances only while adjacent. For a projectile
        # compare the turn before impact and the following turn.
        length = 7 if zombie else 2

        def record(
            trace: list[tuple[int, float]],
            grid: np.ndarray,
            health: int,
            reward: float,
        ) -> None:
            pos = int((grid == 13).argmax())
            near = grid[max(pos - 1, 0) : pos + 2]
            adjacent = (15 if zombie else 17) in near
            if adjacent or (not zombie and trace):
                trace.append((health, reward))

        # In a clear corridor only this creature can damage the player.
        for _ in range(8192):
            _, info = env.reset()
            line = info["semantic"][0, 0]
            if (
                line.max() != kind
                or (line > 13).sum() != 1
                or (line == 4).sum() >= 6
            ):
                continue
            center = len(line) // 2
            y = int(line.argmax())
            between = line[min(y, center) + 1 : max(y, center)]
            if not np.isin(between, (2, 4, 5)).all():
                continue
            reset_oracle(ref, info)
            approach = 3 if y < center else 4
            actual: list[tuple[int, float]] = []
            expected: list[tuple[int, float]] = []
            # Zombies start more than ten cells away. Stop after six moves
            # so the zombie must close the gap. Wait for arrows in place.
            for tick in range(ref._length):
                action = approach if zombie and tick < 6 else 0
                _, reward, term, trunc, info = env.step(
                    np.array([action], np.int32)
                )
                _, score, done, oracle = ref.step(action)
                self.assertEqual(term[0] or trunc[0], done)
                record(
                    actual,
                    info["semantic"][0, 0],
                    info["inventory"]["health"][0],
                    reward[0],
                )
                record(
                    expected,
                    oracle["semantic"][0],
                    oracle["inventory"]["health"],
                    score,
                )
                if min(len(actual), len(expected)) >= length:
                    self.assertLess(expected[length - 1][1], 0)
                    np.testing.assert_allclose(
                        actual[:length], expected[:length], rtol=0, atol=1e-7
                    )
                    return
        self.fail("No complete contact sequence")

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

        def populations(grid: np.ndarray) -> np.ndarray:
            corners = np.r_[0:12, 48:60]
            far = grid[:, corners][:, :, corners]
            return (far == 15).reshape(-1, 2, 12, 2, 12).sum((2, 4))

        ref = crafter.Env(seed=520)
        samples = []
        for _ in range(24):
            ref.reset()
            samples.append(features(ref._world._mat_map, ref._sem_view()))
        expected = np.array(samples)

        # Different creature positions alone can change the semantic map.
        task_id = "CrafterReward-v1"
        check_seeded_resets(
            self,
            task_id,
            info_keys=("materials",),
            field_expectations={"materials": (True, True, True)},
        )
        env = make_gymnasium(task_id, num_envs=8, seed=928)
        self.addCleanup(env.close)
        worlds = []
        x, y = np.indices(ref._world.area) - 32
        dist2 = x * x + y * y
        active = np.abs(x) + np.abs(y) < 18
        moves = np.zeros(5, np.int64)
        occupied = removed = 0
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
            # The four distant 12x12 chunks stay outside the update radius.
            # At tick 10, daylight sets the zombie target to zero and each
            # occupied chunk has a 40% chance of losing exactly one zombie.
            initial = populations(before)
            for _ in range(8):
                *_, after = env.step(np.zeros(8, np.int32))
            np.testing.assert_array_equal(
                populations(after["semantic"]), initial
            )
            *_, after = env.step(np.zeros(8, np.int32))
            loss = initial - populations(after["semantic"])
            self.assertTrue(np.isin(loss, (0, 1)).all())
            occupied += np.count_nonzero(initial)
            removed += int(loss.sum())
        self.assertGreater(occupied, 0)
        self.assertAlmostEqual(
            removed, 0.4 * occupied, delta=5 * np.sqrt(0.24 * occupied)
        )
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
        collected = np.zeros(32, dtype=bool)
        for _ in range(100):
            _, reward, _, _, info = env.step(np.full(32, 5, np.int32))
            counts = info["achievements"]["collect_sapling"]
            np.testing.assert_array_equal(
                info["inventory"]["sapling"], np.minimum(counts, 9)
            )
            np.testing.assert_array_equal(reward, (counts > 0) & ~collected)
            collected = counts > 0
        # Each use of Do on grass has a 10% chance of yielding a sapling.
        # Count successful events, as inventory saturates at nine.
        drops = info["achievements"]["collect_sapling"]
        self.assertGreater(drops.std(), 0)
        self.assertAlmostEqual(drops.sum(), 320, delta=5 * np.sqrt(320 * 0.9))
        idle = np.zeros(32, np.int32)
        for _ in range(109):
            obs, *_ = env.step(idle)
        previous = obs[:, :6, :6, 0].astype(np.int16)
        obs, *_ = env.step(idle)
        # At midnight the outer corners see the noise through a half-strength
        # red channel. Check the spread of each pixel across environments.
        corner = obs[:, :6, :6, 0]
        self.assertAlmostEqual(corner.mean(), 40, delta=3)
        self.assertAlmostEqual(corner.std(axis=0).mean(), 14, delta=3)
        # Independent uniform draws differ by a third of their range on
        # average, about (127 - 32) / 6 after lighting.
        self.assertAlmostEqual(np.abs(corner - previous).mean(), 15, delta=3)


if __name__ == "__main__":
    absltest.main()
