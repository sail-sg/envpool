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
"""Parallel play, collision timing, local views and full Butterfly frames."""

from collections import deque
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
from absl.testing import absltest, parameterized

from envpool.pettingzoo.oracle import check_frame, check_parallel_step, pair
from envpool.registration import make_spec


def sync_pistons(native: Any, oracle: Any) -> tuple:
    """Recreate body transforms before Munk2D builds its collision index."""
    obs, info = native.reset()
    world = oracle.unwrapped
    x, y, spin, *heights = info["snapshot"][0]
    # Teleporting the bodies after reset leaves the spatial index in a
    # different order. Supply the initial displacements at construction.
    rng = Mock()
    rng.choice.side_effect = [491 - h for h in heights]
    rng.integers.side_effect = [y - 410, x - (world.screen_width - 110)]
    rng.uniform.return_value = spin
    with patch.object(world, "np_random", rng):
        oracle.reset()
    return obs, info


class _ButterflyTest(parameterized.TestCase):
    def test_cooperative_pong(self) -> None:
        rng = np.random.default_rng(12)
        for tracking in (True, False):
            with pair(
                "butterfly/cooperative_pong-v6", cake_paddle=tracking
            ) as (native, oracle):
                obs, info = native.reset()
                expected, _ = oracle.reset()
                world = oracle.unwrapped.env
                # Initial pixels are fixed. Only the serve direction varies.
                world.ball._speed = info["snapshot"][0].tolist()
                np.testing.assert_array_equal(obs, list(expected.values()))
                check_frame(native, oracle)
                for i in range(900):
                    if tracking:
                        moves = []
                        for paddle in (world.p0, world.p1):
                            dy = (
                                world.ball._rect.centery
                                - paddle.rects[0].centery
                            )
                            moves.append(2 if dy > 6 else int(dy < -6))
                        actions = np.array(moves, np.int32)
                    else:
                        actions = rng.integers(3, size=2, dtype=np.int32)
                    result = native.step(actions)
                    expected = check_parallel_step(result, oracle, actions)
                    self.assertTrue(
                        np.array_equal(result[0], list(expected.values())), i
                    )
                    if i == 60 or not oracle.agents:
                        check_frame(native, oracle)
                    if not oracle.agents:
                        break
                self.assertEmpty(oracle.agents)

    def test_pistonball(self) -> None:
        # An infinite mass would abort inside cpBodySetMass on reset.
        with self.assertRaises(ValueError):
            make_spec("butterfly/pistonball-v6", ball_mass=np.inf)
        rng = np.random.default_rng(17)
        for continuous, n in ((True, 20), (False, 7)):
            with (
                self.subTest(continuous=continuous),
                pair(
                    "butterfly/pistonball-v6",
                    continuous=continuous,
                    n_pistons=n,
                ) as (native, oracle),
            ):
                world = oracle.unwrapped
                obs, info = sync_pistons(native, oracle)
                expected = {a: world.observe(a) for a in oracle.agents}
                for i in range(126):
                    # Independently integrated in the same native solver.
                    physical = [
                        *world.ball.position,
                        world.ball.angular_velocity,
                    ]
                    physical.extend(p.position.y for p in world.pistonList)
                    np.testing.assert_allclose(
                        info["snapshot"][0], physical, rtol=1e-6, atol=1e-5
                    )
                    # Only the ball outline and spin marker differ between
                    # rasterizers (~0.3% of pixels in the most affected crop).
                    error = np.abs(
                        obs.astype(np.int16) - np.stack(list(expected.values()))
                    )
                    self.assertLess(error.mean(axis=(1, 2, 3)).max(), 0.65)
                    if i in (0, 25) or not oracle.agents:
                        check_frame(native, oracle)
                    if not oracle.agents:
                        break
                    actions = (
                        rng.uniform(-1, 1, size=(n, 1)).astype(np.float32)
                        if continuous
                        else rng.integers(3, size=n, dtype=np.int32)
                    )
                    result = native.step(actions)
                    obs, _, _, _, info = result
                    expected = check_parallel_step(result, oracle, actions)
                self.assertEmpty(oracle.agents)

    @parameterized.parameters(
        ("vector", {}),
        ("vector-masked", {"spawn_delay": 5}),
        ("vector-sequence", {"line_death": True}),
        ("image", {"max_cycles": 50}),
    )
    def test_knights_archers_zombies(
        self, mode: str, kwargs: dict[str, Any]
    ) -> None:
        with pair(
            "butterfly/knights_archers_zombies-v11", obs_method=mode, **kwargs
        ) as (native, oracle):
            rng = np.random.default_rng(12)
            rolls: deque[int] = deque()

            def draw(low: int, high: int) -> int:
                # Replay only spawn locations and wobble choices. The
                # simulator must request each one at the correct time.
                value = rolls.popleft()
                self.assertIn(value, range(low, high))
                return value

            obs, _ = native.reset()
            expected, _ = oracle.reset()
            oracle.unwrapped.np_random = Mock(integers=draw)
            agents = oracle.possible_agents
            for i in range(901):
                for agent, target in expected.items():
                    actual = obs[agents.index(agent)]
                    if mode == "image":
                        # Rotated sprite edges in each 512x512 crop.
                        error = np.abs(actual.astype(np.int16) - target)
                        self.assertLess(error.mean(), 0.8)
                    else:
                        if mode == "vector-sequence":
                            self.assertFalse(actual[len(target) :].any())
                            actual = actual[: len(target)]
                        np.testing.assert_allclose(
                            actual, target, rtol=1e-12, atol=1e-12
                        )
                if i in (0, 30) or not oracle.agents:
                    check_frame(native, oracle)
                if not oracle.agents:
                    break
                actions = rng.integers(6, size=len(agents), dtype=np.int32)
                if mode == "vector-masked":
                    actions.fill(4)  # Repeated arrow volleys and sword swings.
                result = native.step(actions)
                obs, _, _, _, info = result
                rolls.extend(int(x) for x in info["snapshot"][0] if x >= 0)
                expected = check_parallel_step(result, oracle, actions)
                self.assertEmpty(rolls)
            self.assertEmpty(oracle.agents)

    @parameterized.parameters(4, 5)
    def test_line_death_at_timeout(self, cycles: int) -> None:
        # Archer 0 crosses the line on cycle 4. Only agents still in play
        # at the start of the final cycle can be truncated.
        with pair(
            "butterfly/knights_archers_zombies-v11",
            num_knights=0,
            line_death=True,
            max_cycles=cycles,
        ) as (native, oracle):
            native.reset()
            oracle.reset()
            actions = np.array([1, 5], np.int32)
            for _ in range(cycles):
                result = native.step(actions)
                check_parallel_step(result, oracle, actions)
            self.assertTrue(result[-1]["players"]["terminated"][0])
            self.assertEmpty(oracle.agents)


if __name__ == "__main__":
    absltest.main()
