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
"""SISL physics, local observations, captures and player lifetimes."""

import itertools
from contextlib import closing
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
from absl.testing import absltest

from envpool.box2d.oracle import prepare_box2d_import, set_walker_terrain
from envpool.pettingzoo.oracle import check_frame, check_parallel_step, pair
from envpool.registration import make_dm

prepare_box2d_import()


def sync_pursuit(native: Any, oracle: Any) -> tuple:
    """Initialize positions once, leaving all future moves to PettingZoo."""
    obs, info = native.reset()
    oracle.reset()
    world = oracle.unwrapped.env
    positions = (
        info["snapshot"][0, : -world.n_evaders].astype(int).reshape(-1, 2)
    )
    for index, layer in enumerate((world.pursuer_layer, world.evader_layer), 1):
        for j in range(layer.n_agents()):
            layer.set_position(j, *positions[j])
        world.model_state[index] = layer.get_state_matrix()
        positions = positions[layer.n_agents() :]
    return obs, {a: oracle.unwrapped.observe(a) for a in oracle.agents}


def walker_noise(world: Any, info: dict) -> None:
    """Supply sensor noise only. All physical measurements come from Box2D."""
    noise = iter(info["snapshot"][0, -7 * world.n_walkers :])
    world.np_random = Mock(normal=lambda loc, scale: loc + next(noise))


def sync_walkers(native: Any, oracle: Any) -> tuple:
    """Rebuild the official world with the native profile, clouds and launch."""
    obs, info = native.reset()
    world = oracle.unwrapped.env
    data = info["snapshot"][0]
    length = world.terrain_length
    points = np.stack(
        (np.arange(length) * (14 / 30), data[1 : 1 + length]), axis=1
    )
    clouds = data[1 + length : -7 * world.n_walkers].reshape(-1, 5, 2)

    def terrain(hardcore: bool) -> None:
        world.terrain = []
        set_walker_terrain(world, itertools.pairwise(points), clouds)
        for walker in world.walkers:
            walker.np_random = Mock(uniform=Mock(return_value=data[0]))

    walker_noise(world, info)
    with (
        patch.object(world, "_generate_terrain", terrain),
        patch.object(world, "_generate_clouds"),
    ):
        expected, _ = oracle.reset()
    return obs, expected


class _SISLTest(absltest.TestCase):
    def test_pursuit(self) -> None:
        cases: tuple[dict[str, Any], ...] = (
            {},
            dict(
                center_box_size=(3, 2),
                x_size=12,
                y_size=10,
                n_pursuers=4,
                n_evaders=5,
                obs_range=5,
                shared_reward=False,
                freeze_evaders=True,
                surround=False,
                n_catch=1,
            ),
            dict(center_box_size=(0, 0), max_cycles=4),
        )
        for kwargs in cases:
            with (
                self.subTest(**kwargs),
                pair("sisl/pursuit-v6", **kwargs) as (native, oracle),
            ):
                rng = np.random.default_rng(8)
                obs, expected = sync_pursuit(native, oracle)
                world = oracle.unwrapped.env
                for i in range(501):
                    np.testing.assert_array_equal(
                        obs, np.stack(list(expected.values())), strict=True
                    )
                    if i in (0, 35) or not oracle.agents:
                        check_frame(native, oracle)
                    if not oracle.agents:
                        break
                    actions = rng.integers(
                        5, size=world.n_pursuers, dtype=np.int32
                    )
                    result = native.step(actions)
                    obs, _, _, _, info = result
                    data = info["snapshot"][0]
                    # After capture, only the surviving evaders draw moves.
                    moves = data[-world.n_evaders :].astype(int)
                    if not world.freeze_evaders:
                        world.evader_controller.rng = Mock(
                            integers=Mock(side_effect=moves[moves >= 0])
                        )
                    expected = check_parallel_step(result, oracle, actions)
                    # Compare even the evaders outside all observation windows.
                    left = world.evader_layer.n_agents()
                    self.assertEqual(left, np.sum(moves >= 0))
                    if left:
                        positions = data[
                            2 * world.n_pursuers : -world.n_evaders
                        ].reshape(-1, 2)
                        np.testing.assert_array_equal(
                            positions[:left],
                            [
                                world.evader_layer.get_position(j)
                                for j in range(left)
                            ],
                        )
                self.assertEmpty(oracle.agents)

    def test_multiwalker_timeout(self) -> None:
        for version in (9, 10):
            with closing(
                make_dm(f"sisl/multiwalker-v{version}", max_cycles=1)
            ) as pool:
                pool.reset()
                ts = pool.step(np.zeros((3, 4), np.float32))
                self.assertTrue(ts.last()[0])
                np.testing.assert_array_equal(
                    ts.observation.players.terminated, version == 9
                )
                np.testing.assert_array_equal(
                    ts.observation.players.truncated, version == 10
                )
                np.testing.assert_array_equal(ts.discount, float(version == 10))

    def test_multiwalker(self) -> None:
        for kwargs in (
            {},
            dict(n_walkers=2, shared_reward=False, terminate_on_fall=False),
        ):
            with (
                self.subTest(**kwargs),
                pair("sisl/multiwalker-v10", **kwargs) as (native, oracle),
            ):
                rng = np.random.default_rng(18)
                obs, expected = sync_walkers(native, oracle)
                agents = oracle.possible_agents
                for i in range(501):
                    ids = [agents.index(a) for a in expected]
                    # The existing BipedalWalker comparison covers the same
                    # float32 joints, contacts and rays across Box2D builds.
                    np.testing.assert_allclose(
                        obs[ids],
                        np.stack(list(expected.values())),
                        rtol=2e-5,
                        atol=2e-4,
                    )
                    if i in (0, 14) or not oracle.agents:
                        check_frame(native, oracle)
                    if not oracle.agents:
                        break
                    actions = rng.uniform(-1, 1, (len(agents), 4)).astype(
                        np.float32
                    )
                    if kwargs:
                        actions[:] = (
                            (0.4, -0.6, -0.2, 0.7),
                            (-0.3, 0.5, 0.6, -0.4),
                        )[i % 2]
                    result = native.step(actions)
                    obs, _, _, _, info = result
                    walker_noise(oracle.unwrapped.env, info)
                    expected = check_parallel_step(
                        result, oracle, actions, atol=2e-4
                    )
                self.assertEmpty(oracle.agents)


if __name__ == "__main__":
    absltest.main()
