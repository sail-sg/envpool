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

"""Full-length Overcooked games, starting from the same direction or recipe."""

from contextlib import closing
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from absl.testing import absltest, parameterized
from jaxmarl.environments import overcooked_layouts, overcooked_v2_layouts
from jaxmarl.environments.overcooked.common import DIR_TO_VEC
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer
from jaxmarl.viz.overcooked_visualizer import OvercookedVisualizer

import envpool.jaxmarl.registration  # noqa: F401
from envpool.python.render_test_utils import render_array
from envpool.registration import make_gymnasium


def meal(manual: bool) -> list[int]:
    """In cramped_room the left chef makes soup while the right chef waits."""
    fill = [3, 5, 2, 0, 5] * 3
    plate = [3, 1, 5, 0, 2, 0]
    deliver = [5, 1, 2, 1, 5]
    return fill + [5] * manual + plate + [4] * 14 + deliver


def kitchen_frame(oracle: Any, state: Any, v2: bool) -> np.ndarray:
    """Compare the board itself without the UI's optional view highlight."""
    if v2:
        return np.asarray(OvercookedV2Visualizer()._render_state(state))
    pad = oracle.agent_view_size - 1
    return OvercookedVisualizer._render_grid(
        np.asarray(state.maze_map)[pad:-pad, pad:-pad],
        agent_dir_idx=np.asarray(state.agent_dir_idx),
        agent_inv=np.asarray(state.agent_inv),
    )


class _CookingTest(parameterized.TestCase):
    @parameterized.parameters(
        *[(False, name, False) for name in overcooked_layouts],
        *[(True, name, False) for name in overcooked_v2_layouts],
        (True, "cramped_room", True),
    )
    def test_episode(self, v2: bool, name: str, manual: bool) -> None:
        game = "overcooked_v2" if v2 else "overcooked"
        kwargs = (
            dict(
                start_cooking_interaction=True,
                indicate_successful_delivery=True,
                agent_view_size=1,
            )
            if manual
            else {}
        )
        oracle = jaxmarl.make(
            game, layout=name if v2 else overcooked_layouts[name], **kwargs
        )
        key = jax.random.key(67)
        _, state = oracle.reset(key)
        advance = jax.jit(oracle.step_env)
        size = len(oracle.agents)
        actions = np.random.default_rng(2).integers(
            6, size=(400, size), dtype=np.int32
        )
        cook = meal(manual) if name == "cramped_room" else []
        if cook:
            actions[: len(cook)] = 4
            actions[: len(cook), int(v2)] = (
                np.take([3, 1, 0, 2, 4, 5], cook) if v2 else cook
            )
        with closing(
            make_gymnasium(
                f"JaxMARL/{game}/{name}", render_mode="rgb_array", **kwargs
            )
        ) as pool:
            obs, info = pool.reset()
            if v2:
                state = state.replace(recipe=jnp.int32(info["recipe"][0]))
            else:
                direction = jnp.asarray(
                    obs[..., 2:6].sum((1, 2)).argmax(-1), jnp.int32
                )
                state = state.replace(
                    agent_dir_idx=direction, agent_dir=DIR_TO_VEC[direction]
                )
            expected = oracle.get_obs(state)
            self.assertEqual(obs.dtype, expected["agent_0"].dtype)
            np.testing.assert_array_equal(obs, list(expected.values()))
            for t, moves in enumerate(actions, 1):
                obs, rew, term, trunc, info = pool.step(moves)
                expected, state, rewards, dones, data = advance(
                    key, state, dict(zip(oracle.agents, moves, strict=True))
                )
                np.testing.assert_array_equal(obs, list(expected.values()))
                np.testing.assert_array_equal(rew, list(rewards.values()))
                np.testing.assert_array_equal(
                    info["shaped_reward"], list(data["shaped_reward"].values())
                )
                self.assertFalse(term[0])
                self.assertEqual(trunc[0], bool(dones["__all__"]))
                if t == len(cook):
                    np.testing.assert_array_equal(rew, 20)
                if (
                    not manual
                    and name in ("cramped_room", "cramped_room_v2")
                    and t in (5, 23, 36)
                ):
                    reference = kitchen_frame(oracle, state, v2)
                    frame = render_array(pool)[0]
                    # The outlines and antialiasing differ. Measure each tile
                    # separately so an omitted chef cannot hide in a large board.
                    error = np.abs(frame.astype(float) - reference)
                    tile_mae = error.reshape(
                        oracle.height, 32, oracle.width, 32, 3
                    ).mean((1, 3, 4))
                    self.assertLess(tile_mae.max(), 8)
            self.assertTrue(trunc[0])
        jax.clear_caches()


if __name__ == "__main__":
    absltest.main()
