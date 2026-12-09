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

"""Drive the polygon robots through every official JaxNav scenario."""

from contextlib import closing
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from absl.testing import absltest, parameterized
from jaxmarl.environments.jaxnav.jaxnav_env import EnvInstance
from jaxmarl.environments.jaxnav.jaxnav_singletons import (
    make_jaxnav_singleton,
    registered_singletons,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import envpool.jaxmarl.registration  # noqa: F401
from envpool.python.render_test_utils import render_array
from envpool.registration import make_gymnasium


def nav_frame(env: Any, state: Any) -> np.ndarray:
    """Draw the upstream map, poses and goals without axes or tick labels."""
    h, w = state.map_data.shape
    fig = Figure(figsize=(w / 2, h / 2), dpi=64)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    env.map_obj.plot_map(ax, state.map_data)
    env.map_obj.plot_agents(ax, state.pos, state.theta, state.goal, state.done)
    ax.set_axis_off()
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3]


def drive(obs: np.ndarray, t: int) -> np.ndarray:
    """Aim at each goal, with a small, varying steering correction."""
    turn = obs[:, -2] * np.pi
    speed = np.where(np.abs(turn) < 0.65, 0.86, 0.0)
    spin = np.clip(
        turn + 0.05 * np.sin(t / 3 + np.arange(len(obs))), -0.45, 0.45
    )
    return np.stack((speed, spin), axis=-1).astype(np.float32)


class _NavTest(parameterized.TestCase):
    def test_spawns(self) -> None:
        with closing(make_gymnasium("JaxMARL/jaxnav", num_envs=32)) as pool:
            _, info = pool.reset()
        grid = info["map"]
        walls = grid[:, 1:-1, 1:-1].sum((1, 2))
        self.assertTrue(np.all(walls < 24))
        self.assertGreater(np.ptp(walls), 10)
        poses = info["pose"].reshape(len(grid), -1, 3)
        starts = poses[:, :, :2]
        goals = info["goal"].reshape(starts.shape)
        self.assertTrue((np.abs(poses[:, :, 2]) <= np.pi).all())
        self.assertTrue((np.linalg.norm(starts - goals, axis=-1) > 0.6).all())
        i, j = np.triu_indices(starts.shape[1], 1)
        for points in (starts, goals):
            x, y = points.astype(int).transpose(2, 0, 1)
            np.testing.assert_array_equal(
                grid[np.arange(len(grid))[:, None], y, x], 0
            )
            self.assertTrue(
                (
                    np.linalg.norm(points[:, i] - points[:, j], axis=-1) > 0.9
                ).all()
            )

    @parameterized.parameters("", *registered_singletons)
    def test_course(self, name: str) -> None:
        key = jax.random.key(19)
        task = "JaxMARL/jaxnav"
        if name:
            task += "/" + name
            oracle = make_jaxnav_singleton(name, map_id="Grid-Rand-Poly")
        else:
            oracle = jaxmarl.make("jaxnav")
        with closing(
            make_gymnasium(task, seed=23, render_mode="rgb_array")
        ) as pool:
            obs, info = pool.reset()
            if name:
                expected, state = oracle.reset()
                np.testing.assert_array_equal(info["map"][0], state.map_data)
                np.testing.assert_allclose(info["goal"], state.goal, atol=2e-6)
            else:
                # Only the random initial map, poses and goals are shared.
                pose = jnp.asarray(info["pose"])
                expected, state = oracle.set_env_instance(
                    EnvInstance(
                        agent_pos=pose[:, :2],
                        agent_theta=pose[:, 2],
                        goal_pos=jnp.asarray(info["goal"]),
                        map_data=jnp.asarray(info["map"][0]),
                        rew_lambda=0.5,
                    )
                )
            for t in range(501):
                ref = np.asarray([expected[a] for a in oracle.agents])
                self.assertEqual(obs.dtype, ref.dtype)
                np.testing.assert_allclose(
                    info["pose"][:, :2], state.pos, atol=1e-5
                )
                np.testing.assert_allclose(
                    info["pose"][:, 2], state.theta, atol=1e-5
                )
                np.testing.assert_allclose(obs[:, -5:], ref[:, -5:], atol=2e-5)
                # The 120-point sensor quantizes distance. Rounding at a
                # bin boundary may move an isolated hit one sample, never
                # a whole scan. Bound both the size and extent of the error.
                bins = np.rint(np.abs(obs[:, :-5] - ref[:, :-5]) * 119)
                self.assertLessEqual(bins.max(), 1)
                self.assertLessEqual(bins.sum(axis=1).max(), 2)
                np.testing.assert_allclose(
                    (obs[:, :-5] + 0.5) * 119,
                    np.rint((obs[:, :-5] + 0.5) * 119),
                    atol=1e-5,
                )
                if t in (0, 5):
                    ref_frame = nav_frame(oracle, state)
                    frame = render_array(pool)[0]
                    self.assertLess(
                        np.abs(frame.astype(float) - ref_frame).mean(), 4
                    )
                    # White space and walls must not hide a missing robot.
                    masks = [
                        (im[..., 0] > 140) & (im[..., 1] < 60)
                        for im in (frame, ref_frame)
                    ]
                    self.assertGreater(
                        (masks[0] & masks[1]).sum(),
                        0.65 * (masks[0] | masks[1]).sum(),
                    )
                if state.ep_done:
                    break
                moves = drive(obs, t)
                expected, state, r, d, data = oracle.step_env(
                    key, state, dict(zip(oracle.agents, moves, strict=True))
                )
                obs, rew, term, trunc, info = pool.step(moves)
                np.testing.assert_allclose(
                    rew, [r[a] for a in oracle.agents], atol=2e-6
                )
                self.assertEqual(bool(term[0] or trunc[0]), bool(d["__all__"]))
                np.testing.assert_array_equal(
                    info["players"]["terminated"] | trunc[0], state.done
                )
                for event in ("GoalR", "MapC", "AgentC", "TimeO"):
                    np.testing.assert_array_equal(info[event], data[event])
            else:
                self.fail("JaxNav episode did not end")
        jax.clear_caches()

    def test_discrete_timeout(self) -> None:
        task = "JaxMARL/jaxnav/BlankTest"
        o = make_jaxnav_singleton(
            "BlankTest",
            map_id="Grid-Rand-Poly",
            act_type="Discrete",
            max_steps=20,
        )
        _, state = o.reset()
        with closing(
            make_gymnasium(task, act_type="Discrete", max_episode_steps=20)
        ) as pool:
            pool.reset()
            for t in range(20):
                a = t % 15
                ref, state, _, d, info = o.step_env(
                    jax.random.key(0), state, {"agent_0": a}
                )
                obs, _, term, trunc, actual = pool.step(np.array([a]))
                np.testing.assert_allclose(
                    obs[0, -5:], ref["agent_0"][-5:], atol=2e-6
                )
                self.assertFalse(term[0])
                self.assertEqual(trunc[0], bool(d["__all__"]))
                np.testing.assert_array_equal(actual["TimeO"], info["TimeO"])
            self.assertTrue(trunc[0])


if __name__ == "__main__":
    absltest.main()
