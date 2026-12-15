# Copyright 2026 Garena Online Private Limited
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
"""Official Gymnasium alignment tests for Box2D environments."""

from contextlib import closing, nullcontext
from typing import Any
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from absl.testing import absltest

import envpool.box2d.registration  # noqa: F401
from envpool.box2d.heuristic import (
    BipedalWalker,
    BipedalWalkerHardcore,
    CarRacing,
    LunarLander,
    LunarLanderContinuous,
)
from envpool.box2d.oracle import (
    lunar_draws,
    prepare_box2d_import,
    set_walker_terrain,
)
from envpool.heuristic_test_utils import check_heuristic
from envpool.python.protocol import GymnasiumStepReturn, InfoDict
from envpool.python.render_test_utils import render_array
from envpool.registration import make_gym

prepare_box2d_import()


def _set_body_state(body: Any, state: np.ndarray) -> None:
    body.position = (float(state[0]), float(state[1]))
    body.angle = float(state[2])
    body.linearVelocity = (float(state[3]), float(state[4]))
    body.angularVelocity = float(state[5])
    body.awake = bool(state[6] > 0.5)


def _reset_walker(oracle: Any, obs: np.ndarray, info: InfoDict) -> None:
    """Supply only terrain, clouds and impulse. Gym builds and steps the walker."""
    from Box2D.b2 import fixtureDef, polygonShape

    base = oracle.unwrapped

    def terrain(hardcore: bool) -> None:
        base.terrain = []
        for poly in info["obstacles"][0]:
            body = base.world.CreateStaticBody(
                fixtures=fixtureDef(
                    shape=polygonShape(vertices=poly.tolist()), friction=2.5
                )
            )
            body.color1, body.color2 = (255, 255, 255), (153, 153, 153)
            base.terrain.append(body)
        set_walker_terrain(
            base, info["terrain_edges"][0], info["cloud_poly"][0]
        )

    with (
        patch.object(base, "_generate_terrain", terrain),
        patch.object(base, "_generate_clouds"),
        patch.object(base, "_np_random") as rng,
    ):
        rng.uniform.return_value = float(info["initial_force"][0])
        expected, _ = oracle.reset()
    np.testing.assert_allclose(obs[0], expected, atol=2e-4)


def _create_track(base: Any, info: InfoDict) -> bool:
    from Box2D.b2 import fixtureDef, polygonShape
    from gymnasium.envs.box2d.car_racing import TRACK_WIDTH

    track = np.asarray(info["track"][0], dtype=np.float64)
    base.track = track.tolist()
    heading, center = track[:, 1], track[:, 2:]
    normal = TRACK_WIDTH * np.column_stack((np.cos(heading), np.sin(heading)))
    left, right = (center - normal).tolist(), (center + normal).tolist()
    base.road = []

    for idx in range(len(track)):
        vertices = [left[idx], right[idx], right[idx - 1], left[idx - 1]]
        tile = base.world.CreateStaticBody(
            fixtures=fixtureDef(shape=polygonShape(vertices=vertices))
        )
        tile.userData = tile
        color_delta = 0.01 * (idx % 3) * 255
        tile.color = base.road_color + color_delta
        tile.road_visited = False
        tile.road_friction = 1.0
        tile.idx = idx
        tile.fixtures[0].sensor = True
        base.road.append(tile)

    base.road_poly = list(
        zip(
            info["road_poly"][0].tolist(),
            info["road_color"][0].astype(int).tolist(),
            strict=True,
        )
    )

    return True


def _reset_car(oracle: Any, obs: np.ndarray, info: InfoDict) -> None:
    """Let Gym build the car and detect starting tile contacts on this track."""
    base = oracle.unwrapped
    with patch.object(base, "_create_track", lambda: _create_track(base, info)):
        expected, _ = oracle.reset()
    assert np.abs(obs[0].astype(np.int16) - expected).mean() < 18
    assert info["tile_visited_count"][0] == base.tile_visited_count


def _set_car_state(base: Any, info: InfoDict) -> None:
    body_states = np.asarray(info["car_body_states"][0])
    _set_body_state(base.car.hull, body_states[0])
    for wheel, state in zip(base.car.wheels, body_states[1:], strict=True):
        _set_body_state(wheel, state)
    for wheel, state in zip(
        base.car.wheels, np.asarray(info["car_wheel_states"][0]), strict=True
    ):
        wheel.gas = float(state[0])
        wheel.brake = float(state[1])
        wheel.steer = float(state[2])
        wheel.phase = float(state[3])
        wheel.omega = float(state[4])


def _official_car_body_states(base: Any) -> np.ndarray:
    bodies = [base.car.hull] + list(base.car.wheels)
    return np.asarray([
        [
            body.position.x,
            body.position.y,
            body.angle,
            body.linearVelocity.x,
            body.linearVelocity.y,
            body.angularVelocity,
            1.0 if body.awake else 0.0,
        ]
        for body in bodies
    ])


def _official_car_wheel_states(base: Any) -> np.ndarray:
    return np.asarray([
        [wheel.gas, wheel.brake, wheel.steer, wheel.phase, wheel.omega]
        for wheel in base.car.wheels
    ])


class Box2DOfficialAlignTest(absltest.TestCase):
    """Check EnvPool Box2D envs against official Gymnasium implementations."""

    def _check_step(
        self, oracle: Any, action: Any, native: GymnasiumStepReturn
    ) -> float:
        obs, reward, term, trunc, info = native
        task = oracle.spec.id
        with (
            lunar_draws(oracle, info)
            if task.startswith("LunarLander")
            else nullcontext()
        ):
            expected, r, t, u, result = oracle.step(action)
        self.assertEqual(bool(term[0]), t)
        self.assertEqual(bool(trunc[0]), u)
        np.testing.assert_allclose(reward[0], r, atol=2e-4)
        if task == "CarRacing-v3":
            self.assertLess(
                np.abs(obs[0].astype(np.int16) - expected).mean(), 18
            )
            self._check_car(oracle.unwrapped, info)
            if t:
                self.assertTrue(result["lap_finished"])
        else:
            np.testing.assert_allclose(obs[0], expected, rtol=2e-5, atol=2e-4)
        return float(r)

    def test_lunar_lander_random_inputs(self) -> None:
        """The draws passed to the oracle should be independent uniforms."""
        from gymnasium.envs.box2d import lunar_lander as ll

        env = make_gym("LunarLander-v3", num_envs=32, num_threads=2)
        self.addCleanup(env.close)
        samples = []
        for _ in range(16):
            _, launch = env.reset()
            *_, flight = env.step(np.full(32, 2))
            h = launch["terrain_heights"] / (ll.VIEWPORT_H / ll.SCALE / 4) - 1
            # The five central heights form the fixed landing pad.
            mid = (h.shape[1] - 1) // 2
            pad = slice(mid - 2, mid + 3)
            np.testing.assert_array_equal(h[:, pad], 0)
            samples.append(
                np.column_stack((
                    np.delete(h, pad, axis=1),
                    launch["initial_force"] / ll.INITIAL_RANDOM,
                    launch["last_dispersion"],
                    flight["last_dispersion"],
                ))
            )
        draws = np.concatenate(samples)
        self.assertTrue((np.abs(draws) <= 1).all())
        # About six standard errors for 512 draws from U(-1, 1).
        np.testing.assert_allclose(draws.mean(axis=0), 0, atol=0.15)
        np.testing.assert_allclose(
            np.cov(draws.T), np.eye(draws.shape[1]) / 3, atol=0.09
        )

    @staticmethod
    def _reset_lander(oracle: Any, obs: np.ndarray, info: InfoDict) -> None:
        with lunar_draws(oracle, info, reset=True):
            expected, _ = oracle.reset()
        np.testing.assert_allclose(obs[0], expected, atol=2e-4)

    def test_lunar_lander(self) -> None:
        """Check both pilots through landing and score independent starts."""
        for policy in (LunarLander(), LunarLanderContinuous()):
            with self.subTest(task=policy.task):
                episodes = check_heuristic(
                    policy, 64, self._reset_lander, self._check_step
                )
                self.assertGreaterEqual(
                    np.mean([e.score for e in episodes]), 280
                )
                self.assertGreaterEqual(
                    sum(e.outcome == "on_pad" for e in episodes), 62
                )

    def test_lander_modes_and_crash(self) -> None:
        """Check both aliases and engine thresholds on a crash trajectory."""
        # Pulse the engines and cut power. At exactly 0.5 the side engine
        # stays off, and a negative command should never fire the main one.
        for name, other, continuous, controls in (
            ("LunarLander", "LunarLanderContinuous", False, [2, 1, 3, 0]),
            (
                "LunarLanderContinuous",
                "LunarLander",
                True,
                [[0.8, 0], [-0.2, 0.9], [0.5, -0.7], [-1, 0.5]],
            ),
        ):
            with (
                self.subTest(task=name),
                closing(gym.make(name + "-v3")) as oracle,
                closing(make_gym(name + "-v2", seed=0)) as alias,
                closing(
                    make_gym(other + "-v3", seed=0, continuous=continuous)
                ) as replay,
            ):
                initial = alias.reset()
                np.testing.assert_equal(initial, replay.reset())
                self._reset_lander(oracle, *initial)
                for step in range(alias.config["max_episode_steps"]):
                    action = np.array(
                        [controls[min(step, len(controls) - 1)]],
                        dtype=np.float32 if continuous else np.int32,
                    )
                    state = alias.step(action)
                    np.testing.assert_equal(state, replay.step(action))
                    self._check_step(oracle, action[0], state)
                    _, reward, term, trunc, _ = state
                    if term[0] or trunc[0]:
                        break
                self.assertTrue(term[0])
                self.assertFalse(trunc[0])
                self.assertEqual(reward[0], -100)

    def test_bipedal_walker(self) -> None:
        """Check course completion at Gym's target and include falls in the mean."""
        for policy, n, solved, minimum in (
            (BipedalWalker(), 24, 22, 305),
            (BipedalWalkerHardcore(), 32, 26, 270),
        ):
            with self.subTest(task=policy.task):
                runs = check_heuristic(
                    policy, n, _reset_walker, self._check_step
                )
                self.assertGreaterEqual(
                    sum(
                        e.outcome == "finished" and e.score >= 300 for e in runs
                    ),
                    solved,
                )
                self.assertGreaterEqual(
                    np.mean([e.score for e in runs]), minimum
                )

    def _check_car(self, base: Any, info: InfoDict) -> None:
        np.testing.assert_allclose(
            info["car_body_states"][0],
            _official_car_body_states(base),
            atol=3e-4,
            rtol=3e-4,
        )
        np.testing.assert_allclose(
            info["car_wheel_states"][0],
            _official_car_wheel_states(base),
            atol=3e-4,
            rtol=3e-4,
        )
        self.assertEqual(info["tile_visited_count"][0], base.tile_visited_count)
        # Bound drift integrated over hundreds of steering inputs. Never
        # overwrite the oracle's tile visits, rewards or lap state.
        if info["elapsed_step"][0] % 20 == 0:
            _set_car_state(base, info)

    def test_car_racing(self) -> None:
        """Drive a complete lap and account for every road tile and step."""
        # Step rewards are differences of float32 totals near 1000.
        # Allow less than a single 0.1 step penalty for accumulated rounding.
        runs = check_heuristic(
            CarRacing(), 4, _reset_car, self._check_step, score_atol=0.05
        )
        for run in runs:
            self.assertEqual(run.outcome, "finished")
            self.assertGreater(run.score, 900)
            self.assertAlmostEqual(
                run.score, 1000 - 0.1 * run.steps, delta=0.05
            )

    def test_reset_render_matches_official_after_state_sync(self) -> None:
        """Check reset render output after official state synchronization."""
        thresholds = {
            "BipedalWalker-v3": 20.0,
            "BipedalWalkerHardcore-v3": 20.0,
            "CarRacing-v3": 15.0,
            "LunarLander-v3": 20.0,
            "LunarLanderContinuous-v3": 20.0,
        }
        for task_id, threshold in thresholds.items():
            with self.subTest(task_id=task_id):
                env = make_gym(
                    task_id,
                    num_envs=1,
                    seed=11,
                    render_mode="rgb_array",
                )
                oracle = gym.make(task_id, render_mode="rgb_array")
                try:
                    obs, info = env.reset()
                    if task_id.startswith("LunarLander"):
                        self._reset_lander(oracle, obs, info)
                    elif task_id.startswith("BipedalWalker"):
                        _reset_walker(oracle, obs, info)
                    else:
                        _reset_car(oracle, obs, info)
                    frame = render_array(env)[0].astype(np.int16)
                    expected = np.asarray(oracle.render(), dtype=np.int16)
                    self.assertEqual(frame.shape, expected.shape)
                    self.assertLess(np.abs(frame - expected).mean(), threshold)
                finally:
                    env.close()
                    oracle.close()


if __name__ == "__main__":
    absltest.main()
