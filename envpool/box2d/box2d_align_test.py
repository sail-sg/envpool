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

import math
from contextlib import closing
from typing import Any

import gymnasium as gym
import numpy as np
from absl.testing import absltest

import envpool.box2d.registration  # noqa: F401
from envpool.box2d.heuristic import LunarLander, LunarLanderContinuous
from envpool.box2d.oracle import (
    lunar_draws,
    prepare_box2d_import,
    set_walker_terrain,
)
from envpool.heuristic_test_utils import (
    check_heuristic,
    check_pair,
    check_spaces,
)
from envpool.python.protocol import GymnasiumStepReturn, InfoDict
from envpool.python.render_test_utils import render_array
from envpool.registration import make_gym

_SCALE = 30.0

prepare_box2d_import()


def _unwrap(env: gym.Env[Any, Any]) -> Any:
    return env.unwrapped


def _set_body_state(body: Any, state: np.ndarray) -> None:
    body.position = (float(state[0]), float(state[1]))
    body.angle = float(state[2])
    body.linearVelocity = (float(state[3]), float(state[4]))
    body.angularVelocity = float(state[5])
    body.awake = bool(state[6] > 0.5)


def _patch_bipedal_walker(base: Any, info: dict[str, Any]) -> None:
    import Box2D
    from Box2D.b2 import fixtureDef, polygonShape, revoluteJointDef
    from gymnasium.envs.box2d import bipedal_walker

    base._destroy()
    base.world = Box2D.b2World()
    base.world.contactListener_bug_workaround = bipedal_walker.ContactDetector(
        base
    )
    base.world.contactListener = base.world.contactListener_bug_workaround
    base.game_over = False
    base.prev_shaping = None
    base.scroll = 0.0
    base.lidar_render = 0
    base.terrain = []

    path4 = np.asarray(info["path4"][0], dtype=np.float64)
    terrain_polys = path4[:-4] / _SCALE
    for poly in terrain_polys[::-1]:
        body = base.world.CreateStaticBody(
            fixtures=fixtureDef(
                shape=polygonShape(
                    vertices=[tuple(float(v) for v in point) for point in poly]
                ),
                friction=2.5,
            )
        )
        body.color1, body.color2 = (255, 255, 255), (153, 153, 153)
        base.terrain.append(body)

    edge_paths = np.asarray(info["path2"][0], dtype=np.float64) / _SCALE
    set_walker_terrain(
        base, edge_paths[::-1], np.asarray(info["cloud_poly"][0])
    )

    init_x = bipedal_walker.TERRAIN_STEP * bipedal_walker.TERRAIN_STARTPAD / 2
    init_y = bipedal_walker.TERRAIN_HEIGHT + 2 * bipedal_walker.LEG_H
    base.hull = base.world.CreateDynamicBody(
        position=(init_x, init_y), fixtures=bipedal_walker.HULL_FD
    )
    base.hull.color1 = (127, 51, 229)
    base.hull.color2 = (76, 76, 127)
    base.hull.ApplyForceToCenter(
        (float(np.asarray(info["initial_force"])[0]), 0.0), True
    )
    base.legs = []
    base.joints = []
    for sign in [-1, +1]:
        leg = base.world.CreateDynamicBody(
            position=(
                init_x,
                init_y - bipedal_walker.LEG_H / 2 - bipedal_walker.LEG_DOWN,
            ),
            angle=(sign * 0.05),
            fixtures=bipedal_walker.LEG_FD,
        )
        leg.color1 = (153 - sign * 25, 76 - sign * 25, 127 - sign * 25)
        leg.color2 = (102 - sign * 25, 51 - sign * 25, 76 - sign * 25)
        rjd = revoluteJointDef(
            bodyA=base.hull,
            bodyB=leg,
            localAnchorA=(0, bipedal_walker.LEG_DOWN),
            localAnchorB=(0, bipedal_walker.LEG_H / 2),
            enableMotor=True,
            enableLimit=True,
            maxMotorTorque=bipedal_walker.MOTORS_TORQUE,
            motorSpeed=sign,
            lowerAngle=-0.8,
            upperAngle=1.1,
        )
        base.legs.append(leg)
        base.joints.append(base.world.CreateJoint(rjd))

        lower = base.world.CreateDynamicBody(
            position=(
                init_x,
                init_y - bipedal_walker.LEG_H * 3 / 2 - bipedal_walker.LEG_DOWN,
            ),
            angle=(sign * 0.05),
            fixtures=bipedal_walker.LOWER_FD,
        )
        lower.color1 = (153 - sign * 25, 76 - sign * 25, 127 - sign * 25)
        lower.color2 = (102 - sign * 25, 51 - sign * 25, 76 - sign * 25)
        rjd = revoluteJointDef(
            bodyA=leg,
            bodyB=lower,
            localAnchorA=(0, -bipedal_walker.LEG_H / 2),
            localAnchorB=(0, bipedal_walker.LEG_H / 2),
            enableMotor=True,
            enableLimit=True,
            maxMotorTorque=bipedal_walker.MOTORS_TORQUE,
            motorSpeed=1,
            lowerAngle=-1.6,
            upperAngle=-0.1,
        )
        lower.ground_contact = False
        base.legs.append(lower)
        base.joints.append(base.world.CreateJoint(rjd))
    base.drawlist = base.terrain + base.legs + [base.hull]
    base.step(np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32))

    base.game_over = bool(np.asarray(info["game_over"])[0] > 0.5)
    base.prev_shaping = float(np.asarray(info["prev_shaping"])[0])
    base.scroll = float(np.asarray(info["scroll"])[0])
    base.drawlist = base.terrain + base.legs + [base.hull]


def _car_road_vertices(
    track: np.ndarray, index: int
) -> list[tuple[float, float]]:
    from gymnasium.envs.box2d import car_racing

    alpha1, beta1, x1, y1 = track[index]
    del alpha1
    alpha2, beta2, x2, y2 = track[index - 1]
    del alpha2
    road1_l = (
        x1 - car_racing.TRACK_WIDTH * math.cos(beta1),
        y1 - car_racing.TRACK_WIDTH * math.sin(beta1),
    )
    road1_r = (
        x1 + car_racing.TRACK_WIDTH * math.cos(beta1),
        y1 + car_racing.TRACK_WIDTH * math.sin(beta1),
    )
    road2_l = (
        x2 - car_racing.TRACK_WIDTH * math.cos(beta2),
        y2 - car_racing.TRACK_WIDTH * math.sin(beta2),
    )
    road2_r = (
        x2 + car_racing.TRACK_WIDTH * math.cos(beta2),
        y2 + car_racing.TRACK_WIDTH * math.sin(beta2),
    )
    return [road1_l, road1_r, road2_r, road2_l]


def _patch_car_racing(base: Any, info: dict[str, Any]) -> None:
    import Box2D
    from Box2D.b2 import fixtureDef, polygonShape
    from gymnasium.envs.box2d import car_racing
    from gymnasium.envs.box2d.car_dynamics import Car

    if base.road:
        for tile in base.road:
            base.world.DestroyBody(tile)
        base.road = []
    if base.car is not None:
        base.car.destroy()

    base.contactListener_keepref = car_racing.FrictionDetector(
        base, base.lap_complete_percent
    )
    base.world = Box2D.b2World(
        (0, 0), contactListener=base.contactListener_keepref
    )
    base.reward = 0.0
    base.prev_reward = 0.0
    base.tile_visited_count = 0
    base.t = 0.0
    base.new_lap = False
    base.track = [
        tuple(float(v) for v in row) for row in np.asarray(info["track"][0])
    ]
    track = np.asarray(base.track, dtype=np.float64)
    base.road = []

    for idx in range(len(track)):
        vertices = _car_road_vertices(track, idx)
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

    road_poly = np.asarray(info["road_poly"][0], dtype=np.float64)
    road_color = np.asarray(info["road_color"][0], dtype=np.float64)
    base.road_poly = [
        (
            [tuple(float(v) for v in point) for point in poly],
            [int(c) for c in color],
        )
        for poly, color in zip(road_poly, road_color, strict=True)
    ]

    base.car = Car(base.world, *base.track[0][1:4])
    base.car.step(1.0 / car_racing.FPS)
    base.world.Step(1.0 / car_racing.FPS, 6 * 30, 2 * 30)
    base.t += 1.0 / car_racing.FPS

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
    base.car.fuel_spent = float(np.asarray(info["car_fuel_spent"])[0])
    base.reward = float(np.asarray(info["car_reward"])[0])
    base.prev_reward = float(np.asarray(info["car_prev_reward"])[0])
    base.t = float(np.asarray(info["car_time"])[0])
    base.new_lap = bool(np.asarray(info["new_lap"])[0] > 0.5)
    base.tile_visited_count = int(np.asarray(info["tile_visited_count"])[0])
    base.state = base._render("state_pixels")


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

    def assert_rollout_close(
        self,
        task_id: str,
        env_obs: np.ndarray,
        oracle_obs: np.ndarray,
        env_reward: np.ndarray,
        oracle_reward: float,
        env_term: np.ndarray,
        oracle_term: bool,
        env_trunc: np.ndarray,
        oracle_trunc: bool,
    ) -> None:
        """Assert that one EnvPool step matches one synced official step."""
        obs_atol = 2e-4 if task_id != "CarRacing-v3" else 18.0
        reward_atol = 2e-4
        if task_id == "CarRacing-v3":
            self.assertLess(
                np.abs(
                    env_obs[0].astype(np.int16) - oracle_obs.astype(np.int16)
                ).mean(),
                obs_atol,
            )
        else:
            np.testing.assert_allclose(
                env_obs[0], oracle_obs, rtol=2e-5, atol=obs_atol
            )
        np.testing.assert_allclose(
            env_reward[0], oracle_reward, atol=reward_atol
        )
        self.assertEqual(bool(env_term[0]), oracle_term)
        self.assertEqual(bool(env_trunc[0]), oracle_trunc)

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

    def _check_lander(
        self, oracle: Any, action: Any, native: GymnasiumStepReturn
    ) -> float:
        obs, rew, term, trunc, info = native
        with lunar_draws(oracle, info):
            o, r, t, u, _ = oracle.step(action)
        self.assert_rollout_close(
            oracle.spec.id, obs, o, rew, float(r), term, t, trunc, u
        )
        return float(r)

    def test_lunar_lander(self) -> None:
        """Check both pilots through landing and score independent starts."""
        for policy in (LunarLander(), LunarLanderContinuous()):
            with self.subTest(task=policy.task):
                episodes = check_heuristic(
                    policy, 64, self._reset_lander, self._check_lander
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
                    self._check_lander(oracle, action[0], state)
                    _, reward, term, trunc, _ = state
                    if term[0] or trunc[0]:
                        break
                self.assertTrue(term[0])
                self.assertFalse(trunc[0])
                self.assertEqual(reward[0], -100)

    def test_bipedal_walker_rollout_matches_official_after_reset_state_sync(
        self,
    ) -> None:
        """Check BipedalWalker rollout after reset state synchronization."""
        action_cycle = [
            np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.4, -0.6, -0.2, 0.7], dtype=np.float32),
            np.array([-0.3, 0.5, 0.6, -0.4], dtype=np.float32),
        ]
        for task_id in ("BipedalWalker-v3", "BipedalWalkerHardcore-v3"):
            with self.subTest(task_id=task_id):
                env = make_gym(task_id, num_envs=2, seed=[5, 5])
                oracle = gym.make(task_id)
                try:
                    check_spaces(oracle, env)
                    env_obs, info = env.reset()
                    check_pair((env_obs, info))
                    oracle.reset(seed=0)
                    base = _unwrap(oracle)
                    _patch_bipedal_walker(base, info)
                    for step in range(120):
                        action = action_cycle[step % len(action_cycle)]
                        state = env.step(np.stack([action, action]))
                        check_pair(state)
                        env_obs, env_rew, env_term, env_trunc, info = state
                        (
                            oracle_obs,
                            oracle_rew,
                            oracle_term,
                            oracle_trunc,
                            _,
                        ) = oracle.step(action)
                        self.assert_rollout_close(
                            task_id,
                            env_obs,
                            oracle_obs,
                            env_rew,
                            float(oracle_rew),
                            env_term,
                            oracle_term,
                            env_trunc,
                            oracle_trunc,
                        )
                        if bool(env_term[0] or env_trunc[0]):
                            break
                finally:
                    env.close()
                    oracle.close()

    def test_car_racing_rollout_matches_official_after_reset_state_sync(
        self,
    ) -> None:
        """Check CarRacing rollout after reset state synchronization."""
        action_cycle = [
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.15, 0.3, 0.0], dtype=np.float32),
            np.array([-0.2, 0.5, 0.0], dtype=np.float32),
            np.array([0.0, 0.2, 0.2], dtype=np.float32),
        ]
        env = make_gym("CarRacing-v3", num_envs=2, seed=[7, 7])
        oracle = gym.make("CarRacing-v3", render_mode="state_pixels")
        try:
            check_spaces(oracle, env)
            env_obs, info = env.reset()
            check_pair((env_obs, info))
            oracle.reset(seed=0)
            base = _unwrap(oracle)
            _patch_car_racing(base, info)
            for step in range(80):
                action = action_cycle[step % len(action_cycle)]
                state = env.step(np.stack([action, action]))
                check_pair(state)
                env_obs, env_rew, env_term, env_trunc, info = state
                (
                    oracle_obs,
                    oracle_rew,
                    oracle_term,
                    oracle_trunc,
                    _,
                ) = oracle.step(action)
                self.assert_rollout_close(
                    "CarRacing-v3",
                    env_obs,
                    oracle_obs,
                    env_rew,
                    float(oracle_rew),
                    env_term,
                    oracle_term,
                    env_trunc,
                    oracle_trunc,
                )
                np.testing.assert_allclose(
                    np.asarray(info["car_body_states"][0]),
                    _official_car_body_states(base),
                    atol=3e-4,
                    rtol=3e-4,
                )
                np.testing.assert_allclose(
                    np.asarray(info["car_wheel_states"][0]),
                    _official_car_wheel_states(base),
                    atol=3e-4,
                    rtol=3e-4,
                )
                if bool(env_term[0] or env_trunc[0]):
                    break
        finally:
            env.close()
            oracle.close()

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
                    _, info = env.reset()
                    if task_id.startswith("LunarLander"):
                        with lunar_draws(oracle, info, reset=True):
                            oracle.reset()
                    else:
                        oracle.reset(seed=0)
                        base = _unwrap(oracle)
                        if task_id.startswith("BipedalWalker"):
                            _patch_bipedal_walker(base, info)
                        else:
                            _patch_car_racing(base, info)
                    frame = render_array(env)[0].astype(np.int16)
                    expected = np.asarray(oracle.render(), dtype=np.int16)
                    self.assertEqual(frame.shape, expected.shape)
                    self.assertLess(np.abs(frame - expected).mean(), threshold)
                finally:
                    env.close()
                    oracle.close()


if __name__ == "__main__":
    absltest.main()
