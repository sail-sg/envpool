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
"""Transition and render tests against the official highway-env package."""

from __future__ import annotations

from contextlib import closing
from typing import Any, NamedTuple, cast
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from absl.testing import absltest

from envpool.highway.highway_oracle_util import (
    _Case,
    assert_render_matches,
    random_road_oracle,
    sync_highway,
)
from envpool.registration import make_gymnasium

_OFFICIAL_ALIGN_STEPS = 128
_EXIT_ALIGN_STEPS = 120
_INTERSECTION_ALIGN_STEPS = 16
_RACETRACK_ALIGN_STEPS = 120


class _Step(NamedTuple):
    obs: Any
    reward: Any
    terminated: Any
    truncated: Any
    info: dict[str, Any]


def _make_oracle(official_id: str, config: dict[str, Any] | None = None) -> Any:
    try:
        wrapper = cast(Any, gym.make(official_id, render_mode="rgb_array"))
    except TypeError:
        wrapper = cast(Any, gym.make(official_id))
    env = wrapper.unwrapped
    if official_id.startswith("intersection-"):
        env.configure({"initial_vehicle_count": 0})
    env.configure({
        "offscreen_rendering": True,
        "render_agent": True,
        **(config or {}),
    })
    env.render_mode = "rgb_array"
    return wrapper


def _envpool_step(env: Any, case: _Case, action: Any) -> _Step:
    if case.player_count == 1:
        return _Step(*env.step(np.asarray(action)[None, ...]))
    return _Step(*env.step(np.asarray(action), np.asarray([0], dtype=np.int32)))


def _envpool_obs(obs: Any, case: _Case) -> Any:
    if isinstance(obs, dict):
        return {key: _envpool_obs(value, case) for key, value in obs.items()}
    obs_array = np.asarray(obs)
    if case.player_count == 1:
        return obs_array[0]
    return tuple(obs_array[player] for player in range(case.player_count))


def _envpool_scalar(value: Any) -> Any:
    value_array = np.asarray(value)
    assert value_array.shape[:1] == (1,), value_array.shape
    return value_array[0]


def _assert_exposed_info_matches_official(
    actual_info: dict[str, Any], expected_info: dict[str, Any]
) -> None:
    for key in ("speed", "crashed", "is_success", "parked"):
        assert (key in actual_info) == (key in expected_info), key
        if key in expected_info:
            value = expected_info[key]
            _assert_tree_close(
                _envpool_scalar(actual_info[key]),
                np.float32(value) if key == "speed" else value,
            )


def _assert_tree_close(actual: Any, expected: Any) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree_close(actual[key], expected[key])
        return
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_tree_close(actual_item, expected_item)
        return
    actual_array = np.asarray(actual)
    expected_array = np.asarray(expected)
    if np.issubdtype(expected_array.dtype, np.floating):
        # Float32 outputs round the physics once. Float64 values can accumulate
        # roundoff over a rollout of up to 128 policy steps with physics substeps.
        tolerance = max(4 * float(np.finfo(expected_array.dtype).eps), 1e-12)
        np.testing.assert_allclose(
            actual_array,
            expected_array,
            rtol=tolerance,
            atol=tolerance,
            strict=True,
        )
    else:
        np.testing.assert_array_equal(actual_array, expected_array, strict=True)


def _restore_official_idm_defaults() -> None:
    from highway_env.vehicle.behavior import IDMVehicle

    # IntersectionEnv mutates the global IDMVehicle class during reset.
    IDMVehicle.COMFORT_ACC_MAX = 3.0
    IDMVehicle.COMFORT_ACC_MIN = -5.0
    IDMVehicle.DISTANCE_WANTED = 10.0


class _HighwayOfficialAlignTest(absltest.TestCase):
    def test_highway_steps_and_render_match_official_after_reset(self) -> None:
        config = {"vehicles_count": 0, "initial_lane_id": 1}
        for official_id in ("highway-v0", "highway-fast-v0"):
            with self.subTest(official_id=official_id):
                self._assert_native_rollout(
                    _Case(official_id),
                    seed=0,
                    config=config,
                    actions=(1, 3, 3, 4),
                    max_steps=_OFFICIAL_ALIGN_STEPS,
                )

    def test_native_official_backend_matches_official_from_patched_reset_state(
        self,
    ) -> None:
        test_cases = (
            (_Case("merge-v0"), (1, 4), 16, 16),
            (_Case("merge-v1"), (1, 4), 16, 16),
            (_Case("merge-generic-v0"), (1, 4), 16, 10),
            (_Case("merge-generic-v1"), (1, 4), 16, 10),
            (_Case("roundabout-v0"), (1,), 11, 10),
            (_Case("roundabout-v1"), (3,), 11, 10),
            (_Case("roundabout-generic-v0"), (1,), 17, 10),
            (_Case("roundabout-generic-v1"), (0,), 17, 10),
            (_Case("two-way-v0"), (0,), 15, 10),
            (_Case("u-turn-v0"), (1,), 7, 7),
            (_Case("u-turn-v1"), (2,), 7, 7),
        )
        for case, actions, max_steps, min_steps in test_cases:
            with self.subTest(official_id=case.official_id):
                # Random traffic can end an episode early. Cover several
                # seeds and keep the aggregate rollout-length requirement.
                total_steps = sum(
                    self._assert_native_rollout(
                        case,
                        seed=seed,
                        actions=actions,
                        max_steps=max_steps,
                    )
                    for seed in (7, 11, 43)
                )
                self.assertGreaterEqual(total_steps, min_steps)

    def _assert_native_rollout(
        self,
        case: _Case,
        *,
        seed: int,
        actions: tuple[Any, ...],
        max_steps: int,
        config: dict[str, Any] | None = None,
        expected_end: str | None = None,
    ) -> int:
        env = make_gymnasium(
            case.official_id,
            num_envs=1,
            seed=seed,
            render_mode="rgb_array",
            **(config or {}),
        )
        env_obs, _ = env.reset()
        if case.official_id == "random-road-v0":
            oracle = random_road_oracle(env, **(config or {}))
        else:
            oracle = _make_oracle(case.official_id, config)
            oracle.reset(seed=123)
            if not case.official_id.startswith("intersection-"):
                _restore_official_idm_defaults()
            sync_highway(oracle, env)
        steps = 0
        try:
            _assert_tree_close(
                _envpool_obs(env_obs, case),
                oracle.unwrapped.observation_type.observe(),
            )
            assert_render_matches(env, oracle, "reset")

            for step in range(max_steps):
                action = actions[step % len(actions)]
                expected = _Step(*oracle.step(action))
                actual = _envpool_step(env, case, action)
                steps += 1

                _assert_tree_close(_envpool_obs(actual.obs, case), expected.obs)
                if case.player_count == 1:
                    _assert_tree_close(
                        _envpool_scalar(actual.reward),
                        np.float32(expected.reward),
                    )
                    _assert_exposed_info_matches_official(
                        actual.info, expected.info
                    )
                else:
                    # v0 returns the mean. All versions report individual
                    # rewards in info, including v1/v2's MultiAgentWrapper.
                    _assert_tree_close(
                        actual.reward,
                        np.asarray(
                            expected.info["agents_rewards"], dtype=np.float32
                        ),
                    )
                # Intersection v1/v2 return a flag per player.
                terminated = bool(np.all(expected.terminated))
                np.testing.assert_array_equal(
                    _envpool_scalar(actual.terminated), terminated
                )
                np.testing.assert_array_equal(
                    _envpool_scalar(actual.truncated), expected.truncated
                )
                assert_render_matches(env, oracle, f"step {step}")
                if terminated or bool(expected.truncated):
                    break
            if expected_end in ("timeout", "exit"):
                self.assertTrue(expected.truncated)
                self.assertFalse(expected.terminated)
                if expected_end == "exit":
                    self.assertTrue(actual.info["is_success"][0])
                    reset = _envpool_step(env, case, actions[0])
                    self.assertFalse(reset.info["is_success"][0])
            elif expected_end is not None:
                self.assertTrue(expected.terminated)
                self.assertTrue(actual.info[expected_end][0])
        finally:
            env.close()
            oracle.close()
        return steps

    def test_generated_road_matches_official_until_crash_park_or_timeout(
        self,
    ) -> None:
        from highway_env.road.generation.engine.gen_utils import (
            line_intersection_t,
        )

        def intersection(
            a: Any, av: Any, b: Any, bv: Any
        ) -> tuple[float, float]:
            t, u = line_intersection_t(a, av, b, bv)
            # A singular solve returns (0, 0), a false hit on a parallel
            # curb. Both parameters can be zero only if the origins coincide.
            if t == u == 0 and not np.array_equal(a, b):
                return np.inf, np.inf
            return t, u

        def drive(
            end: str, seed: int, *actions: tuple[float, float], **config: int
        ) -> None:
            with (
                self.subTest(end=end),
                patch(
                    "highway_env.envs.common.observation.line_intersection_t",
                    intersection,
                ),
            ):
                self._assert_native_rollout(
                    _Case("random-road-v0"),
                    seed=seed,
                    config=config,
                    actions=tuple(
                        np.array(move, dtype=np.float32) for move in actions
                    ),
                    max_steps=32,
                    expected_end=end,
                )

        drive("crashed", 0, (0.3, 0.35), (0.1, -0.05))
        drive("timeout", 2, (0.02, 0.04), (-0.02, -0.04), max_timesteps=8)

        # Find adjacent spots that allow a straight approach on any platform.
        for seed in range(128):
            with closing(
                make_gymnasium("RandomRoad-v0", seed=seed, parking_seed=seed)
            ) as pool:
                dx, dy, cosine, _ = pool.reset()[0]["relative_goal"][0]
            if 0.08 < abs(dx) < 0.12 and abs(dy) < 0.003 and cosine > 0.998:
                break
        else:
            self.fail("No adjacent parking spots on the generated roads")

        # Two seconds accelerating and two braking travel 4*a meters.
        # Goal offsets are in 100 m units and the acceleration range is ±5.
        a = 5 * float(dx)
        drive(
            "parked", seed, (a, 0), (a, 0), (-a, 0), (-a, 0), parking_seed=seed
        )

    def test_native_parking_steps_match_official_from_patched_state(
        self,
    ) -> None:
        actions = tuple(
            np.asarray(move, dtype=np.float32)
            for move in ((0, 0), (0.25, -0.15), (-0.25, 0.15), (0, 0))
        )
        for task in (
            "parking-v0",
            "parking-ActionRepeat-v0",
            "parking-parked-v0",
        ):
            with self.subTest(official_id=task):
                self._assert_native_rollout(
                    _Case(task),
                    seed=11,
                    actions=actions,
                    max_steps=_OFFICIAL_ALIGN_STEPS,
                )

    def test_native_exit_matches_official_from_patched_state(self) -> None:
        # Let traffic pass, move right onto the ramp and continue to timeout.
        take_exit = (1,) * 9 + (2,) * 9
        for case in (_Case("exit-v0"), _Case("exit-v1")):
            total_steps = 0
            for actions in ((1,), take_exit, (3,), (4,), (1, 3)):
                with self.subTest(
                    official_id=case.official_id, actions=actions
                ):
                    total_steps += self._assert_native_rollout(
                        case,
                        seed=13,
                        actions=actions,
                        max_steps=_EXIT_ALIGN_STEPS,
                        expected_end="exit" if actions == take_exit else None,
                    )
            self.assertGreaterEqual(total_steps, 80)

    def test_native_intersection_matches_official_from_patched_state(
        self,
    ) -> None:
        discrete_action_sequences = (
            (1,),
            (0,),
            (2,),
            (0, 0, 1, 0),
            (1, 2, 0, 1),
        )
        continuous_action_sequences = (
            (np.asarray([0.0, 0.0], dtype=np.float32),),
            (np.asarray([-1.0, 0.0], dtype=np.float32),),
            (np.asarray([0.0, 0.2], dtype=np.float32),),
            (np.asarray([0.0, -0.2], dtype=np.float32),),
            (
                np.asarray([0.0, 0.0], dtype=np.float32),
                np.asarray([0.25, -0.15], dtype=np.float32),
                np.asarray([-0.25, 0.15], dtype=np.float32),
                np.asarray([0.0, 0.0], dtype=np.float32),
            ),
        )
        for case, action_sequences in (
            (_Case("intersection-v0"), discrete_action_sequences),
            (_Case("intersection-v1"), continuous_action_sequences),
            (_Case("intersection-v2"), discrete_action_sequences),
        ):
            total_steps = 0
            for actions in action_sequences:
                with self.subTest(
                    official_id=case.official_id, actions=actions
                ):
                    total_steps += self._assert_native_rollout(
                        case,
                        seed=17,
                        config={"spawn_probability": 0.0},
                        actions=actions,
                        max_steps=_INTERSECTION_ALIGN_STEPS,
                    )
            self.assertGreaterEqual(total_steps, 25)

    def test_native_multi_agent_intersection_matches_official_patched_state(
        self,
    ) -> None:
        action_sequences = (
            ((1, 1),),
            ((0, 1),),
            ((0, 0),),
            ((2, 2),),
            ((1, 1), (2, 1), (1, 0), (0, 2), (1, 1)),
            ((0, 2), (1, 1), (2, 0), (1, 2)),
        )
        for case in (
            _Case("intersection-multi-agent-v0", player_count=2),
            _Case("intersection-multi-agent-v1", player_count=2),
            _Case("intersection-multi-agent-v2", player_count=2),
        ):
            total_steps = 0
            for actions in action_sequences:
                with self.subTest(
                    official_id=case.official_id, actions=actions
                ):
                    total_steps += self._assert_native_rollout(
                        case,
                        seed=19,
                        config={"spawn_probability": 0.0},
                        actions=actions,
                        max_steps=_INTERSECTION_ALIGN_STEPS,
                    )
            self.assertGreaterEqual(total_steps, 25)

    def test_native_lane_keeping_matches_official_through_lane_change(
        self,
    ) -> None:
        # Full steering leaves the straight lane by step four. Keep driving
        # to check that the new reference persists with different controls.
        actions = tuple(
            np.array([steer], np.float32)
            for steer in (-1, -1, -1, -1, 0, 0.25, 1, 0)
        )
        for frequency in (10, 5):
            with self.subTest(policy_frequency=frequency):
                self._assert_native_rollout(
                    _Case("lane-keeping-v0"),
                    seed=23,
                    config={
                        "state_noise": 0.0,
                        "derivative_noise": 0.0,
                        "policy_frequency": frequency,
                    },
                    actions=actions,
                    max_steps=len(actions),
                )

    def test_time_to_collision_at_two_decisions_per_second(self) -> None:
        for task, action, steps in (
            ("two-way-v0", 0, 15),
            ("u-turn-v0", 1, 4),
            ("u-turn-v1", 2, 4),
        ):
            with self.subTest(task=task):
                self._assert_native_rollout(
                    _Case(task),
                    seed=5,
                    config={"policy_frequency": 2},
                    actions=(action,),
                    max_steps=steps,
                    expected_end="timeout" if task == "two-way-v0" else None,
                )

    def test_native_racetrack_matches_official_from_patched_state(self) -> None:
        actions = (np.asarray([0.0], dtype=np.float32),)
        for case in (
            _Case("racetrack-v0"),
            _Case("racetrack-v1"),
            _Case("racetrack-large-v0"),
            _Case("racetrack-large-v1"),
            _Case("racetrack-oval-v0"),
            _Case("racetrack-oval-v1"),
        ):
            with self.subTest(official_id=case.official_id):
                self._assert_native_rollout(
                    case,
                    seed=29,
                    actions=actions,
                    max_steps=_RACETRACK_ALIGN_STEPS,
                )


if __name__ == "__main__":
    absltest.main()
