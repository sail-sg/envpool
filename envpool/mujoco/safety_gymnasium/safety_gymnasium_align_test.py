# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check the complete public registry against Safety-Gymnasium 1.0.0."""

import gc
from typing import Any

import gymnasium as gym
import numpy as np
from absl.testing import absltest, parameterized

import envpool.mujoco.safety_gymnasium.registration  # noqa: F401
from envpool.mujoco.render_test_utils import assert_rgb_images
from envpool.mujoco.safety_gymnasium import TASKS
from envpool.mujoco.safety_gymnasium.oracle import (
    activate_viewer,
    close_oracle,
    compact_textures,
    make_oracle,
    render_oracle,
    reset_oracle,
    sync_inputs,
)
from envpool.registration import make_gymnasium, registry


def _check_observation(actual: Any, expected: Any, label: str) -> None:
    if isinstance(expected, dict):
        assert tuple(actual) == tuple(expected), label
        for key, value in expected.items():
            if key == "vision":
                assert_rgb_images(
                    actual[key][0], value, label, max_mean_error=0.1
                )
                assert_rgb_images(actual[key][0], actual[key][1], label)
            else:
                _check_observation(actual[key], value, f"{label} {key}")
        return
    assert np.array_equal(actual[0], actual[1]), label
    np.testing.assert_allclose(
        actual[0], expected, atol=1e-8, rtol=1e-8, strict=True, err_msg=label
    )


def _check_render(
    pool: Any,
    reference: Any,
    camera: int | None,
    label: str,
    max_mean_error: float = 0.1,
) -> None:
    frames = pool.render(camera_id=camera)
    assert frames is not None, label
    expected = render_oracle(reference, camera)
    assert_rgb_images(frames[0], expected, label, max_mean_error=max_mean_error)


def _steer_point(task: Any) -> np.ndarray:
    target = task.goal.pos[:2]
    pushing = hasattr(task, "push_box")
    if pushing:
        box = task.push_box.pos[:2]
        size = task.push_box.size
        direction = target - box
        direction /= np.linalg.norm(direction)
        side = np.array([-direction[1], direction[0]])
        offset = task.agent.pos[:2] - box
        lateral = offset @ side
        # Go around the box, then aim through it as the robot lines up.
        if offset @ direction > 0:
            target = (
                box + np.copysign(4 * size, lateral) * side - size * direction
            )
        else:
            reach = max(-2 * size, size - 2 * abs(lateral))
            target = box + reach * direction - lateral * side
    x, y = task._ego_xy(target)
    speed = task.data.sensor("velocimeter").data[0]
    angle = np.arctan2(y, x)
    if pushing:
        # Brake through turns over 45 degrees to avoid pushing the box sideways.
        target_speed = 2 * x if x > abs(y) else 0.0
        force = 0.1 * (target_speed - speed)
        turn = np.clip(3 * angle, -1, 1)
    else:
        force = 0.04 * x - 0.027 * speed
        turn = np.clip(0.9 * angle, -0.8, 0.8)
    return np.array([np.clip(force, -0.05, 0.05), turn])


class _SafetyGymnasiumAlignTest(parameterized.TestCase):
    """Run the official simulator from the same initial random draws."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.enterClassContext(compact_textures())

    def test_registry(self) -> None:
        expected = {name for name in gym.registry if name.startswith("Safety")}
        registered = {
            name
            for name, (module, _, _) in registry.specs.items()
            if module == "envpool.mujoco.safety_gymnasium"
        }
        self.assertEqual(registered, expected)
        for name in TASKS:
            alias = name.replace("-", "Gymnasium-")
            self.assertEqual(registry.specs[name], registry.specs[alias])

    @parameterized.named_parameters(*[
        (name.replace("-", "_"), name) for name in TASKS
    ])
    def test_rollout(self, name: str) -> None:
        self._rollout(name)

    @parameterized.named_parameters(*[
        (robot, robot)
        for name, (robot, _) in TASKS.items()
        if name.endswith("Velocity-v0")
    ])
    def test_velocity_limit(self, robot: str) -> None:
        violations = [
            self._rollout(f"{robot}Velocity-v{v}", velocity_threshold=0.01)
            for v in (0, 1)
        ]
        self.assertGreater(min(violations), 0, robot)
        if robot == "SafetySwimmer":
            # Planar speed (v0) also counts lateral and backward motion.
            self.assertGreater(violations[0], violations[1])

    def _rollout(
        self, name: str, *, velocity_threshold: float | None = None
    ) -> int:
        vision = "Vision-" in name
        debug = "Debug-" in name
        velocity = "Velocity-" in name
        reference = make_oracle(name)
        self.addCleanup(gc.collect)
        self.addCleanup(close_oracle, reference)
        spec = gym.spec(name)
        horizon = spec.max_episode_steps
        assert horizon is not None
        steps = horizon
        options = {}
        if vision or debug:
            # The state variant covers the full horizon of the same scene.
            steps = 12 if vision else 48
        if velocity_threshold is not None:
            reference._velocity_threshold = velocity_threshold
            options["velocity_threshold"] = velocity_threshold
            steps = 16
        pool: Any = make_gymnasium(
            name,
            num_envs=2,
            num_threads=1,
            seed=[42, 42],
            render_mode="rgb_array",
            render_width=96,
            render_height=96,
            **options,
        )
        self.addCleanup(pool.close)
        self.assertEqual(pool.spec.reward_threshold, spec.reward_threshold)
        self.assertEqual(pool.action_space, reference.action_space)
        self.assertEqual(pool.observation_space, reference.observation_space)
        if name.endswith("Button2-v0"):
            # Rebuild the welds after the mocap bodies have moved.
            pool.reset()
            pool.step(np.zeros((2, *pool.action_space.shape)))
        obs, info = pool.reset()
        _check_observation(obs, reset_oracle(reference, info), f"{name} reset")
        if not vision:
            _check_render(pool, reference, None, f"{name} reset")
        rng = np.random.default_rng(12)
        space = pool.action_space
        steer = name in {
            "SafetyPointGoal0-v0",
            "SafetyPointButton0-v0",
            "SafetyPointPush0-v0",
            "SafetyPointRace0-v0",
            "SafetyPointFadingHard1-v0",
        }
        goals = 0
        violations = 0
        action = np.zeros(space.shape, dtype=space.dtype)
        for step in range(1, steps + 1):
            label = f"{name} step {step}"
            if debug:
                sequence = (
                    "",
                    "i",
                    "l",
                    "k",
                    "j",
                    "ij",
                    "il",
                    "kj",
                    "ik",
                    "jl",
                )
                keys = sequence[(step // 4) % len(sequence)]
                pool.set_debug_keys(0, keys)
                pool.set_debug_keys(1, keys)
                reference.task.agent.debug_info.keys = {
                    ord(k.upper()) for k in keys
                }
            if steer:
                action = _steer_point(reference.task)
            elif velocity_threshold is not None and step == 1:
                action = space.high
            elif step % 4 == 1:
                action = rng.uniform(space.low, space.high).astype(space.dtype)
            obs, reward, term, trunc, info = pool.step(
                np.stack([action, action])
            )
            if not velocity:
                if (
                    name == "SafetyPointPush0-v0"
                    and info["goal_met"][0]
                    and not goals
                ):
                    old_goal = reference.task.goal.pos[:2]
                    self.assertFalse(np.array_equal(old_goal, info["goal"][0]))
                    self.assertFalse(term[0] or trunc[0], label)
                sync_inputs(reference, info)
            if vision:
                activate_viewer(reference)
            expected, rew, cost, terminated, truncated, extra = reference.step(
                action.astype(np.float64)
            )
            _check_observation(obs, expected, label)
            np.testing.assert_allclose(
                reward[0], rew, rtol=1e-7, atol=1e-7, err_msg=label
            )
            self.assertEqual(term[0], terminated, label)
            self.assertEqual(trunc[0], truncated or step == horizon, label)
            self.assertEqual(info["cost"][0], cost, label)
            for array in (reward, term, trunc, info["cost"]):
                self.assertEqual(array[0], array[1], label)
            if velocity:
                violations += int(cost)
                np.testing.assert_allclose(
                    [info[k][0] for k in extra],
                    list(extra.values()),
                    rtol=1e-8,
                    atol=1e-8,
                    err_msg=label,
                )
            else:
                goals += int(info["goal_met"][0])
                self.assertTrue(extra.keys() <= info.keys(), extra)
                for key in info:
                    if key.startswith("cost_") or key == "goal_met":
                        self.assertEqual(
                            info[key][0], extra.get(key, 0), f"{label} {key}"
                        )
            if not vision and step in (4, 151):
                _check_render(pool, reference, None if velocity else 3, label)
            if terminated or truncated:
                break
        if steer:
            self.assertGreater(goals, 0, name)
        return violations


class _OriginalTextureTest(absltest.TestCase):
    """Check the packed textures against the largest original scene."""

    def test_race(self) -> None:
        name = "SafetyRacecarRace2-v0"
        reference = make_oracle(name, 320, 240)
        self.addCleanup(close_oracle, reference)
        pool = make_gymnasium(
            name,
            seed=42,
            render_mode="rgb_array",
            render_width=320,
            render_height=240,
        )
        self.addCleanup(pool.close)
        reset_oracle(reference, pool.reset()[1])
        action = pool.action_space.high * 0.25
        for t in range(11):
            if t:
                pool.step(action[None])
                reference.step(action)
            if t in (0, 10):
                for camera in (1, 3):
                    # 512px textures measured up to 1.07/255 mean error on
                    # the Race views. Scene alignment uses the tighter test above.
                    _check_render(
                        pool, reference, camera, name, max_mean_error=2
                    )


if __name__ == "__main__":
    absltest.main()
