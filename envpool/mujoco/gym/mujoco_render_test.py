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
"""Tests for the batched MuJoCo render API."""

from typing import Any, cast

import numpy as np
from absl.testing import absltest

from envpool.mujoco.oracle import set_initial_state
from envpool.mujoco.render_oracle import (
    activate_viewer,
    close_oracle,
    configure_gymnasium_renderer,
)

configure_gymnasium_renderer()

import gymnasium as gym

import envpool.mujoco.gym.registration as reg
from envpool.python.render_test_utils import (
    check_render_batch,
    render_array,
    zero_action,
)
from envpool.registration import make_gym

_RENDER_STEPS = 3
_TASK_IDS = tuple(
    sorted(
        f"{task}-{version}"
        for task, versions, _ in reg.gym_mujoco_envs
        for version in versions
    )
)
_OFFICIAL_RENDER_TASK_IDS = tuple(
    task_id for task_id in _TASK_IDS if task_id.endswith("-v5")
)


def _render_official_array(env: gym.Env[Any, Any]) -> np.ndarray:
    activate_viewer(env.unwrapped)
    return cast(np.ndarray, env.render())


def _official_viewer_debug(
    env: gym.Env[Any, Any],
    first_frame: np.ndarray,
    second_frame: np.ndarray,
) -> str:
    base_env = cast(Any, env.unwrapped)
    renderer = base_env.mujoco_renderer
    viewer = renderer.viewer
    if viewer is None:
        return "official viewer was not initialized"
    diff = np.abs(first_frame.astype(np.int16) - second_frame.astype(np.int16))
    return (
        "official render debug: "
        f"backend={getattr(viewer, 'backend', None)!r}, "
        f"camera_id={renderer.camera_id}, "
        f"default_cam_config={renderer.default_cam_config!r}, "
        f"cam_type={viewer.cam.type}, fixedcamid={viewer.cam.fixedcamid}, "
        f"azimuth={viewer.cam.azimuth:.3f}, "
        f"elevation={viewer.cam.elevation:.3f}, "
        f"distance={viewer.cam.distance:.3f}, "
        f"lookat={np.asarray(viewer.cam.lookat).tolist()}, "
        f"first_mean={float(first_frame.mean()):.3f}, "
        f"second_mean={float(second_frame.mean()):.3f}, "
        f"first_second_mean_delta={float(diff.mean()):.3f}, "
        f"first_second_max_delta={int(diff.max()) if diff.size else 0}"
    )


def _assert_frames_close(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    max_mean_abs_diff: float = 1.0,
    max_mismatch_ratio: float = 0.1,
) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(
            f"frame shapes differ: {actual.shape} != {expected.shape}"
        )
    diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    if diff.size == 0:
        return
    mismatch_ratio = float(np.count_nonzero(diff)) / float(diff.size)
    mean_abs_diff = float(diff.mean())
    if mean_abs_diff > max_mean_abs_diff:
        raise AssertionError(
            "mean render delta "
            f"{mean_abs_diff:.3f} exceeded {max_mean_abs_diff:.3f}; "
            f"actual range=({int(actual.min())}, {int(actual.max())}) "
            f"mean={float(actual.mean()):.3f}, "
            f"expected range=({int(expected.min())}, {int(expected.max())}) "
            f"mean={float(expected.mean()):.3f}, "
            f"max_delta={int(diff.max())}"
        )
    if mismatch_ratio > max_mismatch_ratio:
        raise AssertionError(
            "render mismatch ratio "
            f"{mismatch_ratio:.4%} exceeded {max_mismatch_ratio:.4%}"
        )


def _check_view(actual: np.ndarray, oracle: gym.Env[Any, Any]) -> None:
    expected = _render_official_array(oracle)
    try:
        _assert_frames_close(
            actual, expected, max_mean_abs_diff=8.0, max_mismatch_ratio=0.12
        )
    except AssertionError as exc:
        debug = _official_viewer_debug(
            oracle, expected, _render_official_array(oracle)
        )
        raise AssertionError(f"{exc}\n{debug}") from exc


class MujocoRenderTest(absltest.TestCase):
    """Render regression tests for Gym-style MuJoCo tasks."""

    def test_rgb_array_render_is_batch_consistent_and_state_invariant(
        self,
    ) -> None:
        """RGB renders should be batch-consistent and free of side effects."""
        env = make_gym(
            "Ant-v5",
            num_envs=2,
            render_mode="rgb_array",
            render_width=64,
            render_height=48,
        )
        try:
            check_render_batch(env, 48, 64, compare=_assert_frames_close)
        finally:
            env.close()

    def test_render_succeeds_for_multiple_steps_for_all_tasks(self) -> None:
        """Every Gym-style MuJoCo task should render repeatedly."""
        for task_id in _TASK_IDS:
            with self.subTest(task_id=task_id):
                env = make_gym(
                    task_id,
                    num_envs=1,
                    seed=0,
                    render_mode="rgb_array",
                    render_width=96,
                    render_height=72,
                )
                try:
                    env.reset()
                    for step_idx in range(_RENDER_STEPS):
                        frame = render_array(env)[0]
                        frame_again = render_array(env)[0]
                        self.assertEqual(frame.shape, (72, 96, 3))
                        self.assertEqual(frame_again.shape, (72, 96, 3))
                        self.assertEqual(frame.dtype, np.uint8)
                        self.assertEqual(frame_again.dtype, np.uint8)
                        self.assertGreater(
                            int(frame.max()) - int(frame.min()), 0
                        )
                        self.assertGreater(
                            int(frame_again.max()) - int(frame_again.min()), 0
                        )
                        if step_idx + 1 < _RENDER_STEPS:
                            env.step(zero_action(env.action_space, 1))
                finally:
                    env.close()

    def test_gymnasium_camera(self) -> None:
        """Compare default and explicitly selected views after state sync."""
        for task_id in _OFFICIAL_RENDER_TASK_IDS:
            with self.subTest(task_id=task_id):
                env = make_gym(
                    task_id,
                    seed=0,
                    render_mode="rgb_array",
                    render_width=96,
                    render_height=72,
                )
                oracle = gym.make(
                    task_id, render_mode="rgb_array", width=96, height=72
                )
                try:
                    _, info = env.reset()
                    oracle.reset(seed=0)
                    set_initial_state(
                        oracle.unwrapped, info["qpos0"][0], info["qvel0"][0]
                    )
                    _check_view(render_array(env)[0], oracle)
                    if task_id == "HalfCheetah-v5":
                        # Move away from the initial camera center, then
                        # switch to the XML camera and back.
                        for t in range(15):
                            action = np.sin(t + np.arange(6)).astype(np.float32)
                            env.step(action[None])
                            oracle.step(action)
                        renderer = cast(Any, oracle.unwrapped).mujoco_renderer
                        renderer.camera_id = 0
                        tracked = cast(np.ndarray, env.render(camera_id=0))[0]
                        _check_view(tracked, oracle)
                        renderer.camera_id = -1
                        free = render_array(env)[0]
                        _check_view(free, oracle)
                        self.assertFalse(np.array_equal(tracked, free))
                finally:
                    close_oracle(oracle.unwrapped)
                    env.close()

    def test_human_render_uses_python_viewer(self) -> None:
        """Human mode should route rendered frames through the Python viewer."""
        env = make_gym(
            "Ant-v5",
            num_envs=1,
            render_mode="human",
            render_width=32,
            render_height=24,
        )
        shown: list[np.ndarray] = []
        cast(Any, env)._show_human_frame = lambda frame: shown.append(
            np.array(frame)
        )
        try:
            env.reset()
            result = env.render()

            self.assertIsNone(result)
            self.assertLen(shown, 1)
            self.assertEqual(shown[0].shape, (24, 32, 3))
            self.assertEqual(shown[0].dtype, np.uint8)
        finally:
            env.close()


if __name__ == "__main__":
    absltest.main()
