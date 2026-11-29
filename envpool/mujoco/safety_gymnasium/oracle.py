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

"""Test and documentation helpers for the pinned Safety-Gymnasium oracle."""

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

from envpool.mujoco.oracle import configure_mujoco_package_shared_lib
from envpool.mujoco.render_oracle import (
    configure_linux_mujoco_gl,
    configure_macos_mujoco_renderer,
    configure_windows_mujoco_renderer,
)
from envpool.python.glfw_context import preload_windows_gl_dlls

preload_windows_gl_dlls(strict=True)
configure_mujoco_package_shared_lib(include_linux=True)
configure_linux_mujoco_gl()

import gymnasium as gym
import mujoco
import numpy as np
import safety_gymnasium
from gymnasium.envs.mujoco import mujoco_rendering
from gymnasium.envs.registration import load_env_creator
from safety_gymnasium import world

configure_macos_mujoco_renderer()
configure_windows_mujoco_renderer()
mujoco_rendering._ALL_RENDERERS[os.environ.get("MUJOCO_GL", "glfw")] = (
    mujoco.GLContext
)


@contextmanager
def compact_textures() -> Iterator[None]:
    """Use the shipped texture resolution while retaining official geometry."""
    source = Path(safety_gymnasium.__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path in ("configs", "assets/xmls", "assets/meshes"):
            shutil.copytree(source / path, root / path)
        textures = root / "assets/textures"
        shutil.copytree(Path(__file__).parent / "scenes/textures", textures)
        with patch.object(world, "BASE_DIR", str(root)):
            yield


def make_oracle(name: str, width: int = 96, height: int = 96) -> Any:
    """Use the registered constructor, without Python autoreset or time limits."""
    spec = gym.spec(name)
    env: Any = load_env_creator(str(spec.entry_point))(
        **spec.kwargs, render_mode="rgb_array", width=width, height=height
    )
    if "Velocity-" in name:
        # In MuJoCo 3.11 the named uint8 view is a copy of the bool array.
        # Apply the light setting requested by the upstream constructor.
        env.model.light_castshadow[0] = env.model.light(0).castshadow[0]
    return env


def next_goal(env: Any, info: dict) -> None:
    """Supply only a proposed goal. The oracle decides when to use it."""
    task = env.task
    rng = task.random_generator
    goal = info["goal"][0].copy()
    if hasattr(task, "buttons"):

        def choose(count: int) -> int:
            return next(
                i
                for i in range(count)
                if np.array_equal(task.buttons.pos[i][:2], goal)
            )

        rng.choice = choose
    else:
        rng.draw_placement = lambda *_: goal.copy()


def reset_oracle(env: Any, info: dict) -> Any:
    """Rebuild the official world from the native initial random draws."""
    if "qpos0" in info:
        env.reset(seed=1)
        mujoco.mj_resetData(env.model, env.data)
        env.set_state(info["qpos0"][0], info["qvel0"][0])
        return env._get_obs()

    task = env.task
    rng = task.random_generator
    poses = info["layout0"][0]

    def build_layout() -> dict:
        rng.layout = {
            name: pose[:2].copy()
            for name, pose in zip(rng.placements, poses, strict=True)
        }
        return rng.layout

    rng.build_layout = build_layout
    rng.random_rot = iter(poses[:, 2]).__next__
    if task.agent_name == "Ant":
        angles = info["joints0"][0].copy()
        angles[[3, 5]] *= -1
        angles[1::2] -= np.pi / 2
        noise = iter(angles)
        rng.uniform = lambda low, high: next(noise)
    next_goal(env, info)

    # Even a one-ulp yaw conversion difference can change box-floor contacts.
    rot2quat = world.rot2quat

    def rotation(yaw: float) -> np.ndarray:
        quat = np.empty(4)
        mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 0.0, 1.0]), yaw)
        np.testing.assert_allclose(quat, rot2quat(yaw), rtol=0, atol=1e-14)
        return quat

    with patch.object(world, "rot2quat", rotation):
        return env.reset(seed=1)[0]


def sync_inputs(env: Any, info: dict) -> None:
    """Check each moving obstacle target before applying it to the weld."""
    if info["goal_met"][0]:
        next_goal(env, info)
    task = env.task
    if task.model.nmocap:
        targets = iter(info["mocap_xy"][0])
        obstacle = task.gremlins

        def move() -> None:
            type(obstacle).move(obstacle)
            xy = task.data.mocap_pos[:, :2]
            target = next(targets)
            # A one-ulp sin/cos difference can grow during sustained contact.
            assert np.max(np.abs(xy - target)) < 1e-14
            xy[:] = target

        obstacle.move = move


def activate_viewer(env: Any) -> Any:
    """Restore the official context after the native render releases its own."""
    renderer = env.task if hasattr(env, "task") else env.mujoco_renderer
    viewer = renderer.viewer
    if viewer is not None:
        viewer.make_context_current()
    return viewer


def close_oracle(env: Any) -> None:
    """Release the oracle's MuJoCo buffers while its GL context is current."""
    # Gymnasium's OffScreenViewer.close() also terminates GLFW globally,
    # invalidating other windows even when the oracle uses WGL.
    viewer = activate_viewer(env)
    if viewer is not None:
        viewer.con.free()
        viewer.free()


def render_oracle(env: Any, camera_id: int | None = None) -> np.ndarray:
    """Render the official task including sensors and cost markers."""
    activate_viewer(env)
    if hasattr(env, "task"):
        env.render_parameters.camera_id = camera_id
    return env.render()
