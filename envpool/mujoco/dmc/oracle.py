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
"""Initialize dm_control physics once for independent step and render checks."""

from typing import Any
from unittest.mock import patch

import mujoco
import numpy as np
from dm_control import suite
from dm_control.mujoco import engine

from envpool.mujoco.dmc.render_oracle import activate_oracle_context


def load_oracle(domain: str, task: str) -> Any:
    """Use EnvPool's 1,000-step limit for LQR."""
    options = {"random": 7}
    if domain == "lqr":
        options["time_limit"] = 30
    return suite.load(domain, task, task_kwargs=options)


def sync_bowl(
    env: Any, native: np.ndarray, min_radius: float, bumps: int
) -> None:
    """Check independent height distributions and spatial roughness before copying."""
    model = env.physics.model.ptr
    resolution = int(model.hfield_nrow[0])
    y, x = np.ogrid[-1 : 1 : resolution * 1j, -1 : 1 : resolution * 1j]
    radius = np.clip(np.sqrt(x * x + y * y), min_radius, 1)
    shape = 0.5 - np.cos(2 * np.pi * radius) / 2
    mask = shape > 0.01
    statistics = []
    for data in (native, model.hfield_data):
        height = data.reshape(resolution, resolution)
        np.testing.assert_allclose(height[~mask], 0, rtol=0, atol=0.02)
        smooth = np.divide(height, shape, out=np.zeros_like(shape), where=mask)
        roughness = [
            np.mean(np.diff(values, axis=0)[inside[1:] & inside[:-1]] ** 2)
            for values, inside in ((smooth, mask), (smooth.T, mask.T))
        ]
        statistics.append((
            np.quantile(smooth[mask], [0.01, 0.1, 0.5, 0.9, 0.99]),
            roughness,
        ))
    # Sampling error scales as 1/sqrt(N) for a bumps x bumps source grid.
    # An unfiltered Quadruped field has ~46x the mean squared height increment.
    np.testing.assert_allclose(
        statistics[0][0], statistics[1][0], rtol=0, atol=3 / bumps
    )
    np.testing.assert_allclose(
        statistics[0][1], statistics[1][1], rtol=0.2, atol=0
    )
    model.hfield_data[:] = native
    # Accessing physics.contexts would create a renderer in physics-only tests.
    if env.physics._contexts is not None:
        activate_oracle_context(env)
        with env.physics.contexts.gl.make_current() as context:
            context.call(
                mujoco.mjr_uploadHField,
                model,
                env.physics.contexts.mujoco.ptr,
                0,
            )


def reset_oracle(env: Any, ts: Any, domain: str, task: str) -> None:
    """Copy the initial pose, randomized model fields and solver warm start."""
    if domain == "quadruped" and task == "escape":
        # The upstream terrain is replaced before any rendering takes place.
        with patch.object(engine.Physics, "contexts", None):
            env.reset()
    else:
        env.reset()
    obs = ts.observation
    with env.physics.reset_context():
        env.physics.data.qpos = obs.qpos0[0]
        if hasattr(obs, "qvel0"):
            env.physics.data.qvel = obs.qvel0[0]
        if hasattr(obs, "act0"):
            env.physics.data.act = obs.act0[0]
        if domain == "lqr":
            env.physics.model.jnt_stiffness[:] = obs.stiffness0[0]
        elif domain == "quadruped" and task == "escape":
            sync_bowl(env, obs.hfield0[0], min_radius=0.04, bumps=30)
        elif domain == "stacker":
            target_x, target_z = obs.target0[0]
            env.physics.named.model.body_pos["target", ["x", "z"]] = (
                target_x,
                target_z,
            )
        elif domain == "cheetah":
            for _ in range(200):
                env.physics.step()
            env.physics.data.time = 0
        elif domain == "reacher":
            target = obs.target[0]
            env.physics.named.model.geom_pos["target", "x"] = target[0]
            env.physics.named.model.geom_pos["target", "y"] = target[1]
        elif domain == "swimmer":
            xpos, ypos = obs.target0[0]
            env.physics.named.model.geom_pos["target", "x"] = xpos
            env.physics.named.model.geom_pos["target", "y"] = ypos
            env.physics.named.model.light_pos["target_light", "x"] = xpos
            env.physics.named.model.light_pos["target_light", "y"] = ypos
        elif domain == "fish" and task == "swim":
            target = obs.target0[0]
            env.physics.named.model.geom_pos["target", "x"] = target[0]
            env.physics.named.model.geom_pos["target", "y"] = target[1]
            env.physics.named.model.geom_pos["target", "z"] = target[2]
        elif domain in {
            "finger",
            "ball_in_cup",
            "humanoid",
            "humanoid_CMU",
        }:
            if domain == "finger" and task in ["turn_easy", "turn_hard"]:
                target_angle = obs.target[0][0]
                hinge = env.physics.named.data.xanchor["hinge", ["x", "z"]]
                radius = env.physics.named.model.geom_size["cap1"].sum()
                target_x = hinge[0] + radius * np.sin(target_angle)
                target_z = hinge[1] + radius * np.cos(target_angle)
                env.physics.named.model.site_pos["target", ["x", "z"]] = (
                    target_x,
                    target_z,
                )
            env.physics.after_reset()
        elif domain == "point_mass":
            env.physics.model.wrap_prm = obs.wrap_prm[0]
        elif domain == "manipulator":
            use_peg = "peg" in task
            insert = "insert" in task
            obj = "peg" if use_peg else "ball"
            target = "target_" + obj
            obj_joints = [obj + "_x", obj + "_z", obj + "_y"]
            receptacle = "slot" if use_peg else "cup"
            (
                target_x,
                target_z,
                target_angle,
                init_type,
                object_x,
                object_z,
                object_angle,
                qvel_objx,
            ) = obs.random_info[0]
            p = env.physics.named
            if insert:
                p.model.body_pos[receptacle, ["x", "z"]] = (
                    target_x,
                    target_z,
                )
                p.model.body_quat[receptacle, ["qw", "qy"]] = (
                    np.cos(target_angle / 2),
                    np.sin(target_angle / 2),
                )
            p.model.body_pos[target, ["x", "z"]] = target_x, target_z
            p.model.body_quat[target, ["qw", "qy"]] = (
                np.cos(target_angle / 2),
                np.sin(target_angle / 2),
            )
            if np.isclose(init_type, 1):
                np.testing.assert_allclose(
                    [object_x, object_z, object_angle],
                    [target_x, target_z, target_angle],
                )
            elif np.isclose(init_type, 2):
                env.physics.after_reset()
                np.testing.assert_allclose(
                    [object_x, object_z],
                    p.data.site_xpos["grasp", ["x", "z"]],
                )
                grasp_direction = p.data.site_xmat["grasp", ["xx", "zx"]]
                np.testing.assert_allclose(
                    object_angle,
                    np.pi - np.arctan2(grasp_direction[1], grasp_direction[0]),
                )
            else:
                p.data.qvel[obj + "_x"] = qvel_objx
            p.data.qpos[obj_joints] = object_x, object_z, object_angle
            env.physics.after_reset()
    if hasattr(obs, "qacc_warmstart0"):
        env.physics.data.qacc_warmstart = obs.qacc_warmstart0[0]
