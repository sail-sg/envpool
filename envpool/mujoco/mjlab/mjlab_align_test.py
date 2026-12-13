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
"""Compare complete native episodes against unmodified official CPU MJLab."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
from absl.testing import absltest, parameterized

import envpool.mujoco.mjlab.registration  # noqa: F401
from envpool.mujoco.mjlab import TASKS
from envpool.mujoco.mjlab.test_support import (
    actions,
    assert_camera,
    motion_file,
    runfile,
    task_options,
)
from envpool.mujoco.render_test_utils import assert_rgb_images
from envpool.registration import make_gymnasium, make_spec


def oracle_command() -> list[str]:
    """Find the isolated oracle launcher without importing its dependencies."""
    suffix = "envpool/mujoco/mjlab/oracle_probe"
    candidate = runfile(suffix, suffix + ".exe")
    if sys.platform == "win32" and candidate.suffix != ".exe":
        return [sys.executable, str(candidate)]
    return [str(candidate)]


def assert_observation_noise(
    actual: np.ndarray,
    clean: np.ndarray,
    terms: dict,
    dimensions: list,
    context: str,
) -> None:
    """Check the sampled sensor error, separately from clean oracle values."""
    offset = 0
    for name, width in dimensions:
        section = slice(offset, offset + width)
        offset += width
        term = terms[name]
        noisy, base = actual[..., section], clean[..., section]
        history = term["history_length"]
        if history > 1:
            # The oldest sample is shifted out. Count each noisy draw once.
            frame = width // history
            np.testing.assert_array_equal(
                noisy[1:, ..., :-frame], noisy[:-1, ..., frame:]
            )
            noisy, base = noisy[..., -frame:], base[..., -frame:]
        params = term["params"]
        if term["func"]["callable"].endswith(".ObjectPoseCameraModel"):
            # A lost frame repeats the last measurement. For a fresh one
            # tanh is 1-Lipschitz and a rotation by a moves a 10 cm endpoint
            # by at most 0.1*a. Include the episode bias and per-tick noise.
            tolerance = sum(
                params[key + "_position_m"][1]
                + 0.1 * params[key + "_orientation_rad"][1]
                for key in ("bias", "noise")
            )
            np.testing.assert_array_equal(noisy[0], noisy[1])
            source = 0
            for tick, value in enumerate(noisy):
                if tick and not np.array_equal(value, noisy[tick - 1]):
                    source = tick - 1
                assert tick - source <= 1 + params["dropout_max_ticks"]
                np.testing.assert_allclose(value, base[source], atol=tolerance)
            continue
        noise = term["noise"]
        if noise is None:
            np.testing.assert_array_equal(noisy, base, err_msg=context + name)
            continue
        # These are the pinned presets' actual noise contracts. New kinds must
        # get their own distribution check instead of being silently accepted.
        assert noise["operation"] == "add" and term["clip"] is None
        scale = np.asarray(term["scale"] if term["scale"] is not None else 1)
        samples = (noisy.astype(np.float64) - base) / scale
        rounding = (
            4
            * np.finfo(np.float32).eps
            * (1 + np.abs(noisy) + np.abs(base))
            / np.abs(scale)
        )
        if prob := params.get("injection_prob", 0):
            # Some cube poses are replaced *before* sensor noise is added.
            # Separate those outliers from regular measurements.
            limit = 6 * noise["std"] if "std" in noise else noise["n_max"]
            valid = np.all(np.abs(samples) <= limit + rounding, axis=-1)
            assert (
                abs((~valid).mean() - prob)
                <= 6 * np.sqrt(prob / valid.size) + 1 / valid.size
            )
            assert (
                np.max(np.abs(noisy[~valid]), initial=0)
                <= (1 if "std" in noise else 0.5) + limit
            )
            samples, rounding = samples[valid], rounding[valid]
        if "std" in noise:
            z = (samples - noise["mean"]) / noise["std"]
            assert abs(z.mean()) < 6 / np.sqrt(z.size), context + name
            assert abs(np.square(z).mean() - 1) < 6 * np.sqrt(2 / z.size), (
                context + name
            )
            continue
        low, high = noise["n_min"], noise["n_max"]
        assert np.all(samples >= low - rounding), context + name
        assert np.all(samples <= high + rounding), context + name
        if high > low:
            centered = (samples - low) / (high - low) - 0.5
            count = centered.size
            # Six standard errors for Uniform(0, 1), not a particular PRNG's
            # sequence. The second moment also rejects frozen/zero noise.
            assert abs(centered.mean()) < 6 / np.sqrt(12 * count), (
                context + name
            )
            assert abs(np.square(centered).mean() - 1 / 12) < 6 / np.sqrt(
                180 * count
            ), context + name
    assert offset == actual.shape[-1]


HAND_MODEL_FIELDS = (
    "geom_size",
    "body_mass",
    "body_inertia",
    "actuator_gainprm",
    "actuator_biasprm",
    "dof_armature",
    "geom_solref",
    "geom_solimp",
)


def native_components(
    snapshot: dict, metadata: dict, motion: dict
) -> tuple[dict, dict, dict]:
    """Separate independently randomized semantic fields for the #432 gate."""
    state = json.loads(snapshot["task"])
    buffers = snapshot["physics"]

    def array(name: str, dtype: Any = np.float32) -> np.ndarray:
        return np.frombuffer(buffers[name], dtype).copy()

    qpos, qvel = array("data.qpos"), array("data.qvel")
    reset: dict[str, np.ndarray] = {}
    startup: dict[str, np.ndarray] = {}
    fixed: dict[str, np.ndarray] = {}
    name = metadata["id"]
    robot_name = "cartpole" if "Cartpole" in name else "robot"
    robot = metadata["entities"][robot_name]["indexing"]
    joints = np.asarray(robot["joint_q_adr"], dtype=int).ravel()
    if "Cartpole" in name:
        # MJLab 1.6 intentionally starts Swingup's slider at exactly zero.
        (fixed if "Swingup" in name else reset)["cart"] = qpos[:1]
        reset.update(
            pole=qpos[1:2], cart_velocity=qvel[:1], pole_velocity=qvel[1:2]
        )
    elif "Velocity" in name:
        root = qpos[np.asarray(robot["free_joint_q_adr"], dtype=int).ravel()]
        reset.update(position=root[:3] - state["origin"], orientation=root[3:7])
        command = state["command"]
        for i, axis in enumerate(("forward", "lateral", "turn")):
            reset["goal:" + axis] = np.array([command["command"][i]])
        reset["heading_target"] = np.array([command["heading_target"]])
        fixed["joints"] = qpos[joints]
    elif name.startswith("WujiHand"):
        obj = metadata["entities"]["object"]
        ids = np.asarray(obj["indexing"]["free_joint_q_adr"]).ravel()
        reset.update(
            joints=qpos[joints], position=qpos[ids[:3]], rotation=qpos[ids[3:]]
        )
        np.testing.assert_allclose(
            np.linalg.norm(reset["rotation"]), 1, atol=1e-5
        )
        if "Reorient" in name:
            reset["wrist"] = array("data.mocap_quat")
            reset["goal"] = np.array(state["command"]["goal_quat_w"])
            np.testing.assert_allclose(
                np.linalg.norm(reset["goal"]), 1, atol=1e-5
            )
            center = np.asarray(obj["default_root_state"]).ravel()[:3]
            radius = metadata["event"]["reset_object_pose"]["params"][
                "pos_noise"
            ]
            np.testing.assert_allclose(
                reset["position"], center, atol=radius + 1e-6
            )
            if "contact_surface_jitter_reset" in metadata["event"]:
                reset["contact_geometry"] = array("model.geom_pos")
                default = np.asarray(
                    metadata["default_model_fields"]["geom_pos"]
                ).ravel()
                np.testing.assert_allclose(
                    reset["contact_geometry"], default, atol=5.1e-4
                )
        else:
            fixed["wrist"] = array("data.mocap_quat")
            reset["reference"] = np.array(state["command"]["command"])
        for field in HAND_MODEL_FIELDS:
            # Small masses and inertias need a relative variation check.
            base = np.asarray(metadata["default_model_fields"][field]).ravel()
            active = base != 0
            startup[field] = array("model." + field)[active] / base[active]
    elif "Tracking" in name:
        command = state["command"]
        reset["reference"] = np.array(command["command"])
        # reset() advances the reference once after writing the sampled pose.
        # Subtract that sampled reference so a changing motion cannot conceal
        # missing independent pose/joint randomization.
        frame = command["time_steps"] - 1
        bodies = metadata["entities"]["robot"]["body_names"]
        reference_root = bodies.index(
            metadata["command"]["motion"]["body_names"][0]
        )
        root = qpos[np.asarray(robot["free_joint_q_adr"], dtype=int).ravel()]
        reset["position_noise"] = (
            root[:3]
            - motion["body_pos_w"][frame, reference_root]
            - state["origin"]
        )
        a = root[3:7].astype(np.float64)
        b = motion["body_quat_w"][frame, reference_root].astype(np.float64) * [
            1,
            -1,
            -1,
            -1,
        ]
        reset["orientation_noise"] = np.r_[
            a[0] * b[0] - a[1:] @ b[1:],
            a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]),
        ]
        reset["joint_noise"] = qpos[joints] - motion["joint_pos"][frame]
    else:
        for axis, value in zip(
            "xyz", state["command"]["target_pos"], strict=True
        ):
            reset["goal:" + axis] = np.array([value])
        fixed["robot_joints"] = qpos[joints]
        for entity, info in metadata["entities"].items():
            if entity == "robot":
                continue
            indices = np.asarray(
                info["indexing"]["free_joint_q_adr"], dtype=int
            ).ravel()
            if indices.size:
                reset[entity + ":position"] = qpos[indices[:3]]
                reset[entity + ":orientation"] = qpos[indices[3:7]]
        if "Multi" in name:
            cubes = metadata["command"]["lift_height"]["entity_names"]
            selected = cubes[state["command"]["target_selection"]]
            geom = metadata["entities"][selected]["indexing"]["geom_ids"][0]
            # The cubes have distinct fixed colors: inspect the selected
            # object's appearance, not its ID or a command counter.
            reset["target_object_color"] = array("model.geom_rgba").reshape(
                -1, 4
            )[geom]

    for term_name, term in metadata["event"].items():
        function = term["func"]["callable"].rsplit(".", 1)[-1]
        if function not in {
            "encoder_bias",
            "body_com_offset",
            "geom_friction",
            "geom_rgba",
        }:
            continue
        target = startup if term["mode"] == "startup" else reset
        if "PenSpin" in name and function == "body_com_offset":
            # The later pseudo-inertia term rebuilds the mass properties
            # from defaults, including the object's center of mass.
            target = fixed
        params = term["params"]
        asset = params.get("asset_cfg", {"name": "robot"})
        entity = asset["name"]
        kind = (
            "joint"
            if function == "encoder_bias"
            else "body"
            if function == "body_com_offset"
            else "geom"
        )
        mapping = np.asarray(
            metadata["entities"][entity]["indexing"][kind + "_ids"], dtype=int
        ).ravel()
        indices = asset.get(kind + "_ids", {"slice": [None, None, None]})
        if isinstance(indices, dict):
            indices = list(range(len(mapping)))[slice(*indices["slice"])]
        if function == "encoder_bias":
            values = np.asarray(state["entities"][entity]["encoder_bias"])[
                indices
            ]
            for i, value in enumerate(values):
                target[f"{term_name}:{i}"] = np.array([value])
            continue
        field = "body_ipos" if kind == "body" else function
        values = array("model." + field).reshape(
            -1, 4 if function == "geom_rgba" else 3
        )[mapping[indices]]
        ranges = params["ranges"]
        axes = params.get("axes")
        if axes is None:
            axes = (
                list(map(int, ranges))
                if isinstance(ranges, dict)
                else [0]
                if function == "geom_friction"
                else range(values.shape[1])
            )
        for axis in axes:
            limits = ranges[str(axis)] if isinstance(ranges, dict) else ranges
            if limits[0] == limits[1]:
                continue
            for i, value in enumerate(values[:, axis]):
                target[f"{term_name}:{axis}:{i}"] = np.array([value])
    if "terrain_state" in metadata:
        heights = array("model.hfield_data")
        addresses = array("model.hfield_adr", np.int32)
        rows, columns = (
            array("model.hfield_nrow", np.int32),
            array("model.hfield_ncol", np.int32),
        )
        for entry in metadata["terrain_state"]["random_heightfields"]:
            index = entry["hfield"]
            offset, count = addresses[index], rows[index] * columns[index]
            startup[f"terrain:{index}"] = heights[offset : offset + count]
    return reset, startup, fixed


def _metadata(task: str) -> dict[str, Any]:
    base = Path(make_spec(task).config.base_path)
    return json.loads(
        (
            base / "mujoco/mjlab/assets" / TASKS[task]["asset"] / "task.json"
        ).read_text()
    )


TERRAIN_COLUMNS = {
    task: len(_metadata(task)["terrain_state"]["origins"][0])
    for task in TASKS
    if "Rough" in task
}


def _curriculum_cases() -> Iterator[tuple[str, str, int, bool]]:
    for task in TASKS:
        if "Velocity" not in task:
            continue
        metadata = _metadata(task)
        stages = metadata["curriculum"]["command_vel"]["params"][
            "velocity_stages"
        ]
        for index, stage in enumerate(stages[1:]):
            yield f"{task}_step{stage['step']}", task, stage["step"], index == 0


class MjlabAlignTest(parameterized.TestCase):
    """Exercise every preset against the pinned official CPU implementation."""

    def test_pen_training(self) -> None:
        """Exercise action freezes, physical disturbances and adaptive resets."""
        task = "WujiHand2_PenSpin"
        with ExitStack() as stack:
            pool: Any = make_gymnasium(task, seed=17, **task_options(task))
            stack.callback(pool.close)
            pool.reset()
            initial = pool._snapshot(include_model=True)
            cfg = json.loads(initial["metadata"])
            event = cfg["event"]["fingertip_random_force"]
            fingers = event["func"]["state"]
            ids = fingers["_global_body_ids"]
            weight = fingers["_gravity_mag"] * np.frombuffer(
                initial["physics"]["model.body_mass"], np.float32
            )
            limit = (
                weight[ids]
                * fingers["_force_scale"]
                * event["params"]["grav_mult_range"][1]
            )
            pen = cfg["entities"]["object"]["indexing"]["body_ids"][0]
            lo, hi = cfg["event"]["object_disturbance"]["params"][
                "grav_mult_range"
            ]
            motion = cfg["command"]["motion"]
            width = round(
                motion["adaptive_sampling_bin_seconds"] / cfg["step_dt"]
            )
            failed: set[tuple[int, int]] = set()
            update = float("inf")
            pool._prepare_reset(cfg["training_steps"], False)
            pool.reset()
            previous = None
            peak = 0.0
            seen = set()
            for action in actions(pool.action_space.shape[0], 512):
                _, _, terminated, _, _ = pool.step(action[None])
                state = pool._snapshot(
                    fields=["data.ctrl", "data.xfrc_applied"]
                )
                progress = json.loads(state["task"])
                cmd = progress["command"]
                targets = np.frombuffer(
                    state["physics"]["data.ctrl"], np.float32
                )
                mask = np.array(cmd["mask"], dtype=bool)
                if mask.any() and progress["steps"] > 1:
                    assert previous is not None
                    self.assertEqual(
                        mask.sum(),
                        cfg["action"]["joint_pos"]["cfg"]["mask_num_dofs"],
                    )
                    np.testing.assert_array_equal(targets[mask], previous[mask])
                    if np.any(targets[~mask] != previous[~mask]):
                        seen.add("mask")
                previous = targets
                wrenches = np.frombuffer(
                    state["physics"]["data.xfrc_applied"], np.float32
                ).reshape(-1, 6)
                forces = np.linalg.norm(wrenches[ids, :3], axis=1)
                self.assertTrue(np.all(forces <= limit + 1e-6))
                if forces.any():
                    seen.add("perturbation")
                force = float(np.linalg.norm(wrenches[pen, :3]) / weight[pen])
                if progress["steps"] < 2:
                    self.assertEqual(force, 0)
                elif progress["steps"] == 2:
                    self.assertTrue(lo - 1e-6 <= force <= hi + 1e-6)
                    peak = force
                elif progress["steps"] == 3:
                    self.assertTrue(0 < force < peak)
                    seen.add("pulse")
                if terminated[0]:
                    if not failed:
                        update = (
                            progress["total_steps"]
                            + motion["adaptive_sampling_update_steps"]
                        )
                    failed.add((
                        cmd["trajectory_ids"],
                        max(0, cmd["time_steps"]) // width,
                    ))
                if cmd["age"] > 1:
                    seen.add("camera dropout")
                if len(seen) == 4 and progress["total_steps"] >= update:
                    break
            self.assertEqual(
                seen, {"mask", "perturbation", "pulse", "camera dropout"}
            )
            # Failed bins cover a small fraction of the nine clips. At least
            # 68% of draws target them (80% adaptive, 15% first-frame holds).
            # Repeated resets with no actions add no outcomes.
            revisits = 0
            for _ in range(32):
                pool.reset()
                cmd = json.loads(pool._snapshot()["task"])["command"]
                revisits += (
                    cmd["trajectory_ids"],
                    cmd["start_frame"] // width,
                ) in failed
            self.assertGreaterEqual(revisits, 8)

    @parameterized.named_parameters((task, task) for task in TASKS)
    def test_native_randomization_components(self, task: str) -> None:
        """Never synchronize an oracle into these native default resets."""
        motion = {}
        if "Tracking" in task:
            with np.load(motion_file(), allow_pickle=False) as data:
                motion = {key: data[key] for key in data.files}
        fields = [
            "data.qpos",
            "data.qvel",
            "model.geom_friction",
            "model.geom_rgba",
            "model.body_ipos",
            "model.hfield_data",
            "model.hfield_adr",
            "model.hfield_nrow",
            "model.hfield_ncol",
        ]
        if task.startswith("WujiHand"):
            fields.extend(("data.mocap_quat", "model.geom_pos"))
            fields.extend("model." + name for name in HAND_MODEL_FIELDS)
        sequences = []
        metadata = None
        for seed in (11, 11, 43):
            with ExitStack() as stack:
                pool: Any = make_gymnasium(
                    task,
                    num_envs=4,
                    num_threads=2,
                    seed=seed,
                    **task_options(task),
                )
                stack.callback(pool.close)
                resets = []
                for _ in range(8):
                    pool.reset()
                    if metadata is None:
                        metadata = json.loads(
                            pool._snapshot(include_model=True)["metadata"]
                        )
                    resets.append([
                        native_components(
                            pool._snapshot(slot, fields=fields),
                            metadata,
                            motion,
                        )
                        for slot in range(4)
                    ])
                sequences.append(resets)
        for group in range(3):
            for field in sequences[0][0][0][group]:
                with self.subTest(group=group, field=field):
                    for reset in range(8):
                        for slot in range(4):
                            np.testing.assert_array_equal(
                                sequences[0][reset][slot][group][field],
                                sequences[1][reset][slot][group][field],
                            )

                    def differs(
                        a: tuple,
                        b: tuple,
                        group: int = group,
                        field: str = field,
                    ) -> bool:
                        # Reject mere roundoff as proof of randomization.
                        return bool(
                            np.max(np.abs(a[group][field] - b[group][field]))
                            > 1e-4
                        )

                    if group != 2:
                        self.assertTrue(
                            any(
                                differs(sequences[0][r][s], sequences[2][r][s])
                                for r in range(8)
                                for s in range(4)
                            ),
                            "different seeds",
                        )
                        self.assertTrue(
                            any(
                                differs(sequence[r][0], sequence[r][s])
                                for sequence in sequences
                                for r in range(8)
                                for s in range(1, 4)
                            ),
                            "parallel streams",
                        )
                    if group == 0:
                        self.assertTrue(
                            any(
                                differs(sequence[0][s], sequence[r][s])
                                for sequence in sequences
                                for r in range(1, 8)
                                for s in range(4)
                            ),
                            "successive resets",
                        )
                    else:
                        for sequence in sequences:
                            for reset in range(1, 8):
                                for slot in range(4):
                                    np.testing.assert_array_equal(
                                        sequence[0][slot][group][field],
                                        sequence[reset][slot][group][field],
                                    )
                    if group == 2:
                        for sequence in sequences:
                            for slot in range(4):
                                np.testing.assert_array_equal(
                                    sequence[0][slot][group][field],
                                    sequences[0][0][0][group][field],
                                )

    def run_oracle(self, folder: Path, sources: list[Path]) -> list[Path]:
        """Run a registry query or isolated replays of the same task."""
        outputs = [folder / f"oracle{i}.npz" for i in range(len(sources))]
        if not sources:
            outputs = [folder / "registry.json"]
        cache = (
            Path(
                os.environ.get("MJLAB_ORACLE_CACHE", os.environ["TEST_TMPDIR"])
            )
            / "warp-cache"
        )
        cmd = oracle_command() + [
            "--output",
            *map(str, outputs),
            "--cache",
            str(cache),
        ]
        cmd += ["--input", *map(str, sources)] if sources else ["--registry"]
        env = os.environ.copy()
        env.pop("OPENAI_API_KEY", None)
        env.pop("WANDB_API_KEY", None)
        env["MPLCONFIGDIR"] = str(cache.parent / "matplotlib")
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            timeout=600,
        )
        (folder / "oracle.log").write_text(result.stdout)
        self.assertEqual(result.returncode, 0, result.stdout[-12000:])
        return outputs

    def test_registry(self) -> None:
        """Compare the complete MJLab and WUJI registry to the compiled IDs."""
        folder = Path(self.create_tempdir().full_path)
        self.assertEqual(
            sorted(TASKS),
            json.loads(self.run_oracle(folder, [])[0].read_text()),
        )

    @parameterized.named_parameters(
        (f"{task}_seed{seed}", task, seed)
        for task in TASKS
        for seed in (17, 43)
        # Column zero exercises exactly this single-slot trajectory.
        if seed != 17 or task not in TERRAIN_COLUMNS
    )
    def test_complete_episode(self, task: str, seed: int) -> None:
        """Compare through an episode boundary, including held cube goals."""
        stage = (
            (_metadata(task)["training_steps"], True)
            if seed == 43 and "Reorient" in task
            else None
        )
        self.compare_episodes(task, seed, curriculum=stage)

    @parameterized.named_parameters(
        (task, task) for task in TASKS if "Tracking" in task
    )
    def test_motion_wrap(self, task: str) -> None:
        """Keep both implementations aligned across reference resampling."""
        self.compare_episodes(task, 17, short_motion=True)

    @parameterized.named_parameters(
        (f"{task}_{slots[0]}_{slots[-1]}", task, columns, slots)
        for task, columns in TERRAIN_COLUMNS.items()
        for slots in batched(range(columns), 4)
    )
    def test_terrain_columns(
        self, task: str, columns: int, slots: tuple[int, ...]
    ) -> None:
        """Share model setup across adjacent columns, checking each spawn and episode."""
        self.compare_episodes(task, 17, num_envs=columns, slots=slots)

    @parameterized.named_parameters(_curriculum_cases())
    def test_curriculum(self, task: str, step: int, promote: bool) -> None:
        """Compare real resets and rollouts at each command-stage boundary."""
        self.compare_episodes(task, 17, curriculum=(step, promote))

    def compare_episodes(
        self,
        task: str,
        seed: int,
        *,
        short_motion: bool = False,
        num_envs: int = 1,
        slots: tuple[int, ...] = (0,),
        curriculum: tuple[int, bool] | None = None,
        render_size: tuple[int, int] = (96, 80),
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Compare independent transitions from native physics and checked event state."""
        folder = Path(self.create_tempdir().full_path)
        options = task_options(task)
        if curriculum and "Reorient" in task:
            # Reach the first kick after the 3 s warmup and at least one
            # goal switch. The other episode uses the default drop threshold.
            options["max_episode_steps"] = round(5 / _metadata(task)["step_dt"])
        if short_motion:
            with np.load(motion_file(), allow_pickle=False) as data:
                np.savez_compressed(
                    folder / "short.npz",
                    **{
                        key: value[:17] if value.ndim > 1 else value
                        for key in data.files
                        for value in (data[key],)
                    },
                )
            options["motion_file"] = str(folder / "short.npz")
        with ExitStack() as stack:
            native: Any = make_gymnasium(
                task,
                num_envs=num_envs,
                batch_size=1,
                num_threads=1,
                seed=seed,
                render_mode="rgb_array",
                render_width=render_size[0],
                render_height=render_size[1],
                **options,
            )
            stack.callback(native.close)
            sources = [folder / f"input{i}.npz" for i in slots]
            traces = [
                self.record_episode(
                    native,
                    source,
                    task,
                    seed,
                    slot,
                    short_motion,
                    curriculum,
                    render_size,
                )
                for slot, source in zip(slots, sources, strict=True)
            ]
            space = native.action_space

        outputs = self.run_oracle(folder, sources)
        images = []
        for env_slot, source, output, trace in zip(
            slots, sources, outputs, traces, strict=True
        ):
            all_values, noisy_rows, metadata = trace
            with np.load(output, allow_pickle=False) as oracle:
                np.testing.assert_array_equal(
                    space.shape, oracle["action_shape"]
                )
                np.testing.assert_array_equal(space.low, oracle["action_low"])
                np.testing.assert_array_equal(space.high, oracle["action_high"])
                dimensions = json.loads(str(oracle["observation_dims"]))
                for group, noisy in noisy_rows.items():
                    with self.subTest(slot=env_slot, noise_group=group):
                        assert_observation_noise(
                            np.stack(noisy),
                            all_values["obs:" + group],
                            metadata["observation"][group],
                            dimensions[group],
                            task,
                        )
                failed_fields = []
                for key, values in all_values.items():
                    expected = oracle[key]
                    with self.subTest(slot=env_slot, field=key):
                        try:
                            self.assertTrue(np.isfinite(values).all(), key)
                            np.testing.assert_equal(
                                values.shape, expected.shape
                            )
                            np.testing.assert_equal(
                                values.dtype, expected.dtype
                            )
                            context = f"{task}, seed {seed}, {key}"
                            if key == "frames":
                                assert_rgb_images(values, expected, context)
                            elif key.startswith("obs:") and {
                                term["func"]["callable"].rsplit(".", 1)[-1]
                                for term in metadata["observation"][
                                    key[4:]
                                ].values()
                            } == {"camera_rgb"}:
                                assert_camera(values, expected, context)
                            elif np.issubdtype(values.dtype, np.floating):
                                # Each transition starts from the same native
                                # physical state; no per-task drift allowances.
                                np.testing.assert_allclose(
                                    values,
                                    expected,
                                    rtol=1e-4,
                                    atol=1e-4,
                                    err_msg=context,
                                )
                            else:
                                np.testing.assert_array_equal(
                                    values, expected, err_msg=context
                                )
                        except AssertionError:
                            failed_fields.append(key)
                            raise
                if failed_fields:
                    artifact = Path(
                        os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", folder)
                    ) / (
                        f"{task}-seed{seed}-short{short_motion}-slot{env_slot}"
                        f"-curriculum{curriculum[0] if curriculum else 'none'}"
                    )
                    artifact.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        artifact / "native.npz",
                        allow_pickle=False,
                        **all_values,
                    )
                    shutil.copy2(source, artifact / "input.npz")
                    shutil.copy2(output, artifact / "oracle.npz")
                    shutil.copy2(folder / "oracle.log", artifact / "oracle.log")
                images.append((all_values["frames"], oracle["frames"]))
        return images

    def record_episode(
        self,
        native: Any,
        source: Path,
        task: str,
        seed: int,
        env_slot: int,
        short_motion: bool,
        curriculum: tuple[int, bool] | None,
        render_size: tuple[int, int],
    ) -> tuple[
        dict[str, np.ndarray], dict[str, list[np.ndarray]], dict[str, Any]
    ]:
        """Record the native episode and save only the inputs needed by the oracle."""
        config = native.spec.config
        env_ids = np.array([env_slot], dtype=np.int32)
        obs, info = native.reset(env_id=env_ids)
        if curriculum is not None:
            native._prepare_reset(*curriculum)
        snapshot = native._snapshot(env_id=env_slot, include_model=True)
        if curriculum is not None:
            before = json.loads(snapshot["task"])
            obs, info = native.reset(env_id=env_ids)
            if "Rough" in task:
                after = json.loads(native._snapshot()["task"])
                # A real change of spawn position must accompany the level;
                # checking only curriculum counters would miss a frozen map.
                self.assertNotEqual(before["origin"], after["origin"])
            snapshot = native._snapshot(env_id=env_slot, include_model=True)
        metadata = json.loads(snapshot["metadata"])
        if config.num_envs > 1:
            state = json.loads(snapshot["task"])
            level = state["command"]["terrain"]["level"]
            origin = np.asarray(
                metadata["terrain_state"]["origins"][level][env_slot]
            )
            # Check the actual robot spawn, not a reported terrain ID: a
            # frozen column must not make seven oracle runs duplicate one.
            qpos = np.frombuffer(snapshot["physics"]["data.qpos"], np.float32)
            root = np.asarray(
                metadata["entities"]["robot"]["indexing"]["free_joint_q_adr"],
                dtype=int,
            ).ravel()[0]
            self.assertLess(
                float(np.max(np.abs(qpos[root : root + 2] - origin[:2]))),
                1.0,
            )
        controls = actions(
            native.action_space.shape[0],
            config.max_episode_steps,
            seed,
        )
        if seed == 43 and task.startswith("WujiHand"):
            # Exercise both limits after the cube controller's warmup.
            controls[25 if "Reorient" in task else 0] = np.tile([-2, 2], 10)
        render_steps = {0, 1, 17, 31, 64, 127, 255, 511}
        rows: dict[str, list[Any]] = {}
        noisy_rows: dict[str, list[np.ndarray]] = {}
        frames, frame_steps = [], []
        motion_frames = []
        step_states = []
        warmstarts = []
        motor_targets = []

        def record(
            step: int, reward: float, terminated: bool, truncated: bool
        ) -> None:
            state = native._snapshot(
                env_id=env_slot,
                fields=[
                    "data.qpos",
                    "data.qvel",
                    "data.qacc_warmstart",
                    "data.ctrl",
                ],
            )
            warmstarts.append(
                np.frombuffer(
                    state["physics"]["data.qacc_warmstart"], np.float32
                ).copy()
            )
            motor_targets.append(
                np.frombuffer(state["physics"]["data.ctrl"], np.float32).copy()
            )
            task_state = json.loads(state["task"])
            step_states.append(
                json.dumps({
                    key: task_state[key]
                    for key in (
                        "command",
                        "event_timers",
                        "origin",
                        "push_velocities",
                    )
                })
            )
            clean = task_state["clean_observations"]
            for key in clean:
                noisy_rows.setdefault(key, []).append(obs[key].copy())
            values = {
                f"obs:{key}": np.asarray(
                    clean.get(key, value), dtype=value.dtype
                ).reshape(value.shape)
                for key, value in obs.items()
            }
            values.update(
                reward=np.array(reward, np.float32),
                terminated=np.array(terminated),
                truncated=np.array(truncated),
                elapsed_step=info["elapsed_step"].copy(),
            )
            if task.startswith("WujiHand"):
                values["reward_terms"] = np.array(
                    [
                        task_state["reward_terms"].get(name, 0)
                        for name in metadata["reward"]
                    ],
                    np.float32,
                )
            for key in ("qpos", "qvel"):
                values[key] = np.frombuffer(
                    state["physics"]["data." + key], np.float32
                )[None].copy()
            for key, value in values.items():
                rows.setdefault(key, []).append(value)
            if short_motion:
                motion_frames.append(task_state["command"]["time_steps"])
            if step in render_steps or terminated or truncated:
                frames.append(native.render(env_ids=env_ids)[0].copy())
                frame_steps.append(step)

        record(0, 0, False, False)
        for step, control in enumerate(controls, 1):
            obs, reward, terminated, truncated, info = native.step(
                control[None], env_id=env_ids
            )
            record(step, reward[0], terminated[0], truncated[0])
            if terminated[0] or truncated[0]:
                break
        self.assertTrue(
            terminated[0] or truncated[0],
            "compare through the actual episode boundary",
        )
        if curriculum and "Reorient" in task:
            first, final = (
                json.loads(row)["command"]
                for row in (step_states[0], step_states[-1])
            )
            self.assertNotEqual(first["goal_quat_w"], final["goal_quat_w"])
            self.assertGreater(np.linalg.norm(final["kick"]), 0)
            self.assertTrue(truncated[0])
        if short_motion:
            self.assertTrue(
                np.any(np.diff(motion_frames) < 0),
                "the rollout must cross a motion-file boundary",
            )
        all_values = {key: np.stack(value) for key, value in rows.items()}
        all_values["frames"] = np.stack(frames)
        all_values["frame_steps"] = np.array(frame_steps)
        initial = {
            "physics:" + key: np.frombuffer(value, np.uint8)
            for key, value in snapshot["physics"].items()
        }
        np.savez_compressed(
            source,
            allow_pickle=False,
            **initial,
            model=np.frombuffer(snapshot["model"], np.uint8),
            state=snapshot["task"],
            metadata=snapshot["metadata"],
            step_states=np.asarray(step_states),
            native_qpos=all_values["qpos"],
            native_qvel=all_values["qvel"],
            native_warmstart=np.stack(warmstarts),
            native_ctrl=np.stack(motor_targets),
            task=task,
            motion_file=config.motion_file,
            # Stop at the last recorded input even if the oracle disagrees
            # about that boundary. Compare the flags before any autoreset.
            actions=controls[:step],
            render_steps=np.array(frame_steps),
            render_size=np.array(render_size),
        )
        return all_values, noisy_rows, metadata


if __name__ == "__main__":
    absltest.main()
