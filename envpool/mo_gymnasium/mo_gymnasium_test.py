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
"""Default-ID coverage, deterministic rollouts and MO-Gymnasium alignment."""

import sys
from contextlib import closing
from typing import Any

import gymnasium as gym
import numpy as np
from absl.testing import absltest, parameterized
from PIL import Image

from envpool.mo_gymnasium import TASKS
from envpool.mo_gymnasium.oracle import (
    MINE_TRIP,
    action_for,
    paired_envs,
    render_pair,
    reset_pair,
    step_oracle,
)
from envpool.mujoco.render_test_utils import assert_rgb_images
from envpool.registration import make_dm, make_gymnasium, make_spec


def _check_sprites(
    actual: np.ndarray, expected: np.ndarray, label: str
) -> None:
    assert (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype == np.uint8
    ), label
    # Compare local scene colors across OpenCV/SDL font and edge rasterizers.
    # The densest fruit tree has 768 labels and a frame mean error of 5.2.
    # Text on white gave a patch mean error of 38. One omitted reservoir
    # label averaged 44 with a peak of 47. Across 64 lander seeds a channel
    # differed by up to 48. Shifting the water by one tile changed a channel
    # by at least 63 even when the RGB mean error was only 32.
    a, b = (
        np.asarray(Image.fromarray(frame).reduce(16))
        for frame in (actual, expected)
    )
    assert_rgb_images(a, b, label, max_mean_error=6)
    patch_error = np.abs(a.astype(np.int16) - b).mean(axis=-1)
    np.testing.assert_allclose(patch_error, 0, rtol=0, atol=40, err_msg=label)
    np.testing.assert_allclose(a, b, rtol=0, atol=50, err_msg=label)


def _check_obs(actual: Any, expected: Any, label: str, atol: float) -> None:
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _check_obs(actual[key], value, label, atol)
        return
    assert np.array_equal(actual[0], actual[1]), label
    if label.startswith("minecart-rgb"):
        _check_sprites(actual[0], expected, label)
    elif actual.dtype.kind in "iu":
        # BreakableBottles uses Python integers and lists for its Dict fields.
        np.testing.assert_array_equal(
            actual[0],
            expected,
            strict=isinstance(expected, np.ndarray),
            err_msg=label,
        )
    else:
        np.testing.assert_allclose(
            actual[0],
            expected,
            atol=atol,
            rtol=1e-6,
            strict=True,
            err_msg=label,
        )


def _check_info(actual: dict, expected: dict, label: str, atol: float) -> None:
    required = {"x_position", "original_reward", "speed", "crashed", "status"}
    missing = (expected.keys() & required) - actual.keys()
    assert not missing, f"{label} missing info {missing}"
    for key in expected.keys() & actual.keys():
        value = expected[key]
        if key == "status":
            value = ("small", "tall", "fireball").index(value)
        np.testing.assert_allclose(
            actual[key], value, atol=atol, rtol=1e-6, err_msg=f"{label} {key}"
        )


def _check_render(pool: Any, reference: Any, label: str) -> None:
    if reference.render_mode is None:  # FishWood's renderer returns text.
        return
    frames, expected = render_pair(pool, reference)
    assert_rgb_images(frames[0], frames[1], label)
    if hasattr(reference.unwrapped, "mujoco_renderer"):
        assert_rgb_images(frames[0], expected, label, max_mean_error=0.1)
    else:
        _check_sprites(frames[0], expected, label)


class _MOGymnasiumTest(parameterized.TestCase):
    """Compare independent transitions from the same random inputs."""

    def test_registry(self) -> None:
        expected = {
            name
            for name, spec in gym.registry.items()
            if str(spec.entry_point).startswith("mo_gymnasium.")
        }
        self.assertEqual(set(TASKS), expected)

    @parameterized.named_parameters(*[
        (name.replace("-", "_"), name) for name in TASKS
    ])
    def test_rollout(self, name: str) -> None:
        self._rollout(name)

    @parameterized.parameters(
        ("mo-highway-v0", {"max_episode_steps": 1}),
        (
            "mo-lunar-lander-continuous-v3",
            {"continuous": False, "max_episode_steps": 16},
        ),
        ("mo-ant-v4", {"use_contact_force": True, "ctrl_cost_weight": 0.25}),
        ("mo-ant-2d-v4", {"use_contact_force": True, "ctrl_cost_weight": 0.0}),
        ("mo-ant-v5", {"use_contact_force": False}),
        ("mo-ant-2obj-v5", {"use_contact_force": False}),
        ("fruit-tree-v0", {"depth": 5}),
        ("fruit-tree-v0", {"depth": 7}),
        ("water-reservoir-v0", {"nO": 4, "penalize": True, "time_limit": 120}),
        (
            "water-reservoir-v0",
            {"nO": 3, "normalized_action": True, "initial_state": [15.0]},
        ),
        ("minecart-v0", {"incremental_frame_skip": False}),
        (
            "breakable-bottles-v0",
            {"prob_drop": 1.0, "unbreakable_bottles": True},
        ),
    )
    def test_task_options(self, name: str, options: dict) -> None:
        self._rollout(name, **options)

    def _rollout(self, name: str, **kwargs: Any) -> None:
        with paired_envs(name, **kwargs) as (pool, ref):
            self.assertEqual(pool.action_space, ref.action_space)
            self.assertEqual(pool.reward_dim, ref.unwrapped.reward_dim)
            if name == "breakable-bottles-v0":
                # Upstream declares binary flags but returns counts.
                for key, space in ref.observation_space.spaces.items():
                    if key != "bottles_dropped":
                        self.assertEqual(pool.observation_space[key], space)
            else:
                self.assertEqual(pool.observation_space, ref.observation_space)
            space = ref.unwrapped.reward_space
            high = np.maximum(space.high, 0)  # EnvPool autoresets return zero.
            if kwargs.get("unbreakable_bottles"):
                high[-1] = 1  # Recovering the last dropped bottle.
            self.assertEqual(
                pool.reward_space,
                gym.spaces.Box(space.low, high, dtype=space.dtype),
            )
            (obs, info), (expected_obs, extra) = reset_pair(pool, ref)
            if "qpos0" in info:
                pixels = make_spec(name, from_pixels=True, **kwargs)
                self.assertEqual(pixels.action_space, ref.action_space)
            # Box2D uses float32 body states and weights the shaping terms by
            # 100. Keep its existing rollout tolerance, including at contact.
            tol = 2e-4 if "lunar" in name else 1e-6
            _check_obs(obs, expected_obs, name, tol)
            _check_info(info, extra, f"{name} reset", tol)
            _check_render(pool, ref, f"{name} reset")
            ref.action_space.seed(7)
            for t in range(1000):
                action = action_for(name, ref, obs, t)
                obs, reward, term, trunc, info = pool.step(
                    np.stack([action, action])
                )
                o, r, end, limit, extra = step_oracle(ref, action, info)
                label = f"{name} step {t + 1}"
                _check_obs(obs, o, label, tol)
                self.assertEqual(reward.dtype, np.float32)
                self.assertEqual(reward.shape, (2, ref.unwrapped.reward_dim))
                self.assertTrue(pool.reward_space.contains(reward[0]), label)
                np.testing.assert_array_equal(
                    reward[0], reward[1], err_msg=label
                )
                np.testing.assert_allclose(
                    reward[0], r, atol=tol, rtol=1e-6, err_msg=label
                )
                np.testing.assert_equal(term, [end, end], err_msg=label)
                np.testing.assert_equal(trunc, [limit, limit], err_msg=label)
                if limit:
                    self.assertEqual(t + 1, pool.config["max_episode_steps"])
                _check_info(info, extra, label, tol)
                if t == 4 or end or limit:
                    _check_render(pool, ref, label)
                if end or limit:
                    break
            else:
                self.fail(f"{name} did not finish")

    @parameterized.parameters(
        ("minecart-v0", {"frame_skip": 20}, [0], [0, 0, -1.1]),
        (
            "breakable-bottles-v0",
            {"prob_drop": 1.0},
            [0, 0, 0, 0, 2, 2, 1, 0, 2, 1, 0],
            [-1, 0, 0],
        ),
        (
            "breakable-bottles-v0",
            {"prob_drop": 1.0, "unbreakable_bottles": True, "time_penalty": 2},
            [0, 0, 0, 0, 2, 2, 1, 1, 0, 2],
            [2, 0, 1],
        ),
    )
    def test_reachable_bounds(
        self, name: str, options: dict, actions: list[int], reward: list[float]
    ) -> None:
        # The upstream spaces exclude stacked bottles, recovering the last
        # bottle and mining for a long frame skip. Keep the actual outcomes.
        with closing(make_dm(name, **options)) as pool:
            pool.reset()
            for action in actions:
                step = pool.step(np.array([action]))
            np.testing.assert_allclose(step.reward[0], reward)
            pool.reward_spec().validate(step.reward[0])
            self.assertTrue(pool.spec.reward_space.contains(step.reward[0]))
            if name == "breakable-bottles-v0":
                drops = step.observation.bottles_dropped[0]
                if not options.get("unbreakable_bottles"):
                    np.testing.assert_array_equal(drops, [2, 0, 0])
                pool.observation_spec().bottles_dropped.validate(drops)
                space = pool.spec.observation_space["bottles_dropped"]
                self.assertTrue(space.contains(drops))

    def test_ant_v4_cannot_unscale_contact_cost_by_zero(self) -> None:
        with self.assertRaisesRegex(ValueError, "ctrl_cost_weight"):
            make_spec("mo-ant-v4", use_contact_force=True, ctrl_cost_weight=0)

    def test_locomotion_control_interfaces(self) -> None:
        name = "mo-halfcheetah-v5"
        with (
            closing(make_gymnasium(name, num_envs=2)) as pool,
            closing(make_gymnasium(name, num_envs=2)) as ref,
        ):
            pool.reset()
            ref.reset()
            pool.action_space.seed(7)
            action = np.stack([pool.action_space.sample() for _ in range(2)])
            np.testing.assert_equal(
                pool.step({"action": action}), ref.step(action)
            )
            if sys.platform == "linux":
                import jax

                handle, _, _, step = pool.xla()
                advance = jax.jit(step)
                # Controls are float32, while MuJoCo exchanges float64 states.
                for x64 in (False, True):
                    with jax.enable_x64(x64):
                        action = -action
                        handle, actual = advance(handle, action)
                        expected = ref.step(action)
                        obs = expected[0].astype(
                            np.float64 if x64 else np.float32
                        )
                        np.testing.assert_array_equal(
                            actual[0], obs, strict=True
                        )
                        np.testing.assert_array_equal(
                            actual[1], expected[1], strict=True
                        )
                with self.assertRaisesRegex(ValueError, "expected shape"):
                    advance.lower(handle, action[:1])

    def test_vector_autoreset_and_render_selection(self) -> None:
        # One slot reaches treasure, the other runs into the time limit.
        with closing(
            make_dm(
                "deep-sea-treasure-v0",
                num_envs=2,
                max_episode_steps=1,
                render_mode="rgb_array",
            )
        ) as pool:
            self.assertEqual(pool.reward_spec().shape, (2,))
            pool.reset()
            pool.send(np.array([1, 3]))
            step = pool.recv()
            np.testing.assert_allclose(
                step.reward, np.array([[0.7, -1], [0, -1]])
            )
            np.testing.assert_array_equal(step.discount, [0, 1])
            self.assertTrue(step.last().all())
            frames = pool.render([1, 0])
            assert frames is not None
            self.assertFalse(np.array_equal(frames[0], frames[1]))
            np.testing.assert_array_equal(frames[:1], pool.render(1))
            step = pool.step(np.array([1, 3]))
            self.assertTrue(step.first().all())
            np.testing.assert_array_equal(step.reward, np.zeros((2, 2)))
            pool.reward_spec().validate(step.reward[0])
            if sys.platform == "linux":
                import jax

                handle, _, _, advance = pool.xla()
                _, step = jax.jit(advance)(
                    handle, np.array([3, 1], dtype=np.int32)
                )
                np.testing.assert_allclose(
                    step.reward, np.array([[0, -1], [0.7, -1]])
                )

    def test_missing_cartridge(self) -> None:
        with self.assertRaisesRegex(ValueError, "rom_path"):
            make_gymnasium("mo-supermario-v0", rom_path="")

    @parameterized.parameters(4, 5)
    def test_reacher_reset_velocities(self, version: int) -> None:
        with closing(
            make_gymnasium(f"mo-reacher-v{version}", num_envs=4)
        ) as pool:
            v = np.array([pool.reset()[1]["qvel0"] for _ in range(8)])
        moving = 8 if version == 4 else 2
        self.assertTrue((np.abs(v) <= 0.005).all())
        np.testing.assert_array_equal(v[:, :, moving:], 0)
        for axis in (0, 1):
            self.assertTrue((np.ptp(v[:, :, :moving], axis=axis) > 0).all())

    @parameterized.parameters(
        ("fishwood-v0", [0, 1], 0, 0.1),
        ("fishwood-v0", [1, 0], 1, 0.9),
        ("breakable-bottles-v0", [0, 0, 0, 0, 2, 2, 1, 1], 2, 0.1),
        ("resource-gathering-v0", [0, 0, 0], 0, 0.1),
    )
    def test_random_events(
        self, name: str, actions: list[int], objective: int, p: float
    ) -> None:
        # Observe actual outcomes before any oracle sync. Repeat every slot's
        # seed to verify the whole sequence of episodes.
        events = []
        with closing(
            make_gymnasium(
                name, seed=list(range(64)) * 2, num_envs=128, num_threads=2
            )
        ) as pool:
            for _ in range(12):
                pool.reset()
                for a in actions:
                    _, reward, _, _, info = pool.step(np.full(128, a))
                self.assertTrue(
                    ((info["draw"] >= 0) & (info["draw"] < 1)).all()
                )
                np.testing.assert_array_equal(reward[:64], reward[64:])
                events.append(reward[:64, objective] != 0)
        outcomes = np.asarray(events)
        self.assertLess(
            abs(outcomes.mean() - p), 0.06
        )  # over five binomial standard errors
        self.assertTrue((outcomes[1:] != outcomes[:-1]).any())
        self.assertTrue((outcomes[:, 1:] != outcomes[:, :-1]).any())

    def test_reservoir_inflow(self) -> None:
        from mo_gymnasium.envs.water_reservoir.dam_env import DamEnv

        with closing(
            make_gymnasium("water-reservoir-v0", num_envs=32, num_threads=2)
        ) as pool:
            levels = np.concatenate([pool.reset()[0] for _ in range(16)])
            np.testing.assert_array_equal(
                np.unique(levels), np.sort(np.float32(DamEnv.s_init))
            )
            # Release all the water so the next level measures fresh inflow.
            levels = np.array([
                pool.step(np.full((32, 1), 200))[0] for _ in range(32)
            ])
        self.assertAlmostEqual(float(levels.mean()), 40, delta=2)
        self.assertAlmostEqual(float(levels.std()), 10, delta=1.5)
        self.assertLess(
            abs(np.corrcoef(levels[1:].flat, levels[:-1].flat)[0, 1]), 0.2
        )

    def _ore_sales(
        self, name: str, trips: int
    ) -> tuple[np.ndarray, np.ndarray]:
        sales = []
        samples = []
        with closing(
            make_gymnasium(name, seed=[3, 3, 4, 5], num_envs=4)
        ) as pool:
            for _ in range(trips):
                _, info = pool.reset()
                rotations = info["rotations"]
                self.assertTrue(((rotations >= 0) & (rotations < 360)).all())
                for a in MINE_TRIP:
                    _, r, end, _, info = pool.step(np.full(4, a))
                    if a == 0:
                        samples.extend(info["noise"][1:].reshape(-1, 2))
                    if end.all():
                        break
                self.assertTrue(end.all())
                np.testing.assert_array_equal(r[0], r[1])
                np.testing.assert_allclose(r[:, :2].sum(axis=1), 1.5)
                sales.append(r[1:, :2].copy())
        return np.asarray(sales), np.asarray(samples)

    def test_ore_sales(self) -> None:
        sales, noise = self._ore_sales("minecart-v0", 8)
        for axis in (0, 1):
            self.assertTrue((np.ptp(sales, axis=axis) > 0).all())
        np.testing.assert_allclose(noise.mean(axis=0), 0, atol=0.4)
        np.testing.assert_allclose(noise.std(axis=0), 1, atol=0.3)
        self.assertLess(abs(np.corrcoef(noise.T)[0, 1]), 0.4)

        rgb, _ = self._ore_sales("minecart-rgb-v0", 2)
        np.testing.assert_array_equal(rgb, sales[:2])
        fixed, _ = self._ore_sales("minecart-deterministic-v0", 2)
        np.testing.assert_array_equal(fixed, 0.75)


if __name__ == "__main__":
    absltest.main()
