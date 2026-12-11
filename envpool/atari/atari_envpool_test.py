# Copyright 2021 Garena Online Private Limited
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
"""Unit tests for Atari EnvPool."""

import sys
from contextlib import closing

import cv2
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from envpool.atari.atari_envpool import _AtariEnvPool, _AtariEnvSpec
from jax import jit, lax

import envpool.atari.registration  # noqa: F401
from envpool.python.seed_test_utils import (
    check_seeded_resets,
    registered_task_ids,
)
from envpool.registration import make_dm, make_gym, make_gymnasium


class _AtariEnvPoolTest(parameterized.TestCase):
    @parameterized.named_parameters([
        (task_id.replace("-", "_"), task_id)
        for task_id in registered_task_ids("envpool.atari")
    ])
    def test_seed_determinism(self, task_id: str) -> None:
        """Random no-op advancement must affect RAM even on static screens."""
        check_seeded_resets(self, task_id, info_keys=("ram",))

    def test_raw_envpool(self) -> None:
        conf = dict(
            zip(
                _AtariEnvSpec._config_keys,
                _AtariEnvSpec._default_config_values,
                strict=False,
            )
        )
        conf["task"] = b"pong"
        conf["num_envs"] = conf["batch_size"] = 3
        env = _AtariEnvPool(_AtariEnvSpec(tuple(conf.values())))
        ids = np.arange(3, dtype=np.int32)
        env._reset(ids)
        for step in range(16):
            state = dict(zip(env._state_keys, env._recv(), strict=True))
            np.testing.assert_array_equal(state["info:env_id"], ids)
            np.testing.assert_array_equal(state["info:players.env_id"], ids)
            self.assertEqual(state["obs"].shape, (3, 4, 84, 84))
            env._send((ids, ids, (ids + step) % 6))

    def test_full_action_space(self) -> None:
        env = make_gym("Pong-v5", full_action_space=True)
        self.assertEqual(env.action_space.n, 18)
        env = make_gym("Breakout-v5", full_action_space=True)
        self.assertEqual(env.action_space.n, 18)

    def test_continuous_joystick(self) -> None:
        # Seaquest uses both axes and fire. At the threshold a control is off.
        with (
            closing(
                make_gym(
                    "Seaquest-v5",
                    continuous=True,
                    continuous_action_threshold=0.25,
                )
            ) as stick,
            closing(make_gym("Seaquest-v5", full_action_space=True)) as buttons,
        ):
            self.assertEqual(stick.action_space.dtype, np.float32)
            np.testing.assert_allclose(stick.action_space.low, [0, -np.pi, 0])
            np.testing.assert_allclose(stick.action_space.high, [1, np.pi, 1])
            stick.reset()
            buttons.reset()
            with self.assertRaisesRegex(ValueError, "finite"):
                stick.step(np.array([[np.nan, 0, 0]], dtype=np.float32))
            moves = [
                ((0.25, 0, 0.25), 0),  # no-op
                ((0, 0, 0.4), 1),  # fire
                ((0.4, 0, 0), 3),  # right
                ((1, np.pi / 4, 1), 14),  # up-right and fire
                ((1, -3 * np.pi / 4, 0), 9),  # down-left
                ((1, -np.pi / 2, 1), 13),  # down and fire
                ((1, np.pi, 1), 12),  # left and fire
            ]
            for polar, index in moves * 6:
                a = stick.step(np.array([polar], dtype=np.float32))
                b = buttons.step(np.array([index]))
                np.testing.assert_array_equal(a[4]["ram"], b[4]["ram"])
                np.testing.assert_array_equal(a[1:4], b[1:4])

    def test_continuous_paddle(self) -> None:
        with closing(
            make_dm(
                "Breakout-v5",
                continuous=True,
                num_envs=2,
                seed=[0, 0],
                noop_max=0,
            )
        ) as env:
            ts = env.reset()
            np.testing.assert_array_equal(*ts.observation.ram)
            # Both press right. Only the analog paddle receives the radius.
            move = np.array([[0.6, 0, 0], [1, 0, 0]], dtype=np.float32)
            for _ in range(4):
                ts = env.step(move)
                if not np.array_equal(*ts.observation.ram):
                    return
            self.fail("Different strengths gave identical paddle movement")

    def test_mode_and_difficulty_change_reset_observation(self) -> None:
        kwargs = {
            "num_envs": 1,
            "seed": 0,
            "stack_num": 1,
            "frame_skip": 1,
            "noop_max": 1,
            "use_fire_reset": False,
            "gray_scale": False,
            "img_height": 210,
            "img_width": 160,
        }

        breakout_default = make_gym("Breakout-v5", **kwargs)
        breakout_hard = make_gym("Breakout-v5", difficulty=1, **kwargs)
        self.assertEqual(breakout_hard.spec.config.difficulty, 1)
        breakout_default_obs, _ = breakout_default.reset()
        breakout_hard_obs, _ = breakout_hard.reset()
        self.assertFalse(
            np.array_equal(breakout_default_obs, breakout_hard_obs)
        )

        freeway_default = make_gym("Freeway-v5", **kwargs)
        freeway_alt_mode = make_gym("Freeway-v5", mode=1, **kwargs)
        self.assertEqual(freeway_alt_mode.spec.config.mode, 1)
        freeway_default_obs, _ = freeway_default.reset()
        freeway_alt_mode_obs, _ = freeway_alt_mode.reset()
        self.assertFalse(
            np.array_equal(freeway_default_obs, freeway_alt_mode_obs)
        )

    def test_align(self) -> None:
        """Both public wrappers must expose the same transitions."""
        with (
            closing(make_gymnasium("SpaceInvaders-v5", num_envs=4)) as gym,
            closing(make_dm("SpaceInvaders-v5", num_envs=4)) as dm,
        ):
            np.testing.assert_array_equal(
                gym.reset()[0], dm.reset().observation.obs
            )
            rng = np.random.default_rng(0)
            for _ in range(1000):
                action = rng.integers(
                    gym.action_space.n, size=4, dtype=np.int32
                )
                obs, reward, term, trunc, _ = gym.step(action)
                ts = dm.step(action)
                np.testing.assert_array_equal(obs, ts.observation.obs)
                np.testing.assert_array_equal(reward, ts.reward)
                np.testing.assert_array_equal(term | trunc, ts.last())

    def test_life_loss_keeps_the_game_clock(self) -> None:
        """A life can cut the discount or end an episode within a game."""
        fire = np.array([1], np.int32)
        with closing(
            make_dm("Breakout-v5", seed=0, zero_discount_on_life_loss=True)
        ) as dm:
            lives = dm.reset().observation.lives[0]
            for step in range(1, 501):
                ts = dm.step(fire)
                self.assertTrue(ts.mid()[0], f"Breakout ended at step {step}")
                if ts.observation.lives[0] < lives:
                    self.assertEqual(ts.discount[0], 0)
                    break
                self.assertEqual(ts.discount[0], 1)
            else:
                self.fail("Breakout never lost a life")

        with closing(
            make_gym(
                "Breakout-v5",
                seed=0,
                episodic_life=True,
                max_episode_steps=step + 1,
            )
        ) as gym:
            gym.reset()
            for _ in range(step):
                _, _, terminated, truncated, info = gym.step(fire)
            self.assertTrue(terminated[0])
            self.assertFalse(truncated[0] or info["terminated"][0])
            _, _, terminated, truncated, info = gym.step(fire)
            self.assertFalse(terminated[0] or truncated[0])
            self.assertEqual(info["lives"][0], lives - 1)
            self.assertEqual(info["elapsed_step"][0], step)
            _, _, terminated, truncated, info = gym.step(fire)
            self.assertFalse(terminated[0])
            self.assertTrue(truncated[0])
            self.assertEqual(info["elapsed_step"][0], step + 1)

    def test_reset_life(self) -> None:
        """Issue 171."""
        for env_id in [
            "atlantis",
            "backgammon",
            "breakout",
            "pong",
            "wizard_of_wor",
        ]:
            np.random.seed(0)
            task_id = (
                "".join([g.capitalize() for g in env_id.split("_")]) + "-v5"
            )
            env = make_gym(task_id, episodic_life=True)
            action_num = env.action_space.n
            env.reset()
            info = env.step(np.array([0]))[-1]
            if info["lives"].sum() == 0:
                # no life in this game
                continue
            for _ in range(10000):
                _, _, terminated, truncated, info = env.step(
                    np.random.randint(0, action_num, 1)
                )
                done = np.logical_or(terminated, truncated)
                if info["lives"][0] == 0:
                    break
                else:
                    self.assertFalse(info["terminated"][0])
            if info["lives"][0] > 0:
                # step too long
                continue
            # for normal atari (e.g., breakout)
            # take an additional step after all lives are exhausted
            _, _, next_terminated, next_truncated, next_info = env.step(
                np.random.randint(0, action_num, 1)
            )
            if done[0] and next_info["lives"][0] > 0:
                self.assertTrue(info["terminated"][0])
                continue
            self.assertFalse(done[0])
            self.assertFalse(info["terminated"][0])
            while not done[0]:
                self.assertFalse(info["terminated"][0])
                _, _, terminated, truncated, info = env.step(
                    np.random.randint(0, action_num, 1)
                )
                done = np.logical_or(terminated, truncated)
            _, _, next_terminated, next_truncated, next_info = env.step(
                np.random.randint(0, action_num, 1)
            )
            self.assertTrue(next_info["lives"][0] > 0)
            self.assertTrue(info["terminated"][0])

    def test_explicit_reset_with_episodic_life_gymnasium(self) -> None:
        """Issue 301."""
        env = make_gymnasium(
            "Breakout-v5",
            num_envs=1,
            seed=42,
            episodic_life=True,
        )
        for i in range(20):
            _, info = env.reset()
            self.assertEqual(
                int(info["lives"][0]),
                5,
                msg=f"reset #{i} returned lives={info['lives']}",
            )

    def test_ram_info(self) -> None:
        env = make_gym("Pong-v5", num_envs=2, seed=0)
        self.assertEqual(env.spec.state_array_spec["info:ram"].dtype, np.uint8)
        self.assertEqual(env.spec.state_array_spec["info:ram"].shape, [128])

        _, info = env.reset()
        ram = info["ram"]
        self.assertEqual(ram.dtype, np.uint8)
        np.testing.assert_allclose(ram.shape, (2, 128))

        changed = False
        previous_ram = ram.copy()
        for _ in range(64):
            _, _, _, _, info = env.step(np.ones(2, dtype=np.int32))
            ram = info["ram"]
            self.assertEqual(ram.dtype, np.uint8)
            np.testing.assert_allclose(ram.shape, (2, 128))
            if np.any(ram != previous_ram):
                changed = True
                break
            previous_ram = ram.copy()

        self.assertTrue(changed)

    def test_partial_step(self) -> None:
        num_envs = 5
        max_episode_steps = 10
        env = make_gym(
            "Defender-v5",
            num_envs=num_envs,
            max_episode_steps=max_episode_steps,
        )
        for _ in range(3):
            env.reset()
            partial_ids = [np.arange(num_envs)[::2], np.arange(num_envs)[1::2]]
            env.step(
                np.zeros(len(partial_ids[1]), dtype=int), env_id=partial_ids[1]
            )
            for _ in range(max_episode_steps - 2):
                _, _, _, truncated, info = env.step(
                    np.zeros(num_envs, dtype=int), env_id=np.arange(num_envs)
                )
                assert np.all(~truncated)
            _, _, _, truncated, info = env.step(
                np.zeros(num_envs, dtype=int), env_id=np.arange(num_envs)
            )
            env_id = np.array(info["env_id"])
            done_id = np.array(sorted(env_id[truncated]))
            assert np.all(done_id == partial_ids[1])
            _, _, _, truncated, info = env.step(
                np.zeros(len(partial_ids[0]), dtype=int),
                env_id=partial_ids[0],
            )
            assert np.all(truncated)

    def test_xla_api(self) -> None:
        env = make_gym(
            "Pong-v5",
            num_envs=10,
            batch_size=5,
            num_threads=2,
            thread_affinity_offset=0,
        )
        if sys.platform in ("darwin", "win32"):
            unavailable_platform = (
                "macOS" if sys.platform == "darwin" else "Windows"
            )
            with self.assertRaisesRegex(
                RuntimeError, f"unavailable on {unavailable_platform}"
            ):
                env.xla()
            return
        handle, recv, send, step = env.xla()
        env.async_reset()
        handle, states = recv(handle)
        info = states[-1]
        action = np.ones(5, dtype=np.int32)
        handle = send(handle, action, env_id=info["env_id"])

        def actor_step(iter: int, handle: jnp.ndarray) -> jnp.ndarray:
            handle, states = recv(handle)
            info = states[-1]
            action = jnp.ones(5, dtype=jnp.int32)
            handle = send(handle, action, env_id=info["env_id"])
            return handle

        @jit
        def loop(num_steps: int = 100) -> jnp.ndarray:
            return lax.fori_loop(0, num_steps, actor_step, handle)

        loop(100)

    def test_xla_correctness(self) -> None:
        env1 = make_gym(
            "Pong-v5",
            num_envs=10,
            batch_size=10,
            num_threads=2,
            thread_affinity_offset=0,
        )
        if sys.platform in ("darwin", "win32"):
            unavailable_platform = (
                "macOS" if sys.platform == "darwin" else "Windows"
            )
            with self.assertRaisesRegex(
                RuntimeError, f"unavailable on {unavailable_platform}"
            ):
                env1.xla()
            return
        env2 = make_gym(
            "Pong-v5",
            num_envs=10,
            batch_size=10,
            num_threads=2,
            thread_affinity_offset=0,
        )
        handle, recv, send, step = env1.xla()
        env1.async_reset()
        env2.async_reset()

        action = np.ones(10, dtype=np.int32)
        for _ in range(100):
            handle, states1 = recv(handle)
            handle = send(handle, action)
            states2 = env2.recv()
            env2.send(action)
            np.testing.assert_allclose(states1[0], states2[0])

    def test_no_gray_scale(self) -> None:
        ref_shape = (12, 84, 84)
        raw_shape = (12, 210, 160)
        env = make_gym("Breakout-v5", gray_scale=False)
        self.assertEqual(env.observation_space.shape, ref_shape)
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (1, *ref_shape))
        env = make_gym(
            "Breakout-v5", gray_scale=False, img_height=210, img_width=160
        )
        self.assertEqual(env.observation_space.shape, raw_shape)
        obs1, _ = env.reset()
        self.assertEqual(obs1.shape, (1, *raw_shape))
        for i in range(0, 12, 3):
            obs_ = cv2.resize(
                obs1[0, i : i + 3].transpose(1, 2, 0),
                (84, 84),
                interpolation=cv2.INTER_AREA,
            )
            np.testing.assert_allclose(
                obs_, obs[0, i : i + 3].transpose(1, 2, 0)
            )

    def test_async_step(self) -> None:
        with closing(
            make_gym("Pong-v5", num_envs=8, batch_size=3, num_threads=3)
        ) as pool:
            pool.async_reset()
            steps = np.zeros(8, dtype=int)
            for _ in range(16):
                obs, _, _, _, info = pool.recv()
                ids = info["env_id"]
                self.assertEqual(obs.shape, (3, 4, 84, 84))
                self.assertLen(set(ids), 3)
                self.assertTrue(((0 <= ids) & (ids < 8)).all())
                np.testing.assert_array_equal(info["elapsed_step"], steps[ids])
                steps[ids] += 1
                pool.send(ids % 6, ids)


if __name__ == "__main__":
    absltest.main()
