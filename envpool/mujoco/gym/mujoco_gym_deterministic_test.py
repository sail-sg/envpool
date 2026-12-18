# Copyright 2022 Garena Online Private Limited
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
"""Unit tests for Mujoco gym deterministic check."""

from contextlib import closing

import numpy as np
from absl.testing import absltest

from envpool.mujoco.gym.registration import gym_mujoco_envs
from envpool.python.seed_test_utils import check_seeded_resets
from envpool.registration import make, make_gym, make_spec


class _MujocoGymDeterministicTest(absltest.TestCase):
    def test_fall_at_time_limit(self) -> None:
        for task, options in (
            ("Hopper-v4", {"healthy_z_min": 2.0}),
            ("InvertedPendulum-v5", {"healthy_z_min": 1.0}),
            ("InvertedDoublePendulum-v5", {"healthy_z_max": 3.0}),
        ):
            with (
                self.subTest(task=task),
                closing(make_gym(task, max_episode_steps=1, **options)) as pool,
            ):
                pool.reset()
                action = np.zeros((1, *pool.action_space.shape))
                _, reward, terminated, truncated, info = pool.step(action)
                self.assertTrue(terminated[0] and truncated[0])
                if task == "Hopper-v4":
                    # No control cost. The legacy survival bonus is paid
                    # even on the last, unhealthy step.
                    np.testing.assert_allclose(reward, info["x_velocity"] + 1)

    def test_half_cheetah_supports_xml_file(self) -> None:
        xml_file = "half_cheetah_envpool.xml"
        spec = make_spec("HalfCheetah-v5", xml_file=xml_file)
        self.assertEqual(spec.config.xml_file, xml_file)

        env = make("HalfCheetah-v5", env_type="gym", xml_file=xml_file)
        env.reset()
        env.close()

    def test_half_cheetah_frame_stack(self) -> None:
        spec = make_spec("HalfCheetah-v5", frame_stack=4)
        self.assertEqual(spec.observation_space.shape, (4, 17))

        env = make_gym("HalfCheetah-v5", num_envs=1, seed=0, frame_stack=4)
        try:
            obs, _ = env.reset()
            self.assertEqual(env.observation_space.shape, (4, 17))
            self.assertEqual(obs.shape, (1, 4, 17))
            np.testing.assert_allclose(obs[0, 0], obs[0, 1])
            np.testing.assert_allclose(obs[0, 1], obs[0, 2])
            np.testing.assert_allclose(obs[0, 2], obs[0, 3])

            action = np.zeros((1, *env.action_space.shape), dtype=np.float64)
            next_obs = env.step(action)[0]
            self.assertEqual(next_obs.shape, (1, 4, 17))
            np.testing.assert_allclose(next_obs[0, :-1], obs[0, 1:])
            self.assertFalse(np.allclose(next_obs[0, -1], obs[0, -1]))
        finally:
            env.close()

    def test_half_cheetah_frame_stack_one_matches_default(self) -> None:
        default_spec = make_spec("HalfCheetah-v5")
        frame_stack_spec = make_spec("HalfCheetah-v5", frame_stack=1)
        self.assertEqual(default_spec.observation_space.shape, (17,))
        self.assertEqual(
            frame_stack_spec.observation_space.shape,
            default_spec.observation_space.shape,
        )

        env0 = make_gym("HalfCheetah-v5", num_envs=1, seed=0)
        env1 = make_gym("HalfCheetah-v5", num_envs=1, seed=0, frame_stack=1)
        try:
            obs0, _ = env0.reset()
            obs1, _ = env1.reset()
            self.assertEqual(obs0.shape, (1, 17))
            self.assertEqual(obs1.shape, obs0.shape)
            self.assertEqual(
                env1.observation_space.shape, env0.observation_space.shape
            )
            np.testing.assert_allclose(obs0, obs1)

            action = np.zeros((1, *env0.action_space.shape), dtype=np.float64)
            next_obs0 = env0.step(action)[0]
            next_obs1 = env1.step(action)[0]
            self.assertEqual(next_obs1.shape, next_obs0.shape)
            np.testing.assert_allclose(next_obs0, next_obs1)
        finally:
            env0.close()
            env1.close()

    def test_registered_tasks(self) -> None:
        # The alignment test checks full paired v5 trajectories.
        fields = ("qpos0", "qvel0")
        for task, versions, _ in gym_mujoco_envs:
            for version in versions:
                task_id = f"{task}-{version}"
                with self.subTest(task=task_id):
                    check_seeded_resets(
                        self,
                        task_id,
                        info_keys=fields,
                        field_expectations=dict.fromkeys(
                            fields, (True, True, True)
                        ),
                        min_resets=2,
                    )
                    if task == "Reacher":
                        self._check_reacher_reset(task_id)

    def _check_reacher_reset(self, task_id: str) -> None:
        # Pose and goal both live in qpos. Noise in one must not hide a
        # frozen value in the other, even across consecutive resets.
        with closing(make_gym(task_id, num_envs=3, seed=[11, 11, 43])) as pool:
            resets = np.stack([pool.reset()[0] for _ in range(2)])
        np.testing.assert_array_equal(resets[:, 0], resets[:, 1])
        obs = np.concatenate(resets[:, 1:])
        goal = obs[:, 4:6]
        self.assertTrue((np.linalg.norm(goal, axis=1) < 0.2).all())
        for name, field in (("pose", obs[:, 2:4]), ("goal", goal)):
            self.assertEqual(len(np.unique(field, axis=0)), len(obs), name)


if __name__ == "__main__":
    absltest.main()
