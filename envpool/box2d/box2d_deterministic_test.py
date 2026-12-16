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
"""Box2D seed variation, aliases and episode boundaries."""

from contextlib import closing
from typing import Any

import numpy as np
from absl.testing import absltest

import envpool.box2d.registration  # noqa: F401
from envpool.python.seed_test_utils import check_seeded_resets
from envpool.registration import make_dm, make_gym

_WALKERS = ("BipedalWalker-v3", "BipedalWalkerHardcore-v3")


class _Box2dEnvPoolDeterministicTest(absltest.TestCase):
    def test_randomized_resets(self) -> None:
        # Paired rollouts live in the alignment tests. Recreate pools here
        # and check each independent source of variation across resets.
        for task, fields in (
            ("CarRacing-v3", ("track",)),
            (_WALKERS[0], ("terrain_edges", "initial_force")),
            (_WALKERS[1], ("terrain_edges", "obstacles", "initial_force")),
            (
                "LunarLander-v3",
                ("terrain_heights", "initial_force", "last_dispersion"),
            ),
            (
                "LunarLanderContinuous-v3",
                ("terrain_heights", "initial_force", "last_dispersion"),
            ),
        ):
            with self.subTest(task=task):
                check_seeded_resets(
                    self,
                    task,
                    info_keys=fields,
                    field_expectations=dict.fromkeys(
                        fields, (True, True, True)
                    ),
                    min_resets=2,
                )

    def test_car_racing_controls(self) -> None:
        # Same track and starting pose. Keep one car stationary throughout.
        env = make_gym("CarRacing-v3", num_envs=5, seed=[0] * 5)
        self.addCleanup(env.close)
        env.reset()
        returns = np.zeros(5)
        controls = np.zeros((5, 3), np.float32)
        controls[:4, 1] = 0.5
        for step in range(33):
            if step == 21:
                # Turn left, turn right, coast, brake, idle.
                controls.fill(0)
                controls[:2, 0] = [-0.5, 0.5]
                controls[3, 2] = 1
            _, reward, term, trunc, info = env.step(controls)
            self.assertFalse((term | trunc).any())
            returns += reward
        hull = info["car_body_states"][:, 0]
        speed = np.linalg.norm(hull[:, 3:5], axis=1)
        self.assertGreater(hull[0, 2] - hull[2, 2], 0.1)
        self.assertGreater(hull[2, 2] - hull[1, 2], 0.1)
        self.assertGreater(speed[2], speed[4] + 1)
        self.assertLess(speed[3], 0.5 * speed[2])
        self.assertGreater(
            info["tile_visited_count"][2], info["tile_visited_count"][4]
        )
        self.assertGreater(returns[2], returns[4])

    def _check_end(
        self, task: str, terminated: bool, limit: int | None, **kw: Any
    ) -> int:
        if limit is not None:
            kw["max_episode_steps"] = limit
        # Use the CarRacing alias for the same trajectory through dm_env.
        dm_task = "CarRacing-v2" if task == "CarRacing-v3" else task
        with (
            closing(make_gym(task, seed=0, **kw)) as pool,
            closing(make_dm(dm_task, seed=0, **kw)) as dm,
        ):
            np.testing.assert_array_equal(
                pool.reset()[0], dm.reset().observation.obs
            )
            action = np.zeros((1, *pool.action_space.shape), np.float32)
            for step in range(1, pool.config["max_episode_steps"] + 1):
                obs, reward, term, trunc, info = pool.step(action)
                ts = dm.step(action)
                self.assertEqual(info["elapsed_step"][0], step)
                np.testing.assert_array_equal(obs, ts.observation.obs)
                np.testing.assert_array_equal(reward, ts.reward)
                if term[0] or trunc[0]:
                    break
                self.assertTrue(ts.mid()[0])
            self.assertEqual(term[0], terminated)
            self.assertEqual(trunc[0], limit is not None)
            if limit is not None:
                self.assertEqual(step, limit)
            if task in _WALKERS:
                self.assertEqual(bool(info["game_over"][0]), terminated)
                if terminated:
                    self.assertEqual(reward[0], -100)
            else:
                self.assertEqual(bool(info["new_lap"][0]), terminated)
            self.assertTrue(ts.last()[0])
            self.assertEqual(ts.discount[0], 0 if terminated else 1)
            obs, reward, term, trunc, info = pool.step(action)
            ts = dm.step(action)
            self.assertTrue(ts.first()[0])
            np.testing.assert_array_equal(obs, ts.observation.obs)
            self.assertEqual(info["elapsed_step"][0], 0)
            self.assertFalse(term[0] or trunc[0])
            self.assertEqual(reward[0], 0)
            return step

    def test_episode_end(self) -> None:
        for task in ("CarRacing-v3", *_WALKERS):
            with self.subTest(task=task):
                self._check_end(task, False, 3)
                # Let the starting tiles satisfy the lap threshold. Walkers
                # fall without torque. Find the actual event time on this build.
                kw = (
                    {"lap_complete_percent": 0.001}
                    if task == "CarRacing-v3"
                    else {}
                )
                step = self._check_end(task, True, None, **kw)
                self._check_end(task, True, step, **kw)


if __name__ == "__main__":
    absltest.main()
