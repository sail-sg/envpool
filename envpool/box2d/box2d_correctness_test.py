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
"""Unit tests for box2d environments correctness check."""

from typing import no_type_check

import numpy as np
from absl import logging
from absl.testing import absltest

import envpool.box2d.registration  # noqa: F401
from envpool.registration import make_gym


class _Box2dEnvPoolCorrectnessTest(absltest.TestCase):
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

    @staticmethod
    @no_type_check
    def heuristic_bipedal_walker_policy(
        s: np.ndarray, h: dict[str, float]
    ) -> tuple[np.ndarray, dict[str, float]]:
        STAY_ON_ONE_LEG, PUT_OTHER_DOWN, PUSH_OFF = 1, 2, 3
        SPEED = 0.29  # will fall forward on higher speed
        SUPPORT_KNEE_ANGLE = 0.1
        state = h["state"]
        moving_leg = h["moving_leg"]
        supporting_leg = h["supporting_leg"]
        supporting_knee_angle = h["supporting_knee_angle"]

        moving_s_base = 4 + 5 * moving_leg
        supporting_s_base = 4 + 5 * supporting_leg

        hip_targ = [0.0, 0.0]  # -0.8 .. +1.1
        knee_targ = [0.0, 0.0]  # -0.6 .. +0.9
        hip_todo = [0.0, 0.0]
        knee_todo = [0.0, 0.0]

        if state == STAY_ON_ONE_LEG:
            hip_targ[moving_leg] = 1.1
            knee_targ[moving_leg] = -0.6
            supporting_knee_angle += 0.03
            if s[2] > SPEED:
                supporting_knee_angle += 0.03
            supporting_knee_angle = min(
                supporting_knee_angle, SUPPORT_KNEE_ANGLE
            )
            knee_targ[supporting_leg] = supporting_knee_angle
            if s[supporting_s_base + 0] < 0.10:  # supporting leg is behind
                state = PUT_OTHER_DOWN
        if state == PUT_OTHER_DOWN:
            hip_targ[moving_leg] = 0.1
            knee_targ[moving_leg] = SUPPORT_KNEE_ANGLE
            knee_targ[supporting_leg] = supporting_knee_angle
            if s[moving_s_base + 4]:
                state = PUSH_OFF
                supporting_knee_angle = min(
                    s[moving_s_base + 2], SUPPORT_KNEE_ANGLE
                )
        if state == PUSH_OFF:
            knee_targ[moving_leg] = supporting_knee_angle
            knee_targ[supporting_leg] = 1.0
            if s[supporting_s_base + 2] > 0.88 or s[2] > 1.2 * SPEED:
                state = STAY_ON_ONE_LEG
                moving_leg = 1 - moving_leg
                supporting_leg = 1 - moving_leg

        if hip_targ[0]:
            hip_todo[0] = 0.9 * (hip_targ[0] - s[4]) - 0.25 * s[5]
        if hip_targ[1]:
            hip_todo[1] = 0.9 * (hip_targ[1] - s[9]) - 0.25 * s[10]
        if knee_targ[0]:
            knee_todo[0] = 4.0 * (knee_targ[0] - s[6]) - 0.25 * s[7]
        if knee_targ[1]:
            knee_todo[1] = 4.0 * (knee_targ[1] - s[11]) - 0.25 * s[12]

        hip_todo[0] -= 0.9 * (0 - s[0]) - 1.5 * s[1]  # PID to keep head strait
        hip_todo[1] -= 0.9 * (0 - s[0]) - 1.5 * s[1]
        knee_todo[0] -= 15.0 * s[3]  # vertical speed, to damp oscillations
        knee_todo[1] -= 15.0 * s[3]

        a = np.array([hip_todo[0], knee_todo[0], hip_todo[1], knee_todo[1]])
        a = np.clip(0.5 * a, -1.0, 1.0)
        return a, {
            "state": state,
            "moving_leg": moving_leg,
            "supporting_leg": supporting_leg,
            "supporting_knee_angle": supporting_knee_angle,
        }

    def solve_bipedal_walker(self, num_envs: int, hardcore: bool) -> None:
        if hardcore:
            env = make_gym("BipedalWalkerHardcore-v3", num_envs=num_envs)
        else:
            env = make_gym("BipedalWalker-v3", num_envs=num_envs)
        max_episode_steps = env.spec.config.max_episode_steps
        hs = np.array([
            {
                "state": 1,
                "moving_leg": 0,
                "supporting_leg": 1,
                "supporting_knee_angle": 0.1,
            }
            for _ in range(num_envs)
        ])
        env_id = np.arange(num_envs)
        self.addCleanup(env.close)
        env.reset(env_id)
        rewards = np.zeros(num_envs)
        action = np.zeros([num_envs, 4])
        for _ in range(max_episode_steps):
            obs, rew, terminated, truncated, info = env.step(action, env_id)
            done = np.logical_or(terminated, truncated)
            env_id = info["env_id"]
            rewards[env_id] += rew
            if np.all(done):
                break
            obs = obs[~done]
            env_id = env_id[~done]
            hs = hs[~done]

            ah = [
                self.heuristic_bipedal_walker_policy(s, h)
                for s, h in zip(obs, hs, strict=False)
            ]
            action = np.array([i[0] for i in ah])
            hs = np.array([i[1] for i in ah])

        mean_reward = np.mean(rewards)
        logging.info(
            f"{hardcore}, {np.mean(rewards):.6f} ± {np.std(rewards):.6f}"
        )
        # These heuristic rollout baselines track the current Gymnasium/Box2D
        # stack. BipedalWalker is sensitive to tiny long-horizon numerical
        # drift under this controller, so keep this as a loose distribution
        # sanity check; step-level alignment is covered in box2d_align_test.
        if hardcore:  # -59.219390 ± 25.209768
            self.assertTrue(abs(mean_reward + 59) < 10, (hardcore, mean_reward))
        else:  # 110.241196 ± 131.039104 on gymnasium 1.2.3 / box2d 2.3.10
            self.assertTrue(
                abs(mean_reward - 110) < 30, (hardcore, mean_reward)
            )

    def test_bipedal_walker_correctness(self, num_envs: int = 100) -> None:
        self.solve_bipedal_walker(num_envs, True)
        self.solve_bipedal_walker(num_envs, False)


if __name__ == "__main__":
    absltest.main()
