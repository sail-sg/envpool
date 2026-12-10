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
"""Native determinism for the dm_control suite."""

from contextlib import closing
from typing import Any

import numpy as np
from absl.testing import absltest, parameterized

from envpool.mujoco.dmc.registration import dmc_mujoco_envs, task_id
from envpool.registration import make_dm


def _draws(obs: Any, domain: str, task: str) -> dict[str, np.ndarray]:
    """Check randomized inputs to the oracle separately from transition outputs."""
    draws = {"pose": obs.qpos0}
    if domain in {"cartpole", "dog"} or (domain, task) == (
        "quadruped",
        "fetch",
    ):
        draws["velocity"] = obs.qvel0
    if domain == "dog":
        draws["activation"] = obs.act0
    if domain == "reacher" or (domain == "finger" and task != "spin"):
        draws["target"] = obs.target
    elif domain in {"swimmer", "stacker"} or (domain, task) == ("fish", "swim"):
        draws["target"] = obs.target0
    elif domain == "manipulator":
        draws["target"] = obs.random_info[:, :3]
        draws["object"] = obs.random_info[:, 4:7]
    elif (domain, task) == ("quadruped", "escape"):
        draws["terrain"] = obs.hfield0
    elif (domain, task) == ("point_mass", "hard"):
        draws["actuator"] = obs.wrap_prm
    elif domain == "lqr":
        draws["stiffness"] = obs.stiffness0
    return draws


class _MujocoDmcDeterministicTest(parameterized.TestCase):
    @parameterized.named_parameters(
        (f"{d}_{t}", d, t, horizon) for d, t, horizon in dmc_mujoco_envs
    )
    def test_rollout(self, domain: str, task: str, horizon: int) -> None:
        name = task_id(domain, task)
        with closing(make_dm(name, num_envs=4, seed=43)) as pool:
            other = pool.reset().observation
        with (
            closing(make_dm(name, num_envs=4, seed=0)) as a,
            closing(make_dm(name, num_envs=4, seed=0)) as b,
        ):
            spec = a.action_spec()
            low, high = (
                (-1.0, 1.0) if domain == "lqr" else (spec.minimum, spec.maximum)
            )
            keys = tuple(a.spec.observation_space.spaces)
            left, right = a.reset(), b.reset()
            self.assertTrue(
                any(
                    not np.allclose(
                        getattr(left.observation, k), getattr(other, k)
                    )
                    for k in keys
                ),
                "different seeds produced the same policy inputs",
            )
            initial = _draws(left.observation, domain, task)
            other_draws = _draws(other, domain, task)
            for k, value in initial.items():
                self.assertFalse(np.allclose(value, value[0]), f"parallel {k}")
                self.assertFalse(
                    np.allclose(value, other_draws[k]), f"seed {k}"
                )

            rng = np.random.default_rng(0)
            for step in range(horizon + 2):
                if step:
                    action = rng.uniform(low, high, (4, *spec.shape))
                    left, right = a.step(action), b.step(action)
                if left.first().any():
                    np.testing.assert_array_equal(left.reward[left.first()], 0)
                    np.testing.assert_equal(
                        _draws(left.observation, domain, task),
                        _draws(right.observation, domain, task),
                    )
                for field in ("step_type", "discount", "reward"):
                    self.assertTrue(
                        np.array_equal(
                            getattr(left, field), getattr(right, field)
                        ),
                        (step, field),
                    )
                for key in keys:
                    self.assertTrue(
                        np.array_equal(
                            getattr(left.observation, key),
                            getattr(right.observation, key),
                        ),
                        (step, key),
                    )
            self.assertTrue(left.first().all(), "missing auto-reset")
            for k, value in _draws(left.observation, domain, task).items():
                # LQR samples its springs once when building the model.
                self.assertEqual(
                    np.allclose(value, initial[k]), k == "stiffness", k
                )

    def test_walker_frame_stack(self) -> None:
        env = make_dm("WalkerWalk-v1", num_envs=1, seed=0, frame_stack=4)
        try:
            obs_spec = env.observation_spec()
            self.assertEqual(obs_spec.orientations.shape, (4, 14))
            self.assertEqual(obs_spec.height.shape, (4,))
            self.assertEqual(obs_spec.velocity.shape, (4, 9))

            ts0 = env.reset()
            np.testing.assert_allclose(
                ts0.observation.orientations[0, 0],
                ts0.observation.orientations[0, 1],
            )
            np.testing.assert_allclose(
                ts0.observation.height[0, 0],
                ts0.observation.height[0, 1],
            )
            np.testing.assert_allclose(
                ts0.observation.velocity[0, 0],
                ts0.observation.velocity[0, 1],
            )

            action_spec = env.action_spec()
            action = np.zeros((1,) + action_spec.shape, dtype=action_spec.dtype)
            ts1 = env.step(action)
            np.testing.assert_allclose(
                ts0.observation.orientations[0, 1:],
                ts1.observation.orientations[0, :-1],
            )
            np.testing.assert_allclose(
                ts0.observation.height[0, 1:],
                ts1.observation.height[0, :-1],
            )
            np.testing.assert_allclose(
                ts0.observation.velocity[0, 1:],
                ts1.observation.velocity[0, :-1],
            )
        finally:
            env.close()

    def test_walker_frame_stack_one_matches_default(self) -> None:
        env0 = make_dm("WalkerWalk-v1", num_envs=1, seed=0)
        env1 = make_dm("WalkerWalk-v1", num_envs=1, seed=0, frame_stack=1)
        try:
            obs_spec0 = env0.observation_spec()
            obs_spec1 = env1.observation_spec()
            self.assertEqual(obs_spec0.orientations.shape, (14,))
            self.assertEqual(
                obs_spec0.orientations.shape, obs_spec1.orientations.shape
            )
            self.assertEqual(obs_spec0.height.shape, obs_spec1.height.shape)
            self.assertEqual(obs_spec0.velocity.shape, obs_spec1.velocity.shape)

            ts0 = env0.reset()
            ts1 = env1.reset()
            np.testing.assert_allclose(
                ts0.observation.orientations, ts1.observation.orientations
            )
            np.testing.assert_allclose(
                ts0.observation.height, ts1.observation.height
            )
            np.testing.assert_allclose(
                ts0.observation.velocity, ts1.observation.velocity
            )

            action_spec = env0.action_spec()
            action = np.zeros((1,) + action_spec.shape, dtype=action_spec.dtype)
            ts0 = env0.step(action)
            ts1 = env1.step(action)
            np.testing.assert_allclose(
                ts0.observation.orientations, ts1.observation.orientations
            )
            np.testing.assert_allclose(
                ts0.observation.height, ts1.observation.height
            )
            np.testing.assert_allclose(
                ts0.observation.velocity, ts1.observation.velocity
            )
        finally:
            env0.close()
            env1.close()


if __name__ == "__main__":
    absltest.main()
