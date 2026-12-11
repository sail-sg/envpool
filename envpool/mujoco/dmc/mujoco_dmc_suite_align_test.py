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
"""Compare all dm_control suite tasks using the same MuJoCo engine."""

from contextlib import closing
from typing import Any

from envpool.mujoco.oracle import configure_mujoco_package_shared_lib
from envpool.python.glfw_context import preload_windows_gl_dlls

configure_mujoco_package_shared_lib(include_linux=True)
preload_windows_gl_dlls(strict=True)

import dm_env
import numpy as np
from absl.testing import absltest, parameterized
from dm_control import suite

from envpool.mujoco.dmc.oracle import load_oracle, reset_oracle
from envpool.mujoco.dmc.registration import task_id
from envpool.registration import make_dm


class _MujocoDmcAlignTest(parameterized.TestCase):
    def run_space_check(self, env0: dm_env.Environment, env1: Any) -> None:
        """Check observation_spec() and action_spec()."""
        obs0, obs1 = env0.observation_spec(), env1.observation_spec()
        for k in obs0:
            self.assertEqual(obs0[k].shape, getattr(obs1, k).shape)
        act0, act1 = env0.action_spec(), env1.action_spec()
        self.assertEqual(act0.shape, act1.shape)
        np.testing.assert_allclose(act0.minimum, act1.minimum)
        np.testing.assert_allclose(act0.maximum, act1.maximum)

    @parameterized.named_parameters(
        (f"{d}_{t}", d, t) for d, t in suite.ALL_TASKS
    )
    def test_alignment(self, domain: str, task: str) -> None:
        oracle = load_oracle(domain, task)
        self.addCleanup(oracle.close)
        spec = oracle.action_spec()
        low, high = (
            (-1.0, 1.0) if domain == "lqr" else (spec.minimum, spec.maximum)
        )
        # Contact-rich models amplify tiny reset differences. Keep the existing
        # shorter independent rollouts and sensor tolerances for those models.
        steps = {"dog": 16, "stacker": 16, "quadruped": 64}.get(domain, 1000)
        obs_atol = {"dog": 2e-4, "stacker": 1e-4, "quadruped": 1e-4}.get(
            domain, 1e-6
        )
        reward_atol, reward_rtol = (
            (1e-4, 1e-3) if steps < 1000 else (1e-8, 1e-7)
        )
        with closing(make_dm(task_id(domain, task))) as pool:
            self.run_space_check(oracle, pool)
            for episode in range(3):
                rng = np.random.RandomState(episode)
                reset_oracle(oracle, pool.reset(), domain, task)
                for step in range(steps):
                    action = rng.uniform(low, high, size=spec.shape)
                    ref = oracle.step(action)
                    native = pool.step(action[None])
                    where = (
                        f"{domain}/{task}, episode {episode}, step {step + 1}"
                    )
                    self.assertEqual(native.step_type[0], ref.step_type, where)
                    self.assertEqual(native.discount[0], ref.discount, where)
                    np.testing.assert_allclose(
                        native.reward[0],
                        ref.reward,
                        rtol=reward_rtol,
                        atol=reward_atol,
                        err_msg=where,
                    )
                    for key, value in ref.observation.items():
                        force = domain == "dog" and key in {
                            "foot_forces",
                            "touch_sensors",
                        }
                        np.testing.assert_allclose(
                            getattr(native.observation, key)[0],
                            value,
                            atol=obs_atol,
                            rtol=1.5e-5 if force else 1e-7,
                            err_msg=f"{where}, {key}",
                        )
                    if ref.last():
                        break


if __name__ == "__main__":
    absltest.main()
