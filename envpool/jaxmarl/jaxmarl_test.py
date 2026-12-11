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

"""Replay all named matches and verify their public interfaces."""

from contextlib import closing

import jaxmarl
import numpy as np
from absl.testing import absltest, parameterized
from jaxmarl.environments import overcooked_layouts, overcooked_v2_layouts
from jaxmarl.environments.jaxnav.jaxnav_singletons import registered_singletons
from jaxmarl.environments.smax.smax_env import MAP_NAME_TO_SCENARIO

import envpool.jaxmarl.registration  # noqa: F401
import envpool.mpe2.registration  # noqa: F401
from envpool.python.render_test_utils import check_render_batch, zero_action
from envpool.python.seed_test_utils import (
    check_seeded_resets,
    check_seeded_rollouts,
    registered_task_ids,
)
from envpool.registration import make_dm, make_gymnasium, registry


class _JaxMarlTest(parameterized.TestCase):
    def test_registry(self) -> None:
        # Optional backends are not part of the upstream base installation.
        optional = {
            "ant_4x2",
            "halfcheetah_6x1",
            "hopper_3x1",
            "humanoid_9|8",
            "walker2d_2x3",
        }
        expected = {
            name
            for name in jaxmarl.registered_envs
            if not name.startswith("JaxRobotarium_")
        } - optional
        reused = {
            "MPE_" + task.removeprefix("mpe2/")
            for task in registry.specs
            if task.startswith("mpe2/")
        }
        expected -= reused - {"MPE_simple_crypto_v3"}
        expected -= {"hanabi", "LearnedPolicyEnemySMAX"}
        for family, scenarios in (
            ("SMAX", MAP_NAME_TO_SCENARIO),
            ("HeuristicEnemySMAX", MAP_NAME_TO_SCENARIO),
            ("jaxnav", registered_singletons),
            ("overcooked", overcooked_layouts),
            ("overcooked_v2", overcooked_v2_layouts),
        ):
            expected.update(f"{family}/{s}" for s in scenarios)
        actual = {
            t.removeprefix("JaxMARL/")
            for t in registry.specs
            if t.startswith("JaxMARL/")
        }
        self.assertSetEqual(actual, expected)
        for name in ("JaxMARL/overcooked", "JaxMARL/overcooked_v2"):
            self.assertEqual(
                registry.specs[name], registry.specs[name + "/cramped_room"]
            )

    @parameterized.parameters(*registered_task_ids(prefix="JaxMARL/"))
    def test_replay(self, task: str) -> None:
        _, family, *scenario = task.split("/")
        fixed = family == "jaxnav" and bool(scenario)
        if family == "overcooked_v2":
            kitchen = overcooked_v2_layouts[
                scenario[0] if scenario else "cramped_room"
            ]
            fixed = len(kitchen.possible_recipes) == 1
        check_seeded_rollouts(self, task, expect_different=not fixed)
        if family == "switch_riddle":
            return
        with closing(
            make_gymnasium(
                task,
                num_envs=2,
                render_mode="rgb_array",
                render_width=160,
                render_height=128,
            )
        ) as pool:
            check_render_batch(
                pool,
                128,
                160,
                action=zero_action(
                    pool.action_space, 2 * pool.config["max_num_players"]
                ),
            )

    def test_hidden_reset_fields(self) -> None:
        for game, fields in (
            ("jaxnav", ("map", "pose", "goal")),
            ("storm", ("pose", "coins")),
            ("storm_2p", ("pose",)),
            ("storm_np", ("pose", "coins")),
        ):
            check_seeded_resets(
                self,
                "JaxMARL/" + game,
                info_keys=fields,
                field_expectations={k: (True,) * 3 for k in fields},
            )

    def test_discount_and_invalid_match(self) -> None:
        with closing(make_dm("JaxMARL/switch_riddle", num_envs=2)) as pool:
            np.testing.assert_array_equal(pool.reset().discount, np.ones(6))
            with self.assertRaises(ValueError):
                pool.step(np.full(6, 3))
            # Tell in only the second match.
            step = pool.step(np.array([0, 0, 0, 2, 2, 2]))
            np.testing.assert_array_equal(step.discount, [1, 1, 1, 0, 0, 0])

    @parameterized.parameters(False, True)
    def test_smax_team_discount(self, timeout: bool) -> None:
        with closing(
            make_dm(
                "JaxMARL/SMAX",
                num_allies=2,
                num_enemies=1,
                max_episode_steps=20,
            )
        ) as pool:
            step = pool.reset()
            # Send one ally into the wall. Then let the lone enemy wait
            # or move east into the opposite wall.
            enemy = 4 if timeout else 1
            for _ in range(20):
                retired = step.observation.players.terminated[0]
                moves = [4, 4, enemy] if retired else [3, 4, 4]
                step = pool.step(np.array(moves))
                if step.last()[0]:
                    break
                np.testing.assert_array_equal(step.discount, 1)
            self.assertTrue(retired)
            self.assertTrue(step.last()[0])
            np.testing.assert_array_equal(
                step.observation.players.terminated, [True, False, not timeout]
            )
            np.testing.assert_array_equal(step.discount, int(timeout))
            if not timeout:
                self.assertGreater(step.reward[0], 0)
                self.assertEqual(step.reward[0], step.reward[1])

    def test_jaxnav_retirement_and_timeout(self) -> None:
        with closing(
            make_dm(
                "JaxMARL/jaxnav/LongCorridor2",
                evaporating=True,
                max_episode_steps=50,
            )
        ) as pool:
            pool.reset()
            # The first robot reaches its goal while the second waits.
            arrived = False
            for _ in range(50):
                step = pool.step(np.array([[1, 0], [0, 0]], np.float32))
                if step.observation.GoalR[0]:
                    self.assertFalse(step.last()[0])
                    arrived = True
                np.testing.assert_array_equal(
                    step.observation.players.terminated, [arrived, False]
                )
                np.testing.assert_array_equal(step.discount, [not arrived, 1])
            self.assertTrue(arrived)
            self.assertTrue(step.last()[0])


if __name__ == "__main__":
    absltest.main()
