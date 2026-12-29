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
"""Unit tests for vizdoom environments."""

import os
import socket
from collections.abc import Iterator
from contextlib import chdir, closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from absl.testing import absltest, parameterized

import envpool.vizdoom.registration  # noqa: F401
from envpool.heuristic import Episode, Heuristic
from envpool.heuristic_test_utils import check_heuristic
from envpool.python.protocol import GymnasiumStepReturn
from envpool.python.seed_test_utils import (
    check_seeded_rollouts,
    registered_task_ids,
)
from envpool.registration import make_dm, make_gym, make_spec
from envpool.vizdoom import heuristic as doom
from envpool.vizdoom.speedrun import _hud
from envpool.vizdoom.speedrun._sight import View

_COUNTERS = (
    "HEALTH",
    "ARMOR",
    "KILLCOUNT",
    "HITCOUNT",
    "DAMAGECOUNT",
    "DEATHCOUNT",
    "FRAGCOUNT",
    "AMMO2",
)


def _photograph(name: str) -> np.ndarray:
    photo = Path(__file__).with_name("testdata") / "on_the_way_out.npz"
    with np.load(photo) as f:
        return np.take(f["palette"], f[name], axis=1)


def _buttons(space: Any, action: np.ndarray) -> np.ndarray:
    # Any nonzero value presses a binary button. Continuous sampling
    # would hold every button on every step. Deltas can have either sign.
    return np.where(space.low == 0, np.rint(action), action)


def _different_game(left: Any, right: Any, slot: int) -> bool:
    """Compare slot zero to another game under the same external action."""
    a, b = left[4], right[4]
    # Symmetric duel spawns may look identical. Compare map coordinates,
    # hit/ammo counters and episode ends, never RNG or frame counters.
    if abs(a["POSITION_Y"][0] - b["POSITION_Y"][slot]) > 1:
        return True
    if any(a[key][0] != b[key][slot] for key in _COUNTERS):
        return True
    if left[2][0] != right[2][slot] or left[3][0] != right[3][slot]:
        return True
    # A moving target may be the only difference. Require adjacent 4x4
    # patches with mean contrast >= 16/255 in the newest grayscale frame.
    delta = left[0][0, -1].astype(np.int16) - right[0][slot, -1]
    changed = np.abs(delta.reshape(21, 4, 21, 4).mean(axis=(1, 3))) >= 16
    return bool(
        (changed[1:] & changed[:-1]).any()
        or (changed[:, 1:] & changed[:, :-1]).any()
    )


@contextmanager
def _temporary_workdir() -> Iterator[None]:
    with TemporaryDirectory() as directory, chdir(directory):
        # All games write to this directory, even on their first reset.
        Path("_vizdoom").mkdir()
        yield


class _VizdoomEnvPoolBasicTest(parameterized.TestCase):
    @parameterized.named_parameters([
        (task_id.replace("-", "_"), task_id)
        for task_id in registered_task_ids("envpool.vizdoom")
    ])
    def test_seed_determinism(self, task_id: str) -> None:
        """Check every registered scenario, including the custom factory."""
        kwargs: dict[str, Any] = {}
        if task_id == "VizdoomCustom-v1":
            # The custom factory requires caller-supplied scenario files.
            basic = make_spec("Basic-v1").config
            kwargs = {"cfg_path": basic.cfg_path, "wad_path": basic.wad_path}
        with _temporary_workdir():
            check_seeded_rollouts(
                self,
                task_id,
                info_keys=(*_COUNTERS, "POSITION_Y"),
                different=_different_game,
                extra_resets=8,
                transform_sample=_buttons,
                **kwargs,
            )

    def _first_shot(
        self, player: type[Heuristic], seeds: tuple[int, ...]
    ) -> list[Episode]:
        # Include the duplicated seed when counting shots.
        triggers = np.zeros(len(seeds) + 1, int)

        def count(action: np.ndarray, ids: np.ndarray) -> None:
            triggers[ids] += action[:, 2] != 0

        def check_kill(transition: GymnasiumStepReturn) -> None:
            _, _, ended, _, info = transition
            # A miss in PredictPosition can also end the episode.
            np.testing.assert_array_equal(info["KILLCOUNT"][ended], 1)

        with _temporary_workdir():
            episodes = check_heuristic(
                player(), seeds, record_action=count, record_step=check_kill
            )

        np.testing.assert_array_equal(triggers, 1)
        for episode in episodes:
            self.assertEqual(episode.outcome, "ended", episode)
            self.assertGreater(episode.score, 1, episode)
        return episodes

    @parameterized.named_parameters(
        ("basic", doom.Basic, (56, 57, 9), 9),
        ("grayscale", doom.SimplerBasic, (25, 57, 9, 131), 9),
        ("rocket", doom.RocketBasic, (25, 57, 9), 12),
    )
    def test_first_shot(
        self, player: type[Heuristic], seeds: tuple[int, ...], deadline: int
    ) -> None:
        for episode in self._first_shot(player, seeds):
            self.assertLessEqual(episode.steps, deadline, episode)

    def test_predict_position(self) -> None:
        """Hit early on both sides of the range. Also score a late shot."""
        episodes = self._first_shot(doom.PredictPosition, (25, 31, 22))
        for episode in episodes[:2]:
            self.assertLessEqual(episode.steps, 75, episode)
        # The original scenario pays 1 and charges .001 per tic waited.
        # Charge all four tics even if the final action ended early.
        # Include seed 22, where waiting costs more than the kill.
        scores = [1 - 0.004 * episode.steps for episode in episodes]
        self.assertGreaterEqual(np.mean(scores), 0.25, episodes)

    def test_predict_position_slow_crossings(self) -> None:
        # Hold steady on 29016 and fire before the center on 29099.
        # 49060 needs another tap after a short turn. On 49709 the
        # longer turn already leads the target by enough.
        seeds = (29016, 29099, 49060, 49709)
        for episode in self._first_shot(doom.PredictPosition, seeds):
            self.assertLessEqual(episode.steps, 30, episode)

    def test_invalid_scenario_mode_reports_initialization_error(self) -> None:
        """Failed startup must report the engine error without crashing cleanup."""
        with (
            TemporaryDirectory(prefix="vizdoom-invalid-mode-") as directory,
            chdir(directory),
            self.assertRaises(RuntimeError),
        ):
            make_gym("Cig-v1", num_envs=1, game_args="")

    def test_timelimit(
        self, num_envs: int = 5, max_episode_steps: int = 10
    ) -> None:
        with closing(
            make_gym(
                "D1Basic-v1",
                num_envs=num_envs,
                max_episode_steps=max_episode_steps,
                use_combined_action=True,
            )
        ) as env:
            for _ in range(3):
                env.reset()
                partial_ids = [
                    np.arange(num_envs)[::2],
                    np.arange(num_envs)[1::2],
                ]
                _, _, _, truncated, info = env.step(
                    np.zeros(len(partial_ids[1]), dtype=int),
                    env_id=partial_ids[1],
                )
                for _ in range(max_episode_steps - 2):
                    _, _, _, truncated, info = env.step(
                        np.zeros(num_envs, dtype=int),
                        env_id=np.arange(num_envs),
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

    def test_hg(
        self,
        num_envs: int = 2,
        step: int = 100,
        width: int = 64,
        height: int = 48,
        max_episode_steps: int = 20,
        render: bool = False,
    ) -> None:
        if render:
            os.makedirs("img", exist_ok=True)
        with closing(
            make_gym(
                "D1Basic-v1",
                num_envs=num_envs,
                max_episode_steps=max_episode_steps,
                use_combined_action=True,
                img_width=width,
                img_height=height,
            )
        ) as env:
            assert env.action_space.n == 6
            obs, _ = env.reset()
            obs = obs.transpose(0, 2, 3, 1)
            action_num = env.action_space.n
            env_id = np.arange(num_envs)
            np.random.seed(0)
            for t in range(step):
                assert obs.shape == (num_envs, height, width, 4), obs.shape
                act = np.random.randint(action_num, size=len(env_id))
                obs_, _, terminated, truncated, info = env.step(act, env_id)
                done = np.logical_or(terminated, truncated)
                env_id = info["env_id"]
                if render:
                    import cv2

                    obs[env_id] = obs_.transpose(0, 2, 3, 1)
                    obs[env_id[done]] = 255
                    obs_all = np.zeros((height, width * num_envs, 3), np.uint8)
                    for j in range(num_envs):
                        obs_all[:, width * j : width * (j + 1)] = obs[
                            j, ..., :-1
                        ]
                    cv2.imwrite(f"img/{t}.png", obs_all)
                if np.any(done):  # even though .step can auto reset
                    done_id = np.array(info["env_id"])[done]
                    obs[done_id] = env.reset(done_id)[0].transpose(0, 2, 3, 1)

    def test_d3_action_space(self) -> None:
        with closing(make_gym("D3Battle-v1", use_combined_action=True)) as env:
            action_num = env.action_space.n
        with closing(
            make_gym("D3Battle-v1", use_combined_action=True, force_speed=True)
        ) as env:
            assert env.action_space.n * 2 == action_num

    @parameterized.parameters(
        ("at_the_exit", 3, 1, 21),  # Move forward between the signs.
        ("at_the_keypad", 1, -8, 44),  # Touch the green switch (Use).
    )
    def test_approach_exit(
        self, view: str, button: int, left: int, right: int
    ) -> None:
        """One look on train 159 and 049 (tics 333 and 1897)."""
        action = doom.CIG2018()(_photograph(view), 0)
        self.assertTrue(action[button])
        # After four tics, face between the visible edges (degrees).
        self.assertBetween(4 * action[7], left, right)

    def test_bearing_when_a_monster_charges(self) -> None:
        # Train 117, tic 211. We had just seen this switch wall facing +Y.
        # At columns 1501 and 1867 its lamps look 247 and 359 pixels tall.
        # That puts its normal 69-71 degrees to our right. The monster
        # filling the left of the screen used to turn our compass to zero.
        image = _photograph("in_front_of_the_lever")
        after_turn = np.exp(1j * np.deg2rad(20.1))
        facing = View(image, 0j, after_turn).heading
        self.assertAlmostEqual(np.angle(facing, deg=True) + 70, 90, delta=2)

    @parameterized.parameters("MAP01", "MAP02")
    def test_finish_after_dying(self, wing: str) -> None:
        """In co-op we can still finish after a death."""
        with socket.socket(type=socket.SOCK_DGRAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        wad = Path(__file__).absolute().parent / "testdata" / "choose.wad"
        cfg = Path(_hud.__file__).absolute().with_name("contestant.cfg")
        self.enterContext(_temporary_workdir())
        with closing(
            make_gym(
                "VizdoomCustom-v1",
                cfg_path=str(cfg),
                wad_path=str(wad),
                map_id=wing,
                game_args=f"-host 1 -port {port} -nomusic +sv_noautoaim 1 +viz_nocheat 1",
                num_envs=1,
                seed=10,
                img_height=1080,
                img_width=1920,
                stack_num=1,
                episodic_life=False,
                force_speed=False,
                frame_skip=2,
                max_episode_steps=245,
            )
        ) as env:
            obs, _ = env.reset()
            pending = np.zeros(env.action_space.shape, np.float32)
            # Let the lava at the start kill us.
            while _hud.read(obs[0, :, 2::3, 1::3]).health:
                obs, _, end, limit, _ = env.step(pending[None])
                self.assertFalse(end or limit)
            play = doom.CIG2018()
            lives: list[bool] = []
            shells: list[int] = []
            decision = 0
            while True:
                action = play(obs[0], decision)
                if not lives or lives[-1] != play.dead:
                    lives.append(play.dead)
                panel = _hud.read(obs[0, :, 2::3, 1::3])
                if panel.weapons[3]:
                    shells.append(panel.shells)
                # Allow two tics between seeing a frame and acting on it.
                for buttons in (pending, action):
                    obs, _, end, limit, _ = env.step(buttons[None])
                    self.assertFalse(
                        limit, "Didn't finish within 14 s of spawning"
                    )
                    if end:
                        self.assertEqual(lives, [True, False])
                        self.assertTrue(
                            np.any(np.diff(shells) < 0),
                            "Didn't take and use the shotgun",
                        )
                        return
                decision += 1
                pending = action

    def test_delta_actions_match_raw_controls(self) -> None:
        task = "Deathmatch-v1"
        base = make_spec(task, use_combined_action=True).action_spec()
        deltas = {
            "LOOK_UP_DOWN_DELTA": (2, -10, 10),
            "MOVE_LEFT_RIGHT_DELTA": (3, -30, 30),
            "MOVE_UP_DOWN_DELTA": (2, -1, 1),  # Unavailable on this map.
        }
        self.enterContext(_temporary_workdir())
        original = Path(make_spec(task).config.cfg_path).read_text()
        path = Path("bounded.cfg").resolve()
        path.write_text(
            original + "\nbutton_max_value = MOVE_LEFT_RIGHT_DELTA 30\n"
        )
        cfg = str(path)
        with (
            closing(make_gym(task, cfg_path=cfg)) as raw,
            closing(
                make_gym(
                    task,
                    cfg_path=cfg,
                    use_combined_action=True,
                    delta_button_config=deltas,
                )
            ) as combined,
        ):
            self.assertEqual(raw.action_space.shape, (20,))
            self.assertEqual(combined.action_space.n, 6 * base.num_values)
            raw.reset()
            combined.reset()
            buttons = np.zeros((1, 20))
            buttons[0, -1] = -31
            self.assertNotIn(buttons[0], raw.action_space)
            for index, look, move in ((0, -10, -30), (2, -10, 30), (4, 10, 0)):
                # The final three controls in deathmatch.cfg are look, turn, move.
                buttons[0, -3:] = look, 0, move
                self.assertIn(buttons[0], raw.action_space)
                expected = raw.step(buttons)[0]
                actual = combined.step(np.array([index]))[0]
                np.testing.assert_array_equal(actual, expected)

    def test_hit_and_damage_rewards(self) -> None:
        with closing(
            make_gym(
                "DefendTheLine-v1",
                use_combined_action=True,
                reward_config={"HITCOUNT": (2, 0), "DAMAGECOUNT": (1, 0)},
                selected_weapon_reward_config={},
            )
        ) as env:
            env.reset()
            for _ in range(40):
                # Fire without turning until the first hit.
                _, reward, _, _, info = env.step(np.array([3]))
                hits, damage = info["HITCOUNT"][0], info["DAMAGECOUNT"][0]
                self.assertEqual(reward[0], 2 * hits + damage)
                if hits:
                    self.assertGreater(damage, 0)
                    break
            else:
                self.fail("No hit while firing at the enemies")

    def test_observation_at_time_limit(self) -> None:
        for task, channels in (("Deathmatch-v1", 12), ("D1Basic-v1", 4)):
            with (
                self.subTest(task=task),
                closing(
                    make_dm(task, use_combined_action=True, max_episode_steps=1)
                ) as env,
            ):
                self.assertEqual(env.observation_spec().obs.shape[0], channels)
                env.reset()
                ts = env.step(np.array([0]))
                self.assertEqual(ts.observation.obs.shape[1], channels)
                self.assertTrue(ts.last()[0])
                env.observation_spec().AMMO7.validate(ts.observation.AMMO7[0])
                self.assertEqual(ts.discount[0], 1)

    def test_action_spec(self) -> None:
        spec = make_spec("D1Basic-v1", use_combined_action=True)
        action_spec = spec.action_spec()
        assert action_spec.num_values == 6
        assert np.issubdtype(action_spec.dtype, np.integer)

    def test_death_and_explicit_reset_with_episodic_life(self) -> None:
        with closing(
            make_gym(
                "TakeCover-v1",
                episodic_life=True,
                reward_config={"DEATHCOUNT": (-1.0, 0.0)},
                selected_weapon_reward_config={},
            )
        ) as env:
            idle = np.zeros((1, 2))
            _, start = env.reset()
            for _ in range(525):
                _, _, terminated, truncated, info = env.step(idle)
                self.assertFalse(terminated[0] or truncated[0])
                if info["HEALTH"][0] < start["HEALTH"][0]:
                    break
            else:
                self.fail("No damage while standing still")
            _, reset = env.reset()
            self.assertEqual(reset["HEALTH"][0], start["HEALTH"][0])

            for _ in range(525):
                _, reward, terminated, truncated, info = env.step(idle)
                self.assertFalse(truncated[0])
                if terminated[0]:
                    self.assertEqual(info["DEATHCOUNT"][0], 1)
                    self.assertEqual(info["HEALTH"][0], 0)
                    self.assertEqual(reward[0], -1)
                    break
                self.assertEqual(reward[0], 0)
            else:
                self.fail("Standing still never ended the episode")
            self.assertEqual(env.reset()[1]["DEATHCOUNT"][0], 0)

        # Dying on the damaging floor costs a frag, one death and all
        # remaining health, even when it also ends the last decision.
        with closing(
            make_gym("D1Basic-v1", frame_skip=2100, max_episode_steps=1)
        ) as env:
            _, start = env.reset()
            _, reward, terminated, truncated, info = env.step(np.zeros((1, 3)))
            self.assertEqual(info["HEALTH"][0], 0)
            self.assertEqual(info["DEATHCOUNT"][0], 1)
            self.assertEqual(info["FRAGCOUNT"][0], -1)
            expected = -1.5 - 0.75 - 0.003 * start["HEALTH"][0]
            self.assertAlmostEqual(reward[0], expected, places=6)
            self.assertTrue(terminated[0] and truncated[0])


if __name__ == "__main__":
    absltest.main()
