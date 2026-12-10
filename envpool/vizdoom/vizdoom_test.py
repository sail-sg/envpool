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
from contextlib import chdir, contextmanager
from tempfile import TemporaryDirectory
from typing import Any, Iterator

import numpy as np
from absl.testing import absltest, parameterized

import envpool.vizdoom.registration as vizdoom_registration
from envpool.python.seed_test_utils import (
    check_seeded_rollouts,
    registered_task_ids,
)
from envpool.registration import make_dm, make_gym, make_spec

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
            kwargs = {
                "cfg_path": os.path.join(
                    vizdoom_registration.maps_path, "basic.cfg"
                ),
                "wad_path": os.path.join(
                    vizdoom_registration.maps_path, "basic.wad"
                ),
            }
        # The engine writes _vizdoom in cwd, as in the render test harness.
        with (
            TemporaryDirectory(prefix="vizdoom-seed-") as directory,
            chdir(directory),
        ):
            check_seeded_rollouts(
                self,
                task_id,
                info_keys=(*_COUNTERS, "POSITION_Y"),
                different=_different_game,
                extra_resets=8,
                **kwargs,
            )

    def test_invalid_scenario_mode_reports_initialization_error(self) -> None:
        """Failed startup must report the engine error without crashing cleanup."""
        with (
            TemporaryDirectory(prefix="vizdoom-invalid-mode-") as directory,
            chdir(directory),
            self.assertRaises(RuntimeError),
        ):
            make_gym("Cig-v1", num_envs=1, game_args="")

    @contextmanager
    def _managed_env(self, env: Any) -> Iterator[Any]:
        try:
            yield env
        finally:
            env.close()

    def get_path(self, path: str) -> str:
        return os.path.join("envpool", "vizdoom", "maps", path)

    def test_timelimit(
        self, num_envs: int = 5, max_episode_steps: int = 10
    ) -> None:
        with self._managed_env(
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
        with self._managed_env(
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
        with self._managed_env(
            make_gym("D3Battle-v1", use_combined_action=True)
        ) as env:
            action_num = env.action_space.n
        with self._managed_env(
            make_gym("D3Battle-v1", use_combined_action=True, force_speed=True)
        ) as env:
            assert env.action_space.n * 2 == action_num

    def test_delta_action_space(self) -> None:
        with self._managed_env(
            make_gym("Deathmatch-v1", use_combined_action=True)
        ) as env:
            action_num = env.action_space.n
        with self._managed_env(
            make_gym(
                "Deathmatch-v1",
                use_combined_action=True,
                delta_button_config={
                    "LOOK_UP_DOWN_DELTA": [11, -10, 10],
                },
            )
        ) as env:
            assert env.action_space.n == 11 * action_num
        with self._managed_env(
            make_gym(
                "Deathmatch-v1",
                use_combined_action=True,
                delta_button_config={
                    "MOVE_LEFT_RIGHT_DELTA": [11, -10, 10],
                    "LOOK_UP_DOWN_DELTA": [11, -10, 10],
                },
            )
        ) as env:
            assert env.action_space.n == 121 * action_num
        with self._managed_env(
            make_gym(
                "Deathmatch-v1",
                use_combined_action=False,
                delta_button_config={
                    "MOVE_LEFT_RIGHT_DELTA": [11, -10, 10],
                    "LOOK_UP_DOWN_DELTA": [11, -10, 10],
                },
            )
        ) as env:
            assert env.action_space.shape[0] == 20

    def test_obs_space(self) -> None:
        with self._managed_env(
            make_dm(
                "Deathmatch-v1",
                use_combined_action=True,
            )
        ) as env:
            assert env.observation_spec().obs.shape[0] == 3 * 4
            env.reset()
            assert (
                env.step(np.array([0]), np.array([0])).observation.obs.shape[1]
                == 3 * 4
            )
        with self._managed_env(
            make_dm("D1Basic-v1", use_combined_action=True)
        ) as env:
            assert env.observation_spec().obs.shape[0] == 1 * 4
            env.reset()
            assert (
                env.step(np.array([0]), np.array([0])).observation.obs.shape[1]
                == 1 * 4
            )

    def test_action_spec(self) -> None:
        spec = make_spec("D1Basic-v1", use_combined_action=True)
        action_spec = spec.action_spec()
        assert action_spec.num_values == 6
        assert np.issubdtype(action_spec.dtype, np.integer)

    def test_explicit_reset_with_episodic_life_gymnasium(self) -> None:
        with self._managed_env(
            make_gym(
                "D1Basic-v1",
                num_envs=1,
                seed=42,
                episodic_life=True,
                use_combined_action=True,
            )
        ) as env:
            env.reset()
            tracked_keys = [
                "AMMO2",
                "HEALTH",
                "HITCOUNT",
                "KILLCOUNT",
                "SELECTED_WEAPON_AMMO",
            ]

            def scalar(info: dict, key: str) -> float:
                return float(np.asarray(info[key]).reshape(-1)[0])

            action_id = None
            changed_key = None
            baseline_value = None
            changed_value = None

            for candidate in range(env.action_space.n):
                _, baseline_info = env.reset()
                for _ in range(64):
                    _, _, terminated, truncated, info = env.step(
                        np.array([candidate], dtype=int)
                    )
                    for key in tracked_keys:
                        current = scalar(info, key)
                        baseline = scalar(baseline_info, key)
                        if current != baseline:
                            action_id = candidate
                            changed_key = key
                            baseline_value = baseline
                            changed_value = current
                            break
                    if changed_key is not None or terminated[0] or truncated[0]:
                        break
                if changed_key is not None:
                    break

            assert changed_key is not None
            assert baseline_value is not None
            assert changed_value is not None
            _, reset_info = env.reset()
            self.assertEqual(
                scalar(reset_info, changed_key),
                baseline_value,
                msg=(
                    f"action={action_id}, key={changed_key}, "
                    f"changed={changed_value}, baseline={baseline_value}"
                ),
            )


if __name__ == "__main__":
    absltest.main()
