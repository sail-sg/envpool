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
"""Optional policy inference for Melting Pot scenarios."""

from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

import dm_env
import numpy as np


class ScenarioBots(ExitStack):
    """Run caller-supplied policies in the background seats of a dm_env pool.

    Pass a factory such as `meltingpot.bot.build`. Policies are loaded on
    first use and closed on context exit. Recurrent state belongs to a seat
    in a particular match, even when several seats use the same policy.
    """

    def __init__(self, pool: Any, build: Callable[[str], Any]) -> None:
        """Attach to a scenario before its first timestep."""
        super().__init__()
        self._pool = pool
        self._build = build
        self._names = pool.config["bots"]
        if not self._names:
            raise ValueError("Expected a Melting Pot scenario")
        self._keys = [
            k[4:] for k in pool.spec.state_array_spec if k.startswith("obs:")
        ]
        self._policies: dict[str, Any] = {}
        self._states: dict[tuple[int, int], Any] = {}
        self.callback(self._policies.clear)
        self.callback(self._states.clear)

    def actions(
        self, timestep: dm_env.TimeStep, focal: np.ndarray
    ) -> np.ndarray:
        """Combine focal actions in player-row order with the sampled bots' actions."""
        obs = timestep.observation
        players = obs.players
        mask = players.bot_id < 0
        if np.shape(focal) != (np.count_nonzero(mask),):
            raise ValueError("Expected one action per focal player")
        joint = np.zeros(mask.size, np.int32)
        joint[mask] = focal
        channels = {k: getattr(obs, k) for k in self._keys}
        if hasattr(obs, "background"):
            channels.update(obs.background._asdict())

        # Upstream bots see the unscaled world. Fetch it once per match.
        worlds = self._pool._render(obs.env_id, 0, 0, -1)
        rows = {env_id: row for row, env_id in enumerate(obs.env_id)}
        for i in np.flatnonzero(~mask):
            key = (players.env_id[i], players.id[i])
            row = rows[key[0]]
            step = dm_env.StepType(timestep.step_type[row])
            if step.last():
                continue  # EnvPool resets this match on its next step.
            name = self._names[key[1]][players.bot_id[i]]
            if name not in self._policies:
                self._policies[name] = self.enter_context(self._build(name))
            policy = self._policies[name]
            if step.first():
                self._states[key] = policy.initial_state()
            # Lab2D represents even scalar channels as zero-dimensional
            # arrays. SavedModel policies use that to convert to float32.
            view = {k: np.asarray(v[i]) for k, v in channels.items()}
            view["WORLD.RGB"] = worlds[row]
            ts = dm_env.TimeStep(
                step, timestep.reward[i], timestep.discount[i], view
            )
            joint[i], self._states[key] = policy.step(ts, self._states[key])
        return joint
