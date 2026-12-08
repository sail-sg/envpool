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
    Policies must leave their input state unchanged. Returned states take
    effect once the whole batch has valid actions.
    """

    def __init__(self, pool: Any, build: Callable[[str], Any]) -> None:
        """Attach to a scenario before its first timestep."""
        super().__init__()
        self._pool = pool
        self._build = build
        self._names = pool.config["bots"]
        if not self._names:
            raise ValueError("Expected a Melting Pot scenario")
        self._num_actions = pool.action_spec().num_values
        self._keys = [
            k[4:] for k in pool.spec.state_array_spec if k.startswith("obs:")
        ]
        self._policies: dict[str, Any] = {}
        self._states: dict[tuple[int, int], Any] = {}
        self.callback(self._policies.clear)
        self.callback(self._states.clear)

    def _action(self, value: int) -> int:
        if not 0 <= value < self._num_actions or int(value) != value:
            raise ValueError(f"Invalid scenario action: {value}")
        return value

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
        # Matches with a LAST timestep reset on step and ignore all actions.
        seats = len(self._names)
        live = np.repeat(~timestep.last(), seats)
        for i, value in zip(np.flatnonzero(mask), focal, strict=True):
            if live[i]:
                joint[i] = self._action(value)
        opponents = np.flatnonzero(live & ~mask)
        if not opponents.size:
            return joint
        channels = {k: getattr(obs, k) for k in self._keys}
        if hasattr(obs, "background"):
            channels.update(obs.background._asdict())

        # Upstream bots see the unscaled world. Fetch it once per match.
        worlds = self._pool._render(obs.env_id, 0, 0, -1)
        next_states = {}
        for i in opponents:
            key = (players.env_id[i], players.id[i])
            row = i // seats
            step = dm_env.StepType(timestep.step_type[row])
            name = self._names[key[1]][players.bot_id[i]]
            if name not in self._policies:
                self._policies[name] = self.enter_context(self._build(name))
            policy = self._policies[name]
            state = (
                policy.initial_state() if step.first() else self._states[key]
            )
            # Lab2D represents even scalar channels as zero-dimensional
            # arrays. SavedModel policies use that to convert to float32.
            view = {k: np.asarray(v[i]) for k, v in channels.items()}
            view["WORLD.RGB"] = worlds[row]
            ts = dm_env.TimeStep(
                step, timestep.reward[i], timestep.discount[i], view
            )
            value, next_states[key] = policy.step(ts, state)
            joint[i] = self._action(value)
        self._states.update(next_states)
        return joint
