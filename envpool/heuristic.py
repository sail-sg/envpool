# Copyright 2026 Garena Online Private Limited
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

"""Evaluate rule-based policies for single-player tasks with scalar rewards."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from copy import copy
from dataclasses import dataclass
from itertools import batched
from types import MappingProxyType

import numpy as np

from envpool.python.protocol import GymnasiumResetReturn, GymnasiumStepReturn
from envpool.registration import make_gymnasium

Policy = Callable[[np.ndarray, int], np.ndarray]
type Action = np.ndarray | np.integer | int
type EpisodePolicy = Callable[[np.ndarray, int], Action]


@dataclass
class Episode:
    """Undiscounted return and outcome of one reset."""

    seed: int
    score: float
    steps: int
    outcome: str


class Heuristic(ABC):
    """A rule-based policy and its evaluation on the selected task."""

    task: str
    env_options: Mapping[str, object] = MappingProxyType({})

    @abstractmethod
    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Choose one action per observation at the zero-based episode step."""

    @abstractmethod
    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        """Classify the final transition of one episode."""

    def options_with_limit(self, steps: int | None) -> dict[str, object]:
        """Copy the pool options. None keeps the task's time limit."""
        options = dict(self.env_options)
        if steps is not None:
            if steps <= 0:
                raise ValueError("max_episode_steps must be positive")
            options["max_episode_steps"] = steps
        return options

    def evaluate(
        self,
        seeds: Iterable[int],
        policy: Policy | None = None,
        *,
        max_episode_steps: int | None = None,
    ) -> list[Episode]:
        """Score one episode per seed. The time limit counts calls to step."""
        options = self.options_with_limit(max_episode_steps)
        episodes: list[Episode] = []
        for batch in batched(seeds, 32):
            n = len(batch)
            with closing(
                make_gymnasium(
                    self.task,
                    num_envs=n,
                    num_threads=min(n, 4),
                    seed=list(batch),
                    **options,
                )
            ) as env:
                episodes.extend(
                    rollout(self, batch, env.reset(), env.step, policy)
                )
        return episodes


def _batch_actions(
    actors: Iterable[EpisodePolicy], obs: np.ndarray, step: int
) -> np.ndarray:
    return np.asarray([
        act(row, step) for act, row in zip(actors, obs, strict=True)
    ])


class StatefulHeuristic(Heuristic):
    """Run each episode with its own observation and action history."""

    _actors: tuple[EpisodePolicy, ...] = ()

    @abstractmethod
    def _act_one(self, obs: np.ndarray, step: int) -> Action:
        """Choose an action for one unbatched observation."""

    def _reset(self) -> None:
        """Allocate fresh mutable history for one episode."""

    def start(self) -> EpisodePolicy:
        """Keep the policy settings and start an independent player."""
        player = copy(self)
        player._actors = ()
        player._reset()
        return player._act_one

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Drive a fixed batch. Step zero starts a fresh set of players."""
        if step == 0:
            self._actors = tuple(self.start() for _ in obs)
        return _batch_actions(self._actors, obs, step)


def rollout(
    task: Heuristic,
    seeds: Sequence[int],
    initial: GymnasiumResetReturn,
    advance: Callable[[np.ndarray, np.ndarray], GymnasiumStepReturn],
    policy: Policy | None = None,
) -> list[Episode]:
    """Score a synchronous batch and retire slots after their final reward."""
    act = task if policy is None else policy
    actors = (
        [act.start() for _ in seeds]
        if isinstance(act, StatefulHeuristic)
        else None
    )
    n = len(seeds)
    obs, info = initial
    ids = info["env_id"]
    score = np.zeros(n)
    finished = {}
    step = 0
    while ids.size:
        action = (
            act(obs, step)
            if actors is None
            else _batch_actions((actors[i] for i in ids), obs, step)
        )
        obs, reward, terminated, truncated, info = advance(action, ids)
        step += 1
        ids = info["env_id"]
        score[ids] += reward
        done = terminated | truncated
        if not done.any():
            continue
        for row in np.flatnonzero(done):
            slot = ids[row]
            finished[slot] = Episode(
                seed=seeds[slot],
                score=float(score[slot]),
                steps=step,
                outcome=task._outcome(obs[row], reward[row], terminated[row]),
            )
        ids, obs = ids[~done], obs[~done]
    return [finished[i] for i in range(n)]
