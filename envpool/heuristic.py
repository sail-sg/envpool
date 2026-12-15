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
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from typing import Any, ClassVar

import numpy as np

from envpool.python.protocol import GymnasiumResetReturn, GymnasiumStepReturn
from envpool.registration import make_gymnasium

Policy = Callable[..., np.ndarray]


@dataclass
class Episode:
    """Undiscounted return and outcome of one reset."""

    seed: int
    score: float
    steps: int
    outcome: str
    metrics: dict[str, float]


class Heuristic(ABC):
    """A rule-based policy and its evaluation on the default task."""

    task: str
    inputs: ClassVar[tuple[str, ...]] = ()
    mean_info: ClassVar[dict[str, str]] = {}

    @abstractmethod
    def __call__(
        self, obs: np.ndarray, step: int, *args: Any, **kwargs: Any
    ) -> np.ndarray:
        """Act on observations, the zero-based step and named public inputs."""

    @abstractmethod
    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        """Classify the final transition of one episode."""

    def evaluate(
        self, seeds: Iterable[int], policy: Policy | None = None
    ) -> list[Episode]:
        """Score one episode per seed in order, optionally using another policy."""
        episodes: list[Episode] = []
        for batch in batched(seeds, 32):
            n = len(batch)
            with closing(
                make_gymnasium(
                    self.task,
                    num_envs=n,
                    num_threads=min(n, 4),
                    seed=list(batch),
                )
            ) as env:
                episodes.extend(
                    rollout(self, batch, env.reset(), env.step, policy)
                )
        return episodes


def rollout(
    task: Heuristic,
    seeds: Sequence[int],
    initial: GymnasiumResetReturn,
    advance: Callable[[np.ndarray, np.ndarray], GymnasiumStepReturn],
    policy: Policy | None = None,
) -> list[Episode]:
    """Score a synchronous batch and retire slots after their final reward."""
    act = task if policy is None else policy
    n = len(seeds)
    obs, info = initial
    active = np.ones(n, dtype=bool)
    score = np.zeros(n)
    totals = {name: np.zeros(n) for name in task.mean_info}
    finished = {}
    step = 0
    while active.any():
        # The same rows must survive in observations and every public input.
        inputs = {key: info[key][active] for key in task.inputs}
        action = act(obs[active], step, **inputs)
        obs, reward, terminated, truncated, info = advance(
            action, info["env_id"][active]
        )
        step += 1
        ids = info["env_id"]
        score[ids] += reward
        for name, key in task.mean_info.items():
            totals[name][ids] += info[key]
        active = ~(terminated | truncated)
        for row in np.flatnonzero(~active):
            slot = ids[row]
            finished[slot] = Episode(
                seed=seeds[slot],
                score=float(score[slot]),
                steps=step,
                outcome=task._outcome(obs[row], reward[row], terminated[row]),
                metrics={
                    name: float(total[slot] / step)
                    for name, total in totals.items()
                },
            )
    return [finished[i] for i in range(n)]
