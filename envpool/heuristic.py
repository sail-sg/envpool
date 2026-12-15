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
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from itertools import batched

import numpy as np

from envpool.python.protocol import (
    GymnasiumResetReturn,
    GymnasiumStepReturn,
    InfoDict,
)
from envpool.registration import make_gymnasium

Policy = Callable[[np.ndarray, int], np.ndarray]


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

    @abstractmethod
    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Choose one action per observation at the zero-based episode step."""

    @abstractmethod
    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        """Classify the final transition of one episode."""

    def _measurements(self, info: InfoDict) -> dict[str, np.ndarray]:
        """Return optional per-step measurements to average over each episode."""
        return {}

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
                    self._rollout(batch, env.reset(), env.step, policy)
                )
        return episodes

    def _rollout(
        self,
        seeds: Sequence[int],
        initial: GymnasiumResetReturn,
        advance: Callable[[np.ndarray, np.ndarray], GymnasiumStepReturn],
        policy: Policy | None = None,
    ) -> list[Episode]:
        """Run one synchronous batch, retiring slots after their final reward."""
        if policy is None:
            policy = self
        n = len(seeds)
        obs, info = initial
        ids = info["env_id"]
        score = np.zeros(n)
        totals: defaultdict[str, np.ndarray] = defaultdict(partial(np.zeros, n))
        finished = {}
        step = 0
        while ids.size:
            action = policy(obs, step)
            obs, reward, terminated, truncated, info = advance(action, ids)
            step += 1
            ids = info["env_id"]
            score[ids] += reward
            for name, values in self._measurements(info).items():
                totals[name][ids] += values
            done = terminated | truncated
            for row in np.flatnonzero(done):
                slot = ids[row]
                finished[slot] = Episode(
                    seed=seeds[slot],
                    score=float(score[slot]),
                    steps=step,
                    outcome=self._outcome(
                        obs[row], reward[row], terminated[row]
                    ),
                    metrics={
                        name: float(total[slot] / step)
                        for name, total in totals.items()
                    },
                )
            ids, obs = ids[~done], obs[~done]
        return [finished[i] for i in range(n)]
