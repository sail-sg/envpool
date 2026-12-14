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

from collections.abc import Callable, Iterable
from contextlib import closing
from dataclasses import dataclass
from itertools import batched

import numpy as np

from envpool.registration import make_gymnasium

Policy = Callable[[np.ndarray, int], np.ndarray]


@dataclass
class Episode:
    """Undiscounted return and outcome of one reset."""

    seed: int
    score: float
    steps: int
    outcome: str
    speed: float | None


@dataclass(frozen=True)
class Heuristic:
    """A default task, its policy and how to classify the final transition."""

    task: str
    policy: Policy
    outcome: Callable[[np.ndarray, float, bool], str]

    def evaluate(
        self, seeds: Iterable[int], policy: Policy | None = None
    ) -> list[Episode]:
        """Score one episode per seed in order, optionally using another policy."""
        if policy is None:
            policy = self.policy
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
                obs, info = env.reset()
                ids = info["env_id"]
                score = np.zeros(n)
                velocity = np.zeros(n) if "x_velocity" in info else None
                finished = {}
                step = 0
                while ids.size:
                    action = policy(obs, step)
                    obs, reward, terminated, truncated, info = env.step(
                        action, ids
                    )
                    step += 1
                    ids = info["env_id"]
                    score[ids] += reward
                    if velocity is not None:
                        velocity[ids] += info["x_velocity"]
                    done = terminated | truncated
                    for row in np.flatnonzero(done):
                        slot = ids[row]
                        finished[slot] = Episode(
                            seed=batch[slot],
                            score=float(score[slot]),
                            steps=step,
                            outcome=self.outcome(
                                obs[row], reward[row], terminated[row]
                            ),
                            speed=float(velocity[slot] / step)
                            if velocity is not None
                            else None,
                        )
                    ids, obs = ids[~done], obs[~done]
                episodes.extend(finished[i] for i in range(n))
        return episodes
