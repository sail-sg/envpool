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

"""Score one complete episode per seed under the default EnvPool settings."""

import argparse
from collections import Counter
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from itertools import batched

import numpy as np

from envpool.registration import make_gymnasium

from .policies import POLICIES, Policy


@dataclass
class Episode:
    """Undiscounted return and outcome of one reset."""

    seed: int
    score: float
    steps: int
    outcome: str
    speed: float | None


def _outcome(
    task: str, obs: np.ndarray, reward: float, terminated: bool
) -> str:
    if task == "CartPole-v1":
        return "unbalanced" if terminated else "balanced"
    if task == "Humanoid-v5":
        return "unhealthy" if terminated else "finished"
    if not terminated:
        return "timeout"
    if task == "MountainCar-v0":
        return "summit" if obs[0] >= 0.5 and obs[1] >= 0 else "missed_goal"
    # LunarLander gives +100 when the body comes to rest, even off the pad.
    if reward != 100:
        return "crash_or_out_of_bounds"
    return "on_pad" if abs(obs[0]) <= 0.2 else "off_pad"


def evaluate(
    task: str,
    seeds: Iterable[int],
    policy: Policy | None = None,
) -> list[Episode]:
    """Score the first episode in each slot, preserving the input seed order."""
    if task not in POLICIES:
        raise ValueError(f"Unsupported task {task!r}")
    if policy is None:
        policy = POLICIES[task]
    episodes: list[Episode] = []
    for batch in batched(seeds, 32):
        n = len(batch)
        with closing(
            make_gymnasium(
                task, num_envs=n, num_threads=min(n, 4), seed=list(batch)
            )
        ) as env:
            obs, info = env.reset()
            ids = info["env_id"]
            score = np.zeros(n)
            velocity = np.zeros(n)
            finished = {}
            step = 0
            while ids.size:
                action = policy(obs, step)
                obs, reward, terminated, truncated, info = env.step(action, ids)
                step += 1
                ids = info["env_id"]
                score[ids] += reward
                if task == "Humanoid-v5":
                    velocity[ids] += info["x_velocity"]
                done = terminated | truncated
                for row in np.flatnonzero(done):
                    slot = ids[row]
                    finished[slot] = Episode(
                        seed=batch[slot],
                        score=float(score[slot]),
                        steps=step,
                        outcome=_outcome(
                            task, obs[row], reward[row], terminated[row]
                        ),
                        speed=velocity[slot] / step
                        if task == "Humanoid-v5"
                        else None,
                    )
                ids, obs = ids[~done], obs[~done]
            episodes.extend(finished[i] for i in range(n))
    return episodes


def main() -> None:
    """Report returns, completion counts and speed across consecutive seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=list(POLICIES))
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    seeds = range(args.seed, args.seed + args.episodes)
    for task in [args.task] if args.task else POLICIES:
        runs = evaluate(task, seeds)
        scores = [e.score for e in runs]
        outcomes = Counter(e.outcome for e in runs)
        counts = " ".join(f"{k}={v}" for k, v in outcomes.items())
        speeds = [e.speed for e in runs if e.speed is not None]
        speed = f" speed={np.mean(speeds):.2f} m/s" if speeds else ""
        print(
            f"{task} mean={np.mean(scores):.2f} sd={np.std(scores):.2f}"
            f" steps={np.mean([e.steps for e in runs]):.1f} {counts}{speed}"
        )


if __name__ == "__main__":
    main()
