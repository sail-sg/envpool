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

"""Run the rule-based policies shipped with EnvPool."""

import argparse
from collections import Counter

import numpy as np

from envpool.box2d.heuristic import LunarLander, LunarLanderContinuous
from envpool.classic_control.heuristic import CartPole, MountainCar
from envpool.mujoco.gym.heuristic import Humanoid

TASKS = {
    policy.task: policy
    for policy in (
        CartPole(),
        MountainCar(),
        LunarLander(),
        LunarLanderContinuous(),
        Humanoid(),
    )
}


def main() -> None:
    """Report returns, outcomes and task metrics across consecutive seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=list(TASKS))
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    seeds = range(args.seed, args.seed + args.episodes)
    for task in [args.task] if args.task else TASKS:
        runs = TASKS[task].evaluate(seeds)
        scores = [e.score for e in runs]
        outcomes = Counter(e.outcome for e in runs)
        counts = " ".join(f"{k}={v}" for k, v in outcomes.items())
        metrics = "".join(
            f" {name}={np.mean([e.metrics[name] for e in runs]):.2f}"
            for name in runs[0].metrics
        )
        print(
            f"{task} mean={np.mean(scores):.2f} sd={np.std(scores):.2f}"
            f" steps={np.mean([e.steps for e in runs]):.1f} {counts}{metrics}"
        )


if __name__ == "__main__":
    main()
