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

from envpool.box2d.heuristic import (
    BipedalWalker,
    BipedalWalkerHardcore,
    CarRacing,
    LunarLander,
    LunarLanderContinuous,
)
from envpool.classic_control.heuristic import (
    Acrobot,
    CartPole,
    MountainCar,
    MountainCarContinuous,
    Pendulum,
)
from envpool.mujoco.gym import heuristic as mujoco
from envpool.mujoco.gym.registration import gym_mujoco_envs
from envpool.toy_text.heuristic import (
    Blackjack,
    Catch,
    CliffWalking,
    CliffWalkingSlippery,
    FrozenLake,
    FrozenLake8x8,
    NChain,
    Taxi,
)

TASKS = {
    policy.task: policy
    for policy in (
        Acrobot(),
        CartPole("CartPole-v0"),
        CartPole(),
        MountainCar(),
        MountainCarContinuous(),
        Pendulum("Pendulum-v0"),
        Pendulum(),
        Blackjack(),
        Catch(),
        CliffWalking("CliffWalking-v0"),
        CliffWalking(),
        CliffWalkingSlippery(),
        FrozenLake(),
        FrozenLake8x8(),
        NChain(),
        Taxi(),
        BipedalWalker(),
        BipedalWalkerHardcore(),
        CarRacing(),
        LunarLander(),
        LunarLanderContinuous(),
        *(
            getattr(mujoco, name)(version)
            for name, versions, _ in gym_mujoco_envs
            for version in versions
        ),
    )
}


def main() -> None:
    """Report returns, lengths and outcomes across consecutive seeds."""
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
        print(
            f"{task} mean={np.mean(scores):.2f} sd={np.std(scores):.2f}"
            f" steps={np.mean([e.steps for e in runs]):.1f} {counts}"
        )


if __name__ == "__main__":
    main()
