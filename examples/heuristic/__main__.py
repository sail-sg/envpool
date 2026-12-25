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

from envpool.atari.heuristic import GAMES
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
from envpool.heuristic import Heuristic
from envpool.mujoco.gym import heuristic as mujoco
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

TASKS: dict[str, Heuristic] = {
    policy.task: policy
    for policy in (
        Acrobot(),
        CartPole(),
        MountainCar(),
        MountainCarContinuous(),
        Pendulum(),
        Blackjack(),
        Catch(),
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
        mujoco.Ant(),
        mujoco.HalfCheetah(),
        mujoco.Hopper(),
        mujoco.Humanoid(),
        mujoco.HumanoidStandup(),
        mujoco.InvertedDoublePendulum(),
        mujoco.InvertedPendulum(),
        mujoco.Pusher(),
        mujoco.Reacher(),
        mujoco.Swimmer(),
        mujoco.Walker2d(),
    )
}


def positive_int(value: str) -> int:
    """Parse an episode or step count."""
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def main() -> None:
    """Report returns, lengths and outcomes across consecutive seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", help="A registered task ID")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Play Atari from one RGB screen per frame",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Use the continuous Atari joystick",
    )
    parser.add_argument(
        "--list", action="store_true", help="List the matching task IDs"
    )
    parser.add_argument(
        "--atari-steps",
        type=positive_int,
        metavar="N",
        help="Play up to N steps in each Atari game (one frame per step with --raw)",
    )
    parser.add_argument("--episodes", type=positive_int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seeds = range(args.seed, args.seed + args.episodes)
    tasks = {} if args.raw or args.continuous else TASKS.copy()
    atari = {
        game.task: game(continuous=args.continuous, raw=args.raw)
        for game in GAMES
        if not args.raw or game.supports_raw
    }
    tasks.update(atari)
    if args.task and args.task not in tasks:
        parser.error(
            f"No policy for {args.task} with these options. See --list."
        )
    if args.atari_steps and args.task and args.task not in atari:
        parser.error("--atari-steps applies only to Atari")
    selected = [args.task] if args.task else tasks
    if args.list:
        print(*selected, sep="\n")
        return
    for task in selected:
        limit = args.atari_steps if task in atari else None
        runs = tasks[task].evaluate(seeds, max_episode_steps=limit)
        label = task if limit is None else f"{task} (limit {limit} steps)"
        scores = [e.score for e in runs]
        outcomes = Counter(e.outcome for e in runs)
        counts = " ".join(f"{k}={v}" for k, v in outcomes.items())
        print(
            f"{label} mean={np.mean(scores):.2f} sd={np.std(scores):.2f}"
            f" steps={np.mean([e.steps for e in runs]):.1f} {counts}",
            flush=True,
        )


if __name__ == "__main__":
    main()
