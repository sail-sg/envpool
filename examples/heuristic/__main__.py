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
from collections.abc import Iterator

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
from envpool.heuristic import Heuristic
from envpool.mujoco.gym import heuristic as mujoco
from envpool.registration import registry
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


def select_policies(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> Iterator[Heuristic]:
    """Choose a game, the quick demo or a whole Atari suite."""
    atari_only = any((args.atari, args.raw, args.continuous, args.atari_steps))
    if not atari_only:
        if args.task in TASKS:
            yield TASKS[args.task]
            return
        if not args.task:
            yield from TASKS.values()
            if not args.list:
                return

        if any(
            family == "envpool.vizdoom" and args.task in (None, task)
            for task, (family, _, _) in registry.specs.items()
        ):
            from envpool.vizdoom.heuristic import SCENARIOS

            for scenario in SCENARIOS:
                if args.task in (None, scenario.task):
                    yield scenario()
                    if args.task:
                        return

    from envpool.atari.heuristic import GAMES

    games = {
        game.task: game for game in GAMES if not args.raw or game.supports_raw
    }
    if args.task:
        selected = [args.task]
    elif args.list or args.raw:
        selected = list(games)
    else:
        selected = [
            name
            for name, (family, _, _) in registry.specs.items()
            if family == "envpool.atari"
        ]
        if not selected:
            parser.error("No Atari games are registered")
    missing = [name for name in selected if name not in games]
    if missing:
        parser.error(
            f"No policy for {', '.join(missing)} with these options. See --list."
        )
    for name in selected:
        yield games[name](continuous=args.continuous, raw=args.raw)


def main() -> None:
    """Report returns, lengths and outcomes across consecutive seeds."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run without arguments for a quick demo. Try Pong-v5 --episodes 1 for a match.",
    )
    parser.add_argument("task", nargs="?", help="A registered task ID")
    parser.add_argument(
        "--atari", action="store_true", help="Play every registered Atari game"
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Use a Raw Atari player (one RGB screen per frame, eight games)",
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
    policies = select_policies(parser, args)
    if args.list:
        print(*(policy.task for policy in policies), sep="\n")
        return
    seeds = range(args.seed, args.seed + args.episodes)
    limit = {}
    label = ""
    if args.atari_steps is not None:
        limit["max_episode_steps"] = args.atari_steps
        label = f" (limit {args.atari_steps} steps)"
    for policy in policies:
        runs = policy.evaluate(seeds, **limit)
        scores = [e.score for e in runs]
        outcomes = Counter(e.outcome for e in runs)
        counts = " ".join(f"{k}={v}" for k, v in outcomes.items())
        print(
            f"{policy.task}{label} mean={np.mean(scores):.2f} sd={np.std(scores):.2f}"
            f" steps={np.mean([e.steps for e in runs]):.1f} {counts}",
            flush=True,
        )


if __name__ == "__main__":
    main()
