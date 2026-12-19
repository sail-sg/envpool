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

"""Check scores and milestones in real games from reset."""

from collections.abc import Callable
from contextlib import closing
from itertools import pairwise
from operator import itemgetter

import numpy as np
from absl.testing import absltest, parameterized

import envpool.atari.registration  # noqa: F401
from envpool.atari.heuristic import (
    Atari,
    BasicMath,
    Bowling,
    Boxing,
    Breakout,
    Enduro,
    Freeway,
    HumanCannonball,
    MontezumaRevenge,
    MsPacman,
    Othello,
    Pong,
    Qbert,
    Seaquest,
    SpaceInvaders,
    Surround,
    TicTacToe3d,
    VideoCheckers,
)
from envpool.heuristic import Episode, rollout
from envpool.heuristic_test_utils import check_heuristic
from envpool.python.protocol import GymnasiumStepReturn, InfoDict
from envpool.registration import make_gymnasium


def play_for(
    policy: Atari, frames: int, observe: Callable[[InfoDict], None]
) -> Episode:
    """Play through a game objective that repeats until timeout or death."""
    options = dict(policy.env_options, max_episode_steps=frames // policy.skip)
    with closing(make_gymnasium(policy.task, seed=0, **options)) as env:
        initial = env.reset()
        observe(initial[1])

        def step(action: np.ndarray, ids: np.ndarray) -> GymnasiumStepReturn:
            transition = env.step(action, ids)
            observe(transition[-1])
            return transition

        return rollout(policy, [0], initial, step)[0]


def _white_discs(ram: np.ndarray) -> int:
    return int(np.count_nonzero(ram[:64] == 255))


def _white_checkers(ram: np.ndarray) -> int:
    # Each pair of rows occupies eight bytes followed by a separator.
    squares = ram[:36].reshape(4, 9)[:, :8]
    return int(np.count_nonzero((squares == 144) | (squares == 160)))


def _players(
    *cases: tuple[type[Atari], *tuple[object, ...]],
) -> list[tuple[str, Atari, *tuple[object, ...]]]:
    """Test each game with all of its controls and observation settings."""
    return [
        (
            f"{game.__name__}_{stick}" + ("_raw" if raw else ""),
            game(continuous=continuous, raw=raw),
            *checks,
        )
        for game, *checks in cases
        for stick, continuous in (("discrete", False), ("continuous", True))
        for raw in ((False, True) if game.supports_raw else (False,))
    ]


class AtariHeuristicTest(parameterized.TestCase):
    """Check game outcomes and returns under each control scheme."""

    @parameterized.named_parameters(
        _players(
            # The paddle tests exercise keeping the second player's
            # history when the first slot retires.
            (Pong, 2, {(21, "win")}, 15000),
            (Breakout, 2, {(864, "empty_wall")}, 36000),
            # Default reset submits a blank answer to problem one.
            (BasicMath, 2, {(9, "game_over")}, 3500),
            # With seed 1590, FIRE is the first input after reset.
            # Also cover the forced miss / spare with a longer start.
            (
                HumanCannonball,
                1590,
                {(7, "hit_7_of_7"), (7, "hit_7_of_8")},
                5000,
            ),
            (Bowling, 1590, {(267, "game_over"), (257, "game_over")}, 6500),
        )
    )
    def test_full_score(
        self,
        policy: Atari,
        second: int,
        results: set[tuple[float, str]],
        frame_limit: int,
    ) -> None:
        """Reach each game's best attainable score and finish in time."""
        # The raw games have a single deterministic opening.
        runs = (
            policy.evaluate([0])
            if policy.raw
            else check_heuristic(policy, (0, second))
        )
        self.assertEqual(
            {(run.score, run.outcome) for run in runs}, results, runs
        )
        for run in runs:
            self.assertLessEqual(run.steps * policy.skip, frame_limit, run)

    @parameterized.named_parameters(
        _players(
            # Game, counter, transition, frame budget, minimum score.
            (Enduro, 45, (1, 2), 13312, 200),  # Pass 200 cars. See day 2.
            (Qbert, 57, (1, 2), 6000, 8000),  # Paint two pyramids.
            (MsPacman, 119, (154, 0), 6200, 2000),  # Start a new maze.
            (Seaquest, 60, (0, 1), 2400, 800),  # Unload six divers.
            (SpaceInvaders, 17, (0, 36), 3200, 630),  # See a fresh wave.
        )
    )
    def test_next_round(
        self,
        policy: Atari,
        ram: int,
        event: tuple[int, int],
        frames: int,
        score: int,
    ) -> None:
        """Finish the objective and still be playing at the time limit."""
        counts: list[int] = []

        def watch(info: InfoDict) -> None:
            v = int(info["ram"][0, ram])
            if not counts or v != counts[-1]:
                counts.append(v)

        episode = play_for(policy, frames, watch)
        self.assertIn(event, set(pairwise(counts)), episode)
        self.assertGreaterEqual(episode.score, score)
        self.assertEqual(episode.outcome, "time_limit", episode)

    @parameterized.named_parameters(_players((MontezumaRevenge,)))
    def test_pyramids(self, player: MontezumaRevenge) -> None:
        """Clear each distinct Montezuma's Revenge pyramid without dying."""
        clears = room = lives = 0

        def visit(info: InfoDict) -> None:
            nonlocal clears, room, lives
            previous, room = room, int(info["ram"][0, 3])
            # The level counter saturates after the second clear.
            # Count actual trips from the treasury back to the entrance.
            clears += previous == 15 and room == 1
            current = int(info["lives"][0])
            if current < lives:
                self.fail(f"Lost a life in room {room} after {clears} clears")
            lives = current

        episode = play_for(player, 15000, visit)
        self.assertEqual(clears, 3, episode)
        self.assertGreaterEqual(episode.score, 50000)
        self.assertEqual(episode.outcome, "time_limit")

    @parameterized.named_parameters(
        _players(
            # Game, second seed, how to read the result, result, ALE return.
            # DD holds the winner even while the four X's blink off.
            # ALE 0.12.1 computes reward from the blinking marks at E1.
            (TicTacToe3d, 32, itemgetter(0xDD - 128), 8, 1),
            (Surround, 2, itemgetter(119), 0x10, 10),  # First to ten.
            (Boxing, 2, itemgetter(18), 0xC0, 100),  # Knockout symbol.
            (Othello, 2, _white_discs, 64, 64),
            # With the latest opening, it's easy to repeat a position forever.
            (VideoCheckers, 1216, _white_checkers, 0, 1),
            (Freeway, 1590, itemgetter(103), 0x34, 34),  # BCD crossing count.
        )
    )
    def test_final_result(
        self,
        policy: Atari,
        second: int,
        read: Callable[[np.ndarray], int],
        final: int,
        score: int,
    ) -> None:
        """Check the game's own result at termination as well as its return."""
        results: list[int] = []

        def finish(info: InfoDict) -> None:
            done = info["terminated"].astype(bool)
            results.extend(map(read, info["ram"][done]))

        runs = check_heuristic(policy, (0, second), record_info=finish)
        self.assertEqual(results, [final] * 3)
        self.assertEqual([r.score for r in runs], [score, score], runs)


if __name__ == "__main__":
    absltest.main()
