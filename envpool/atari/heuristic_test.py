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


class AtariHeuristicTest(parameterized.TestCase):
    """Check game outcomes and returns under each control scheme."""

    @parameterized.product(
        tuple(
            dict(
                game=game,
                second=second,
                results=results,
                frame_limit=limit,
                raw=raw,
            )
            for game, second, results, limit in (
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
            for raw in ((False, True) if game.supports_raw else (False,))
        ),
        continuous=(False, True),
    )
    def test_full_score(
        self,
        game: type[Atari],
        second: int,
        results: set[tuple[float, str]],
        frame_limit: int,
        raw: bool,
        continuous: bool,
    ) -> None:
        """Reach each game's best attainable score and finish in time."""
        policy = game(raw=raw, continuous=continuous)
        # The raw games have a single deterministic opening.
        runs = (
            policy.evaluate([0])
            if raw
            else check_heuristic(policy, (0, second))
        )
        self.assertEqual(
            {(run.score, run.outcome) for run in runs}, results, runs
        )
        for run in runs:
            self.assertLessEqual(run.steps * policy.skip, frame_limit, run)

    @parameterized.product(
        (
            # Pass all 200 cars and see day two.
            dict(game=Enduro, ram=45, event=(1, 2), frames=13312, score=200),
            # Survive the change of board and collect two round bonuses.
            dict(game=Qbert, ram=57, event=(1, 2), frames=6000, score=8000),
            # Eat the last dot and start a new maze.
            dict(
                game=MsPacman, ram=119, event=(154, 0), frames=6200, score=2000
            ),
            # Return six divers. This counter advances after they unload.
            dict(game=Seaquest, ram=60, event=(0, 1), frames=2400, score=800),
            # Shoot the last alien and see a fresh formation.
            dict(
                game=SpaceInvaders,
                ram=17,
                event=(0, 36),
                frames=3200,
                score=630,
            ),
        ),
        continuous=(False, True),
        raw=(False, True),
    )
    def test_next_round(
        self,
        game: type[Atari],
        ram: int,
        event: tuple[int, int],
        frames: int,
        score: int,
        continuous: bool,
        raw: bool,
    ) -> None:
        """Finish the objective and still be playing at the time limit."""
        counts: list[int] = []

        def watch(info: InfoDict) -> None:
            v = int(info["ram"][0, ram])
            if not counts or v != counts[-1]:
                counts.append(v)

        episode = play_for(game(raw=raw, continuous=continuous), frames, watch)
        self.assertIn(event, set(pairwise(counts)), episode)
        self.assertGreaterEqual(episode.score, score)
        self.assertEqual(episode.outcome, "time_limit", episode)

    @parameterized.product(continuous=(False, True), raw=(False, True))
    def test_pyramids(self, continuous: bool, raw: bool) -> None:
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

        player = MontezumaRevenge(raw=raw, continuous=continuous)
        episode = play_for(player, 15000, visit)
        self.assertEqual(clears, 3, episode)
        self.assertGreaterEqual(episode.score, 50000)
        self.assertEqual(episode.outcome, "time_limit")

    @parameterized.product(
        (
            # DD holds the winner even while the four X's blink off.
            # ALE 0.12.1 computes reward from the blinking marks at E1.
            dict(game=TicTacToe3d, second=32, ram=0xDD - 128, final=8, score=1),
            # First to ten. The return is the difference in points.
            dict(game=Surround, second=2, ram=119, final=0x10, score=10),
            # The score display switches to a knockout symbol at 100.
            dict(game=Boxing, second=2, ram=18, final=0xC0, score=100),
            # All 64 stones are white.
            dict(game=Othello, second=2, ram=78, final=0x64, score=64),
            # The crossing count is displayed in binary-coded decimal.
            dict(game=Freeway, second=1590, ram=103, final=0x34, score=34),
        ),
        continuous=(False, True),
    )
    def test_final_result(
        self,
        game: type[Atari],
        second: int,
        ram: int,
        final: int,
        score: int,
        continuous: bool,
    ) -> None:
        """Check the game's own result at termination as well as its return."""
        results = []

        def finish(info: InfoDict) -> None:
            done = info["terminated"].astype(bool)
            results.extend(info["ram"][done, ram])

        runs = check_heuristic(
            game(continuous=continuous), (0, second), record_info=finish
        )
        self.assertEqual(results, [final] * 3)
        self.assertEqual([r.score for r in runs], [score, score], runs)


if __name__ == "__main__":
    absltest.main()
