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
from operator import itemgetter

import numpy as np
from absl.testing import absltest, parameterized

import envpool.atari.registration  # noqa: F401
from envpool.atari.heuristic import (
    Adventure,
    Atari,
    BasicMath,
    Bowling,
    Boxing,
    Breakout,
    Enduro,
    FlagCapture,
    Freeway,
    Hangman,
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
    VideoCube,
    WordZapper,
)
from envpool.heuristic import Episode, rollout
from envpool.heuristic_test_utils import check_heuristic
from envpool.python.protocol import GymnasiumStepReturn, InfoDict
from envpool.registration import make_gymnasium


def play_for(
    policy: Atari,
    frames: int,
    observe: Callable[[InfoDict], None],
    *,
    seed: int = 0,
    games: int = 1,
) -> list[Episode]:
    """Play on one console and observe every reset and step."""
    options = dict(policy.env_options, max_episode_steps=frames // policy.skip)
    runs = []
    with closing(make_gymnasium(policy.task, seed=seed, **options)) as env:

        def step(action: np.ndarray, ids: np.ndarray) -> GymnasiumStepReturn:
            transition = env.step(action, ids)
            observe(transition[-1])
            return transition

        for _ in range(games):
            initial = env.reset()
            observe(initial[1])
            runs.extend(rollout(policy, [seed], initial, step))
    return runs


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
            (Adventure, 2, {(1, "chalice_home")}, 2000),
            (FlagCapture, 8, {(35, "game_over")}, 4648),
            (VideoCube, 2, {(6, "solved_in_158")}, 4500),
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
    def test_scored_game(
        self,
        policy: Atari,
        second: int,
        results: set[tuple[float, str]],
        frame_limit: int,
    ) -> None:
        """Finish the game and collect the expected return."""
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
            (Qbert, 57, (1, 2), 6000, 8000),  # Paint two pyramids.
            (MsPacman, 119, (154, 0), 6200, 2000),  # Start a new maze.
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
        current: int | None = None
        completed = False

        def watch(info: InfoDict) -> None:
            nonlocal current, completed
            previous, current = current, int(info["ram"][0, ram])
            if (previous, current) == event:
                completed = True

        (episode,) = play_for(policy, frames, watch)
        self.assertTrue(completed, episode)
        self.assertGreaterEqual(episode.score, score)
        self.assertEqual(episode.outcome, "time_limit", episode)

    @parameterized.named_parameters(_players((Seaquest,)))
    def test_rescue(self, player: Seaquest) -> None:
        """Unload a full crew and score again at sea without losing a life."""
        if player.raw:
            frames, fare, score = 1600, 50, 800
        elif player.continuous:
            frames, fare, score = 2200, 50, 800
        else:
            frames, fare, score = 7200, 150, 5000  # Third full crew.

        # Each diver who disembarks pays 50 points on the first load,
        # then 100 on the second, 150 on the third, etc.
        crew = lives = 0
        back_at_sea = False

        def watch(info: InfoDict) -> None:
            nonlocal crew, lives, back_at_sea
            remaining = int(info["lives"][0])
            if remaining < lives:
                crew = 0
            lives = remaining
            if award := info["reward"][0]:
                back_at_sea |= crew >= 6
                crew = crew + 1 if award == fare else 0

        (episode,) = play_for(player, frames, watch)
        self.assertTrue(back_at_sea, episode)
        self.assertGreaterEqual(episode.score, score, episode)
        self.assertEqual(episode.outcome, "time_limit", episode)

    @parameterized.named_parameters(_players((Enduro,)))
    def test_clear_lane(self, player: Enduro) -> None:
        """Make the passing quota without a skid, then score to the limit."""
        # Drive to the last frame once to cover the photo finish. In the
        # other modes check the quota by halfway through the first day.
        full = not player.raw and not player.continuous
        target = 200
        day = 0

        def watch(info: InfoDict) -> None:
            nonlocal target, day
            ram = info["ram"][0]
            if full and not day:
                startup = 255 - int(ram[48])
                target = 2414 + (startup >= 7) + (startup >= 14)
            day = int(ram[45])
            self.assertEqual(ram[35], 0)  # Car or shoulder contact.

        frames = 108000 if full else 6656
        (run,) = play_for(player, frames, watch)
        self.assertEqual(day, 9 if full else 1, run)
        self.assertEqual(run.score, target, run)
        self.assertEqual(run.steps, frames // player.skip, run)
        self.assertEqual(run.outcome, "time_limit", run)

    @parameterized.named_parameters(_players((SpaceInvaders,)))
    def test_victory_shot(self, player: SpaceInvaders) -> None:
        """Hit the saucer after clearing the first wave without shields."""
        aliens = waves = 0
        bonus = False

        def watch(info: InfoDict) -> None:
            nonlocal aliens, waves, bonus
            previous, aliens = aliens, int(info["ram"][0, 17])
            if previous and not aliens:
                waves += 1
            if (
                waves == 4
                and previous == aliens == 0
                and info["reward"][0] == 200
            ):
                bonus = True
            self.assertEqual(info["lives"][0], 3)

        # Wave 2 used to end in an invasion on this opening.
        (run,) = play_for(player, 6260, watch, seed=80)
        self.assertTrue(bonus, run)
        self.assertEqual(run.outcome, "time_limit", run)
        self.assertGreaterEqual(run.score, 4 * 630 + 200)

    @parameterized.named_parameters(_players((Hangman,)))
    def test_new_words(self, player: Hangman) -> None:
        """Solve different puzzles. A fresh pool always gets the same word."""
        lengths = set()

        def finish(info: InfoDict) -> None:
            if info["terminated"][0]:
                ram = info["ram"][0]
                # Six revealed cells, including trailing spaces (letter 26).
                self.assertEqual(ram[0xFD - 128], 0b111111)
                letters = ram[0xF3 - 128 : 0xF9 - 128]
                lengths.add(int(np.count_nonzero(letters != 26)))

        for run in play_for(player, 2000, finish, seed=5, games=3):
            self.assertEqual((run.score, run.outcome), (1, "game_over"), run)
        self.assertEqual(lengths, {4, 5, 6})

    @parameterized.named_parameters(_players((WordZapper,)))
    def test_spell(self, player: WordZapper) -> None:
        """Spell each word shown at the start of its round."""
        solved: list[bytes] = []
        prompts: dict[int, bytes] = {}

        def watch(info: InfoDict) -> None:
            tiles = bytes(info["ram"][0, 28:34]).rstrip(b"/")
            if info["reward"][0]:
                solved.append(tiles)
            elif tiles.isalpha():
                prompts.setdefault(len(tiles), tiles)

        # This opening deals RANDOM, exercising both D and O.
        (run,) = play_for(player, 6000, watch, seed=957)
        self.assertEqual(solved, [prompts.get(n) for n in (4, 5, 6)], run)
        self.assertEqual((run.score, run.outcome), (3, "game_over"), run)

    @parameterized.named_parameters(_players((MontezumaRevenge,)))
    def test_pyramids(self, player: MontezumaRevenge) -> None:
        """Earn back the lives spent on shortcuts and collect the side prizes."""
        room = lives = initial_lives = points = 0
        clears: list[int] = []
        falls: set[int] = set()

        def visit(info: InfoDict) -> None:
            nonlocal room, lives, points, initial_lives
            ram = info["ram"][0]
            previous, room = room, int(ram[3])
            if previous != 15:
                points += int(info["reward"][0])
            elif room == 1:
                # That's a real clear. The game's level counter stops at 2.
                clears.append(points)
                points = 0
            current = int(info["lives"][0])
            if not initial_lives:
                initial_lives = current
            if current < lives:
                # Budget one fall per pyramid, with the entrance key in hand.
                self.assertEqual((room, ram[65], lives - current), (1, 2, 1))
                self.assertNotIn(len(clears), falls)
                falls.add(len(clears))
            lives = current

        (episode,) = play_for(player, 14400, visit)
        # Check the route separately from the variable treasury haul.
        doors = 3 * (100 + 300)  # Three keys and three doors.
        sword = 100 + 3000  # Pick it up and use it to kill a guard.
        amulet, jewel = 200, 1000
        self.assertEqual(
            clears,
            [
                doors + sword + 3 * jewel + amulet,  # Three jewels in the dark.
                doors + jewel + amulet,
                doors + sword,
            ],
            episode,
        )
        self.assertGreaterEqual(lives, initial_lives)
        self.assertGreaterEqual(episode.score, 62000)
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

        # Play a fresh console and a reused one. In Surround, resetting
        # twice puts the light cycle on a different course.
        runs = check_heuristic(
            policy, (31, second), record_info=finish, repeat_reset=True
        )
        self.assertEqual(results, [final] * 3)
        self.assertEqual([r.score for r in runs], [score, score], runs)


if __name__ == "__main__":
    absltest.main()
