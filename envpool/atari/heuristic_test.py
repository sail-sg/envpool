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

import numpy as np
from absl.testing import absltest, parameterized

import envpool.atari.registration  # noqa: F401
from envpool.atari._vision import read_display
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
    LostLuggage,
    MiniatureGolf,
    MontezumaRevenge,
    MsPacman,
    Othello,
    Pong,
    Qbert,
    Seaquest,
    Skiing,
    SpaceInvaders,
    SpaceWar,
    Surround,
    Tetris,
    TicTacToe3d,
    VideoCheckers,
    VideoChess,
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


def _ink(frame: np.ndarray) -> np.ndarray:
    # Column 72 is between the scores in Boxing, Surround and Freeway.
    # The colors can change when the game ends.
    return np.any(frame != frame[:, 72:73], axis=2)


def _ten_to_zero(first: np.ndarray, last: np.ndarray) -> bool:
    # Both units still show the zeros from reset. A vertical stroke
    # has appeared in the winner's tens column.
    want = _ink(first)[6:21]
    want[:, 104:108] = True
    return np.array_equal(want, _ink(last)[6:21])


def _boxing_result(first: np.ndarray, last: np.ndarray) -> tuple[str, str]:
    def read(frame: np.ndarray) -> str:
        return read_display(
            _ink(frame), 5, 37, 46, extra={"63666c786c666300": "K"}
        )

    return read(first), read(last)


def _crossings(first: np.ndarray, last: np.ndarray) -> int:
    return int(read_display(_ink(last), 5, 40, 48)) - int(
        read_display(_ink(first), 5, 40, 48)
    )


def _won_space_war(first: np.ndarray, last: np.ndarray) -> bool:
    # Sample one pixel per stroke. On the right we should still
    # see the zero from reset. On the left, a 7.
    points = last[30:40:2, 32:44:4, 1] > 100
    seven = np.array([[1, 1, 1]] + [[0, 0, 1]] * 4)
    enemy = np.s_[30:40, 112:124]
    return np.array_equal(points, seven) and np.array_equal(
        first[enemy], last[enemy]
    )


def _unloaded(first: np.ndarray, last: np.ndarray) -> tuple[str, int]:
    """Read the airport's score and remaining suitcases."""
    ink = np.all(last == first[177, 30], axis=-1)
    score = read_display(
        ink,
        186,
        *range(88, 129, 8),
        extra={"78fc0c18180cfc78": "3", "78fcccccccccfc78": "0"},
    )
    return score.strip(), int(ink[177, 30:77:8].sum())


def _ten_strokes(first: np.ndarray, last: np.ndarray) -> bool:
    ink = np.all(last == first[9, 40], axis=-1)
    display = ink[9:19:2, 16:44:4]
    cap, sides = [0, 0, 1, 0, 1, 1, 1], [0, 0, 1, 0, 1, 0, 1]
    return np.array_equal(display, [cap, sides, sides, sides, cap])


# Qe6 is protected by the knight on c7. The cursor occupies
# the queen's previous square (x).
_RANKS = (
    ".r.q.bnr p.N..kpp p...Q... ........ ....x... P....... .PP..PPP R.B.K.NR"
)
_MATE = np.array(list(_RANKS.replace(" ", ""))) != "."


def _checkmate(obs: np.ndarray) -> bool:
    return np.array_equal(VideoChess.occupied(obs), _MATE)


def _four_rows(obs: np.ndarray) -> bool:
    columns = Tetris.well(obs).sum(axis=-2)
    lost = columns[:-1] - columns[-1]
    # The next piece at spawn can hide some of the change.
    return bool((lost >= 4).sum(axis=-1).max() >= 7)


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

    @parameterized.named_parameters(_players((Skiing,)))
    def test_slalom(self, player: Skiing) -> None:
        """Time the whole descent, including the part skied during reset."""

        def judge(run: Episode, first: np.ndarray, last: np.ndarray) -> None:
            gates, start = player.read_result(first)
            missed, finish = player.read_result(last)
            self.assertEqual(
                (gates, missed, run.outcome), (20, 0, "all_gates"), str(run)
            )
            self.assertLessEqual(run.steps, 492, str(run))
            # If we caught the first pole in time to turn entirely
            # during acceleration, require the faster finish.
            self.assertLessEqual(
                finish, 3270 if start <= 30 else 3272, str(run)
            )
            # In the first half second the clock prints 0, 2, 3, 5,
            # 7, 8, ... ALE has already charged the next tick.
            already_paid = start + (1 if start % 5 == 2 else 2)
            self.assertEqual(run.score, already_paid - finish, str(run))

        check_heuristic(
            player, (31, 1590), repeat_reset=True, check_render=judge
        )

    @parameterized.named_parameters(_players((Enduro,)))
    def test_enduro(self, player: Enduro) -> None:
        """Earn the first day's flags. In the long race, earn the trophy."""
        full = not (player.raw or player.continuous)
        settings = dict(player.env_options, render_mode="rgb_array")
        if not full:
            settings["max_episode_steps"] = 11200 // player.skip
        with closing(make_gymnasium(player.task, seed=0, **settings)) as race:
            (run,) = rollout(player, [0], race.reset(), race.step)
            photo = race.render()
            assert photo is not None
        self.assertEqual(run.outcome, "time_limit")
        # Once the quota is met, flags replace the counter for the
        # rest of the day. We can read them even as they flutter.
        icons = (72,) if full else (72, 80, 88, 96)
        dashboard = read_display(
            photo[0, :, :, 0] == 0,
            180,
            56,
            *icons,
            extra={
                "1838181818183c00": "1",
                "7d7d7d7e38103800": " trophy",
                "f7c7878787b7f7f7": "F",
                "f7f1f0f0f0f6f7f7": "F",
            },
        )
        if full:
            # The car counter can lag a last-frame pass by one frame.
            self.assertEqual(dashboard, "9 trophy")
            self.assertGreaterEqual(run.score, 2300)
        else:
            self.assertEqual(dashboard, "1FFFF")
            self.assertEqual(run.score, 200)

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

    @parameterized.named_parameters(
        _players(
            (VideoChess, _checkmate, 1), (Tetris, _four_rows, (51, 62), 600)
        )
    )
    def test_milestone(
        self,
        player: Atari,
        visible: Callable[[np.ndarray], bool],
        score: int | tuple[int, int],
        steps: int | None = None,
    ) -> None:
        """Catch the event on screen in each scored game."""
        pending = {0, 1, 2}

        def watch(step: GymnasiumStepReturn) -> None:
            obs, *_, info = step
            for frame, slot in zip(obs, info["env_id"], strict=True):
                if slot in pending and visible(frame):
                    pending.remove(slot)

        runs = check_heuristic(
            player,
            2,
            max_episode_steps=steps,
            record_step=watch,
            repeat_reset=True,
        )
        self.assertFalse(pending, visible.__name__)
        target = score[player.continuous] if isinstance(score, tuple) else score
        for run in runs:
            if steps is None:
                self.assertEqual(
                    (run.score, run.outcome), (target, "game_over")
                )
            else:
                self.assertGreaterEqual(run.score, target, run)
                self.assertEqual(run.outcome, "time_limit", run)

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
            # Game, second seed, return, expected finish. For some games
            # we can read this directly from the final observation. For
            # others (e.g., the K in KO) use the native render.
            (
                TicTacToe3d,
                32,
                1,
                True,
                lambda _, last: TicTacToe3d.shows_four_x(last),
            ),
            (Surround, 2, 10, True, _ten_to_zero),
            (Boxing, 2, 100, (" 0", "K0"), _boxing_result),
            (Freeway, 1590, 34, 34, _crossings),
            (Othello, 2, 64, "all_white"),
            (VideoCheckers, 1216, 1, "captured_all"),
            # After the last missile, all that remains is to let the
            # ten-minute match clock run out.
            (SpaceWar, 2, 7, True, _won_space_war, 270),
            # Three flights. Collect 25 bags each at 3, 4 and 5
            # points and keep all the spares.
            (LostLuggage, 2, 300, ("300", 3), _unloaded, 975),
            (MiniatureGolf, 2, 26, True, _ten_strokes),
        )
    )
    def test_final_result(
        self,
        policy: Atari,
        second: int,
        score: int,
        expected: object,
        read: Callable[[np.ndarray, np.ndarray], object] | None = None,
        steps: int | None = None,
    ) -> None:
        """Check the game's own result as well as its return."""

        def judge(run: Episode, first: np.ndarray, last: np.ndarray) -> None:
            assert read is not None
            self.assertEqual(read(first, last), expected, str(run))

        runs = check_heuristic(
            policy,
            (31, second),
            repeat_reset=True,
            check_render=judge if read else None,
            max_episode_steps=steps,
        )
        outcome = "game_over" if steps is None else "time_limit"
        for run in runs:
            self.assertEqual(run.score, score, str(run))
            self.assertEqual(
                run.outcome, outcome if read else expected, str(run)
            )


if __name__ == "__main__":
    absltest.main()
