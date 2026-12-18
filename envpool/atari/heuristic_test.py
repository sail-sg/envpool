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


"""Play full games from reset through the last reward."""

from absl.testing import absltest, parameterized

import envpool.atari.registration  # noqa: F401
from envpool.atari.heuristic import (
    Atari,
    BasicMath,
    Bowling,
    Breakout,
    HumanCannonball,
    Pong,
)
from envpool.heuristic_test_utils import check_heuristic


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


if __name__ == "__main__":
    absltest.main()
