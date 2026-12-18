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
from envpool.atari.heuristic import Atari, Breakout, Pong
from envpool.heuristic_test_utils import check_heuristic


class AtariHeuristicTest(parameterized.TestCase):
    """Check game outcomes and returns under each control scheme."""

    @parameterized.product(
        (
            dict(game=Pong, score=21, outcome="win", frame_limit=15000),
            dict(
                game=Breakout,
                score=864,
                outcome="empty_wall",
                frame_limit=36000,
            ),
        ),
        raw=(False, True),
        continuous=(False, True),
    )
    def test_full_score(
        self,
        game: type[Atari],
        score: int,
        outcome: str,
        frame_limit: int,
        raw: bool,
        continuous: bool,
    ) -> None:
        """Win every point or clear every brick."""
        policy = game(raw=raw, continuous=continuous)
        # Each raw game has one opening. The default starts exercise
        # keeping the second paddle's history when the first game ends.
        runs = policy.evaluate([0]) if raw else check_heuristic(policy, (0, 2))
        for run in runs:
            with self.subTest(seed=run.seed):
                self.assertEqual(run.score, score)
                self.assertEqual(run.outcome, outcome)
                self.assertLessEqual(run.steps * policy.skip, frame_limit)


if __name__ == "__main__":
    absltest.main()
