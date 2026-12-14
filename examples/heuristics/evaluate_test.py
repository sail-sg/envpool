# Copyright 2021 Garena Online Private Limited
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

"""Short behavior checks for the frozen example policies."""

import unittest

from evaluate import evaluate


class HeuristicTest(unittest.TestCase):
    """Check the task outcomes using the installed EnvPool wheel."""

    def test_cartpole(self) -> None:
        """Balance the pole through the time limit."""
        for episode in evaluate("CartPole-v1", range(4)):
            self.assertEqual(episode.outcome, "balanced")
            self.assertEqual(episode.score, 500)

    def test_mountain_car(self) -> None:
        """Keep each car's score with its seed as other slots reach the summit."""
        seeds = [1, 3, 2, 0]
        runs = evaluate("MountainCar-v0", seeds)
        self.assertEqual([e.seed for e in runs], seeds)
        for episode in runs:
            self.assertEqual(episode.outcome, "summit")
            self.assertLess(episode.steps, 110)
            self.assertEqual(episode.score, -episode.steps)

    def test_lunar_lander(self) -> None:
        """Check touchdown location and return in both action modes."""
        for task in ("LunarLander-v3", "LunarLanderContinuous-v3"):
            with self.subTest(task=task):
                runs = evaluate(task, range(8))
                self.assertGreaterEqual(
                    sum(e.outcome == "on_pad" for e in runs), 7
                )
                self.assertGreater(sum(e.score for e in runs) / len(runs), 245)

    def test_humanoid(self) -> None:
        """Check forward motion as well as survival."""
        runs = evaluate("Humanoid-v5", range(8))
        self.assertGreaterEqual(sum(e.outcome == "finished" for e in runs), 6)
        self.assertGreater(sum(e.speed or 0 for e in runs) / len(runs), 3.5)


if __name__ == "__main__":
    unittest.main()
