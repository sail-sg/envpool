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

"""Optimal policies for the default Toy Text games."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from envpool.heuristic import Heuristic


class Catch(Heuristic):
    """Intercept the ball at the bottom of the board."""

    task = "Catch-v0"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Move one column toward the ball until the paddle is underneath it."""
        ball = obs[:, step].argmax(1)
        paddle = obs[:, -1].argmax(1)
        return 1 + np.sign(ball - paddle)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "caught" if terminated and reward == 1 else "missed"


class FrozenLake(Heuristic):
    """Maximize the probability of reaching the goal before timeout."""

    task = "FrozenLake-v1"
    size, horizon = 4, 100
    holes: tuple[int, ...] = (5, 7, 11, 12)

    @cached_property
    def _actions(self) -> np.ndarray:
        # A command samples three equiprobable directions. Exclude the worst
        # neighbor by aiming in the opposite direction. Edges reflect in place.
        value = np.zeros((self.size, self.size))
        value[-1, -1] = 1
        actions = np.empty((self.horizon, value.size), dtype=np.int32)
        for t in reversed(range(self.horizon)):
            v = np.pad(value, 1, mode="edge")
            neighbors = np.stack((
                v[1:-1, :-2],
                v[2:, 1:-1],
                v[1:-1, 2:],
                v[:-2, 1:-1],
            ))
            actions[t] = (neighbors.argmin(0).ravel() + 2) % 4
            value = (neighbors.sum(0) - neighbors.min(0)) / 3
            value.flat[list(self.holes)] = 0
            value[-1, -1] = 1
        return actions

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Use the default board and the time left in the episode."""
        return self._actions[step, obs]

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if not terminated:
            return "timeout"
        return "goal" if obs == self.size**2 - 1 else "hole"


class FrozenLake8x8(FrozenLake):
    """Solve the larger lake with the same finite-horizon recursion."""

    task = "FrozenLake8x8-v1"
    size, horizon = 8, 200
    holes = (19, 29, 35, 41, 42, 46, 49, 52, 54, 59)


class Taxi(Heuristic):
    """Take the shortest route to the passenger and then the destination."""

    task = "Taxi-v4"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Cross blocked columns via the open middle row."""
        row, col = np.divmod(obs // 20, 5)
        passenger = obs // 4 % 5
        carrying = passenger == 4
        stop = np.where(carrying, obs % 4, passenger)
        target_row = 4 * (stop >= 2)
        target_col = np.array([0, 4, 0, 3])[stop]
        horizontal = np.where(col < target_col, 2, 3)
        # On the default map, index each wall by the column to its left.
        edge = col - (col > target_col)
        wall = ((row < 2) & (edge == 1)) | (
            (row > 2) & ((edge == 0) | (edge == 2))
        )
        cross = np.where(wall, row > 2, horizontal)
        vertical = np.where(row == target_row, 4 + carrying, row > target_row)
        return np.where(col == target_col, vertical, cross)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "delivered" if terminated and reward == 20 else "timeout"


class NChain(Heuristic):
    """Seek the repeatable reward at the far end of the chain."""

    task = "NChain-v0"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Take the small reward when too little time remains for the large one."""
        left = 1000 - step
        # With five steps left at the start, reaching the large reward
        # requires five consecutive successes. Taking two still pays more.
        return ((obs + left <= 4) | ((left == 5) & (obs == 0))).astype(int)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "terminated" if terminated else "horizon"


@dataclass(frozen=True)
class CliffWalking(Heuristic):
    """Take the shortest path across the row above the cliff."""

    task: str = "CliffWalking-v1"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Climb out of the start, walk right, then descend at the far edge."""
        return np.where(obs == 36, 0, np.where(obs % 12 == 11, 2, 1))

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "goal" if terminated and obs == 47 else "timeout"


@dataclass(frozen=True)
class CliffWalkingSlippery(CliffWalking):
    """Minimize expected travel time while excluding slips into the cliff."""

    task: str = "CliffWalkingSlippery-v1"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Slide up the left edge, cross high and slide down the right edge."""
        row, col = np.divmod(obs, 12)
        up = (col == 0) | ((row == 2) & (col < 11))
        return np.where(obs == 36, 3, np.where(up, 0, 1))


class Blackjack(Heuristic):
    """Use infinite-deck, hit-or-stand basic strategy against a standing dealer."""

    task = "Blackjack-v1"

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Stand at the threshold for the dealer upcard and usable-ace flag."""
        total, dealer, soft = obs.T
        hard_min = np.where(
            (2 <= dealer) & (dealer <= 6), 12 + (dealer < 4), 17
        )
        soft_min = 18 + ((dealer == 1) | (dealer >= 9))
        return (total < np.where(soft, soft_min, hard_min)).astype(int)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if not terminated:
            return "timeout"
        if obs[0] > 21:
            return "bust"
        return "won" if reward > 0 else "lost" if reward < 0 else "draw"
