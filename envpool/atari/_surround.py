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

"""Stay clear of the other trail in Surround."""

import numpy as np

from envpool.atari._controller import FOUR_WAY, NOOP, Atari
from envpool.atari._paths import distances

# One cell spans 2.1 by 3.6 pixels in the resized image. Include the walls.
_GRID = np.ix_(
    ((np.arange(20) + 3.5) * 3.6).astype(int),
    ((np.arange(40) + 0.5) * 2.1).astype(int),
)


def _steer(board: np.ndarray) -> int:
    # On a crash the bright head can be on a wall.
    board = np.pad(board, 1)
    heads = np.argwhere(board == 179)
    if len(heads) != 1:
        return NOOP
    y, x = heads[0]
    space, enemy = board == 104, board == 110
    arrival = distances(space | enemy, enemy, diagonal=False).astype(int)
    reachable = arrival < 255
    moves = {}
    for spot, key in zip(
        ((y - 1, x), (y, x + 1), (y, x - 1), (y + 1, x)),
        FOUR_WAY,
        strict=True,
    ):
        if space[spot] and arrival[spot] > 1:
            goal = np.zeros_like(space)
            goal[spot] = True
            ours = distances(space, goal, diagonal=False)
            # Claim only cells we'll reach first, paying for this first step.
            claim = ours < arrival - 1
            lead = np.count_nonzero(claim) - 2 * np.count_nonzero(
                reachable & ~claim
            )
            # With twice their room to maneuver, start closing them in.
            moves[key] = min(lead, 0), -arrival[spot], lead
    return max(moves, key=moves.__getitem__, default=NOOP)


class Surround(Atari):
    """Steer for the cells we can reach before the other player."""

    task = "Surround-v5"
    actions = (NOOP, *FOUR_WAY)

    def _reset(self) -> None:
        self._previous = b""
        self._command = NOOP

    def move(self, obs: np.ndarray, step: int) -> int:
        """Resample only when the visible trails change."""
        board = obs[-1][_GRID]
        key = board.tobytes()
        if key != self._previous:
            self._previous = key
            self._command = _steer(board)
        return self._command
