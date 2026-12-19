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


"""Box the opponent into a corner in Surround."""

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FOUR_WAY,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    Atari,
)

# Sample each playable square, 4 × 9 native pixels.
_GRID = np.ix_(
    (np.arange(39, 198, 9) * 0.4).astype(int),
    (np.arange(6, 156, 4) * 0.525).astype(int),
)
_EXITS = {40: DOWN, 1: RIGHT, -40: UP, -1: LEFT}


class Surround(Atari):
    """Draw a line from wall to wall and outlast the other player."""

    task = "Surround-v5"
    actions = (NOOP, *FOUR_WAY)

    def _reset(self) -> None:
        """Leave a border around the playable squares for the walls."""
        self._board = np.zeros((20, 40), dtype=np.uint8)
        self._sealed = False
        self._previous = -1
        self._command = LEFT

    def _steer(self, us: int, enemy: int, free: np.ndarray) -> int:
        y, x = divmod(us, 40)
        if y == 10 and 26 < x <= 30:
            # We'll never visit the opening squares again in this round.
            self._sealed = False
            return LEFT
        if self._sealed:
            # Fill our side. Prefer squares with few ways back out.
            options = (d for d in _EXITS if free[us + d])
            move = min(
                options,
                key=lambda d: sum(bool(free[us + d + i]) for i in _EXITS),
                default=0,
            )
            return _EXITS.get(move, NOOP)

        if x == 26:
            return UP if y > 1 else LEFT  # Anchor to the top wall.
        if y == 18 or x == 1:
            self._sealed = True
            return RIGHT if y == 18 else DOWN

        # Run a fence to the bottom. Bend it left to take more space
        # whenever we can still reach its end strictly before the opponent.
        # That also puts us first at every square along the way.
        ey, ex = divmod(enemy, 40)
        ours = 1 + 18 - y
        theirs = abs(ex - (x - 1)) + 18 - ey
        clear = free[us - 1 : -40 : 40].all()
        return LEFT if ours < theirs and clear else DOWN

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose a direction at each square once the heads are visible."""
        self._board[1:-1, 1:-1] = obs[-1][_GRID]
        cells = self._board.ravel()
        us = np.flatnonzero(cells == 179)
        if us.size == 1 and (head := int(us[0])) != self._previous:
            enemy = np.flatnonzero(cells == 110)
            if enemy.size == 1:
                self._command = self._steer(head, int(enemy[0]), cells == 104)
                self._previous = head
        return self._command
