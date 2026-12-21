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

"""Play board games through the on-screen cursor."""

from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    EIGHT_WAY,
    FIRE,
    NOOP,
    JoystickSequence,
    move_wrapped_cursor,
)

# The four planes are drawn in perspective. Each row begins five
# pixels to the right and ten below the previous one.
_Z, _Y, _X = np.indices((4, 4, 4)).reshape(3, -1)
_TOP = 16 + 46 * _Z + 10 * _Y
_LEFT = 55 + 8 * _X + 5 * _Y

# Sample just inside the right-hand stroke of an O.
_ROWS = np.rint((_TOP + 5.5) * 0.4 - 0.5).astype(int)
_CENTERS = (_LEFT + 8.5) * 0.525 - 0.5
_COLS = np.rint(_CENTERS).astype(int)


def _winning_lines() -> np.ndarray:
    # Choose opposite ends of a row, column, or diagonal.
    xyz = np.stack([_X, _Y, _Z], axis=1)
    opposite = ((xyz[:, None] - xyz) % 3 == 0).all(-1)
    first, last = np.nonzero(np.triu(opposite, 1))
    return first[:, None] + (last - first)[:, None] // 3 * np.arange(4)


_LINES = _winning_lines()


class TicTacToe3d(JoystickSequence):
    """Prefer squares that keep several winning lines open at once."""

    task = "TicTacToe3d-v5"
    actions = (NOOP, FIRE, *EIGHT_WAY)

    def _choose(self, ours: np.ndarray, theirs: np.ndarray) -> int:
        x = ours[_LINES].sum(1)
        o = theirs[_LINES].sum(1)
        eligible = ~(ours | theirs)
        value = np.zeros(64)
        finishes, forks = [], []
        for us, them in ((x, o), (o, x)):
            live = them == 0
            three = _LINES[(us == 3) & live]
            finishes.append(np.bincount(three.ravel(), minlength=64) > 0)
            pair = (us == 2) & live
            crossings = np.bincount(_LINES[pair].ravel(), minlength=64)
            forks.append(crossings >= 2)

            # Favor lines that cross another open pair at a square
            # that will still be empty after our move.
            links = (crossings[_LINES] - pair[:, None]) * eligible[_LINES]
            future = links.sum(1, keepdims=True) - links
            weight = 4**us * live
            points = weight[:, None] * (1 + 16 * future)
            value += np.bincount(_LINES.ravel(), points.ravel())

        # Win, block, fork or prevent a fork, in that order.
        for goal in (*finishes, *forks):
            if np.any(goal & eligible):
                eligible &= goal
        return int(np.where(eligible, value, -1.0).argmax())

    @staticmethod
    def shows_four_x(frame: np.ndarray) -> bool:
        """Look for a line of Xs in a native render.

        While a game is in progress one of them can be the cursor.
        To count a win, also check for game over and the point.
        """
        crosses = frame[_TOP + 5, _LEFT + 7, 0] > frame[_TOP + 5, 16, 0]
        return bool(crosses[_LINES].all(1).any())

    def play(self) -> Iterator[int]:
        """Read the opponent's turn, including marks that blink."""
        ours = np.zeros(64, bool)
        here = 0
        while True:
            tiles = np.zeros(64, bool)
            for _ in range(4):
                # The whole board disappears while the console computes.
                while np.ptp(self.obs[-1, 28]) < 24:
                    yield NOOP
                f = self.obs[-1].astype(np.int16)
                tiles |= f[_ROWS, _COLS] > f[_ROWS, 5] + 7
                yield NOOP
            tiles[here] = False
            theirs = tiles & ~ours
            if not ours.any() and theirs.sum() == 2:
                # Reset pressed FIRE before the computer's second turn.
                ours[0] = True
            if theirs.sum() != ours.sum() + 1:
                continue
            if ours[_LINES].all(1).any() or theirs[_LINES].all(1).any():
                yield from repeat(NOOP)
            there = self._choose(ours, theirs)
            yield from move_wrapped_cursor(here, there, 4, 16)
            ours[there] = True
            here = there
            yield FIRE
