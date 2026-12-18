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


"""Cut off the opponent's trail in Surround."""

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

_GRID = np.ix_(
    (np.arange(39, 198, 9) * 0.4).astype(int),
    (np.arange(2, 160, 4) * 0.525).astype(int),
)
_MOVES = (UP, RIGHT, DOWN, LEFT)
_DELTA = (-40, 1, 40, -1)


def _bits(mask: np.ndarray) -> int:
    return int.from_bytes(np.packbits(mask, bitorder="little"), "little")


def _neighbors(cells: int) -> int:
    # Both outer columns are walls.
    return (cells << 1) | (cells >> 1) | (cells << 40) | (cells >> 40)


def _divide(us: int, them: int, free: int) -> tuple[int, int]:
    """Give each square to the head that can reach it first."""
    free ^= us
    ours, theirs = us, them
    while us or them:
        them = _neighbors(them) & free
        free ^= them
        theirs |= them
        us = _neighbors(us) & free
        free ^= us
        ours |= us
    return ours, theirs


def _length(area: int, p: int, facing: int, hand: int) -> int:
    """Count how many squares we can visit by following one wall."""
    n = 0
    while True:
        area ^= 1 << p
        n += 1
        for turn in (hand, 0, -hand):
            d = (facing + turn) % 4
            q = p + _DELTA[d]
            if q >= 0 and area & (1 << q):
                p, facing = q, d
                break
        else:
            return n


class Surround(Atari):
    """Claim space that we can fill and leave little room for the opponent."""

    task = "Surround-v5"
    actions = (NOOP, *FOUR_WAY)

    def _reset(self) -> None:
        """Wait for the heads to appear."""
        self._previous = -1
        self._command = NOOP

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose a direction whenever we advance to a new square."""
        cells = obs[-1][_GRID].ravel()
        head = np.flatnonzero(cells == 179)
        moved = head[head != self._previous]
        if not moved.size:
            return self._command
        self._previous = int(moved[0])
        enemy, free = _bits(cells == 110), _bits(cells == 104)
        choices = []
        for d, delta in enumerate(_DELTA):
            p = self._previous + delta
            if p < 0 or not free & (front := 1 << p):
                continue
            ours, theirs = _divide(front, enemy, free)
            visit = max(_length(ours, p, d, hand) for hand in (1, -1))
            # Prioritize closing off their escape routes. Once the heads
            # are separated, their area is constant across our moves.
            value = visit - 16 * theirs.bit_count()
            safe = not (front & _neighbors(enemy))
            choices.append((safe, value, _MOVES[d]))
        if choices:
            self._command = max(choices)[-1]
        return self._command
