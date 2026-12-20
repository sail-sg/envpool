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


"""Limit the computer's replies in Othello."""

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

_EMPTY, _WHITE, _BLACK, _RIM = range(4)
_COLORS = (0, 1, -1, 0)

# A one-cell rim lets a line of discs end at the edge of the board.
_RAYS = (-11, -10, -9, -1, 1, 9, 10, 11)
_CORNERS = {11, 18, 81, 88}
_EDGES = {
    10 * y + x
    for y in range(1, 9)
    for x in range(1, 9)
    if x in (1, 8) or y in (1, 8)
}
_CENTERS = np.ix_(
    ((27 + 22 * np.arange(8)) * 0.4).astype(int),
    ((23 + 16 * np.arange(8)) * 0.525).astype(int),
)


def _moves(board: bytes, player: int) -> dict[int, list[int]]:
    """List destinations in reading order with the discs they would turn."""
    captures: dict[int, list[int]] = {}
    opponent = _BLACK if player == _WHITE else _WHITE
    for i, color in enumerate(board):
        if color != _EMPTY:
            continue
        for d in _RAYS:
            first = p = i + d
            while board[p] == opponent:
                p += d
            if p != first and board[p] == player:
                captures.setdefault(i, []).extend(range(first, p, d))
    return captures


def _turns(board: bytes, player: int) -> dict[bytes, int]:
    """Return the possible board positions and final cursor locations."""
    turns = {}
    for p, captures in _moves(board, player).items():
        result = bytearray(board)
        for square in (p, *captures):
            result[square] = player
        y, x = divmod(p - 11, 10)
        turns[bytes(result)] = 8 * y + x
    return turns


def _value(board: bytes) -> int:
    """Restrict Black's options, especially corners.

    A disc next to an empty square can offer Black an easy capture.
    Also mildly prefer leaving edge discs black to turn later.
    """
    white = _moves(board, _WHITE)
    black = _moves(board, _BLACK)
    exposed = {
        i + d for i, color in enumerate(board) if color == _EMPTY for d in _RAYS
    }
    return (
        2 * len(white)
        - 8 * len(black)
        - 14 * len(black.keys() & _CORNERS)
        - 4 * sum(_COLORS[board[i]] for i in exposed)
        - sum(_COLORS[board[i]] for i in _EDGES)
    )


class Othello(JoystickSequence):
    """Select White's move after watching the computer flip its discs."""

    task = "Othello-v5"
    actions = (NOOP, FIRE, *EIGHT_WAY)

    @staticmethod
    def _read(obs: np.ndarray) -> bytes:
        # Empty squares have the background color. Black also paints
        # the grid. Use both swatches from the same image as the discs
        # since the colors cycle once the board is full.
        frame = obs[-1]
        tiles = frame[_CENTERS]
        board = np.full((10, 10), _RIM, np.uint8)
        board[1:-1, 1:-1] = np.where(
            tiles == frame[10, 7], _BLACK, _WHITE * (tiles != frame[0, 0])
        )
        return board.tobytes()

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if terminated:
            board = self._read(obs)
            if board.count(_WHITE) == 64:
                return "all_white"
        return super()._outcome(obs, reward, terminated)

    def play(self) -> Iterator[int]:
        """Follow the shared cursor from each player's last move."""
        yield FIRE  # Hide the cursor in the bottom right.
        cursor = 63
        board = self._read(self.obs)
        while True:
            options = _turns(board, _WHITE)
            if options:
                board = max(options, key=_value)
                square = options[board]
                yield from move_wrapped_cursor(cursor, square, 8, 8)
                yield FIRE
                cursor = square

            replies = _turns(board, _BLACK)
            if replies:
                while (seen := self._read(self.obs)) not in replies:
                    yield FIRE
                cursor, board = replies[seen], seen
            else:
                while self._read(self.obs) != board:
                    yield FIRE
                # It takes one frame per square to determine a pass.
                yield from repeat(NOOP, 17)
