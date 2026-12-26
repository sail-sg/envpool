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
from functools import lru_cache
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


# A one-cell rim lets a line of discs end at the edge of the board.
_RAYS = (-11, -10, -9, -1, 1, 9, 10, 11)
_CORNERS = {11, 18, 81, 88}
_X = {22: 11, 27: 18, 72: 81, 77: 88}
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


def _turns(board: bytes, player: int) -> dict[bytes, int]:
    """Map each legal successor to the square played."""
    turns = {}
    opponent = _BLACK if player == _WHITE else _WHITE
    for i, color in enumerate(board):
        if color != _EMPTY:
            continue
        flips: list[int] = []
        for d in _RAYS:
            end = i + d
            while board[end] == opponent:
                end += d
            if board[end] == player:
                flips.extend(range(i + d, end, d))
        if flips:
            after = bytearray(board)
            for square in (i, *flips):
                after[square] = player
            turns[bytes(after)] = i
    return turns


def _cell(square: int) -> int:
    """Convert a square inside the rim to a cursor position from 0 to 63."""
    y, x = divmod(square - 11, 10)
    return y * 8 + x


def _priority(board: bytes, p: int) -> int:
    """Group Black's replies by the squares it prefers in our games."""
    if p in _CORNERS:
        return 0
    if p in _X:
        return 1 if board[_X[p]] == _WHITE else 4
    if p in (33, 36, 63, 66):
        return 1
    y, x = divmod(p, 10)
    if p in _EDGES or (3 <= y <= 6 and 3 <= x <= 6):
        return 2
    # A black disc on the adjacent edge makes the square attractive.
    backed = any(
        p + d in _EDGES and board[p + d] == _BLACK for d in (-10, -1, 1, 10)
    )
    return 1 if backed else 3


def _transpose(board: bytes) -> bytes:
    return np.frombuffer(board, np.uint8).reshape(10, 10).T.tobytes()


def _sweep(options: dict[bytes, int], budget: Iterator[int]) -> bytes | None:
    """Look for a line that fills the board with white."""
    for after in options:
        if next(budget, None) is None:
            break
        if _BLACK not in after:
            if _EMPTY not in after:
                return after
            continue
        replies = _turns(after, _BLACK)
        if replies:
            rank = {b: _priority(after, i) for b, i in replies.items()}
            best = min(rank.values())
            if best == 0:
                continue  # A black corner can never turn white.
            # Make Black's best replies lead to the same position.
            # Two tied moves can give us mirror images across the diagonal.
            likely = {
                max(b, _transpose(b)) for b, r in rank.items() if r == best
            }
            if len(likely) > 1:
                continue
            reply = likely.pop()
        else:
            reply = max(after, _transpose(after))  # Black must pass.
        if _sweep(_turns(reply, _WHITE), budget) is not None:
            return after
    return None


@lru_cache
def _place_white(board: bytes) -> tuple[bytes, int] | None:
    root = max(board, _transpose(board))
    options = _turns(root, _WHITE)
    if not options:
        return None

    # Sweeping is impossible if Black already owns a corner. In
    # unfamiliar positions even a fruitless search has to fit in a turn.
    possible = all(root[i] != _BLACK for i in _CORNERS)
    after = _sweep(options, iter(range(1024))) if possible else None
    if after is None:
        # Prefer taking a corner, then limiting Black's legal replies.
        after = min(
            options,
            key=lambda b: (options[b] not in _CORNERS, len(_turns(b, _BLACK))),
        )
    square = _cell(options[after])
    if root == board:
        return after, square
    y, x = divmod(square, 8)
    return _transpose(after), 8 * x + y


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
            if turn := _place_white(board):
                board, square = turn
                yield from move_wrapped_cursor(cursor, square, 8, 8)
                yield FIRE
                cursor = square

            replies = _turns(board, _BLACK)
            if replies:
                while (seen := self._read(self.obs)) not in replies:
                    yield FIRE
                cursor, board = _cell(replies[seen]), seen
            else:
                while self._read(self.obs) != board:
                    yield FIRE
                # After the last flip the game still ignores the stick
                # for a short time when Black passes.
                yield from repeat(NOOP, 12)
