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


"""Advance men and pursue opposing pieces in Video Checkers."""

from collections.abc import Iterator
from functools import lru_cache
from itertools import pairwise, repeat
from math import inf

import numpy as np

from envpool.atari._controller import (
    DL,
    DR,
    FIRE,
    UL,
    UR,
    JoystickSequence,
    direction,
)

_BLACK, _KING, _WHITE, _CROWN, _RIM, _CURSOR = range(1, 7)
_START = 63
_THEM = frozenset((_WHITE, _CROWN))
_US = frozenset((_BLACK, _KING))
_UP, _DOWN = (-11, -9), (9, 11)
_STEPS = ((), _UP, _UP + _DOWN, _DOWN, _UP + _DOWN)

_ROWS, _COLS = np.nonzero(np.indices((8, 8)).sum(0) % 2)
_DARK = 11 + 10 * _ROWS + _COLS
_Y = np.rint((28.5 + 22 * _ROWS) * 0.4 - 0.5).astype(int)
_X = np.rint((32.5 + 16 * _COLS) * 0.525 - 0.5).astype(int)
_TILES = (
    _Y[:, None, None] + np.arange(-3, 4)[:, None],
    _X[:, None, None] + np.arange(-2, 3),
)
_SHAPES = np.array([0, _CURSOR, _RIM, _KING, _BLACK, _CROWN, _WHITE])
_Path = tuple[int, ...]


def _land(board: bytes, i: int, step: int, captured: int = 0) -> bytes:
    result = bytearray(board)
    piece = result[i]
    square = i + step
    promote = (piece == _BLACK and square < 20) or (
        piece == _WHITE and square >= 80
    )
    result[square] = piece + promote
    result[i] = 0
    if captured:
        result[captured] = 0
    return bytes(result)


def _jumps(
    board: bytes,
    enemy: frozenset[int],
    path: _Path,
) -> Iterator[tuple[bytes, _Path]]:
    i = path[-1]
    extended = False
    for d in _STEPS[board[i]]:
        if board[i + d] in enemy and not board[i + 2 * d]:
            after = _land(board, i, 2 * d, i + d)
            there = (*path, i + 2 * d)
            if after[there[-1]] != board[i]:
                yield after, there  # Crowning ends a turn.
            else:
                yield from _jumps(after, enemy, there)
            extended = True
    if not extended and len(path) > 1:
        yield board, path


@lru_cache(maxsize=8192)
def _turns(board: bytes, black: bool) -> dict[bytes, _Path]:
    us, them = (_US, _THEM) if black else (_THEM, _US)
    pieces = [i for i, p in enumerate(board) if p in us]
    jumps = dict(turn for i in pieces for turn in _jumps(board, them, (i,)))
    return jumps or {
        _land(board, i, d): (i, i + d)
        for i in pieces
        for d in _STEPS[board[i]]
        if not board[i + d]
    }


def _value(board: bytes) -> int:
    """Keep men near the edges and bring kings in to chase the other side."""
    black = [divmod(i, 10) for i, p in enumerate(board) if p in _US]
    white = [divmod(i, 10) for i, p in enumerate(board) if p in _THEM]

    def points(
        side: list[tuple[int, int]], other: list[tuple[int, int]]
    ) -> int:
        total = 0
        for y, x in side:
            edge = min(x - 1, 8 - x, y - 1, 8 - y)
            piece = board[10 * y + x]
            if piece in (_BLACK, _WHITE):
                advance = 8 - y if piece == _BLACK else y - 1
                total += 16 + advance - edge
            else:
                distance = min(max(abs(y - r), abs(x - c)) for r, c in other)
                total += 25 + edge - distance
        return total

    return points(black, white) - points(white, black)


def _score(
    board: bytes,
    black: bool,
    depth: int,
    alpha: float,
    beta: float = inf,
) -> float:
    options = _turns(board, black)
    if not options:
        # Blocking White with a piece still on the board won't earn a win.
        return inf if _THEM.isdisjoint(board) else -inf
    p, q, *_ = next(iter(options.values()))
    if depth <= 0 and abs(p - q) <= 11:
        return _value(board)
    # Finish forced captures before evaluating the position.
    for b in options:
        score = _score(b, not black, depth - 1, alpha, beta)
        if black:
            alpha = max(alpha, score)
        else:
            beta = min(beta, score)
        if beta <= alpha:
            break
    return alpha if black else beta


@lru_cache(maxsize=256)
def _choose(board: bytes, opening: bool) -> tuple[bytes, _Path] | None:
    options = _turns(board, True)
    if opening:
        # The opening FIRE picks up the man at row 6, column 3.
        options = {b: m for b, m in options.items() if m[0] == _START}
    if len(options) <= 1:
        return next(iter(options.items()), None)
    # Include the current move in the six plies of search.
    best, path = -inf, None
    for b, move in options.items():
        score = _score(b, False, 5, best)
        if path is None or score > best:
            best = score
            path = b, move
    return path


def _diagonal(i: int, j: int) -> int:
    """Keep moving diagonally even for squares in the same row or column."""
    r, c = divmod(i, 10)
    y, x = divmod(j, 10)
    return direction(
        x - c or (1 if c < 5 else -1), y - r or (1 if r < 5 else -1)
    )


class VideoCheckers(JoystickSequence):
    """Play the piece under the cursor, then follow the blinking cursor."""

    task = "VideoCheckers-v5"
    actions = (FIRE, UR, UL, DR, DL)

    @staticmethod
    def _read(obs: np.ndarray) -> bytes:
        # Brightness distinguishes the hollow kings, solid men and X cursors.
        ink = obs[-1][_TILES].sum((1, 2))
        index = np.searchsorted([500, 1300, 1760, 2300, 2880, 3900], ink)
        board = np.full(100, _RIM, np.uint8)
        board[_DARK] = _SHAPES[index]
        return board.tobytes()

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # During the computer's turn the board can disappear a row at
        # a time. The light corner squares must both be visible.
        if terminated and 0 < obs[-1, 11, 17] == obs[-1, 72, 75]:
            board = self._read(obs)
            if _THEM.isdisjoint(board) and _US.intersection(board):
                return "captured_all"
        return super()._outcome(obs, reward, terminated)

    def play(self) -> Iterator[int]:
        """Watch the piece land after each jump and the board after each turn."""
        opening = True
        move = UL
        start = bytearray(self._read(self.obs))
        start[_START] = _BLACK  # the opening cursor can blink over this man
        board = bytes(start)
        yield FIRE
        while (turn := _choose(board, opening)) is not None:
            board, path = turn
            if not opening:
                while (seen := self._read(self.obs))[path[0]] != _CURSOR:
                    if _CURSOR in seen:
                        move = _diagonal(seen.index(_CURSOR), path[0])
                    yield move
                yield FIRE
            for i, j in pairwise(path):
                move = _diagonal(i, j)
                while self._read(self.obs)[j] not in _US:
                    yield move
                yield FIRE
            replies = _turns(board, False)
            while (board := self._read(self.obs)) not in replies:
                yield move
            opening = False
        yield from repeat(move)
