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

"""Plan catches and chain reactions on the five ramps in Klax."""

from functools import lru_cache

import numpy as np

from envpool.atari._controller import (
    DL,
    DOWN,
    DR,
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UP,
    Atari,
)
from envpool.atari._vision import Cell, bitmap, coverage, fixed_display

# Measure tile colours at the least blurred pixel of each row. The
# ramp and bins are on a PAL screen, 250 lines before preprocessing.
_COLUMNS = np.array([33, 37, 41, 46, 50])


def _bars(start: np.ndarray, stop: np.ndarray) -> np.ndarray:
    bands = [
        coverage(np.asarray(a), int(b - a), 250)
        for a, b in zip(start, stop, strict=True)
    ]
    return np.column_stack(bands)


_RAILS = np.array([40, 47, 55, 64, 74, 85, 98])
_END = np.array([42, 50, 58, 68, 78, 90, 105])
_STRIPES = _bars(_RAILS, _END).sum(1)
_FLOOR = _bars(_END + 1, np.r_[_RAILS[1:], 115] - 1).sum(1)
_RAMP = (82 * (_STRIPES[:, None] + _FLOOR[:, None] * (np.arange(5) % 2)))[13:38]
_ROWS = 171 - np.arange(5) * 5
_BIN = _bars(_ROWS, _ROWS + 4)
_SAMPLES = _BIN.argmax(0)
_GAIN = 1 / _BIN.max(0)[:, None]
_BASE = _bars(np.array([175]), np.array([177]))[_SAMPLES] * 82
_PADDLE = 119 + 5 * np.arange(6)
_HAND = _bars(_PADDLE, _PADDLE + 4)
_STACK = _HAND.argmax(0)
_FACTOR = (1 / _HAND.max(0))[:-1]


def _cell(
    x: int, y: int, names: str, codes: str, level: int, margin: int
) -> Cell:
    strips = bitmap(codes, (-1, 16))[:, :15]
    photos = np.pad(
        strips.reshape(-1, 5, 3), ((0, 0), (3, 3), (margin, margin))
    )
    return x - margin, y - 3, names, level * photos


_READ = fixed_display(
    [
        *(
            _cell(x, 184, "KDTPH ", "b75a d6de e924 f7c8 b7da 0000", 199, 1)
            for x in (54, 86)
        ),
        *(
            _cell(
                x,
                197,
                " 0142375698",
                "0000 56d4 592e b792 c5ee e51c e5a4 f31c f3de f79e f7de",
                210,
                2,
            )
            for x in range(56, 97, 8)
        ),
    ],
    screen_height=250,
)


def quota(frame: np.ndarray) -> tuple[str, int] | None:
    """Read the kind and number of lines, points or tiles still to get."""
    display = _READ(frame)
    left = display[2:].strip()
    if display[0] in "KHDPT" and display[1] == "T" and left.isdecimal():
        return display[0], int(left)
    return None


# Seven distinguishable shades plus a wild tile and an
# unknown tile. After a warp two colours can have the same shade.
_WILD, _UNKNOWN = 7, 8
_TOSS = -1
_LEVELS = np.array([64, 87, 210, 199, 105, 172, 129])
_ERROR = np.abs(np.arange(512)[:, None] - _LEVELS)
_COLOUR = _ERROR.argmin(1)
_COLOUR[_ERROR.min(1) > 4] = _WILD
_COLOUR[:6] = -1

# Each colour has a six-by-six bit plane. Leave the last row and
# column empty to keep shifts from wrapping into adjacent lines.
_LOW = sum(1 << (6 * i) for i in range(5))
_AREA = 31 * _LOW
_ALL = sum(1 << (36 * i) for i in range(7))
_INK = tuple(1 << (36 * i) for i in range(_WILD)) + (_ALL, 0)
_RATES = (
    (1, 50, 1000, 1500),
    (6, 100, 500, 1000),
    (5, 500, 1000, 1500),
    (7, 500, 1000, 1500),
)
_Drop = tuple[int, int, int, int, tuple[int, int, int, int, int]]


def _fold(board: int) -> int:
    masked = board | board >> 144
    masked |= masked >> 72
    return (masked | masked >> 36) & _AREA


def _collapse(board: int, removed: int) -> int:
    # Remove the highest gap of each column in parallel. Only tiles
    # above a gap move, by a single place toward the bottom.
    board &= ~(removed * _ALL)
    while removed:
        highest = removed
        for step in range(1, 5):
            highest &= ~((removed >> step) & (_LOW * (31 >> step)))
        falling = board & (((32 * _LOW - 2 * highest) & _AREA) * _ALL)
        board = (board ^ falling) | (falling >> 1)
        removed ^= highest
    return board


@lru_cache(4096)
def _drops(board: int, filled: int, colour: int) -> list[_Drop]:
    """Estimate the payout and remaining tiles for each open lane."""
    space = (filled + _LOW) & _AREA
    options = []
    while space:
        cell = space & -space
        space -= cell
        tiles = board | cell * _INK[colour]
        used = filled | cell
        score = multiplier = total = horizontal = diagonal = 0
        while True:
            removed = points = 0
            for shift, short, medium, long in _RATES:
                pairs = tiles & (tiles >> shift)
                triples = pairs & (pairs >> shift)
                if not triples:
                    continue
                four = triples & (triples >> shift)
                five = four & (four >> shift)
                # A line of wild tiles is still one line. Keep
                # overlapping fours even if they use different colours.
                starts, fours, fives = _fold(triples), _fold(four), _fold(five)
                n = (starts & ~(fours | (fours << shift))).bit_count()
                longer = (fours & ~(fives | (fives << shift))).bit_count()
                full = fives.bit_count()
                points += short * n + medium * longer + long * full
                multiplier += n + longer + full
                credit = n + 2 * longer + 3 * full
                total += credit
                if shift == 6:
                    horizontal += credit
                elif shift != 1:
                    diagonal += credit
                removed |= (
                    triples | (triples << shift) | (triples << (shift * 2))
                )
            if not removed:
                break
            score += points * min(multiplier, 9)
            gaps = _fold(removed)
            tiles = _collapse(tiles, gaps)
            used = _collapse(used, gaps)
        lane = (cell.bit_length() - 1) // 6
        options.append((
            tiles,
            used,
            lane,
            score,
            (total, horizontal, diagonal, score, 0),
        ))
    return options


@lru_cache(8192)
def _opportunities(board: int, filled: int, warp: bool) -> int:
    """Find gaps where one tile could complete long or crossing lines."""
    future = 0.35 if warp else 0.5
    crossing = 800 if warp else 1500
    # Keep the two indistinguishable colours together for a chance
    # at a match. Count those cells as occupied throughout the plan.
    dim = filled & ~_fold(board)
    empty = (_AREA ^ filled) * _ALL
    ready = ((filled + _LOW) & _AREA) * _ALL
    joined = paid = pairs = 0
    grouped = 0
    for d, short, medium, long in _RATES:
        pale = dim & (dim >> d)
        grouped += 80 * pale.bit_count()
        grouped += (short // 4) * (pale & (pale >> d)).bit_count()
        before, after = board << d, board >> d
        middle = before & after & empty
        pair = board & after
        triples = ((pair >> d) | (pair << (2 * d))) & empty | middle
        fours = middle & ((before << d) | (after >> d))
        fives = fours & (before << d) & (after >> d)
        pairs += pair.bit_count()
        for mask, value in (
            (triples, short),
            (fours, medium - short),
            (fives, long - medium),
            (joined & triples, crossing),
        ):
            if mask:
                paid += value * (
                    (mask & ready).bit_count() + future * mask.bit_count()
                )
        joined |= triples
    crowd = filled.bit_count() + 2 * (filled & (_LOW * 24)).bit_count()
    return int(
        grouped
        + 0.45 * paid
        + (80 if warp else 40) * pairs
        - (130 if warp else 150) * crowd
    )


@lru_cache(8192)
def _choose(
    board: int,
    filled: int,
    hand: tuple[int, ...],
    kind: int,
    left: int,
    warp: bool,
) -> tuple[bool, int, int, int]:
    # Clearing the wave trumps hoarding a high-scoring combination.
    if not left:
        return True, (13000 if warp else 3000) - 100 * filled.bit_count(), 0, -1
    if not hand:
        return True, _opportunities(board, filled, warp), 0, -1
    best = (False, 0, 0, -1)
    for tiles, used, lane, points, credit in _drops(board, filled, hand[0]):
        if used == _AREA:
            continue
        progress = min(credit[kind], left)
        fits, merit, earned, _ = _choose(
            tiles, used, hand[1:], kind, left - progress, warp
        )
        value = (
            merit
            + points
            + (0 if kind == 3 else (300 if warp else 0)) * progress
        )
        best = max(best, (fits, value, points + earned, lane))
    return best


class Klax(Atari):
    """Trade a scoring drop against the time needed for the next catch."""

    task = "Klax-v5"

    def _reset(self) -> None:
        self.last = -2
        self.layout: tuple[bytes, tuple[int, ...]] | None = None
        self.aim: int | None = None
        self.goal = (0, 3)
        self.track: tuple[int, int, int, int] | None = None
        self.grip = 0
        self.warp = False

    def _target(self, frame: np.ndarray, held: np.ndarray) -> int | None:
        levels = (frame[_SAMPLES[:, None], _COLUMNS] - _BASE).clip(0) * _GAIN
        grid = _COLOUR[np.rint(levels).astype(int).T.clip(0, 511)]
        hand = tuple(_COLOUR[held.clip(0, 511)].tolist())
        # Keep the ambiguous tiles in the stack but don't plan on
        # clearing a line through them (the two shades can disagree).
        if self.warp:
            grid[grid == 6] = _UNKNOWN
            hand = tuple(k if k != 6 else _UNKNOWN for k in hand)
        if target := quota(frame):
            self.goal = "KHDPT".index(target[0]), target[1]
        # Hold our chosen play until we see new tiles. The quota
        # can update a few steps after the board does.
        key = grid.tobytes(), hand
        if key == self.layout:
            return self.aim
        self.layout = None
        # Wait if the flashing or falling tiles leave the grid unreadable.
        if (
            np.count_nonzero(grid == _WILD) > 2
            or ((grid[:, 1:] >= 0) & (grid[:, :-1] < 0)).any()
            or min(hand) < 0
        ):
            return None
        board = filled = 0
        for i, k in enumerate(grid.ravel().tolist()):
            if k >= 0:
                cell = 1 << (6 * (i // 5) + i % 5)
                filled |= cell
                board |= cell * _INK[k]
        self.layout = key
        _, _, points, lane = _choose(
            board, filled, hand[:4], *self.goal, self.warp
        )
        capacity = 4 if self.warp else 5
        # With only a few spaces left, throw back the top tile if
        # that exposes a scoring play farther down the stack.
        if self.warp and filled.bit_count() >= 20 and (not points or lane < 0):
            for start in range(1, len(hand)):
                fits, _, pays, _ = _choose(
                    board, filled, hand[start:], *self.goal, self.warp
                )
                if fits and pays:
                    return _TOSS
        if len(hand) >= capacity or points > 0 or filled.bit_count() >= 21:
            return lane if lane >= 0 else None
        return None

    def move(self, obs: np.ndarray, step: int) -> int:
        """Follow the leading tile and drop into an open bin between catches."""
        f = obs[-1]
        if f[59, 30] != 82 or f[59, 31] != 82:
            self.track = None
            self.layout = None
            self.grip = 0
            # After five waves take the rightmost warp. The flashing
            # cursor has to reach the third panel before selecting it.
            if f[20, 15] == 64 and f[47, 15] == 64:
                self.warp = True
                if f[52:57, 24:70].sum(0).argmax() < 32:
                    return RIGHT if step % 2 else NOOP
            return FIRE if step % 4 == 1 else NOOP
        rows, cols = np.nonzero(abs(f[13:38, _COLUMNS] - _RAMP) > 1.5)
        lane = int(cols[-1]) if rows.size else None
        distance = int(rows[-1]) if rows.size else 0
        light = f[_STACK, 30:54].max(1)
        visible = np.flatnonzero(light)
        size = int(visible[-1]) if visible.size else 0
        # Keep tracking through the edge-on pose of a tumbling tile.
        if self.track:
            old, depth, last, grip = self.track
            if (
                (lane is None or distance < depth)
                and size <= grip
                and step - last <= 2
            ):
                lane, distance = old, min(25, depth + 2 * (step - last))
            else:
                self.track = None
        if lane is not None and self.track is None:
            self.track = lane, distance, step, size
        bar = np.flatnonzero(f[40, 30:54] > 1)
        center = (bar[0] + bar[-1] + 61) * 80 / 84 if bar.size else -1
        half = round((center - 63) / 4)
        offset = 0 if lane is None else 2 * lane - half
        follow = RIGHT if offset > 0 else LEFT if offset < 0 else NOOP
        caught = size > self.grip
        self.grip = size
        if caught:
            return follow
        if size:
            held = np.rint(light[:size] * _FACTOR[:size]).astype(int)
            aim = self._target(f, held)
        else:
            self.layout = None
            aim = None
        self.aim = aim
        if aim == _TOSS:
            if step - self.last > 3:
                self.last = step
                return UP
        elif aim is not None:
            delta = aim * 2 - half
            travel = abs(delta) + (
                0 if lane is None else abs(2 * aim - 2 * lane)
            )
            if distance + 0.7 * (travel + 1) <= 24 or size >= 5:
                if delta >= 2:
                    return RIGHT
                if delta <= -2:
                    return LEFT
                if step != self.last + 1:
                    self.last = step
                    return FIRE if not delta else RF if delta > 0 else LF
        elif self.warp and size == 5 and step - self.last > 6:
            self.last = step
            return UP
        elif abs(offset) <= 1 and distance >= 10:
            return DR if offset == 1 else DL if offset == -1 else DOWN
        return follow
