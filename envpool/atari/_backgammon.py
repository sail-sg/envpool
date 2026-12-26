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


"""Race the computer at Backgammon with the DQN picture and a paddle."""

from collections.abc import Iterator
from functools import lru_cache
from itertools import count
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import FIRE, LEFT, NOOP, RIGHT, JoystickSequence

# White moves 24 to 1. Count red checkers as negative. After the 24
# points come white on the bar, then red on the bar. Move to 0 to bear off.
type _Board = tuple[int, ...]
type _Dice = tuple[int, ...]


# Each stack is a line of up to six pairs of checkers. To read red
# even on nearly isoluminant green, compare two *columns* within
# the same step of the triangle. Avoid the checker floating at its tip.
_CENTERS = [14, 18, 23, 27, 31, 35]
_EDGES = [13, 20, 21, 26, 32, 34]
_LEFT = np.array([_CENTERS, _EDGES]).repeat(2, axis=1)
_INNER, _EDGE = np.stack((_LEFT, 83 - _LEFT), axis=1).repeat(13, axis=1)
_Y = (
    (38 + 12 * np.r_[12:-1:-1, :13][:, None] + np.tile([8, 3], 6)) * 0.4
).astype(int)


def _board(frame: np.ndarray) -> tuple[_Board, int]:
    """Count even red on green, which differ by four shades of gray."""
    middle = frame[_Y, _INNER]
    occupied = middle != frame[_Y, _EDGE]
    stacks = np.cumprod(occupied, axis=1).sum(axis=1)
    points = (stacks * np.where(middle[:, 0] > 182, 1, -1)).tolist()
    # Either side of the screen can be used as our bar.
    right, left = points.pop(19), points.pop(6)
    board = (0, *points, max(0, left, right), min(0, left, right))
    return board, 20 if right > 0 else 7


def _dice(frame: np.ndarray) -> _Dice:
    """Sum the white area. Each black pip costs exactly six TV pixels."""
    dice = []
    for x in (32, 43):
        white = frame[6:14, x : x + 10].sum() * (160 * 210 / (84 * 84 * 236))
        pips = (14 * 17 - white) / 6
        die = int(round(pips))
        if not 1 <= die <= 6 or abs(pips - die) >= 0.24:
            return ()
        dice.append(die)
    return tuple(dice) * (2 if dice[0] == dice[1] else 1)


type _Dial = tuple[
    int, int
]  # last end touched (NOOP means neither), ticks from there


class _Click(NamedTuple):
    buttons: tuple[int, ...]
    dial: _Dial


def _spin(n: int) -> tuple[int, ...]:
    return (LEFT if n < 0 else RIGHT,) * abs(n)


def _click(
    dial: _Dial, lift: bool, origin: int, tick: int, side: int, sweep: int = 0
) -> _Click:
    before, here = dial
    keys: tuple[int, ...] = ()
    if origin != before:
        keys = (origin,) * 12
        here = 0
    delta = tick - here
    for leg in (delta,) if delta * side > 0 else (delta - side, side):
        # A loose checker takes longer to catch up with the paddle.
        keys += _spin(leg) + (NOOP,) * (2 if lift else 2 + abs(leg))
    return _Click(
        keys + _spin(sweep) + (FIRE, NOOP, NOOP, NOOP), (origin, tick + sweep)
    )


# Include the two bars in the stop numbers under the gold selector.
_STOP = (0, *range(1, 7), *range(8, 20), *range(21, 27))

# A four-frame tick spans almost four stops. Approaching a tick from
# the right selects the stop above the one we'd select from the left.
_RIGHTWARD = (
    (NOOP, -4, (2, 6, 10, 13, 17, 21, 25)),
    (LEFT, 1, (1, 5, 9, 12, 16, 20, 24)),
    (RIGHT, -9, (3, 7, 11, 15, 18, 22, 26)),
)
# Fill gaps in the center range by sweeping through a row
# and clicking in motion. For example, turn left from stop 18 for
# three ticks, then click to drop at 8 as the checker approaches 7.
_SWEEPS = {
    stop: (tick, side, direction * duration)
    for tick, side, direction, stops in (
        (0, -1, -1, (15, 0, 8, 4, 1)),
        (-1, -1, -1, (0, 9, 5)),
        (0, -1, 1, (0, 24)),
        (-2, 1, 1, (12,)),
        (1, 1, -1, (19,)),
        (-1, 1, 1, (0, 0, 23)),
    )
    for duration, stop in enumerate(stops, 1)
    if stop
}


def _detents(stop: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield paddle origin, tick, approach direction and sweep, if any."""
    if not stop:
        yield LEFT, 0, -1, 0
    for origin, first, stops in _RIGHTWARD:
        for side, desired in ((-1, stop - 1), (1, stop)):
            if desired in stops:
                yield origin, first + stops.index(desired), side, 0
    if stop in _SWEEPS:
        yield (NOOP, *_SWEEPS[stop])


@lru_cache(1024)
def _aim(
    dial: _Dial, stop: int, keep_center: bool, *, lift: bool, retry: int = 0
) -> _Click | None:
    candidates = []
    for origin, tick, side, sweep in _detents(stop):
        # Once we hit either end of the paddle we can't select
        # point 13 again. Avoid this until all five are off it.
        if origin == NOOP and dial[0] != NOOP or keep_center and origin != NOOP:
            continue
        if lift and sweep:
            continue
        if retry and sweep:
            end, n = tick + sweep, abs(sweep)
            sign = 1 if sweep > 0 else -1
            # Measured catches across different sweep lengths,
            # most reliable first. Negative means approach the
            # starting tick from its other side. At zero, come
            # back one tick from the far side of the target.
            second = -1 if sweep > 0 else -n - 1
            lengths = (n, second, max(1, n - 2), -n, n + 1, n + 2, -n - 2, 0)
            arc = lengths[(retry - 1) % len(lengths)]
            start = max(-5, min(5, end - sign * abs(arc)))
            direction = -side if arc < 0 else side
            return _click(
                dial, lift, origin, start, direction, end - start or -sign
            )
        candidates.append(_click(dial, lift, origin, tick, side, sweep))
    return min(candidates, key=lambda c: len(c.buttons), default=None)


class _Hop(NamedTuple):
    start: int
    end: int
    board: _Board
    dice: _Dice


def _moves(b: _Board, dice: _Dice) -> Iterator[_Hop]:
    """Enter from the bar first. Bring everyone home before bearing off."""
    sources = [25] if b[25] else [i for i, n in enumerate(b) if n > 0]
    for die in sorted(set(dice)):
        remaining = list(dice)
        remaining.remove(die)
        for i in sources:
            j = max(i - die, 0)
            if b[j] < -1:
                continue
            out = list(b)
            out[i] -= 1
            if j:
                if out[j] == -1:
                    out[26] -= 1
                    out[j] = 0
                out[j] += 1
            elif sources[-1] > 6 or (die > i and sources[-1] > i):
                continue
            yield _Hop(i, j, tuple(out), tuple(remaining))


def _risk(b: _Board) -> int:
    """Estimate how many pips we leave exposed over 36 replies."""
    red = sum(1 << i for i in range(1, 25) if b[i] < 0)
    land = sum(1 << i for i in range(1, 25) if b[i] < 2)
    blots = sum(1 << i for i in range(1, 25) if b[i] == 1)
    if not blots:
        return 0

    def hits(a: int, z: int) -> int:
        # Shift the possible starting points forward one die at a time.
        # Red must play from 0 until everyone is off the bar.
        reach, bar = red, -b[26]
        for d in (a, z) * (2 if a == z else 1):
            options = ((1 if bar else reach) << d) & land
            if options:
                reach |= options
                if bar:
                    bar -= 1
        return reach & blots

    # Charge for time lost re-entering too. Using the right bar can
    # cost us access to the midpoint (13) for the rest of the game.
    entry = 80 if b[13] > 0 else 15
    cost = 0
    for a in range(1, 7):
        for z in range(1, a + 1):
            shots = hits(a, z) | hits(z, a)
            if shots:
                closest = (shots & -shots).bit_length() - 1
                cost += (entry + 25 - closest) * (1 if a == z else 2)
    return cost


@lru_cache(2048)
def _value(b: _Board, free: bool) -> int:
    """Estimate our lead after moves, blocks and likely hits."""
    risk = _risk(b)
    lead = -25 * (b[25] + b[26])
    last_red = 0 if b[26] else 25
    back = 25 if b[25] else 0
    far = trapped = buried = prime = span = home = 0
    for i, n in enumerate(b[1:25], 1):
        if n < 0:
            lead -= n * (25 - i)
            last_red = min(last_red, i)
        elif n > 0:
            lead -= n * i
            back = max(back, i)
            far += n * i * i
            trapped += n * sum(q <= -2 for q in b[max(1, i - 6) : i])
            buried += max(0, n - 2) * max(0, 7 - i)
        if n >= 2:
            prime += 13 + span
            home += i <= 6
            span += 1
        else:
            span = 0
    if back <= last_red:
        home = prime = 0  # No one left to block.
    if not free:
        # Save the back men while red is busy re-entering.
        split = sum(n > 0 for n in b[18:24]) * -b[26]
        return 36 * (lead + home + 22 * split) - 2 * risk
    off = 15 - sum(n for n in b if n > 0)
    race = 2 * lead + prime + off - 11 * trapped - buried
    return 36 * race - 3 * far - 7 * risk


type _Rank = tuple[int, int, bool, int, int]


@lru_cache(1024)
def _choose(
    b: _Board, bar: int, dice: _Dice, dial: _Dial, unlocked: bool, book: int
) -> tuple[_Rank, _Hop | None]:
    # Use the most dice, then the higher die. For equal positions
    # prefer the one we can play with the least travel of the paddle.
    best = (-len(dice), -sum(dice), False, _value(b, unlocked), 0)
    choice = None
    for hop in _moves(b, dice):
        i, j, after, left = hop
        lift = _aim(dial, bar if i == 25 else _STOP[i], b[13] > 0, lift=True)
        if lift is None:
            continue
        drop = _aim(lift.dial, _STOP[j], after[13] > 0, lift=False)
        if drop is None:
            continue
        (spare, pips, _, position, travel), _move = _choose(
            after, bar, left, drop.dial, unlocked, 0
        )
        travel -= len(lift.buttons) + len(drop.buttons)
        opening = bool(book) and (i, j) == (
            (13, book) if len(dice) == 2 else (book, 8)
        )
        rank = spare, pips, opening, position, travel
        if rank > best:
            best, choice = rank, hop
    return best, choice


class Backgammon(JoystickSequence):
    """Bear off every white checker."""

    task = "Backgammon-v5"

    def __init__(self, *, continuous: bool = False, raw: bool = False) -> None:
        """Have the console roll the dice. Include the paddle button."""
        super().__init__(continuous=continuous, raw=raw)
        self.env_options = MappingProxyType({
            **self.env_options,
            "difficulty": 3,
            "full_action_space": True,
        })

    def _press(self, click: _Click) -> Iterator[int]:
        self._dial = click.dial
        yield from click.buttons

    def _slide(
        self, b: _Board, bar: int, move: _Hop, outcomes: dict[_Board, _Dice]
    ) -> Iterator[int]:
        i, j, desired, _ = move
        held = list(b)
        held[i] -= 1
        now = b
        for attempt in count():
            if now == b:
                # Lift again if a missed click put the checker back.
                source = bar if i == 25 else _STOP[i]
                lift = _aim(self._dial, source, b[13] > 0, lift=True)
                if lift is None:
                    return
                yield from self._press(lift)
                now, _ = _board(self.obs[-1])
            if now != tuple(held):
                return
            drop = _aim(
                self._dial, _STOP[j], desired[13] > 0, lift=False, retry=attempt
            )
            if drop is None:
                return
            yield from self._press(drop)
            now, _ = _board(self.obs[-1])
            if now in outcomes:
                return

    def play(self) -> Iterator[int]:
        """Play one die, then replan from the new board."""
        self._dial = NOOP, 0
        first = True
        while True:
            dice: _Dice = ()
            still = 0
            while True:
                roll = _dice(self.obs[-1])
                still = still + 1 if roll and roll == dice else 0
                dice = roll
                # The computer blanks the board while thinking.
                # Wait for two steady white dice.
                if still == 8:
                    break
                yield NOOP
            b, bar = _board(self.obs[-1])
            # Use an opening total of five to run a checker safely
            # from 13 to our stack on 8, playing the larger die first.
            book = 13 - max(dice) if first and sum(dice) == 5 else 0
            first = False
            while dice:
                _, move = _choose(b, bar, dice, self._dial, b[13] <= 0, book)
                if move is None:
                    yield FIRE
                    break
                # If it lands elsewhere on a legal move, the board
                # tells us which die we actually used.
                left = {
                    m.board: m.dice
                    for m in _moves(b, dice)
                    if m.start == move.start
                }
                yield from self._slide(b, bar, move, left)
                b, bar = _board(self.obs[-1])
                dice = left.get(b, dice)
                if next(_moves(b, dice), None) is None:
                    break
