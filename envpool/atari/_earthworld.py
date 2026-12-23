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

"""Find the eleven clues in Swordquest and claim the Warrior's Sword."""

from collections import deque
from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    NOOP,
    UP,
    JoystickSequence,
    move_wrapped_cursor,
)

# Telling where a raft will be is easier in native pixels. The rider's
# waist shows between the red stripes, even when the sprite covers a raft.
_WIDTH = 160
_WAIST = 62 - 4 * np.arange(13)
_CENTERS = (np.arange(84) + 0.5) * _WIDTH / 84 - 0.5
_X = np.arange(_WIDTH)
_SAMPLE = np.intp((_X + 0.5) * 84 / _WIDTH)
_LANES = np.arange(12)[:, None]
_FLOW = np.tile([1, -1], 6)
_DOOR = (_X >= 83) & (_X < 91)

# How far ahead to look for connections, in joystick steps.
_HORIZON = 96
_WHEN = np.arange(_HORIZON)
_PAD = 4 * _HORIZON + 8  # Max drift, including time airborne.


def _next_raft(
    level: int, x: float, speed: np.ndarray, water: np.ndarray
) -> int | None:
    """When should we leave to get as far upriver as possible?"""
    decks = np.vstack((water, _DOOR))
    decks &= np.roll(decks, -1, axis=1) & np.roll(decks, 1, axis=1)

    # A hop lands seven frames after our last picture. Both rafts
    # continue moving. Another hop can start three steps after this one.
    velocities = np.r_[0, speed, 0]
    drift = np.rint(velocities[:, None] * (4 * _WHEN + 7)).astype(np.intp)
    seats = np.array([round(x)])
    ready = first = np.array([0])
    departure = None
    for lane in range(level, 13):
        landing = seats[:, None] + drift[lane]
        seat = landing - drift[lane + 1]
        possible = (ready[:, None] <= _WHEN) & (landing >= 5) & (landing <= 153)
        i, t = np.nonzero(possible & decks[lane, seat % _WIDTH])
        if not len(i):
            break

        # Keep the earliest arrival at each moving seat. It can wait
        # for any connection a later arrival could take. Treat the
        # same raft sailing by again as a different set of seats.
        best = np.full(_WIDTH + 2 * _PAD, _HORIZON**2)
        begin = t if lane == level else first[i]
        np.minimum.at(best, seat[i, t] + _PAD, t * _HORIZON + begin)
        valid = np.flatnonzero(best < _HORIZON**2)
        landed, first = np.divmod(best[valid], _HORIZON)
        ready, seats = landed + 3, valid - _PAD
        departure = int(best.min() % _HORIZON)  # First hop of that route.
    return departure


def _rider(p: np.ndarray) -> tuple[int, float]:
    knight = (p[_WAIST].astype(float) - 18).clip(0)
    mass = knight.sum(axis=1)
    level = int((mass > 80).argmax())  # Zero when still on shore.
    waist = min(level + 1, 12)
    x = knight[waist] @ _CENTERS / max(1, mass[waist]) if level else 87
    return level, float(x)


class _Rapids:
    """Estimate the current in each lane from the passing rafts."""

    def __init__(self) -> None:
        self.history: deque[np.ndarray] = deque(maxlen=13)
        self.speed = _FLOW * 0.5
        self.deck = np.zeros((12, _WIDTH), bool)
        self._wait = 9
        self._board = False

    def steer(self, p: np.ndarray) -> int:
        level, x = _rider(p)
        shift = np.rint(4 * self.speed[:, None]).astype(np.intp)
        obscured = ((abs(_LANES - level) <= 2) & (abs(_X - x) < 6)) | (_X < 2)
        forecast = self.deck[_LANES, (_X - shift) % _WIDTH]
        visible = p[_WAIST[:12, None] - 2, _SAMPLE] > 74
        self.deck = np.where(obscured, forecast, visible)

        # A raft can split, but the piece after the longest gap stays.
        # Count pixels since the last bit of red, wrapping at the edge.
        tail = -1 - self.deck[:, ::-1].argmax(axis=1)
        last = np.maximum.accumulate(
            np.where(self.deck, _X, tail[:, None]), axis=1
        )
        gap = (_X - last).argmax(axis=1)
        self.history.append(gap)
        if len(self.history) >= 9:
            advance = (gap - self.history[0] + 80) % _WIDTH - 80
            rate = advance / (4 * (len(self.history) - 1))
            self.speed = _FLOW * np.clip(rate * _FLOW, 0, 1)

        if self._wait:
            self._wait -= 1
            return NOOP
        if not self._board:
            delay = _next_raft(level, x, self.speed, self.deck)
            if delay is None or delay > 6:
                self._wait = 3 if delay is None else 4
                return NOOP  # Look again in a moment.
            if delay:
                self._wait, self._board = delay - 1, True
                return NOOP
        self._wait, self._board = 2, False
        return UP


_ZODIAC = (
    "Virgo Leo Cancer Gemini Taurus Aries Pisces "
    "Aquarius Capricorn Sagittarius Scorpio Libra"
).split()
_OBJECTS = (
    "shoes cloak lamp amulet rope key necklace ring talisman "
    "water armor dagger door sign food hook sword warrior"
).split()

# At each sign, drop the listed items you're carrying and pick up
# the others. We started with the published solution linked in
# examples/heuristic/atari.md. We tried leaving individual pieces
# out, watching which clues still appeared on the next doorway.
#
# After earning 8-4 we can take the dagger elsewhere and still earn
# 25-6. We can also see 37-5 before 17-3. Arrange the three river
# trips around what we leave on the far bank (ring and armor, then
# cloak, then shoes). Wear the necklace when carrying the amulet to
# keep the exits from changing.
_ROUTE = """
Gemini      dagger lamp sword
Cancer      lamp hook ring
Capricorn   armor
Sagittarius cloak
Aquarius    ring water talisman armor

Pisces      water
Leo         food rope
Taurus      key shoes food
Leo         rope
Virgo       rope shoes sword necklace
Scorpio     key amulet
Gemini      dagger amulet necklace
Taurus      food dagger
Gemini      necklace
Cancer      hook
Libra       hook necklace
Scorpio     food
Sagittarius talisman
Scorpio     food
Libra       hook necklace
Virgo       shoes food sword
Gemini      amulet sword
Aquarius    ring cloak armor

Scorpio     amulet key hook
Sagittarius talisman
Taurus      ring
Pisces      water
Aries       key shoes water
Aries       water key shoes
Taurus      key ring
Gemini      water sword
Leo         sword
Cancer      lamp talisman
Virgo       food ring rope
Libra       armor lamp
Scorpio     hook rope amulet food
Aquarius    cloak shoes

Capricorn   cloak
Libra       lamp hook
Virgo       ring
Cancer      talisman amulet lamp
Leo         sword
Libra       ring
Capricorn   cloak sword
Sagittarius talisman
Aries       cloak
Gemini      necklace
"""

# Four rows of six. The bottom row is the player's bag.
_ROWS = np.array([17, 35, 53, 74])
_COLS = np.array([21, 29, 38, 46, 54, 63])
_GRID_Y = _ROWS[:, None, None, None] + np.arange(-2, 3)[:, None]
_GRID_X = _COLS[:, None, None] + np.arange(-2, 3)


def _scene(p: np.ndarray) -> str:
    floor = p[32, 1]
    if not p[77, 4]:
        return "title"
    # In Leo, a black waterfall can also look like an empty inventory.
    if floor not in (0, 74):
        if p[6, 3] == 74 and p[18, 9] == p[50, 10] == floor:
            return "room"
        if p[6, 3] == p[54, 74] == p[65, 6] == floor:
            return "inventory"
    # The rainbow of horizontal stripes around a clue.
    if np.ptp(p[5:12, 0]) > 40 and not np.ptp(p[35, :15]):
        return "clue"
    return "passage"


class Earthworld(JoystickSequence):
    """Exchange objects at the zodiac signs and hop from raft to raft."""

    task = "Earthworld-v5"
    _sign: int
    _focus: int
    _bag: dict[str, int]

    @property
    def _page(self) -> str:
        return _scene(self.obs[-1])

    def _walk(self, goal: int) -> Iterator[int]:
        if self._sign == goal:
            # A clue appears as you go through the next doorway.
            yield from self._walk((goal + 1) % 12)
        while self._sign != goal:
            ascend = (goal - self._sign) % 12 <= 6
            button = UP if ascend else DOWN
            floor = self.obs[-1, 32, 1]
            while self._page != "room" or self.obs[-1, 32, 1] == floor:
                yield FIRE if self._page == "clue" else button
            self._sign = (self._sign + (1 if ascend else -1)) % 12

    def _point(self, cell: int) -> Iterator[int]:
        # The default observation sometimes hides the blinking cursor.
        # It starts on the door and moves once per 20 frames.
        yield from move_wrapped_cursor(
            self._focus, cell, 6, 4, diagonal=False, steps=5
        )
        self._focus = cell

    def _transfer(self, item: str) -> Iterator[int]:
        shelf = _OBJECTS.index(item)
        cell = self._bag.get(item, shelf)
        yield from self._point(cell)
        yield from repeat(FIRE, 2)
        while True:
            yield NOOP
            # Wait to see the empty source cell. The cursor may be
            # covering it in every other frame.
            p = self.obs[-1]
            visible = p[_GRID_Y, _GRID_X].min((2, 3)) < p[_ROWS, 2:3] - 17
            if not visible.flat[cell]:
                break
        if cell == shelf:
            used = set(np.flatnonzero(visible[-1]) + 18)
            self._bag[item] = int(min(used.difference(self._bag.values())))
        else:
            del self._bag[item]

    def _visit(self, sign: str, items: list[str]) -> Iterator[int]:
        yield from self._walk(_ZODIAC.index(sign))
        while self._page == "room":
            yield FIRE
        if sign == "Aquarius":
            river = _Rapids()
            yield from repeat(NOOP, 12)
            while self._page != "inventory":
                yield river.steer(self.obs[-1])
            # The fanfare locks the menu for about four seconds.
            yield from repeat(NOOP, 65)
        elif self._page == "inventory":
            yield from repeat(NOOP, 18)  # One second for direct entry.
        else:
            # We brought protection for the horns, spears or waterfall.
            while self._page != "inventory":
                yield UP
            # UP may already be moving the cursor. Hold it a moment
            # longer to finish one row above the door.
            yield UP
            yield UP
            self._focus = 6
        for item in items:
            yield from self._transfer(item)
        yield from self._point(_OBJECTS.index("door"))
        while self._page != "room":
            yield FIRE

    def play(self) -> Iterator[int]:
        """Make the deliveries and take the sword from the last shelf."""
        self._sign = _ZODIAC.index("Virgo")
        self._focus = 12
        self._bag = {"dagger": 18, "hook": 19, "rope": 20}
        while (page := self._page) != "room":
            yield FIRE if page == "title" else UP
        for sign, *goods in (
            line.split() for line in _ROUTE.splitlines() if line
        ):
            yield from self._visit(sign, goods)
        while self._page != "title":
            yield UP
        while self._page != "inventory":
            yield FIRE
        yield from repeat(NOOP, 20)
        yield from self._transfer("warrior")
        # We have the prize. The console may idle back to the title.
        yield from repeat(NOOP)
