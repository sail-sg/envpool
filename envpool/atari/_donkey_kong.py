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


"""Use the ladders as waiting places between barrels and fireballs."""

from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    FIRE,
    LEFT,
    NOOP,
    RF,
    RIGHT,
    UP,
    Atari,
    with_fire,
)

# Ladder feet and heights measured on the sloping girders. The runner
# covers four picture pixels in three turns, horizontally or vertically.
_LADDERS = (45, 105, 45, 85, 65, 105, 73)
_HEIGHTS = (190, 168, 140, 110, 82, 57, 50)


def _flame(f: np.ndarray, y: int) -> float:
    line = f[y - 3 : y + 1, 15:69].max(axis=0)
    x = np.flatnonzero(line > 155)
    return (int(x[0]) + int(x[-1]) + 31) * 80 / 84 if x.size else -1.0


class DonkeyKong(Atari):
    """Climb to the top, then cross each deck to pull both rivets."""

    task = "DonkeyKong-v5"

    def _reset(self) -> None:
        self._flat: bool | None = None
        self._later = False
        self._start = 0
        self._buttons: Iterator[int] = iter(())

    def move(self, obs: np.ndarray, step: int) -> int:
        """Restart on a change of board or a return to the starting square."""
        self._f = f = obs[-1]
        self._step = step
        # A solid blue deck spans the bottom of the rivet board.
        flat = bool(f[69, 17:60].min() > 35)
        y = 64 if flat else 72
        self._spawn = bool(
            f[y, 23:28].max() > 190 and (flat or 115 < f[71, 23:28].max() < 160)
        )
        if flat != self._flat or (self._spawn and step - self._start > 52):
            self._later |= flat
            self._flat = flat
            self._start = step
            self._buttons = self._rivets() if flat else self._barrels()
        return next(self._buttons, UP)

    def _climb(self, x: int, row: int, length: int) -> Iterator[int]:
        # Mario turns his back when he takes a ladder. If his white
        # face is still at the foot, see which way he missed. One TV
        # pixel can make the difference, particularly after a jump.
        goal = (x + 3) * 0.525
        a = int(goal) - 6
        offsets = np.arange(a, a + 13) + 0.5 - goal
        height = int(0.4 * (_HEIGHTS[row] - 10))
        yield from repeat(UP, 3)
        for _ in range(7):
            face = self._f[height - 1 : height + 2, a : a + 13].astype("i")
            mass = np.maximum(face - 155, 0).sum(0)
            if not mass[3:-3].any():
                break
            yield RIGHT if mass @ offsets <= 0 else LEFT
            yield from repeat(UP, 3)
        yield from repeat(UP, 3)
        # Wait partway up. A barrel on the next girder can
        # pass over Mario's head, even if he can't jump it in
        # the time he'd have between stepping off and contact.
        v = _HEIGHTS[row + 1] - 2
        incoming = -1 if row % 2 == 0 else 1
        a, b = sorted(round((x + 4 + incoming * dx) * 0.525) for dx in (-6, 34))
        lo, hi = round((v - 8) * 0.4), round((v + 3) * 0.4)
        for _ in range(60):
            if self._f[lo:hi, a:b].max() < 164:
                break
            yield NOOP
        yield from repeat(UP, length - 6)

    def _barrels(self) -> Iterator[int]:
        yield RF
        while self._spawn:
            yield RF
        jumped = self._step - 1
        for r in range(6):
            start, end = _LADDERS[r : r + 2]
            sign = 1 if end > start else -1
            forward, back = (RIGHT, LEFT) if sign > 0 else (LEFT, RIGHT)
            distance = round(abs(end - start) * 0.75)
            y = round((_HEIGHTS[r] - 3) * 0.4)
            for k in range(int(r == 0), distance):
                if self._later and r == 0 and k == 27:
                    # Later waves can send a barrel straight down the
                    # middle ladder. Let it pass before starting up.
                    yield from repeat(NOOP, 19)
                if r == 4 and k == 18 and (self._f[20:24, 28:43] > 150).any():
                    # Let the next barrel turn the corner before jumping.
                    for _ in range(48):
                        if (self._f[29:33, 53:58] > 150).any():
                            break
                        yield NOOP
                x = start + 4 + sign * k * 4 / 3
                a, b = sorted(int((x + sign * dx) * 0.525) for dx in (7, 12))
                if (
                    self._step - jumped > 11
                    and (self._f[y - 1 : y + 2, a:b] > 175).any()
                ):
                    jumped = self._step
                    yield with_fire(forward)
                else:
                    yield forward
            # A jump carries us past a ladder. Come back on landing.
            extra = max(0, jumped + 9 - self._step)
            yield from repeat(forward, extra)
            yield from repeat(back, extra)
            if r == 1:
                for _ in range(17):
                    if self._f[52:59, 28:43].max() <= 125:
                        break
                    yield NOOP
            if r == 4:
                while (self._f[20:24, 35:54] > 150).any():
                    yield NOOP
            if r == 5 and self._f[19, 37] > 15 and self._f[19, 38] > 175:
                yield RIGHT
            length = round((_HEIGHTS[r] - _HEIGHTS[r + 1]) * 0.75) + 1
            if r == 5:
                yield from repeat(UP, length)
            else:
                yield from self._climb(end, r, length)

    def _rivets(self) -> Iterator[int]:
        # Fire through the intermission, then wait for the landing.
        yield from repeat(FIRE, 12)
        yield from repeat(NOOP, 8)
        yield from repeat(LEFT, 5)
        for level, trigger in enumerate((96, 82, 62, 86)):
            # Wait on the ladder for the flame to travel away from
            # us. Meet it on the return trip, between the two rivets.
            climb = 6
            if level == 3 and self._f[27:31, 41:43].max() < 60:
                # The hammer is gone from the middle of the deck. If carrying
                # it, hold up until our feet leave the deck.
                while self._f[33:35, 60:65].max() > 85:
                    yield UP
                climb = 1
            yield from repeat(UP, climb)
            sign = 1 if level % 2 == 0 else -1
            y = round((141 - 28 * level) * 0.4)
            previous = -1.0
            for _ in range(125):
                x = _flame(self._f, y)
                gap = x - trigger if sign > 0 else 160 - x - trigger
                if (
                    x > 0
                    and previous > 0
                    and (x - previous) * sign > 0
                    and 0 <= gap <= 3
                ):
                    break
                previous = x
                yield NOOP
            yield from repeat(UP, 16)
            button = RIGHT if sign > 0 else LEFT
            jumped = -13
            far = slice(56, 68) if sign > 0 else slice(16, 28)
            linger = 36 if level < 3 else 0
            for k in range(57):
                center = 42 + k * 4 / 3 if sign > 0 else 118 - k * 4 / 3
                if self._step - jumped > 9 and 32 <= k <= 40:
                    # Let the flame back across the far rivet before we pull it.
                    while linger and self._f[y - 2 : y + 2, far].max() > 155:
                        linger -= 1
                        yield NOOP
                a, b = sorted(
                    round((center + sign * dx) * 0.525) for dx in (7, 12)
                )
                if (
                    self._step - jumped > 12
                    and (self._f[y - 4 : y + 1, a:b] > 150).any()
                ):
                    jumped = self._step
                    yield with_fire(button)
                else:
                    yield button
