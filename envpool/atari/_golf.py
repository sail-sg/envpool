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

"""Read the moving gate on each green and take nine holes in ten strokes."""

from collections.abc import Iterator
from itertools import repeat

from envpool.atari._controller import (
    DOWN,
    FIRE,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    JoystickSequence,
)


class MiniatureGolf(JoystickSequence):
    """Aim off the rails. The club accelerates as it moves away from the ball."""

    task = "MiniatureGolf-v5"

    def _gate(self, direction: int) -> int:
        # Exclude blended turf at the edges and the red digits in the HUD.
        red = self.obs[-1, 10:] == 128
        rows = red[:-1] & red[1:]
        y, x = (rows[:, :-1] & rows[:, 1:]).nonzero()
        if not x.size:
            return -1
        if direction in (LEFT, RIGHT):
            return int(x.max()) + 1
        return int(y.max()) + 11

    def _putt(
        self,
        gate: int,
        low: int,
        high: int,
        *aim: tuple[int, int],
        to_cup: bool = True,
    ) -> Iterator[int]:
        """Read the gate's right or bottom edge as it crosses the sightline."""
        for stick, ticks in aim:
            yield from repeat(stick, ticks)

        walls = self.obs[-1, 15:80] > 180
        sign = 1 if gate in (RIGHT, DOWN) else -1
        edge = self._gate(gate)
        while True:
            prev = edge
            yield NOOP
            edge = self._gate(gate)
            if low <= edge <= high and prev >= 0 and sign * (edge - prev) > 0:
                break
        yield FIRE

        if to_cup:
            # Watch the course. The hole number disappears as soon as
            # you hit the ball and is replaced by the stroke count.
            while True:
                current = self.obs[-1, 15:80] > 180
                if (current ^ walls).sum() > walls.size // 12:
                    break
                yield NOOP
            # Let the club appear at the new tee.
            yield from repeat(NOOP, 4)

    def play(self) -> Iterator[int]:
        """Sight the gap, hit through it and watch for the next hole."""
        yield from self._putt(
            RIGHT, 11, 12, (LEFT, 49), (RIGHT, 3), (DOWN, 3), (UP, 19)
        )
        yield from self._putt(
            LEFT, 66, 67, (RIGHT, 35), (DOWN, 2), (LEFT, 3), (UP, 16)
        )
        yield from self._putt(
            LEFT, 16, 17, (DOWN, 27), (LEFT, 2), (RIGHT, 25), (UP, 7)
        )
        yield from self._putt(
            RIGHT, 55, 55, (UP, 2), (RIGHT, 53), (LEFT, 9), (UP, 13)
        )
        yield from self._putt(UP, 42, 44, (DOWN, 29), (UP, 2), (RIGHT, 33))
        yield from self._putt(
            DOWN, 73, 73, (UP, 19), (LEFT, 2), (RIGHT, 34), (DOWN, 21)
        )

        # On the seventh green, lay up in either of the two upper
        # alleys. The ball is lighter than the turf in all four frames.
        yield from self._putt(
            DOWN, 52, 52, (RIGHT, 2), (DOWN, 27), (RIGHT, 20), to_cup=False
        )
        while True:
            inner = bool((self.obs[:, 18:20, 43:45] > 150).all())
            if inner or (self.obs[:, 14:16, 64] > 165).all():
                break
            yield NOOP
        yield from self._putt(UP, 61, 61, (DOWN, 18), (RIGHT, 2))

        yield from self._putt(DOWN, 21, 21, (DOWN, 2), (LEFT, 50), (DOWN, 8))
        # The lie on seven distinguishes the two timings of the last bank.
        mark = 21 if inner else 41
        yield from self._putt(
            RIGHT, mark, mark, (UP, 22), (LEFT, 32), (RIGHT, int(inner))
        )
        yield from repeat(NOOP)
