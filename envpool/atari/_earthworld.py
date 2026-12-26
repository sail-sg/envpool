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

"""Read the shelves and cross the river in Swordquest: Earthworld."""

from collections import deque
from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    JoystickSequence,
    move_wrapped_cursor,
)

# Starting room is zero. Number the objects by their fixed places on the
# shelves: six per row, skipping the exit and the sign on the last row.
# Each visit lists the room, deposits, and pickups. Keep 6 until 3 reaches
# its destination to avoid being teleported. Carrying 8 opens the side
# doors and spares us the moving walls in room 1.
_TOUR = (
    (0, (), (6,)),
    (2, (13,), (7,)),
    (8, (), (10,)),
    (9, (), (1,)),
    (7, (7, 10), (8, 9)),
    (6, (9,), ()),
    (1, (4,), (12,)),
    (4, (12,), (5, 0)),
    (10, (5,), (3,)),
    (3, (11, 3, 6), (14,)),
    (5, (0,), ()),
    (3, (), (11,)),
    (2, (), (13,)),
    (0, (14,), ()),
    (11, (13,), ()),
    (4, (11,), (12,)),
    (6, (), (9,)),
    (10, (12,), ()),
    (5, (9,), ()),
)

_FLOOR = (110, 98, 167, 125, 129, 193, 137, 107, 181, 214, 107, 157)
_CELLS = (21, 29, 38, 46, 54, 63)
# Up to 17 columns in eight decisions on the fastest current.
_WINDOW = 8
_ALIGN = (np.arange(84) - np.arange(18)[:, None]) % 84


def _hall(p: np.ndarray) -> bool:
    return bool(
        p[3, 3] == 74 and p[3, 41] == p[20, 21] != 74 and p[62, 1] == 74
    )


def _card(p: np.ndarray) -> bool:
    return bool(p[3, 3] == p[35, 4] == p[64, 76] > 74)


def _marked(p: np.ndarray, index: int) -> bool:
    y = (17, 35, 53, 74)[index // 6]
    x = _CELLS[index % 6]
    return bool(p[y - 2 : y + 3, x - 2 : x + 3].min() < p[y, 1])


def _jump(old: np.ndarray, p: np.ndarray) -> bool:
    # The currents alternate in direction, but their speeds change.
    def flow(k: int) -> float:
        sign = 1 - 2 * (k % 2)
        y = 60 - 4 * k
        before = old[y, ::sign] > 80
        now = p[y, ::sign] > 80
        loss = np.count_nonzero(before[_ALIGN] != now, axis=1)
        return float(sign * loss.argmin() / _WINDOW)

    # Only the adventurer reaches the gaps between rafts. In a two-step
    # hop he drifts for about 1.85 steps before the new current takes over.
    y, x = np.nonzero(p[62:13:-4] > 40)
    if not y.size:
        return False
    lane = int(y[0])
    speed = flow(lane - 1) if lane else 0
    landing = float(x[y == lane].mean()) + 1.85 * speed
    if lane == 12:
        return 43.5 <= landing <= 47.5
    dx = flow(lane)
    # Leave room for a jump from the last leftward raft to the fixed dock.
    if lane == 11 and landing + 2.5 * dx < 43.5:
        return False
    row = p[60 - 4 * lane]
    aim = landing - 2 * dx
    if not 0 <= aim < 83:
        return False
    if lane:
        solid = np.flatnonzero((row >= 145) & (row <= 150))
        return bool(
            74 <= row[round(aim)] <= 150 or (np.abs(solid - aim) <= 0.75).any()
        )
    if not 145 <= row[round(aim)] <= 150:
        return False

    # Leave when the second row is about to wrap left and the third
    # is crossing midstream. That lets us ride right before turning back.
    return bool((p[56, :21] == 148).any() and (p[52, 31:53] == 148).any())


class Earthworld(JoystickSequence):
    """Cross the river and find seven clues, including two that score zero."""

    task = "Earthworld-v5"
    here: int

    def _walk(self, target: int) -> Iterator[int]:
        side = 8 in self.bag or 5 in self.bag
        while self.here != target:
            ahead = (target - self.here) % 12
            forward = ahead <= 6
            # UP advances one room, LEFT advances four. With the side
            # doors open we're at most one shortcut and two steps away.
            if side and min(ahead, 12 - ahead) > 2:
                button, stride = LEFT if forward else RIGHT, 4
            else:
                button, stride = UP if forward else DOWN, 1
            room = (self.here + (stride if forward else -stride)) % 12
            while _hall(self.obs[-1]):
                yield button
            # Wait out the tunnel. FIRE turns the striped clue pages.
            # Rooms 7 and 10 have the same gray, so track the door too.
            while (
                not _hall(self.obs[-1]) or self.obs[-1, 20, 21] != _FLOOR[room]
            ):
                yield (
                    FIRE if np.unique(self.obs[-1, 4:64, 1]).size > 7 else NOOP
                )
            self.here = room

    def _enter(self) -> Iterator[int]:
        while _hall(self.obs[-1]):
            yield FIRE
        history: deque[np.ndarray] = deque(maxlen=_WINDOW)
        ready = self.step + _WINDOW
        while not _card(self.obs[-1]):
            if self.here != 7:
                yield UP
                continue
            p = self.obs[-1]
            jump = self.step >= ready and _jump(history[0], p)
            history.append(p.copy())
            if jump:
                ready = self.step + 3
            yield UP if jump else NOOP
        # The shelves appear before they accept direction changes. This
        # pause is longer after the river crossing.
        yield from repeat(NOOP, 75 if self.here == 7 else 16)

    def _trade(
        self, drop: tuple[int, ...], take: tuple[int, ...]
    ) -> Iterator[int]:
        yield from self._enter()
        # Crossing room 9 while pressing UP also moves the cursor up once.
        # Its blink can disappear in max pooling. Move one cell at a time
        # and confirm the transfer at both ends before updating the bag.
        cursor = 6 if self.here == 9 else 12
        for item in (*drop, *take):
            taking = item in take
            shelf = item + 2 * (item >= 12)
            slot = self.bag.index(None if taking else item)
            cell = shelf if taking else 18 + slot
            yield from move_wrapped_cursor(
                cursor, cell, 6, 4, diagonal=False, steps=5
            )
            cursor = cell
            while True:
                yield FIRE
                yield NOOP
                yield NOOP
                board = self.obs[-2:].max(0)
                if (
                    _marked(board, shelf) != taking
                    and _marked(board, 18 + slot) == taking
                ):
                    break
            self.bag[slot] = item if taking else None
        yield from move_wrapped_cursor(
            cursor, 12, 6, 4, diagonal=False, steps=5
        )
        while _card(self.obs[-1]):
            yield FIRE

    def play(self) -> Iterator[int]:
        """Watch for the first hallway before trying to open the shelves."""
        self.here = 0
        self.bag: list[int | None] = [11, 13, 4, None, None, None]
        while not _hall(self.obs[-1]):
            yield FIRE
        for room, drop, take in _TOUR:
            yield from self._walk(room)
            yield from self._trade(drop, take)
        yield from self._walk(6)
        yield from repeat(NOOP)
