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
# doors and spares us the moving walls in room 1. Deliver 9 to room 6
# first, then collect it on the way back for the last unscored page.
_TOUR = (
    (2, (13,), (7,)),
    (3, (11,), (14,)),
    (8, (), (10,)),
    (9, (), (1,)),
    (7, (7, 10), (9, 8)),
    (0, (14,), (6,)),
    (1, (4,), (12,)),
    (2, (), (13,)),
    (10, (12,), (3,)),
    (11, (13,), ()),
    (10, (), (12,)),
    (3, (3, 6), (11,)),
    (4, (11, 12), (5, 0)),
    (6, (9,), ()),
    (10, (5,), ()),
    (6, (), (9,)),
    (5, (0, 9), ()),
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


def _jump(old: np.ndarray, p: np.ndarray, early: bool) -> bool:
    # The currents alternate in direction, but their speeds change.
    def flow(k: int) -> float:
        sign = 1 - 2 * (k % 2)
        y = 60 - 4 * k
        before = old[y, ::sign] > 80
        now = p[y, ::sign] > 80
        loss = np.count_nonzero(before[_ALIGN] != now, axis=1)
        return float(sign * loss.argmin() / _WINDOW)

    # The gaps between rafts show the adventurer alone. Two steps
    # after a jump pooling can show both the old and the new row.
    y, x = np.nonzero(p[62:13:-4] > 40)
    if not y.size or (early and y[-1] - y[0] < 2):
        return False
    lane = int(y[0]) + int(early)
    if lane == 0:
        # The right-moving raft passes the player's left foot.
        return bool(p[60, 41] < 80 < p[60, 44])
    # Most of the two-step hop follows the raft we just left.
    landing = float(x[y == lane].mean()) + 1.85 * flow(lane - 1)
    if lane == 12:
        return 43.5 <= landing <= 47.5
    dx = flow(lane)
    row = p[60 - 4 * lane]
    aim = landing - 2 * dx
    if not 0 <= round(aim) < row.size:
        return False
    solid = np.flatnonzero(row == 148)
    if not (80 <= row[round(aim)] <= 150 or (np.abs(solid - aim) <= 1).any()):
        return False
    if lane == 11:
        return landing + 2 * dx >= 43.5

    # Look one jump further. Allow some drift at both edges so we
    # don't get carried off screen before we can make that jump.
    wait = np.arange(42)
    after = landing + (wait + 2) * dx
    source = np.rint(after - (wait + 4) * flow(lane + 1)).astype(int)
    raft = p[56 - 4 * lane, source % 84]
    keep = (after >= 12) & (after < 72)
    return bool((keep & (raft > 80) & (raft <= 150)).any())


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
            # Hold FIRE in the tunnel to turn any arriving clue pages.
            # Rooms 7 and 10 have the same gray, so track the door too.
            while (
                not _hall(self.obs[-1]) or self.obs[-1, 20, 21] != _FLOOR[room]
            ):
                yield FIRE
            self.here = room

    def _enter(self) -> Iterator[int]:
        while _hall(self.obs[-1]):
            yield FIRE
        history: deque[np.ndarray] = deque(maxlen=_WINDOW)
        ready = self.step
        while not _card(self.obs[-1]):
            if self.here != 7:
                yield UP
                continue
            p = self.obs[-1]
            jump = (
                len(history) == _WINDOW
                and self.step >= ready
                and _jump(history[0], p, self.step == ready)
            )
            history.append(p.copy())
            if jump:
                ready = self.step + 2
            yield UP if jump else NOOP
        # The shelves appear before they accept direction changes. This
        # pause is longer after the river crossing.
        yield from repeat(NOOP, 58 if self.here == 7 else 15)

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
