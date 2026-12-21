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


"""Counter the opening jab and alternate hands in Boxing."""

from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    DR,
    DRF,
    NOOP,
    RIGHT,
    UR,
    JoystickSequence,
    with_fire,
)


def _center(mask: np.ndarray) -> float:
    rows = np.flatnonzero(mask.any(axis=1))
    # Convert a gray-image midpoint into screen pixels below the top rope.
    return 1.25 * (int(rows[0] + rows[-1]) - 18) if rows.size else 0.0


class Boxing(JoystickSequence):
    """Aim each hand where the other sends the opponent."""

    task = "Boxing-v5"

    def _positions(self) -> tuple[float, float]:
        ring = self.obs[-1, 15:70, 14:71]
        return _center(ring > 185), _center(ring < 50)

    def _points(self) -> bytes:
        return self.obs[-1, :6, 20:32].tobytes()

    def play(self) -> Iterator[int]:
        """Lure him to the top rope, then cut across his path on the rebound."""
        while self._positions()[1] > 5:
            yield NOOP
        while self._positions()[1] < 10:
            yield NOOP
        yield from repeat(DR, 4)
        score = self._points()
        yield DRF
        yield DR

        ticks, hand = 4, 0
        while True:
            me, him = self._positions()
            current = self._points()
            # Old and new digits may overlap for one pooled frame.
            if current != score and ticks > 1:
                hand = 1 if him > me else -1
                ticks = 0
            score = current

            if ticks < 5 and hand:
                # During stun he moves two pixels per frame toward our
                # opposite glove. Aim 12 pixels from his landing point.
                stun = max(0, 11 - 4 * ticks)
                error = him + hand * (12 - 2 * stun) - me
            else:
                error = him - me + (-16 if him > me else 16)
            move = DR if error >= 4 else UR if error <= -4 else RIGHT
            yield with_fire(move) if ticks % 4 == 2 else move
            ticks += 1
