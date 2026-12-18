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


"""Find the earliest safe crossing in Freeway."""

from collections.abc import Iterator
from functools import lru_cache

import numpy as np

from envpool.atari._controller import DOWN, NOOP, UP, JoystickSequence


@lru_cache(maxsize=8192)
def _road(t: int) -> int:
    """Mark safe chicken heights in frame t (bit 6 is home, 178 scores)."""
    traffic = 0
    for lane in range(10):
        east = lane < 5
        period = 5 - lane if east else lane - 4
        distance = (t + period - 2) // period
        x = (distance if east else -distance) % 160
        left, right = x - 40, 53 - x
        if min(left, right) < 0:
            continue
        # The sprites can overlap over a 14 × 17 rectangle. Trim the
        # corners to an octagon around their measured silhouettes.
        near = max(13, 17 - left, 16 - right)
        far = min(29, 25 + 2 * left, 19 + right * (15 if east else 10) // 3)
        traffic |= ((1 << (far - near + 1)) - 1) << (near + 16 * lane)
    return ~traffic


def _crossing(t: int, height: int) -> Iterator[int]:
    """Expand all reachable heights, then trace the earliest path back."""
    reachable = 1 << height
    advanced = []
    while reachable and reachable.bit_length() <= 178:
        stay = up = reachable
        for _ in range(4):
            safe = _road(t)
            stay &= safe
            up = (up & safe) << 1
            t += 1
        reachable = stay | up
        advanced.append(up)
    if reachable:
        path = []
        bird = 1 << (reachable.bit_length() - 1)
        for up in reversed(advanced):
            if bird & up:
                path.append(UP)
                bird >>= 4
            else:
                path.append(NOOP)
        yield from reversed(path)


class Freeway(JoystickSequence):
    """Start each crossing when the chicken steps off the curb."""

    task = "Freeway-v5"
    actions = (NOOP, UP, DOWN)

    def play(self) -> Iterator[int]:
        """Read the traffic phase from the car moving one pixel per frame."""
        # Let the westbound car enter fully from the right edge.
        yield NOOP
        yield UP
        ink = np.abs(self.obs[-1, 37:40, 6:] - 142.0).sum(axis=0)
        x = float(np.average(np.arange(6.5, 84), weights=ink)) * 160 / 84
        start = round(162 - x) - self.step * self.skip
        while True:
            # Scoring pauses the chicken. As it leaves the curb its head
            # brightens this patch by about 64 units per pixel of height.
            light = int(self.obs[-1, 74:76, 23:26].sum())
            y = 6 + round((light - 876) / 64)
            if 6 < y <= 10:
                yield from _crossing(start + self.skip * self.step, y)
            yield UP
