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


"""Play Freeway by watching for gaps in traffic."""

from collections import deque
from functools import cache
from math import lcm

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from envpool.atari._controller import DOWN, NOOP, UP, Atari
from envpool.atari._paths import crossing, mask_bits
from envpool.atari._vision import bitmap

_CURB = 187
_FINISH = 15


@cache
def _traffic() -> tuple[int, ...]:
    """Mark the safe rows for one period of traffic."""
    # Traced from RGB frames. Solid bounding boxes miss crossings
    # where the chicken's tail just clears a tire.
    car = bitmap("667ff3cdcdcdcdf37f66", (10, 8))
    chicken = [
        bitmap(ink, (8, 7)) for ink in ("081865cf8f0c0c", "040c35cf8f1818")
    ]
    height, width = chicken[0].shape
    time = np.arange(160 * lcm(1, 2, 3, 4, 5))
    hits = np.zeros((len(time), _CURB + 1), bool)
    for lane, speed in enumerate((-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)):
        stride = abs(speed)  # TV frames per pixel
        travel = (time + stride - 2).clip(0) // stride
        x = (157 + np.sign(speed) * travel) % 160
        # Slide each walking pose over a photo of a car, starting
        # where the chicken just touches its top left corner.
        facing = car if speed < 0 else car[:, ::-1]
        patch = np.pad(facing, ((height - 1,) * 2, (width - 1,) * 2))
        view = sliding_window_view(patch, (height, width))
        a, b = ((view & pose).any(axis=(-2, -1)) for pose in chicken)
        top = 27 + 16 * lane - (height - 1)
        foot = (top + np.arange(len(a)) + 2) % 8 < 4
        contact = np.where(foot, b.T, a.T)
        col = 44 - x + width - 1  # left wing in the padded photo
        t = np.flatnonzero((0 <= col) & (col < len(contact)))
        hits[t, top : top + len(a)] |= contact[col[t]]
    return tuple(mask_bits(row) for row in ~hits[:, ::-1])


def _traffic_time(gray: np.ndarray) -> int:
    # The bumper darkens the first of its pixels in proportion to how far
    # it's covered it. Pooling with the previous (lighter) road shows it
    # one frame back. It travels one pixel per TV frame.
    strip = gray[37, 58:]
    edge = int((strip < 142).argmax())
    road = (int(strip[edge]) - 66) / 76
    return round(159 - (58 + edge + road) * 160 / 84)


class Freeway(Atari):
    """Find a gap wide enough for a chicken."""

    task = "Freeway-v5"
    actions = (NOOP, UP, DOWN)

    def _height(self, gray: np.ndarray) -> int:
        if (self._from_curb or self._y < 180) and gray[
            76:78, 23:26
        ].mean() > 178:
            # The scoring pause varies in length. See how far the white
            # chicken has walked across the dark curb.
            rise = round((float(gray[74, 25:27].mean()) - 100) / 25)
            return _CURB - max(rise, 0)
        # Usually we advance one pixel per frame. If we get knocked back,
        # look for the chicken's bright wing farther down the road.
        wing = gray[5:80, 23:25].mean(axis=1) - self._road
        peak = int(wing.argmax())
        seen = round((peak + 5.5) * 2.5 - 5)
        if wing[peak] > 55 and abs(seen - self._y) > 4:
            return max(_FINISH + 1, min(_CURB, seen))
        return self._y

    def move(self, obs: np.ndarray, step: int) -> int:
        """Dash partway across, then look for the next gap."""
        gray = obs[-1]
        if not step:
            self._path: deque[int] = deque()
            self._road = gray[5:80, 22].copy()
            self._from_curb = True
            self._y = _CURB - 4
            return UP
        if step == 1:
            self._start = _traffic_time(gray) - 4
        y = self._height(gray)
        self._from_curb = y == _CURB
        if y != self._y:
            self._path.clear()
        act = UP
        if not self._from_curb:
            if not self._path:
                traffic = _traffic()
                times = range(self._start + 4 * step, len(traffic) - 3, 4)
                route = crossing(
                    traffic.__getitem__, _CURB - y, _CURB - _FINISH, UP, times
                )
                self._path.extend(route or [DOWN])
            act = self._path.popleft()
        shift = 4 * ((act == DOWN) - (act == UP))
        self._y = max(_FINISH + 1, min(_CURB, y + shift))
        return act
