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


"""Climb the five floors of the temple to rescue Princess Victoria."""

import numpy as np

from envpool.atari._controller import (
    DF,
    DL,
    DLF,
    DOWN,
    DR,
    DRF,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    ULF,
    UP,
    URF,
    Atari,
)
from envpool.atari._vision import boxes

_X = np.arange(84)
# The floor lanterns repeat every 32 TV pixels. Read their phase to
# tell how far the camera has moved since we last saw a falling pot.
_STRIPE = np.hanning(84) * np.exp(2j * np.pi * _X / (32 * 84 / 160))

_Drop = tuple[float, float, int]


class KungFuMaster(Atari):
    """Stand a punch's length away, strike and crouch between blows."""

    task = "KungFuMaster-v5"
    actions = (
        NOOP,
        UP,
        RIGHT,
        LEFT,
        DOWN,
        DR,
        DL,
        RF,
        LF,
        DF,
        URF,
        ULF,
        DRF,
        DLF,
    )

    def _reset(self) -> None:
        self._floor = 1
        self._lit = self._health = 0
        self._x = 44
        self._phase = 0.0
        self._pots: list[_Drop] = []
        self._rail = np.zeros((11, 84), np.uint8)
        self._grab = self._escape = self._cover = 0
        self._jab = self._box = self._kick = 0

    def _watch(self, obs: np.ndarray) -> None:
        f = obs[-1]
        # The floor indicators blink. Read them as they come on.
        lit = int(np.count_nonzero(f[13, [15, 20, 24, 28, 32]] == 68))
        if lit > self._lit and lit != self._floor:
            self._floor, self._x, self._pots = lit, 44, []
        self._lit = lit
        phase = float(np.angle(f[72] @ _STRIPE) * (16 / np.pi))
        shift = ((phase - self._phase + 16) % 32 - 16) * 84 / 160
        self._phase = phase

        # We stay at the center while the camera scrolls. At the end
        # of a floor, follow the white shirt out of the center.
        if abs(shift) >= 0.6:
            self._x = 44
        white = np.maximum(0, f[54:62].astype(int) - 176).sum(0)
        shirt = np.convolve(white, [1, 1, 1], "same") - 36 * (_X - self._x) ** 2
        if shirt.max() > 40:
            self._x = int(shirt.argmax())

        # Look for pots even before they clear the upper railing.
        rail = obs[:, 27:38]
        np.copyto(self._rail, rail[-1], where=(rail == rail[-1]).all(0))
        moving = np.vstack((rail[-1] != self._rail, f[38:63] != 85))
        seen = [
            (6 + x + (w - 1) / 2, 27 + y + (h - 1) / 2)
            for x, y, w, h in boxes(moving[:, 6:])
            if 2 <= h <= 7 and 2 <= w <= 9
        ]
        tracked = []
        for x, y, missed in self._pots:
            x, y = x + shift, y + 3.2
            for i, (u, v) in enumerate(seen):
                if abs(x - u) < 3 and abs(y - v) < 2.5:
                    seen.pop(i)
                    tracked.append(((x + u) / 2, (y + v) / 2, 0))
                    break
            else:
                if missed < 2 and y < 63:
                    tracked.append((x, y, missed + 1))
        self._pots = tracked + [(x, y, 0) for x, y in seen if 28 <= y <= 48]

    def _intercept(self, step: int, way: int) -> int | None:
        if step < self._kick:
            return None
        best = None
        for x, y, _ in self._pots:
            for height, blows in ((52.4, (LF, RF)), (59.4, (DLF, DRF))):
                due = (height - y) / 3.2
                if due < -0.62:
                    continue
                reach = 2.1 * max(0, round(due))
                for side in (-way, way):
                    # Can we get into range before it falls any lower?
                    at = x - self._x - 6.5 * side
                    miss = max(0.0, abs(at) - reach)
                    if miss > 1.6 or at * way < reach - 7.4:
                        continue
                    cost = due + miss**2 - 1.6 * (at * way) / 3
                    if best is None or cost < best[0]:
                        best = cost, due, at, blows[int(side > 0)]
        if best is None:
            return None
        _, due, at, strike = best
        if due < 0.5:
            self._kick = step + 5
            return strike
        return RIGHT if at >= 0.95 else LEFT if at < -0.95 else DOWN

    def move(self, obs: np.ndarray, step: int) -> int:
        """Head for the stairs while fighting on both sides."""
        self._watch(obs)
        f = obs[-1]
        way, go, back = (
            (-1, LEFT, RIGHT) if self._floor % 2 else (1, RIGHT, LEFT)
        )

        # A henchman's hold drains one pixel of the bar at a time.
        # Time the shaking from the moment he grabs us.
        health = int(f[17, 26:46].sum())
        if 0 < self._health - health <= 170:
            if step >= self._escape:
                self._grab = step
            self._escape = step + 8
        self._health = health
        if step < self._escape:
            return back if (step - self._grab) % 2 else go

        dx = _X - self._x
        low = (f[60:62].max(0) < 85) & (f[59] == 85) & (f[62] == 85)
        if np.any(low & (abs(dx) <= 12)):
            return UP
        if f[20, 26] > 64:
            boots = (f[56:63] < 40).sum(0)
            opponent = _X[(boots >= 2) & (_X >= 6)]
            if opponent.size:
                gap = (opponent.mean() - self._x) * way
                if 4 <= gap <= 6 and step >= self._box:
                    self._box = step + 3
                    return DLF if way < 0 else DRF
                return go if gap > 5 else back if gap < 5 else DOWN
        if (strike := self._intercept(step, way)) is not None:
            return strike

        wall = f[45, 10]
        high = (f[51:53].max(0) < wall) & (f[50] == wall) & (f[53] == wall)
        if np.any(high & (abs(dx) <= 8)):
            self._cover = step + 3
        if step >= self._jab:
            bodies = (f[51:63] != wall).sum(0) >= 7
            near = dx[bodies & (_X >= 6) & (abs(dx) > 3)]
            if near.size:
                foe = near[abs(near).argmin()]
                if abs(foe) <= (9 if way * foe < 0 else 8):
                    self._jab = step + 4
                    return DLF if foe < 0 else DRF
        return DOWN if step < self._cover else go
