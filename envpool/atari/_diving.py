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

"""Collect and surface full loads of divers in Seaquest."""

import numpy as np

from envpool.atari._controller import (
    DF,
    DLF,
    DRF,
    FIRE,
    LF,
    RF,
    UF,
    ULF,
    URF,
    Atari,
)
from envpool.atari._vision import window_reduce

# Depths of the four shipping lanes, measured at torpedo height.
_LANES = np.arange(73, 146, 24)
_DIVER, _SHIP, _BOMB = range(3)
_MOTION = np.array([
    (0, 0),
    (1, 0),
    (-1, 0),
    (0, 1),
    (1, 1),
    (-1, 1),
    (0, -1),
    (1, -1),
    (-1, -1),
])
_BUTTONS = (FIRE, RF, LF, DF, DRF, DLF, UF, URF, ULF)


class Seaquest(Atari):
    """Intercept divers and check for approaching vessels before each dive."""

    task = "Seaquest-v5"
    supports_raw = True

    def _reset(self) -> None:
        """Start at sea level with an empty submarine."""
        sx, sy = self._sx, self._sy = (
            (1.0, 1.0) if self.raw else (84 / 160, 0.4)
        )
        self._x, self._y = 84.0, 53.0
        # With only one frame between decisions it is safer to keep
        # moving until the torpedo actually hits.
        self._vulnerable, self._caution = (0.65, 7) if self.raw else (0.15, 20)
        self._face = 1
        self._last_air = self._air = 0.0
        self._filling = True
        self._ascend = False
        self._prev = np.empty((4, 0))
        self._band = np.rint(_LANES[:, None] * sy).astype(int) + np.arange(
            -round(8 * sy), round(5 * sy)
        )
        self._w = 16 if self.raw else 8
        self._cargo = np.rint(sx * np.arange(61, 103, 8)).astype(int)

    def _read(self, obs: np.ndarray) -> tuple[np.ndarray, ...]:
        sx, sy = self._sx, self._sy
        f = obs[1 if self.raw else -1]
        air = (
            int(
                (
                    f[round(172 * sy), round(49 * sx) : round(112 * sx)] > 175
                ).sum()
            )
            / sx
        )
        if air > 0:
            self._filling = (
                air > self._last_air if air != self._last_air else self._filling
            )
            self._last_air = self._air = air
        else:
            # The low-oxygen warning blanks the gauge on alternate frames.
            self._air = max(0.0, self._air - self.skip / 32)
        seals = f[int(179 * sy) : round(187 * sy), self._cargo]
        self._load = int((seals < 115).any(axis=0).sum())

        field = f[round(50 * sy) : round(153 * sy)]
        match = (
            ((field == 187) | (field == 236))
            if self.raw
            else np.maximum(0.0, field.astype(np.float32) - 90)
        )
        hull = window_reduce(
            match.astype(np.float32), 1 if self.raw else 2, self._w, np.add
        )
        j, i = divmod(int(hull[::-1].argmax()), hull.shape[1])
        j = len(hull) - 1 - j
        if hull[j, i] > (12 if self.raw else 880):
            self._x = (i + self._w * 0.5) / sx
            self._y = 50 + (j + (0 if self.raw else 1)) / sy - 1

        # Separate horizontal runs in each lane after masking our own boat.
        sea = f[: round(156 * sy)].copy()
        a, b = round(sx * (self._x - 9)), round(sx * (self._x + 9))
        sea[round(sy * (self._y - 8)) : round(sy * (self._y + 5)), a:b] = 0
        lanes = sea[self._band]
        r, c = np.nonzero((lanes > (30 if self.raw else 39)).any(1))
        if not r.size:
            self._prev = np.empty((4, 0))
            return tuple(self._prev)
        start = np.r_[
            0, np.flatnonzero((r[1:] != r[:-1]) | (c[1:] > c[:-1] + 2)) + 1
        ]
        right = c[np.r_[start[1:] - 1, -1]] + 1
        pixels = lanes[r, :, c]
        lines = np.maximum.reduceat(pixels, start)
        h = (lines > (30 if self.raw else 39)).sum(1)
        if self.raw:
            blue = np.add.reduceat((pixels == 72).sum(1), start)
            diver = (blue >= 6) & (h > 5)
            ship = (h > 3) & ~diver
            keep = diver | ship | ((blue >= 2) & (h <= 2))
        else:
            peak = lines.max(axis=1)
            diver = (peak <= 86) & (h >= 4) & (right - c[start] < 10)
            ship = (peak > 86) & (h >= 3)
            keep = diver | ship | ((peak <= 64) & (h <= 2))

        k = np.where(diver, _DIVER, np.where(ship, _SHIP, _BOMB))[keep]
        x = (c[start] + right)[keep] * 0.5 / sx
        y = _LANES[r[start][keep]]
        rate = np.choose(k, [0.19, 0.65, 1.8])
        v = np.where(x < 84, rate, -rate)
        old, px, py, pv = self._prev
        if old.size:
            d = abs(x[:, None] - (px + self.skip * pv)) + 100 * (
                (k[:, None] != old) | (y[:, None] != py)
            )
            idx = d.argmin(axis=1)
            weight = self.skip * 0.09
            estimate = (
                pv[idx] * (1 - weight) + (x - px[idx]) / self.skip * weight
            )
            v = np.where(d[np.arange(len(x)), idx] < 9, estimate, v)
        self._prev = np.array([k, x, y, v])
        return k, x, y, v

    def move(self, obs: np.ndarray, step: int) -> int:
        """Plan a short intercept, rising early enough to refill the tank."""
        k, x, y, v = self._read(obs)
        if self._filling:
            self._ascend = False
        else:
            self._ascend |= self._load == 6 or self._air < 6 and self._load > 0
        if self._filling:
            return DF
        if self._y < 63:
            return UF if self._ascend else DF
        divers = k == _DIVER
        ships = k == _SHIP
        if self._ascend:
            tx, ty = self._x, 52.0
        elif divers.any():
            eta = np.maximum(abs(x - self._x), abs(y - self._y))
            lead = x + v * eta
            merit = np.maximum(abs(lead - self._x) - 10, abs(y - self._y))
            idx = np.where(divers, merit, np.inf).argmin()
            tx, ty = lead[idx], y[idx]
        elif ships.any():
            lead = x + 12 * v
            pos = lead + np.where(lead < self._x, 1, -1) * 28
            merit = abs(y - self._y) + 0.25 * abs(pos - self._x)
            idx = np.where(ships, merit, np.inf).argmin()
            tx, ty = pos[idx], y[idx] - 2
        else:
            tx, ty = 84.0, 97.0

        tx = np.clip(tx, 23, 144)
        dx, dy = _MOTION.T[:, :, None]
        times = np.array([self.skip, 5, 10, 16])
        future_x = np.clip(self._x + dx * times, 16, 152)
        future_y = np.clip(self._y + dy * times, 53, 148)
        face = np.where(dx[:, 0] == 0, self._face, dx[:, 0])
        distance = abs(future_y - ty) + abs(future_x - tx) * 0.75
        cost = distance.min(1) + 0.25 * distance[:, 0]
        if not self._ascend:
            cost += 100 * (future_y[:, -1] < 60)

        dangers = ~divers
        if dangers.any():
            rx = x[dangers] + times[:, None] * v[dangers] - future_x[:, :, None]
            ry = y[dangers] - future_y[:, :, None]
            bomb = k[dangers] == _BOMB
            # Aim before closing the remaining distance.
            aimed = (face[:, None, None] * rx > 10) & (abs(ry) < 4) & ~bomb
            fired = np.maximum.accumulate(aimed, axis=1)
            loss = np.minimum(16 - abs(rx), np.where(bomb, 7, 12) - abs(ry + 2))
            risk = np.maximum(loss, 0) * np.where(fired, self._vulnerable, 1.0)
            cost += self._caution * risk.max((1, 2)) - 16 * aimed.any(
                axis=1
            ).sum(axis=1)

        choice = int(cost.argmin())
        self._face = int(face[choice])
        return _BUTTONS[choice]
