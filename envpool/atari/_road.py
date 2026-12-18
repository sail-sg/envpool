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

"""Steer through traffic from the perspective view in Enduro."""

import numpy as np

from envpool.atari._controller import (
    DL,
    DOWN,
    DR,
    FIRE,
    HORIZONTAL,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    Atari,
)


class Enduro(Atari):
    """Project the traffic in each scanline onto the road at the car's depth."""

    task = "Enduro-v5"
    actions = HORIZONTAL + (DOWN, DR, DL, RF, LF)
    supports_raw = True
    _candidates = np.arange(-30.0, 31.0, 3.0)

    def _reset(self) -> None:
        """Cache the perspective transform from the horizon at row 52."""
        sx, sy = (1.0, 1.0) if self.raw else (84 / 160, 0.4)
        # In the gray view the two-frame max makes cars a little wider
        # and each steering command lasts four frames.
        self._cruise = 138.4 if self.raw else 141.2
        self._deadband = 0.3 if self.raw else 0.6
        self._grip = 1.1 if self.raw else 2.0
        self._pace = 1.4 if self.raw else 2.25
        self._lead = 1 if self.raw else -1
        self._radius = 20 if self.raw else 21.5
        self._horizon = 46 if self.raw else 53
        self._center = 0.00493 if self.raw else 0.00522
        self._move_cost = 0.00281 if self.raw else 0.00161
        self._change_cost = 0.00177 if self.raw else 0.00112
        self._sx, self._sy = sx, sy
        self._band = slice(
            round(78 * sy), round(155 * sy), 2 if self.raw else 1
        )
        self._left = 8 if self.raw else 5
        self._rows = (np.arange(210 if self.raw else 84)[self._band] + 0.5) / sy
        self._cols = (np.arange(self._left, 160 if self.raw else 84) + 0.5) / sx
        self._half_width = (self._rows - 52) * 0.5
        self._scale = 100 / (self._rows - 52)
        self._road = np.full(len(self._rows), 88.0)
        self._cost = np.zeros(len(self._candidates))
        self._pos = self._side = self._steering = 0.0
        self._x, self._y = 86.0, 149.0
        self._crop = (
            slice(int(131 * sy), int(155 * sy)),
            slice(int(60 * sx), round(113 * sx)),
        )

    def _read(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        car = obs[(1 if self.raw else -1, *self._crop)] == 192
        if self.raw:
            car = car[1:, 1:] & car[:-1, 1:] & car[1:, :-1] & car[:-1, :-1]
        y, x = np.nonzero(car)
        if y.size:
            shift = 1 if self.raw else 0.5
            self._x = (
                self._crop[1].start + int(x.sum()) / x.size + shift
            ) / self._sx
            self._y = (
                self._crop[0].start + int(y.sum()) / y.size + shift
            ) / self._sy + (0.2 if self.raw else -0.8)

        field = obs[1 if self.raw else -1, self._band, self._left :]
        # Most pixels are the uniform road/verge color. In RGB, include
        # red so that even the red taillights on black asphalt stand out.
        if self.raw:
            field = field | obs[0, self._band, self._left :]
        bg = np.bincount(field[-1, ::4]).argmax()
        self._snow = bg == 236
        diff = field != bg
        a = diff.argmax(axis=1)
        b = field.shape[1] - 1 - diff[:, ::-1].argmax(axis=1)
        left = self._cols[a] + self._half_width
        right = self._cols[b] - self._half_width
        edge = np.where(
            abs(left - self._road) < abs(right - self._road), left, right
        )
        self._road[:] = np.where(
            abs(left - right) < 4,
            (left + right) * 0.5,
            np.where(diff.any(1), edge, self._road),
        )
        j, i = np.nonzero(diff)
        x, y = self._cols[i], self._rows[j]
        projected = (x - self._road[j]) * self._scale[j]
        traffic = (abs(projected) < 39) & (
            (abs(x - self._x) > 10) | (abs(y - self._y) > 8)
        )
        return projected[traffic], self._y - y[traffic]

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose a reachable gap and steer toward it."""
        cars, gap = self._read(obs)
        center = np.interp(self._y, self._rows, self._road)
        pos = (self._x - center) * 100 / (self._y - 52)
        grip = 1 if self._snow else 2
        pred = pos + self._grip * self._steering * grip
        targets = self._candidates
        if cars.size:
            # Evaluate each gap along a path the car can actually
            # reach before passing the traffic at that depth.
            reach = np.maximum(self.skip * grip, gap * self._pace)
            path = np.clip(targets[:, None], pred - reach, pred + reach)
            risk = np.maximum(0, 1 - abs(path - cars) / self._radius)
            weight = np.exp(-np.maximum(gap - 4, 0) / self._horizon)
            cost = (risk * weight).max(axis=1)
        else:
            cost = np.zeros_like(self._cost)
        penalty = np.maximum(cost, self._cost)
        self._cost[:] = cost
        penalty += self._center * abs(targets) + self._move_cost * abs(
            targets - pred
        )
        penalty += self._change_cost * abs(targets - self._side)
        self._side = float(targets[np.argmin(penalty)])
        error = self._side - pred - self._lead * (pos - self._pos) / self.skip
        self._pos = pos
        band = self.skip * self._deadband
        turn = int(error > band) - int(error < -band)
        self._steering = turn
        return (
            (NOOP, RIGHT, LEFT) if self._y < self._cruise else (FIRE, RF, LF)
        )[turn]
