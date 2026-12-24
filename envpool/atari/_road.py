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

"""Drive Enduro from the view through the windshield.

Watch the cars come down a straight road. Near the horizon even a whole
lane is only a few pixels wide. Measure their horizontal gaps in units
of the distance between the road edges on the SAME row. Now a car you
spotted far away can be tracked in its lane even as you round a bend.
"""

from collections import deque
from functools import cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    DL,
    DOWN,
    DR,
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    Atari,
)
from envpool.atari._vision import ENDURO_DIGITS, read_display, window_reduce

_TURNS = np.array([0, -1, 1])
_THROTTLE = FIRE, LF, RF
_COAST = NOOP, LEFT, RIGHT
_BRAKE = DOWN, DL, DR


def _depth(y: np.ndarray) -> np.ndarray:
    # Spread out rows near the horizon so each car travels through
    # these bins at roughly constant speed.
    return 16 + 40 * np.log(110 / (y - 40))


_BINS = np.arange(96)
_SPEEDS = np.arange(-6, 11)
_PREVIOUS = (_BINS + _SPEEDS[:, None]).clip(0, _BINS[-1])

# Possible offsets from the middle of the road, in pixels at our depth.
_HALF, _DELAY = 36, 0.3587
_X = np.arange(-_HALF, _HALF + 1)
_LANES = np.array([-23, 0.5, 24])
_CHECKS = np.array([0.25, 0.75])
_TIME = (_DELAY + (np.arange(8)[:, None] + _CHECKS)).reshape(-1, 1)

# Costs tuned by playing complete races. Penalize riding the verge and
# changing direction. Allow more uncertainty the further ahead we look.
_EDGE = 1.0537 * (0.015 * np.maximum(0, abs(_X) - 29.0804) ** 2)
_POSITION = _EDGE + 0.2 * (_X / 40) ** 2
_SWITCH = 0.0725 * (_TURNS[:, None] - _TURNS) ** 2
_UNCERTAINTY = 5 + 0.15 * _TIME


@cache
def _sweep(drift: int, grip: int) -> tuple[np.ndarray, ...]:
    """Where will a four-frame turn take us?"""
    dx = drift + _TURNS[:, None] * grip
    end = (_X + dx + _HALF).clip(0, len(_X) - 1)
    # Check clearance twice during the turn. A lane can be empty at
    # our destination and still have a car blocking the way there.
    path = _X + _CHECKS[:, None, None, None] * dx
    overlaps = np.exp(-((abs(path - _LANES[:, None, None]) / 16.3998) ** 7))
    cost = _POSITION[end] + 0.0001 * abs(_TURNS[:, None])
    return end, overlaps.reshape(-1, end.size), cost


def _steer(
    traffic: np.ndarray, x: int, turning: int, drift: int, grip: int
) -> int:
    """Find the cheapest route through the next eight decisions."""
    end, overlaps, cost = _sweep(drift, grip)
    exposure = traffic.reshape(-1, len(overlaps)) @ overlaps
    risk = exposure.reshape(-1, *end.shape) + cost
    best = risk[-1]
    for immediate in risk[-2::-1]:
        straight, left, right = best[:, end] + _SWITCH[:, :, None]
        future = np.minimum(straight, np.minimum(left, right))
        best = immediate + 0.9232 * future
    now = _HALF + min(_HALF, max(-_HALF, x))
    return int((best[:, now] + _SWITCH[turning]).argmin())


_DASH = {
    "7d7d7d7e38103800": "T",
    "f7c7878787b7f7f7": "F",
    "f7f1f0f0f0f6f7f7": "F",
}


@cache
def _odometer() -> dict[bytes, str]:
    """Read the outgoing digit, e.g., 9 when rolling from 9 to 0."""
    font = [ENDURO_DIGITS[i : i + 8] for i in range(0, len(ENDURO_DIGITS), 8)]

    # We see nine scanlines. On a carry, several wheels roll
    # together. Glyph 10 is a leading blank, which rolls to 1.
    return {
        (font[(n + 1) % 10] + current)[y : y + 9]: str(n % 10)
        for n, current in enumerate(font)
        for y in range(8)
    }


class RaceResult(NamedTuple):
    """Score in days and kilometers, and progress toward the passing quota.

    Flags and trophy indicate what's visible now. When flags are flying
    they can hide a trophy earned earlier in the race.
    """

    day: int
    km: float
    net_passes: int
    flags: bool
    trophy: bool


class Enduro(Atari):
    """Read the road, estimate closing speed and steer through the gaps."""

    task = "Enduro-v5"
    actions = NOOP, FIRE, RIGHT, LEFT, DOWN, DR, DL, RF, LF
    supports_raw = True

    @staticmethod
    def read_result(photo: np.ndarray) -> RaceResult:
        """Score the race from its dashboard.

        Use a native RGB render. The dashboard updates one game frame
        after a scoring event, so a last-frame pass may not show yet.
        """
        ink = photo[:, :, 0] == 0
        wheels = np.packbits(ink[164:173, 56:104], axis=1).T
        wheels[-1] ^= 255  # Read the inverted wheel as tenths of a km.
        tenths = "".join(_odometer()[w.tobytes()] for w in wheels)

        board = read_display(ink, 180, *range(56, 104, 8), extra=_DASH)
        day = int(board[:2])
        flags = board[3:] == "FFF"
        remaining = 0 if flags else int(board[3:])
        return RaceResult(
            day=day,
            km=int(tenths) / 10,
            net_passes=200 + (day - 1) * 300 - remaining,
            flags=flags,
            trophy=board[2] == "T",
        )

    def _reset(self) -> None:
        """Set up the road coordinates and forget previous traffic."""
        sx, sy = (1.0, 1.0) if self.raw else (84 / 160, 84 / 210)
        left, top, bottom = (
            int(np.ceil(8 * sx)),
            int(np.ceil(64 * sy)),
            int(155 * sy),
        )
        self._area = np.s_[top:bottom, left:]
        self._x = (
            np.arange(left, round(160 * sx), dtype=np.float32) + 0.5
        ) / sx
        self._y = (np.arange(top, bottom, dtype=np.float32) + 0.5) / sy - 0.5
        self._z = np.rint(_depth(self._y)).astype(int)
        self._width = self._y - 53
        self._far = abs(self._y - 120) < 4
        self._near = abs(self._y - 148) < 6

        # Windows the size of the player's car in this observation.
        w = round(16 * sx)
        h = w // 2
        self._window = h, w
        self._lowest = slice(int((self._y >= 127).argmax()), None)
        self._car_x = self._x[: 1 - w] + (w - 1) / 2 / sx
        self._car_y = self._y[self._lowest] + (h - 1) / 2 / sy

        self._speed, self._bend = 6.0, 0.0
        self._middle = np.full_like(self._y, 87.5)
        # Look for the same cars four frames apart. On raw RGB we also
        # steer halfway between those frames.
        empty = np.zeros((len(_BINS), len(_LANES)), bool)
        self._look_every = 2 if self.raw else 1
        looks = 4 // (self.skip * self._look_every)
        self._history = deque([(empty, empty)] * looks, looks)
        self._interval = 1.0 / looks
        self._gain = 1 - 0.7**self._interval if self.raw else 0.3
        self._steering = 0
        self._button = FIRE

    def _follow_edges(self, edges: np.ndarray, ice: bool) -> float:
        """Find the middle of the road even with one edge out of view."""
        drawn = edges.any(axis=1)
        left = self._x[edges.argmax(axis=1)]
        right = self._x[::-1][edges[:, ::-1].argmax(axis=1)]
        pair = drawn & (abs(right - left - self._width - 0.5) <= 3)
        middle = (left + right) / 2

        # On ice, max-pooling two frames can erase both dark edges.
        # Predict how far the road moved and correct that estimate
        # with the fragments of the curve we can still see.
        dx = 0.4 * max(-6.0, min(6.0, self._bend)) - 4 * _TURNS[self._steering]
        prior = self._middle + self._interval * (0.65 * dx if ice else dx)
        if pair.any():
            correction = middle[pair] - prior[pair]
            prior = prior + np.interp(self._y, self._y[pair], correction)

        # If that width fits on just one side, use the single edge.
        a, b = left + self._width / 2, right - self._width / 2
        single = np.where(abs(a - prior) < abs(b - prior), a, b)
        partial = drawn & (abs(single - prior) <= 4)
        self._middle = np.where(
            pair, middle, np.where(partial, single, prior)
        ).astype(np.float32)

        bottom = np.median(self._middle[self._near])
        self._bend = float(np.median(self._middle[self._far]) - bottom)
        # As the road moves left, our gray car moves right.
        return float(86 + (87 - bottom) / 2)

    def _look(self, obs: np.ndarray) -> tuple[np.ndarray, float, float, int]:
        road = obs[1 if self.raw else -1][self._area]
        surface = np.bincount(road[::9, ::8].ravel()).argmax()
        ice = surface > 200
        contrast = abs(road.astype(np.int16) - surface)
        pilot = contrast[self._lowest].astype(np.float32)
        if self.raw:
            gray = (road == obs[0][self._area]) & (road == obs[2][self._area])
            pilot *= gray[self._lowest]
            edges = (contrast > 0) & gray
            traffic = (contrast > 0) & ~gray
        else:
            edges = traffic = contrast > 3
            if ice:
                pilot[road[self._lowest] < 168] = -30
        expect = self._follow_edges(edges.view(np.uint8), bool(ice))
        box = window_reduce(pilot, *self._window, np.add)
        box[:, abs(self._car_x - expect) > 4] = 0
        row, col = np.unravel_index(box.argmax(), box.shape)
        x, y = self._car_x[col], self._car_y[row]
        if abs(x - expect) > 3:
            x = expect
        offset = x - np.median(self._middle[abs(self._y - y) < 4])

        # In RGB the rival alongside us has a different color.
        # In grayscale we have to exclude our own car by position.
        if not self.raw:
            traffic &= (abs(self._y[:, None] - y) >= 10) | (
                abs(self._x - x) >= 11
            )
        i, j = traffic.nonzero()
        across = (self._x[j] - self._middle[i] - 0.8) / self._width[i]
        lane = np.rint(across / 0.27)
        car = (abs(lane) <= 1) & (abs(across - 0.27 * lane) <= 0.07)
        seen = np.zeros((len(_BINS), len(_LANES)), bool)
        seen[self._z[i[car]], lane[car].astype(int) + 1] = True
        return seen, float(offset), y, int(surface)

    def _forecast(self, seen: np.ndarray, y: float, ice: bool) -> np.ndarray:
        previous, traffic = self._history[0]
        z, lane = seen.nonzero()
        if z.size:
            # At what speed would these be the same cars we saw last time?
            last = 3 * previous.astype(np.int16)
            last[1:] += previous[:-1]
            last[:-1] += previous[1:]
            votes = last[_PREVIOUS[:, z], lane].sum(axis=1)
            fit = votes - 0.02 * z.size * (_SPEEDS - self._speed) ** 2
            self._speed += self._gain * (_SPEEDS[fit.argmax()] - self._speed)

        # Keep track of a car hidden by our own. On ice a car in
        # plain sight can disappear for one observation, just like an edge.
        here = float(_depth(np.asarray(y)))
        old = _PREVIOUS[round(self._speed) - _SPEEDS[0]]
        depth = _BINS[:, None]
        traffic = seen | (traffic[old] & (depth <= here + 5))
        if ice:
            traffic |= previous[old]
        self._history.append((seen, traffic))

        # For each planned position along the road, find the nearest
        # car in each lane, in front of or behind that position.
        behind = np.maximum.accumulate(np.where(traffic, depth, -200))
        ahead = np.minimum.accumulate(np.where(traffic, depth, 200)[::-1])[::-1]
        future = here + _TIME * max(1, self._speed) + 1
        lower = future[:, 0].astype(int).clip(0, len(_BINS) - 2)
        gap = np.minimum(future - behind[lower], ahead[lower + 1] - future)
        return np.exp(-((gap.clip(0, 40) / _UNCERTAINTY) ** 2))

    def move(self, obs: np.ndarray, step: int) -> int:
        """Read the road and accelerate into a gap in traffic."""
        if step % self._look_every:
            return self._button
        seen, offset, y, surface = self._look(obs)
        ice = surface > 200
        traffic = self._forecast(seen, y, ice)
        grip = 4 if ice else 6 if y >= 142 else 8
        drift = max(
            -5, min(5, round(-0.5094 * self._bend * (0.56 if ice else 1)))
        )
        lag = 0 if ice else 1.5 * _TURNS[self._steering]
        x = round(offset + lag + _DELAY * drift)
        self._steering = _steer(traffic, x, self._steering, drift, grip)

        fog = 72 <= surface <= 76
        pace = 4.0235 if ice else 4.3891 if fog else 5.5723
        if self._speed < pace - 0.6567:
            buttons = _THROTTLE
        elif self._speed > pace + 0.6567:
            buttons = _BRAKE
        else:
            buttons = _COAST
        self._button = buttons[self._steering]
        return self._button
