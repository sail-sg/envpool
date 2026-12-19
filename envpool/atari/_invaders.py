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

"""Lead the formation's march and dodge incoming shots in Space Invaders."""

from collections import deque

import numpy as np

from envpool.atari._controller import (
    FIRE,
    HORIZONTAL_FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    Atari,
)
from envpool.atari._vision import phase_detector

# Aliens march in larger, more frequent steps as the formation shrinks.
# Express speed in pixels per 64 frames (one complete cadence).
_SPEED = (
    np.repeat(
        [16 * 5, 9 * 4, 9 * 3, 5 * 3, 4 * 3, 3 * 2, 2], [2, 1, 1, 1, 3, 14, 15]
    )
    / 64
)
_STRIDE = np.repeat([5, 4, 3, 2, 1], [2, 1, 5, 14, 15])
_LANES = np.arange(38.0, 121.0)
_DIRECTIONS = np.array([0, 1, -1])
_FIRE_IN = np.arange(0.0, 65.0, 4.0)[:, None]

_LATER = np.arange(72.0, 233.0, 8.0)[:, None]
_LAUNCH = np.vstack([_FIRE_IN, _LATER])
_REACH = (_LATER - _FIRE_IN[-1]) * 0.5


class SpaceInvaders(Atari):
    """Aim where a column will be when the shot reaches the nearest alien."""

    task = "SpaceInvaders-v5"
    actions = HORIZONTAL_FIRE
    supports_raw = True
    caution = 6.5

    def _reset(self) -> None:
        """Compute the phases of a 16-by-18 grid at pixel centers."""
        sx, sy = self._sx, self._sy = (1.0, 1.0) if self.raw else (0.525, 0.4)
        self._xs = (np.arange(round(160 * sx)) + 0.5) / sx
        self._ys = (np.arange(round(210 * sy)) + 0.5) / sy
        self._columns = phase_detector(self._xs, 16)
        self._rows = phase_detector(self._ys, 18)
        self._plan_at: int | None = None
        self._x = 38.0
        self._last = 0
        self._phase = (26.0 + 8) % 16 - 8
        self._march = 1
        self._bombs: np.ndarray = np.empty((2, 0))
        self._streaks: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=2 if self.raw else 1
        )
        self._camp = np.zeros((len(_FIRE_IN), len(_LANES)))
        self._fire = np.zeros(len(_LANES), bool)

    def _fleet(
        self, f: np.ndarray, bunkers: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        field = f == 134 if self.raw else (f >= 53) & ~bunkers
        field[(self._ys < 30) | (self._ys >= 185)] = False
        j, i = np.nonzero(field)
        # Project the bright pixels onto the formation's rows and columns.
        px, py = self._columns(i), self._rows(j)
        col = np.rint((self._xs[i] - px) / 16).astype(int)
        row = np.rint((self._ys[j] - py) / 18).astype(int)
        ids = col * 16 + row
        cells = np.flatnonzero(np.bincount(ids) >= (19 if self.raw else 4))
        if cells.size:
            shift = (px - self._phase + 8) % 16 - 8
            if abs(shift) > 0.59:
                self._march = 1 if shift > 0 else -1
                self._phase = float(px)
        c, r = np.divmod(cells, 16)
        return px + 16 * c, py + 18 * r

    def _bunkers(self, obs: np.ndarray) -> np.ndarray:
        if self.raw:
            return obs[0] == 181
        region = (self._ys >= 155) & (self._ys <= 176)
        intact = (obs[-1] == 107) & region[:, None]
        nearby = abs(self._xs - np.array([[46], [78], [110]])) <= 5.5
        occupied = (nearby & intact.any(0)).sum(1) >= 2
        return nearby[occupied].any(0) & region[:, None]

    def _lead(self, x: np.ndarray, y: np.ndarray, count: int) -> np.ndarray:
        # Each reversal brings the target ten pixels nearer. At the
        # rocket's speed of 2 px/frame, skip five frames of flight on
        # each bounce. Include time lost to a partial step at the wall.
        span = max(1.0, 107.0 - (x.max() - x.min()))
        speed = _SPEED[count]
        pause = 5 * speed + _STRIDE[count] * 0.5
        wall = 133 - x.max() if self._march == 1 else x.min() - 26
        # Holding FIRE for four frames? Aim for the end of the press.
        # The cannon may still be waiting for its last rocket to land.
        distance = (_LAUNCH + (self.skip - 1) + (182.0 - y) * 0.5) * speed
        phase = span - wall + distance
        runs, across = np.divmod(phase, span + pause)
        displacement = np.where(
            runs % 2 == 0,
            np.minimum(span, across),
            np.maximum(0.0, span - across),
        )
        return x + self._march * (displacement - (span - wall))

    def _aim(self, obs: np.ndarray) -> None:
        bunker = self._bunkers(obs)
        x, y = self._fleet(obs[1 if self.raw else -1], bunker)
        if not x.size:
            self._cost = abs(_LANES - 110) + _FIRE_IN
            self._camp.fill(0)
            self._fire.fill(False)
            return
        count = min(len(x), 36)
        # Fire at the lowest surviving alien in each column.
        last = np.r_[x[1:] != x[:-1], True]
        x, y = x[last], y[last]
        all_targets = self._lead(x, y, count)
        target = all_targets[: len(_FIRE_IN)]
        error = abs(_LANES[:, None] - target[:, None, :])
        missed = np.maximum(0.0, error - 1.5)

        # The entire wave descends on a reversal. Once the lowest row
        # is close enough, a single reversal can end the game.
        height = y.max()
        urgency = 2 * (1 + 100 * max(0.0, (height - 146) / 16))
        threat = urgency * (height - y)
        stale = (bunker & (obs[0] == 181 if self.raw else obs[-1] > 45)).sum(0)
        cover = stale[(_LANES * self._sx).astype(int)] / self._sy
        self._cost = _FIRE_IN + 5 * cover + (threat + 6 * missed**2).min(2)
        future = all_targets[len(_FIRE_IN) :, None, :]
        out_of_bounds = abs(future - np.clip(future, 38, 120))
        short = abs(_LANES[:, None] - future) - _REACH[:, :, None]
        error = (np.maximum(out_of_bounds, short) - 1.5).clip(min=0)
        later = (_LATER[:, :, None] + threat + 6 * error**2).min((0, 2))
        self._cost[-1] = np.minimum(self._cost[-1], later)
        self._fire = (abs(_LANES - target[0, :, None]) <= 2.0).any(0)
        # A fresh bomb here could be too close for us to dodge on sight.
        eta = (181 - y).clip(min=0)
        distance = abs(_LANES[:, None] - x - 1.5)
        risk = (self.caution - distance).clip(min=0.0) * np.exp(-eta / 14)
        self._camp = 7 * ((_FIRE_IN >= eta)[:, None, :] * risk).max(2)

    def _shots(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offset = round(120 * self._sy)
        low = f[offset : round(196 * self._sy)]
        if self.raw:
            streak = low == 142
        else:
            streak = (low >= 17) & (low <= 75)
            streak[:, 2:-2] &= (low[:, :-4] == 0) & (low[:, 4:] == 0)
            streak[1:] &= streak[:-1]
        j, i = np.nonzero(streak)
        cols = np.flatnonzero(np.bincount(i) >= (4 if self.raw else 2))
        bottom = np.zeros(f.shape[1], int)
        np.maximum.at(bottom, i, j)
        return self._xs[cols], self._ys[bottom[cols] + offset]

    def _track(self, f: np.ndarray) -> None:
        x, y = self._shots(f)
        bombs, end = self._bombs
        end = end + self.skip
        same = (abs(x - bombs[:, None]) < 2.0) & (abs(y - end[:, None]) <= 3.0)
        keep = ~same.any(1) & (end > 145) & (end <= 202)
        new = same.any(0)
        for elapsed, (u, b) in enumerate(self._streaks, 1):
            close = abs(x - u[:, None]) < 1.5
            dy = y - b[:, None]
            new |= (
                close
                & (dy > 0)
                & (abs(dy - elapsed * self.skip) < (1 if self.raw else 3))
            ).any(0)
        self._streaks.appendleft((x, y))
        self._bombs = np.array([
            np.r_[x[new], bombs[keep]],
            np.r_[y[new], end[keep]],
        ])

    def _plan(self, at: float) -> int:
        bombs, end = self._bombs
        risk = self._camp.copy()
        if len(bombs):
            y = end + _FIRE_IN
            crosses = (y >= 181) & (y <= 207)
            overlap = (self.caution - abs(_LANES[:, None] - bombs)).clip(
                min=0.0
            )
            risk += crosses @ (400 * overlap**2).T

        # At four-frame intervals the cannon can move two pixels.
        # First minimize risk after taking the shot. This lets us wait
        # or cross behind a bomb without planning to take a hit.
        v = np.empty((2, len(_LANES)))
        v[0] = risk[-1]
        v[1] = v[0] + self._cost[-1]
        for hazard, aim in zip(risk[-2:0:-1], self._cost[-2:0:-1], strict=True):
            proceed = v + 0.12
            np.minimum(v[:, :-2], proceed[:, 2:], out=v[:, :-2])
            np.minimum(v[:, 2:], proceed[:, :-2], out=v[:, 2:])
            v += hazard
            np.minimum(v[1], v[0] + aim, out=v[1])
        values = np.interp(at + 2 * _DIRECTIONS, _LANES, v[1])
        values += 0.3 * abs(_DIRECTIONS - self._last)
        return int(_DIRECTIONS[values.argmin()])

    def move(self, obs: np.ndarray, step: int) -> int:
        """Time the next shot while moving toward a safe firing position."""
        f = obs[1 if self.raw else -1]
        if self._plan_at is None:
            # Watch the left column march from x=26 to x=27. Time
            # our four-frame steering cadence from that first march,
            # even when a different number of no-ops preceded it.
            columns, _ = self._fleet(f, self._bunkers(obs))
            if not columns.size or columns[0] < 26.5:
                return NOOP
            self._plan_at = step + 4 // self.skip - 1
        _, i = np.nonzero(f[185:195] == 132 if self.raw else f[74:78] >= 79)
        x = (
            self._xs[i].mean()
            if i.size
            else self._x + self._last * self.skip * 0.5
        )
        self._x = float(min(120, max(38, x)))
        at = self._x + self._last * 0.5
        self._track(f)
        if step >= self._plan_at:
            self._plan_at = step + 4 // self.skip
            self._aim(obs)
            self._last = self._plan(at)
        launch = self._x + 0.5 * self._last * (self.skip - 1)
        shoot = self._fire[min(120, max(38, round(launch))) - 38]
        return ((FIRE, RF, LF) if shoot else (NOOP, RIGHT, LEFT))[self._last]
