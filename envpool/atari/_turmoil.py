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

"""Clear traffic lanes and bring back the prizes in Turmoil."""

import numpy as np

from envpool.atari._controller import (
    EIGHT_WAY,
    FIRE,
    LF,
    NOOP,
    RF,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._paths import reflect
from envpool.atari._vision import coverage

# Look between the dividers. Distances are native pixels from the center.
_TOP = 39 + 21 * np.arange(7)
_ROWS = _TOP[:, None] * 2 // 5 + np.arange(6)
_X = (np.arange(84) + 0.5) * 160 / 84 - 80


def _stripes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = coverage(_TOP[:, None] + np.arange(13), 1, 210)
    printed = np.take_along_axis(rows, _ROWS[:, None], axis=-1)
    half = (236, 104, 121, 110, 110, 110)
    hull = np.rint((*half[::-1], 110, *half) @ printed)
    # Leave out the hull's two outer scanlines, where the engine flickers.
    steady = ~np.any(printed[:, (0, -1)], axis=1)
    bullet = np.rint((236, 110, 236) @ printed[:, 5:8])
    return hull[..., None], steady[..., None], bullet[..., None]


_HULL, _STEADY, _BULLET = _stripes()
_OTHER_LANES = ~np.eye(7, dtype=bool)


def _reachable(
    t: np.ndarray, lane: np.ndarray, pay: np.ndarray, cost: np.ndarray
) -> np.ndarray:
    """Best return from each square if we can move one lane per tick.

    The last axis lets us price the board under several assumptions
    about which enemies are still alive.
    """
    scores = np.full((len(cost) + 1, 7, pay.shape[-1]), -np.inf)
    np.maximum.at(scores, (t, lane), pay)
    scores[-1] = 0
    for i in range(len(cost) - 1, -1, -1):
        best = scores[i]
        walk = scores[i + 1] - cost[i]
        np.maximum(best, walk, out=best)
        np.maximum(best[1:], walk[:-1], out=best[1:])
        np.maximum(best[:-1], walk[1:], out=best[:-1])
    return scores


class Turmoil(Atari):
    """Choose two lanes to score in and a safe way to reach both."""

    task = "Turmoil-v5"
    actions = (NOOP, FIRE, *EIGHT_WAY, RF, LF)

    def __init__(self, *, continuous: bool = False, raw: bool = False) -> None:
        """List firing positions. Diagonals can hit in either lane."""
        super().__init__(continuous=continuous, raw=raw)
        depth = 6 if continuous else 9
        decay = 0.885 if continuous else 0.93
        self._speed_margin = 0.9 if continuous else 0.25
        self._prize_value = 20 if continuous else 12
        self._latest_departure = 48 if continuous else 24
        self._trip = 19 if continuous else 16
        self._shot_time = 5 if continuous else 7
        self._plan_from = 7 if continuous else 13
        offsets = [(0, 0)]
        if continuous:
            offsets.extend([(1, 0), (-1, 0), (0, -1), (0, 1)])
        self._shots = np.array([
            (t, j, j + a, j + b)
            for t in range(depth)
            for j in range(7)
            for a, b in offsets
            if 0 <= j + a < 7 and 0 <= j + b < 7
        ]).T
        self._clock = np.arange(depth + 1)[:, None]
        self._discount = decay ** np.arange(depth + 9)

    def _reset(self) -> None:
        self._lane = 6
        self._ship = 0.0
        self._dy = 0
        self._x = np.zeros(7)
        self._v = np.zeros(7)
        self._traffic = np.zeros(7, bool)
        self._lit = np.zeros(7, int)

        self._busy = np.zeros(7, int)
        self._tank = np.zeros(7, bool)
        self._ignore = np.zeros(7, bool)
        self._return_by = 0
        self._outbound = NOOP

    def _scan(self, image: np.ndarray) -> np.ndarray:
        lanes = image[_ROWS].astype(float)
        hull = (abs(lanes - _HULL) * _STEADY).max(1) <= 1
        row, col = np.nonzero(hull)
        if row.size:
            # A single exposure can show us in two lanes.
            front = -1 if self._dy > 0 else 0
            self._lane = int(row[front])
            self._ship = float(_X[col[front]])
        else:
            self._lane = max(0, min(6, self._lane + self._dy))

        # Some enemies have the same stripes as a shot, in a dimmer
        # shade. Require a full-bright column. Erase the half-lit
        # columns either side and any sliver leaving the screen.
        core = abs(lanes - _BULLET).max(1) <= 1
        beam = core.copy()
        beam[:, 1:] |= core[:, :-1]
        beam[:, :-1] |= core[:, 1:]
        beam[:, [0, -1]] |= ~lanes[:, :, [1, -2]].any(1)
        column = lanes.sum(1)
        ink = np.where(beam, 0, column)
        occupied = hull.any(1)
        occupied[self._lane] = True
        center = 0 if abs(self._ship) <= 5 else self._ship
        ink[(ink <= 4) | (occupied[:, None] & (abs(_X - center) < 8))] = 0

        amount = ink.sum(1)
        seen = amount > 0
        coast = reflect(self._x + self._v, -76, 76)
        x = np.where(seen, (ink @ _X) / np.maximum(amount, 1), coast)
        dx = x - self._x
        speed = np.where(self._v * dx > 0, (self._v + dx) / 2, dx)
        self._v = np.where(
            self._traffic & (abs(dx) < 21), speed, -2 * np.sign(x)
        )
        self._x = x
        self._traffic = seen | (self._traffic & occupied & (abs(x) < 12))

        torso = (lanes[:, 2:4].sum(1) * (ink > 0)).sum(1)
        self._tank = np.where(seen, amount > 2500, self._tank)
        # Ghosts are hollow. Explosions are bright in the middle.
        ghost = (torso <= 0.34 * amount) & ~self._tank
        debris = (amount >= 1800) & (torso > 0.455 * amount)
        self._ignore = np.where(seen, ghost | debris, self._ignore)

        # The prize pulses in either dock. Weigh both shapes and
        # their superposition and check their center of mass.
        ends = np.stack((column[:, :6], column[:, -6:][:, ::-1]), axis=1)
        sizes = ends.sum(2)
        moment = ends @ (_X[:6] + 80)
        dock = abs(moment - sizes * [6, 5]) < 0.12 * sizes
        lit = dock & (abs(sizes[..., None] - [480, 928, 1408]).min(2) < 8)
        prize = lit.any(1)
        self._lit = np.where(prize, 1 + self._lit, 0)
        self._x = np.where(prize, np.where(lit[:, 0], -74.0, 75.0), self._x)
        self._v[prize] = 0.0
        return prize

    def _plan(self, prize: np.ndarray, step: int) -> tuple[int | None, int]:
        """Return a lane to shoot into (if any) and one to move to."""
        x, v, clock, lane = self._x, self._v, self._clock[:-1], self._lane
        path = reflect(x + (self._clock + 0.4) * v, -76, 76)
        here, there = path[:-1], path[1:]
        clearance = np.minimum(abs(here), abs(there))
        room = 11 + self._speed_margin * abs(v)
        cost = np.where(self._traffic, 20 * np.maximum(0, room - clearance), 0)

        # Shots travel about 16 pixels per tick. Allow time to catch
        # a tank from behind before it reaches the wall and turns.
        rear = (here * (there - here) > 0) & (abs(here) + 4 * abs(v) < 84)
        due = np.where(
            prize,
            self._lit + clock <= self._latest_departure,
            (rear | ~self._tank) & (abs(here) > 11),
        )
        due &= self._traffic & (step + clock >= self._busy)

        t, j, start, end = self._shots
        clears = (end == j) & ~self._ignore[j]
        legal = (
            due[t, j]
            & (~prize[j] | (start == end))
            & (clears | (cost[t, end] == 0))
        )
        t, j, start, end = self._shots[:, legal]
        pickup = prize[j]
        value = np.where(
            pickup, self._prize_value, np.where(self._ignore[j], 0.08, 1.0)
        )
        value *= self._discount[t + np.where(pickup, 9, 1)]

        # Price the best reachable second shot on a different target.
        # Plan on a kill. Check the lane again in the next image.
        crossing = cost[..., None]
        offers = np.where(_OTHER_LANES[j], value[:, None], -np.inf)
        second = _reachable(t, start, offers, crossing * _OTHER_LANES)
        # A round trip to the dock lasts longer than this forecast.
        value += np.where(pickup, 0, second[t + 1, end, j])

        scores = _reachable(t, start, value[:, None], crossing)
        walk = scores[1, :, 0] - cost[0]
        dest = max(
            (lane, max(0, lane - 1), min(6, lane + 1)), key=lambda k: walk[k]
        )
        now = np.flatnonzero((t == 0) & (start == lane))
        if now.size and abs(self._ship) <= 7:
            shot = now[value[now].argmax()]
            if value[shot] >= walk[dest]:
                return int(j[shot]), int(end[shot])
        return None, dest

    def move(self, obs: np.ndarray, step: int) -> int:
        """Turn home when the prize disappears just ahead of the bow."""
        image = obs[-1]
        if (image[18] > 0).sum() > 60:  # flash between waves
            self._reset()
            return FIRE
        prize = self._scan(image)
        self._dy = 0
        if self._outbound:
            dock = 2 if self._outbound == LF else -3
            if step < self._return_by and image[_ROWS[self._lane], dock].any():
                return self._outbound
            self._outbound = NOOP
        home = LF if self._ship > 0 else RF
        if abs(self._ship) > self._plan_from:
            return home
        target, dest = self._plan(prize, step)
        self._dy = dest - self._lane
        if abs(self._ship) > 7:
            return direction(round(-self._ship), self._dy) if self._dy else home
        if target is None:
            return direction(0, self._dy)
        fire = with_fire(direction(1 if self._x[target] > 0 else -1, self._dy))
        if prize[target]:
            self._outbound = fire
            self._return_by = step + 11
        self._busy[target] = step + (
            self._trip if prize[target] else self._shot_time
        )
        return fire
