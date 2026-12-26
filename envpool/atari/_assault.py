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

"""Intercept the moving aliens and use the side guns on landed fireballs."""

from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UP,
    Atari,
    direction,
)
from envpool.atari._paths import reflect

_X = (np.arange(84) + 0.5) * 160 / 84 - 0.5
_DELAY = np.arange(10)[:, None]
_DRIVE: np.ndarray = 8 * np.arange(-9, 10)


def _center(glow: np.ndarray, window: slice = slice(None)) -> float:
    return float(glow[window] @ _X[window] / max(1, glow[window].sum()))


def _falling(sky: np.ndarray) -> tuple[float | None, bool, bool]:
    """Distinguish incoming single missiles from the brighter vertical shots."""
    light = sky.sum(1)
    thick = np.flatnonzero(light > 198)
    if thick.size:
        return _center(sky[thick].sum(0)), True, thick[-1] >= 17

    thin = np.flatnonzero((light >= 58) & (light <= 102))
    if thin.size >= 3:
        band = sky[thin].sum(0)
        j = int(band.argmax())
        window = slice(max(0, j - 1), j + 2)
        if band[window].sum() >= 150:
            return _center(band, window), False, False
    return None, False, False


class _Alien(NamedTuple):
    x: float
    speed: float
    streak: int


class Assault(Atari):
    """Drive to where a vertical shot will meet one of the three attackers."""

    task = "Assault-v5"
    actions = (NOOP, FIRE, UP, RIGHT, LEFT, RF, LF)

    def _reset(self) -> None:
        self._gun = 79.0
        self._turn = self._ready = self._bobbing = self._split_for = 0
        self._side = -50
        self._targets: dict[int, _Alien] = {}
        self._landed: tuple[int, float] | None = None

    def _track(self, f: np.ndarray) -> None:
        """Track each altitude separately. Later invaders can split in two."""
        bands = f[21:51].reshape(3, 10, 84)[:, :4].sum(1)
        low = f[37:45].sum(0)
        dots = np.flatnonzero(low > 65)
        if dots.size >= 7 and np.diff(dots).max() >= 3 and f[16:36].sum() < 250:
            self._bobbing += 1
        elif self._bobbing:
            self._bobbing -= 1
        if self._bobbing >= 12:
            self._split_for = 70

        split = self._split_for > 0
        if split:
            bands[-1] = low
        last, self._targets = self._targets, {}
        for i, band in enumerate(bands):
            if np.count_nonzero(band > 65) < 4 - split:
                continue
            col = int(np.correlate(band, np.ones(8), "same").argmax())
            x = _center(band, slice(max(0, col - 5), col + 6))
            old = last.get(i)
            if old and 1.6 < abs(x - old.x) < 12:
                v = x - old.x
                age = old.streak + 1 if old.speed * v > 0 else 1
                self._targets[i] = _Alien(x, v, age)
            else:
                self._targets[i] = _Alien(x, 0, 0)

    def _aim(self, step: int) -> tuple[int, bool]:
        """Leave time to cool down. Stay far enough infield to dodge either way."""
        gun = self._gun + _DRIVE
        legal = (
            (abs(_DRIVE) <= _DELAY * 8)
            & (gun >= 35)
            & (gun <= 124)
            & (step + _DELAY >= self._ready)
        )
        value = np.zeros(legal.shape)
        split = self._split_for > 0
        self._split_for -= split
        for i, (x, v, age) in self._targets.items():
            if not age:
                continue
            # Account for rebounds while the shot travels to the alien's row.
            eta = _DELAY + (28, 22, 17)[i] / 4 + split
            hit = reflect(x + v * eta, 11, 149)
            chance = np.maximum(0, 1 - ((hit - gun) / 7.5) ** 2)
            weight = (0.45 + 0.35 * i) * min(1, 0.66 * age)
            np.maximum(value, chance * weight / (eta + 0.8 * _DELAY), out=value)
        value[~legal] = 0
        t, j = divmod(int(value.argmax()), len(gun))
        dx = (gun[j] if value[t, j] > 0 else 79) - self._gun
        return int(dx > 3) - int(dx < -3), bool(not t and value[t, j] > 0.022)

    def move(self, obs: np.ndarray, step: int) -> int:
        """Shoot up to score and sideways to defend the cannon."""
        f = obs[-1]
        last, self._turn = self._turn, 0
        # The sky flashes after a hit on our cannon.
        if f[60, 10] and f[62, 60] and f[65, 27]:
            self._gun = 79.0
            self._targets.clear()
            self._landed = None
            return NOOP

        body = f[72:74].sum(0)
        match = np.correlate(body, [0.5, 1, 1, 1, 0.5], "same")
        j = int((match - 4 * abs(_X - self._gun)).argmax())
        if match[j] < 390:
            return NOOP
        center = _center(body, slice(max(0, j - 3), j + 3))
        gun = self._gun = center + 1.8 * last
        self._track(f)
        turn, shoot = self._aim(step)
        heat = np.count_nonzero(f[78, 48:] > 20)

        missile, wide, landing = _falling(f[46:70])
        if missile is not None:
            gap = gun - missile
            limit = 27 if wide else 13
            if abs(gap) < limit or abs(gap + 8 * turn) < limit - 3:
                turn = 1 if gap >= 0 else -1
                if abs(gap) >= limit - 3:
                    turn = 0
                elif missile < 40 and (gap > -10 or missile < 24):
                    turn = 1
                elif missile > 120 and (gap < 10 or missile > 136):
                    turn = -1
                shoot = False
            if landing:
                self._landed = step, missile

        # A fireball turns toward us after landing. Aim the side gun
        # back at it, even when we're driving away.
        if self._landed is not None:
            floor = f[71:74].sum(0, dtype=float)
            sparks = np.maximum(floor - 155, 0)
            sparks[abs(_X - gun) < 8] = 0
            glowing = sparks.sum()
            time, x = self._landed
            if glowing > 175 and abs((current := _center(sparks)) - x) < 17:
                time, x = self._landed = step, current
            gap = gun - x
            can_fire = step >= self._side + 7 and heat < 31
            if step > time + 2:
                self._landed = None
            elif can_fire and glowing > 165 and (heat < 14 or abs(gap) < 22):
                self._side = step
                return LF if gap > 0 else RF
            else:
                turn = (1 if gap > 0 else -1) if abs(gap) < 40 else 0
                shoot = shoot and abs(gap) > 23

        if shoot and heat < 15:
            self._ready = step + 10
            return UP
        self._turn = turn
        self._gun = gun + 8 * turn
        return direction(turn, 0)
