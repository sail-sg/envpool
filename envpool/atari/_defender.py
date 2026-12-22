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

"""Guide a Defender laser after it leaves the ship."""

from typing import NamedTuple

import numpy as np

from envpool.atari._controller import RF, Atari, direction, with_fire
from envpool.atari._vision import associate, boxes


class _Contact(NamedTuple):
    x: float
    y: float
    alien: bool = True
    vx: float = 0
    vy: float = 0
    age: int = 0


_Where = tuple[float, float]


def _read(
    sky: np.ndarray, ship: _Where
) -> tuple[list[_Contact], _Where | None]:
    u, v = ship
    contacts = []
    beam = None
    width = 0
    for i, j, w, h in boxes(sky > 3):
        x, y = (i + w / 2) * 160 / 84, (j + 16 + h / 2) * 2.5
        if w < 11:
            # The ship and its exhaust can reappear in the second
            # of the two exposures, even if a laser is still visible.
            if abs(x - u) > 13 or abs(y - v) > 7:
                # Two exposures of a tumbling 2-by-2 bullet can span
                # several columns. It still carries much less light
                # than a Lander or a Mutant.
                alien = bool(sky[j : j + h, i : i + w].sum() >= 485)
                contacts.append(_Contact(x, y, alien))
        elif h <= 5 and w > width:
            light = sky[j : j + h, i : i + w].sum(1)
            center = np.arange(h) @ light / light.sum()
            beam = x, (j + 16.5 + center) * 2.5
            width = w
    return contacts, beam


def _track(
    old: list[_Contact], now: list[_Contact], scroll: float
) -> list[_Contact]:
    predicted = [
        p._replace(x=p.x + p.vx - scroll, y=p.y + p.vy, age=p.age + 1)
        for p in old
    ]
    offers = []
    for i, p in enumerate(predicted):
        for j, q in enumerate(now):
            dx, dy = q.x - p.x, q.y - p.y
            error = abs(dx) + abs(dy) + 8 * (p.alien != q.alien)
            if error <= 23:
                offers.append((error, i, j, (dx, dy)))
    matches, missing, fresh = associate(len(old), len(now), offers)
    result = [now[j] for j in fresh]
    for i, j, (dx, dy) in matches:
        p, q = old[i], now[j]
        result.append(
            q._replace(
                vx=max(-5, min(5, p.vx + 0.45 * dx)),
                vy=max(-6, min(6, p.vy + 0.45 * dy)),
            )
        )
    result.extend(predicted[i] for i in missing if predicted[i].age <= 5)
    return result


_MOVES = np.array([(x, y) for x in (1, -1, 0) for y in (0, -1, 1)])
_T = np.arange(1, 9)[:, None, None] / 4


_Flight = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class Defender(Atari):
    """Steer the beam through its target and out of incoming fire."""

    task = "Defender-v5"

    def _launch(self) -> None:
        self._x = 34
        self._y = 130.0
        self._face = 1
        self._rise = self._search = self._course = 0
        self._dry = 6
        self._speed = 0.0
        self._sky: list[_Contact] = []
        self._trigger = False

    def _reset(self) -> None:
        """Wait for the first shot, which reveals the helm's phase."""
        self._clock: int | None = None
        self._launch()

    def _routes(self) -> np.ndarray:
        if any(p.alien and not p.age for p in self._sky):
            self._search = self._course = 0
        else:
            # A whole lap without seeing an enemy? The last one
            # might be keeping pace. Try meeting it head-on.
            self._search += 1
            if self._search == 4:
                self._course = self._face
            elif self._search == 74:
                self._course = -self._course
                self._search = 5
        if not self._course:
            return _MOVES
        return _MOVES[:3] if self._course > 0 else _MOVES[3:6]

    def _flight(self, moves: np.ndarray, slot: int) -> _Flight:
        # The helm responds only once in sixteen TV frames. Even
        # when we release the joystick, the camera keeps moving to
        # show us what's ahead of the ship.
        bank, climb = moves.T[:, :, None]
        face = np.where((slot < 4) & (bank != 0), bank, self._face)
        first = min(2, slot // 2 + 1)
        pivot = max(34, min(133, self._x - self._face * first))
        x = (pivot - face * (2 - first)).clip(34, 133)
        thrust = np.where(bank, self._speed + bank, self._speed * 0.83)
        y = (self._y + 4 * climb).clip(46, 166)
        return x, y, face, thrust.clip(-8, 8)

    def _aim(
        self,
        beam: _Where | None,
        moves: np.ndarray,
        flight: _Flight,
    ) -> tuple[int, bool]:
        if not self._sky:
            patrol = 3 * (not self._course and self._face < 0) + (self._y > 150)
            return patrol, not self._trigger
        x, y, alien, vx, vy, age = np.array(self._sky).T
        ux, uy, face, speed = flight
        gap = x + vx - speed - ux
        dist, side = abs(gap), np.sign(gap)
        height = y + vy - uy

        # Time to bring a contact onto the screen and within reach
        # of the beam. We can climb four TV rows per decision.
        room = np.where(side > 0, 155 - ux, ux - 4)
        entry = np.maximum(0, dist - room) / np.maximum(2, 8 - side * vx)
        when = (
            np.maximum(entry, (abs(height) - 3) / 4)
            + np.minimum(dist, room) / 40
        )
        intercept = (y + vy * (1 + 0.8 * np.minimum(15, when))).clip(45, 153)
        turns = side != face
        cost = (
            np.maximum(entry, (abs(intercept - uy) - 1) / 4)
            + np.minimum(dist, room) / 45
            + 5 * turns
            + 2 * age
        )
        cost += 500 * (alien == 0)

        eligible = (age < 3) & ~turns & (entry < 1)
        wait = cost
        if beam is not None:
            # Even a shot already in flight follows us vertically.
            depth = self._face * (beam[0] - self._x) + 28
            travel = np.maximum(0, (dist - depth - 21) / 28)
            on_course = (dist >= depth - 20) & (face == self._face)
            keep = on_course & (abs(height + vy * travel) <= 5.5)
            wait = cost - 8 * (eligible & keep) / (travel + 1)
        shoot = wait
        if not self._trigger:
            eta = np.maximum(0, (dist - 39) / (28 + side * (speed - vx)))
            hit = eligible & (abs(height + vy * eta) < 5.5)
            shoot = cost - 8 * hit / (eta + 1)
        hold, pull = wait.min(1), shoot.min(1)

        # Check all eight game frames for collisions along the path.
        across = (self._x + (ux - self._x) * _T).clip(34, 133)
        altitude = (self._y + (uy - self._y) * _T).clip(46, 166)
        dx = abs(x + (vx - speed) * _T - across)
        dy = abs(y + vy * _T - altitude)
        danger = np.maximum(0, 9 + 2 * alien - np.maximum(dx, dy))
        risk = (danger / (1 + _T)).max((0, 2))
        bank = moves[:, 0]
        loss = (
            np.minimum(hold, pull)
            + 4 * risk**2
            + 1.25 * (bank != self._face)
            + 0.5 * (bank == 0)
        )
        k = loss.argmin()
        return int(k), bool(not self._trigger and pull[k] <= hold[k])

    def move(self, obs: np.ndarray, step: int) -> int:
        """Find the next alien and fly the beam through it."""
        f = obs[-1]
        sky = f[16:62]
        if self._clock is not None:
            self._clock = (self._clock - 4) % 16
        else:
            # We hold right and fire during takeoff. The front of
            # that first laser tells us precisely how many frames
            # have passed since launch, even between decisions.
            for x, _, w, _ in boxes(sky[34:39] > 3):
                if w >= 14:
                    age = round(((x + w) * 160 / 84 - 68) / 7)
                    self._clock = (3 - age) % 16
                    break
            else:
                return RF

        # The ship appears before the controls come alive.
        # Wait for a contact inside the scanner rim.
        active = f[6:14, 26:58].any()
        blank = not sky.any()
        if self._dry == 6 and (blank or not active):
            return RF
        # The scanner can stay active after we lose a ship.
        # Between waves the number is alone in the sky.
        banner = not active and sky.sum() == sky[12:16, 37:46].sum()
        self._dry = self._dry + 1 if blank or banner else 0
        if self._dry >= 6:
            self._launch()
            return RF

        contacts, beam = _read(sky, (self._x, self._y))
        self._sky = _track(self._sky, contacts, self._speed)
        if beam:
            self._y = beam[1] + self._rise
        moves = self._routes()
        xs, altitude, face, speed = options = self._flight(moves, self._clock)
        k, self._trigger = self._aim(beam, moves, options)
        bank, self._rise = moves[k].tolist()
        self._x, self._y = int(xs[k, 0]), float(altitude[k, 0])
        self._face, self._speed = int(face[k, 0]), float(speed[k, 0])
        button = direction(bank, self._rise)
        return with_fire(button) if self._trigger else button
