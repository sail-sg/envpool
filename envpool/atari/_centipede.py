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

"""Defend the bottom row of the mushroom garden."""

from functools import lru_cache

import numpy as np

from envpool.atari._controller import Atari, direction, with_fire
from envpool.atari._paths import reflect
from envpool.atari._vision import associate, coverage, spans

_BANK = np.arange(-1, 2)[:, None]
_TIME = np.arange(1, 13, 2)[:, None, None] / 4
_COLUMNS = (np.arange(84) + 0.5) * 160 / 84 - 0.5


@lru_cache
def _garden() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Twenty lanes, nine scanlines apart. A mushroom cap occupies
    # the last three scanlines. The wand and its shots light all nine.
    # Fit their brightness independently in each column, then subtract
    # them to see the insects. This works when the level changes color.
    lanes = 9 * np.arange(20)
    caps = coverage(7 + lanes, 3, 210)
    sparks = coverage(1 + lanes, 9, 210)
    stamps = np.concatenate((caps, sparks))[:, :73].T
    insects = coverage(5 + lanes, 6, 210)[:, :73]
    return stamps, np.linalg.pinv(stamps), insects


def _read(
    frame: np.ndarray, center: float, bank: int
) -> tuple[float, bool, np.ndarray, np.ndarray]:
    background, lens, lanes = _garden()
    sky = frame[:73].astype(float)
    emit = lens @ sky
    wand = emit[-1]
    at, best = center, np.inf
    for i, j in spans(wand > 11):
        band = wand[i:j]
        mass = float(band.sum())
        if mass >= 58:
            x = float(band @ _COLUMNS[i:j]) / mass
            if abs(center - x) < best:
                at, best = x + 0.5 * bank, abs(center - x)

    signal = lanes @ np.maximum(0, abs(sky - background @ emit) - 1.5)
    occupied = np.zeros((20, 85), bool)
    occupied[:, :84] = signal > 5
    bugs = []
    for a, b in spans(occupied.ravel()):
        row, i = divmod(int(a), 85)
        j = i + int(b - a)
        if signal[row, i:j].sum() >= 13:
            bugs.append((
                (i + j) * 80 / 84 - 0.5,
                8 + 9 * row,
                (j - i) * 80 / 84,
            ))
    return (
        at,
        bool(best < 8),
        np.asarray(bugs).reshape(-1, 3).T,
        (emit[:20] > 24).cumsum(0),
    )


def _follow(
    seen: np.ndarray, previous: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x, y, w = seen
    a, b, width, u, v, n, age = previous
    error = (
        abs((a + u)[:, None] - x)
        + abs((b + v)[:, None] - y)
        + 0.5 * abs(width[:, None] - w)
    )
    pairs, lost, _ = associate(
        len(a),
        len(x),
        (
            (float(error[i, j] + age[i]), i, j, ())
            for i, j in zip(*np.where(error < 20), strict=True)
        ),
    )
    tracks = np.zeros((7, len(x)))
    tracks[:3] = seen
    for i, j, _ in pairs:
        gain = 0.6 if n[i] else 1
        tracks[3:6, j] = (
            u[i] + gain * (x[j] - a[i] - u[i]),
            v[i] + 0.35 * (y[j] - b[i] - v[i]),
            n[i] + 1,
        )
    # When the spider moves into our row, a centipede traveling along
    # it can disappear for several frames, even at a different x.
    # Coast only through that occlusion, until the next turn at most.
    if len(lost) and 179 in y:
        entered = any(b[i] < y[j] == 179 and n[i] for i, j, _ in pairs)
        keep = [
            i
            for i in lost
            if b[i] == 179
            and n[i] >= 3
            and abs(v[i]) <= 1
            and abs(u[i]) >= 1
            and (age[i] or entered)
            and age[i] < 4
            and 17 <= a[i] + u[i] <= 142
        ]
        if keep:
            unseen = previous[:, keep]
            unseen[0] += unseen[3]
            unseen[6] += 1
            return np.column_stack((tracks, unseen)), unseen
    return tracks, tracks[:, :0]


class Centipede(Atari):
    """Lead the lowest insect and slip past it if cornered."""

    task = "Centipede-v5"

    def _reset(self) -> None:
        self._x = 77.0
        self._bank = self._held = 0
        self._bugs = np.empty((7, 0))
        self._leap: tuple[int, int] | None = None

    def _lead(
        self,
        here: float,
        stride: np.ndarray,
        spot: np.ndarray,
        caps: np.ndarray,
    ) -> int:
        cost = 0.2 * abs(spot[:, 0] - 79)

        if self._bugs.size:
            x, y, w, u, v, n, age = self._bugs
            height = 176 - y
            flight = np.maximum(0.25, height / 36)
            head = x + np.sign(u) * np.maximum(0, w - 2)
            delay = 1 + np.maximum(0, abs(head + flight * u - spot) - 3) / 10
            aim = reflect(head + (flight + delay) * u, 17.0, 142.0)
            line = reflect(head + u * (1 + flight), 17.0, 142.0)
            miss = abs(spot - line)
            lead = (
                abs(spot - aim) / 9
                + 10 * flight
                - 1.5 * ((miss <= 2) & (n >= 1))
                + 32 * age  # Avoid chasing a target we can no longer see.
            )

            across = (here + stride * _TIME).clip(17, 141)
            beside = abs(across - (x + u * _TIME)) - w - 2
            below = abs(height - v * _TIME) - 7
            risk = np.maximum(0, 5 - np.maximum(beside, below)) / (0.5 + _TIME)

            # When its head hits an edge, it reverses and drops
            # into the next lane. Don't wait until we see it turn.
            nose = head + u * _TIME
            meets_wall = (nose < 17.0) | (nose > 142.0)
            step_down = np.maximum(0, height - 9 - v * _TIME) - 7
            edge = abs(across - reflect(nose, 17.0, 142.0)) - 4
            also = (
                meets_wall
                * np.maximum(0, 8 - np.maximum(step_down, edge))
                / (0.5 + _TIME)
            )
            risk = np.maximum(risk, also)

            # Can we shoot it before it crosses our path?
            lane = (y // 9).astype(int)
            col = np.rint((spot + 0.5) * 84 / 160 - 0.5).astype(int)
            clear = caps[19, col] == caps[lane, col]
            now = (abs(here - head - flight * u) < 5) & clear[1]
            lined = (miss < 5) & clear
            impact = np.where(now, flight, np.where(lined, 1 + flight, np.inf))
            risk *= 1 - 0.8 * (_TIME > impact + 0.2)
            cost = 0.2 * cost + lead.min(1) + 2 * risk.max((0, 2)) ** 2

        return int(cost.argmin()) - 1

    def _escape(self, here: float, stride: int, unseen: np.ndarray) -> int:
        corner = min(here - 17, 141 - here) < 7
        # In the open, stand our ground and shoot if we can see the insect.
        threats = self._bugs if corner else unseen
        if not threats.size:
            return 0
        x, y, w, u, _, n, _age = threats
        speed = u - 0.5 * stride
        distance = abs(x - here) - w - 2
        close = (176 - y < 12) & (distance <= 3 * abs(speed))
        approaching = close & (n > 0) & ((here - x) * speed > 0)
        if not approaching.any():
            return 0
        if corner:
            return 1 if here < 79 else -1
        i = int(np.argmin(np.where(approaching, distance, np.inf)))
        return 1 if x[i] > here else -1

    def move(self, obs: np.ndarray, step: int) -> int:
        """Guard the bottom row and climb over insects that block our escape."""
        here, bottom, seen, caps = _read(obs[-1], self._x, self._bank)
        self._bugs, unseen = _follow(seen, self._bugs)
        speed = min(12, 1 + 2 * self._held)
        stride = _BANK * speed
        spot = (here + stride).clip(17, 141)
        if self._leap is None:
            jump = self._escape(here, speed * self._bank, unseen)
            if jump:
                self._leap = step, jump

        bank = None
        vertical = 0
        if self._leap:
            start, heading = self._leap
            age = step - start
            if bottom and age > 4:
                self._leap = None
            else:
                # Go up and around. Descend until we see the wand
                # back in its firing position.
                if age < 4:
                    bank = heading
                vertical = int(age >= 3) - int(age < 2)
        if bank is None:
            bank = self._lead(here, stride, spot, caps)
        self._x = float(spot[bank + 1, 0])
        self._bank = bank
        self._held = self._held + 1 if bank else 0
        return with_fire(direction(bank, vertical))
