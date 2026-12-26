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

"""Guard the convoy by taking long shots and dodging split missiles."""

from typing import NamedTuple

import numpy as np

from envpool.atari._controller import Atari, direction, with_fire
from envpool.atari._vision import boxes


class _Flight(NamedTuple):
    """A helicopter, a jet, or a missile on the desert backdrop."""

    x: float
    y: float
    kind: int  # helicopter (+1), jet (-1), or missile (0)
    vx: float = 0
    vy: float = 0
    moving: bool = False
    missing: bool = False


def _objects(
    frame: np.ndarray,
) -> tuple[list[tuple[float, float]], list[_Flight]]:
    # The player's gold helicopter is wide and dimmer than the white
    # enemy helicopters. Dark jets can lose strokes during pooling.
    air = frame[23:64, 5:].astype(np.int16) - 131
    choppers = []
    ships = []
    missiles = []
    for sign in (1, -1):
        for x, y, w, h in boxes(air * sign > 5):
            blob = air[y : y + h, x : x + w] * sign
            mass = blob.sum()
            if not 8 <= mass <= 1900 or w > 15 or h > 8:
                continue
            u = (x + 5 + w / 2) * 160 / 84 - 0.5
            v = (y + 23 + h / 2) * 2.5 - 0.5
            if sign > 0 and w >= 7 and mass > 375 and blob.max() <= 65:
                choppers.append((u, v))
            elif h >= 2 and (
                w >= 3
                and sign > 0
                and mass > 155
                or 2 <= w <= 8
                and sign < 0
                and mass > 55
            ):
                ships.append(_Flight(u, v, sign))
            elif w <= 3 and h <= 3 and sign > 0 and mass >= 17:
                missiles.append(_Flight(u, v, 0))
    return choppers, ships + missiles


def _track(
    previous: list[_Flight], seen: list[_Flight], x: float, speed: int
) -> list[_Flight]:
    """Pair the closest sightings and bridge a single missing picture."""
    tracks = []
    for obj in seen:
        u, v, k = obj.x, obj.y, obj.kind
        last = min(
            (p for p in previous if p.kind == k),
            key=lambda p: abs(p.x + p.vx - u) + 2 * abs(p.y + p.vy - v),
            default=None,
        )
        if last and abs(last.x + last.vx - u) < 24 and abs(v - last.y) < 11:
            previous.remove(last)
            dx, dy = u - last.x, v - last.y
            if last.moving:
                dx = 0.35 * last.vx + 0.65 * dx
                dy = 0.4 * last.vy + 0.6 * dy
            tracks.append(_Flight(u, v, k, dx, dy, True))
        else:
            tracks.append(_Flight(u, v, k, -speed if u > x else speed))
    for target in previous:
        if not target.missing and target.moving and abs(target.x - x) < 60:
            tracks.append(
                target._replace(
                    x=target.x + target.vx, y=target.y + target.vy, missing=True
                )
            )
    return tracks


class ChopperCommand(Atari):
    """Hover facing right, then turn away when a missile splits overhead."""

    task = "ChopperCommand-v5"

    def _reset(self) -> None:
        """Start on the right before the game positions the helicopter."""
        self.x, self.y = 142.0, 107.0
        self._tracks: list[_Flight] = []
        self._last = self._turn = self._return = self._escape = 0

    def _climb(self) -> int:
        """Compare climbing, hovering and descending against incoming paths."""
        # We can climb or descend about four TV pixels per decision.
        # A close pass in the next four frames costs the most.
        costs = [0.0, 0.0, 0.0]
        aims = []
        for u, v, kind, vx, vy, _, missing in self._tracks:
            dx = u - self.x
            if kind and dx >= 25 and not missing and (vx >= 0 or dx > abs(vx)):
                height = v + 1.35 * vy
                aims.append((abs(height - self.y) + dx * 0.1, height))
            if abs(dx) > 91 or abs(self.y - v) > 44:
                continue
            width, clearance = (14, 9) if kind else (10, 7)
            for dt in range(1, 5 if kind else 6):
                height = v + vy * dt * 0.8
                column = u + vx * dt
                if kind and u >= 8 and column < 9 and dt < 4 and self.x < 40:
                    # An aircraft can turn back just as it leaves the screen.
                    column = 17 - column
                offset = abs(column - self.x)
                if (
                    offset > width + abs(vx) * 0.18
                    or abs(height - self.y) > 17 + 4 * dt
                ):
                    continue
                for j, direction_y in enumerate((-1, 0, 1)):
                    predicted = max(
                        62, min(156, self.y + direction_y * (4 * dt - 0.45))
                    )
                    overlap = max(0.0, clearance - abs(predicted - height))
                    costs[j] += (
                        overlap**2 * (1 - 0.2 * (offset / width)) / dt**1.4
                    )
        goal = min(aims)[1] if aims else 101.0
        desired = int(goal > self.y + 1.7) - int(goal < self.y - 1.7)
        if max(costs) <= 0.001:
            return desired
        return min(
            (-1, 0, 1),
            key=lambda d: (
                costs[d + 1]
                + abs(d - desired) * (1 if d else 1.2)
                + 0.25 * abs(d - self._last)
            ),
        )

    def move(self, obs: np.ndarray, step: int) -> int:
        """Get clear of vertically splitting warheads before aiming again."""
        own, seen = _objects(obs[-1])
        if own:
            self.x, self.y = min(
                own, key=lambda z: abs(z[0] - self.x) + abs(z[1] - self.y)
            )
        # Initial speed estimate for a new contact. Subsequent sightings
        # measure its velocity directly.
        self._tracks = _track(
            self._tracks, seen, self.x, 8 if step < 3399 else 14
        )
        if not self._turn and not self._return:
            for p in self._tracks:
                if p.kind or not p.moving or p.missing:
                    continue
                if (
                    abs(p.vx) <= 3
                    and abs(p.x - self.x) <= 9
                    and abs(p.y - self.y) <= 35
                    and abs(p.vy) > 2
                    and p.vy * (self.y - p.y) > 0
                ):
                    self._turn = 3
                    self._escape = 1 if self.y > p.y else -1
                    break
        if self._turn:
            self._turn -= 1
            self._return = 7
            return with_fire(direction(-1, self._escape))
        self._last = self._climb()
        right = int(self._return > 0)
        self._return -= right
        return with_fire(direction(right, self._last))
