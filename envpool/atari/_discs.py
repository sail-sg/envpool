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

"""Dodge the incoming discs in TRON Deadly Discs."""

from math import hypot

import numpy as np

from envpool.atari._controller import NOOP, Atari, direction, with_fire
from envpool.atari._vision import boxes

# Try the centre and all eight directions. A diagonal covers less
# ground along each axis than a straight run.
_MOVES = (
    (0, 0),
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
)
_Blob = tuple[int, int, int, int]
_Sighting = tuple[float, float, bool]


def _center(box: _Blob) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2, y + h / 2


class Trondead(Atari):
    """Line up throws on the move and sidestep returning fire."""

    task = "Trondead-v5"

    def _reset(self) -> None:
        self.x, self.y = 33.0, 23.0
        self.dx = self.dy = 0
        self.thrown = -50
        self.faded = 0
        self.history: list[list[_Sighting]] = []

    def _velocity(self, x: float, y: float, disc: bool) -> tuple[float, float]:
        # A single frame's rounding error can look like a change of
        # direction. Prefer longer baselines while a match is plausible.
        frames = 3 if disc else 4
        for age in range(min(len(self.history), frames), 0, -1):
            distance, u, v = min(
                (
                    (hypot(x - u, y - v), u, v)
                    for u, v, small in self.history[-age]
                    if small == disc
                ),
                default=(99.0, x, y),
            )
            if distance <= (
                4 if age == 1 else age * (2.7 if disc else 0.7) + 1
            ):
                return (x - u) / age, (y - v) / age
        return 0.0, 0.0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Aim for where a warrior will be when the disc arrives."""
        # Ignore the doors and scoreboard. The arena is grey (142).
        # Warriors turn from light green to dark green in wave two.
        # Track the player by continuity as the colours change.
        arena = obs[-1, 19:66, 9:75]
        dark = sorted(
            boxes(arena < 140, gap=2), key=lambda b: b[2] * b[3], reverse=True
        )
        px, py = self.x + self.dx, self.y + self.dy
        bodies = [b for b in dark if b[3] >= 4]
        bright = list(boxes(arena > 144, gap=2))

        def delta(box: _Blob) -> float:
            u, v = _center(box)
            return hypot(u - px, v - py) + 0.4 * abs(box[3] - 6)

        if not bodies:
            return NOOP
        me = min(bodies, key=delta)
        if delta(me) > 10:
            # We don't normally travel ten pixels in one observation.
            # A partially obscured player can be just three pixels high,
            # and after four hits the player is brighter than the floor.
            bodies.extend(b for b in dark if b[3] == 3 and delta(b) < 5)
            for box in bright:
                x, y, w, h = box
                if h >= 4 and arena[y : y + h, x : x + w].max() <= 150:
                    bodies.append(box)

            # Entering a lit door takes us to the opposite side.
            def through(b: _Blob) -> float:
                u, v = _center(b)
                return min(
                    delta(b),
                    hypot(61 - abs(u - px), v - py) + 2,
                    hypot(u - px, 39 - abs(v - py)) + 2,
                )

            exit_sprite = min(bodies, key=through)
            me = (
                exit_sprite
                if through(exit_sprite) <= 8
                else min(bodies, key=delta)
            )

        self.x, self.y = x, y = _center(me)
        left, top, width, height = me
        # The suit fades under fire. Require two sightings because
        # one partly obscured frame can make a healthy player look pale.
        suit = arena[top : top + height, left : left + width]
        self.faded = self.faded + 1 if suit.min() >= 126 else 0
        # Our outbound disc is thin. A second press recalls it.
        away = any(b[3] < 4 and b[2] < 3 for b in dark)
        others = [b for b in bright if b != me]
        others.extend(b for b in dark if b != me and (b[3] >= 4 or b[2] >= 3))
        incoming = []
        enemies = []
        seen = []
        for box in others:
            u, v = _center(box)
            disc = box[3] < 4
            vx, vy = self._velocity(u, v, disc)
            seen.append((u, v, disc))
            dx, dy = u - x, v - y
            if disc:
                incoming.append((dx, dy, vx, vy))
            else:
                # The disc flies about 2.8 pixels per decision.
                lead = hypot(dx, dy) * 0.8 / 2.8
                dx += lead * vx
                dy += lead * vy
                enemies.append((hypot(dx, dy), dx, dy))
        self.history = self.history[-3:] + [seen]

        # Stop to fire only if the nearest incoming shot will miss.
        if (
            step - self.thrown >= 10
            and not away
            and not any(
                hypot((a + vx * 3) * 1.4, b + vy * 3) < 4.5
                for a, b, vx, vy in incoming
            )
        ):
            best = 1e5
            throw = None
            for distance, dx, dy in enemies:
                # Quantize the angle to an eighth turn, then estimate
                # the perpendicular miss against a tall, narrow target.
                sx, sy = abs(dx), abs(dy)
                if sx < 0.42 * sy:
                    miss = sx
                    dx = 0
                elif sy < 0.42 * sx:
                    miss = sy * 0.7
                    dy = 0
                else:
                    miss = abs(sx * 0.9675 - sy) * 0.6
                cost = miss + distance * 0.06
                if miss <= 2.6825 and cost < best:
                    throw = with_fire(direction(dx, dy))
                    best = cost
            if throw is not None:
                self.thrown = step
                self.dx = self.dy = 0
                return throw

        distance, tx, ty = min(enemies, default=(20.0, 33 - x, 23 - y))

        def risk(move: tuple[int, int]) -> float:
            dx, dy = move
            sx, sy = dx * 5.25, dy * 4.9
            if dx and dy:
                sx *= 0.65
                sy *= 0.65
            px = max(2.0, min(64.0, x + sx))
            py = max(3.0, min(44.0, y + sy))
            sx, sy = px - x, py - y
            danger = 0.0
            for a, b, vx, vy in incoming:
                for t in (2, 4, 6, 8):
                    d = hypot(
                        (a + vx * t - sx * t * 0.2) * 1.3,
                        b + vy * t - sy * t * 0.2,
                    )
                    danger += max(0.0, 7 - d) ** 2
            # Keep some distance and space to turn, favouring a
            # slight orbit to break the enemy's line of fire.
            gap = hypot(tx - sx, ty - sy)
            alignment = min(
                abs(tx - sx),
                abs(ty - sy),
                abs(abs(tx - sx) - abs(ty - sy)) * 0.7,
            )
            edge = max(abs(px - 33) - 26, abs(py - 23) - 17, 0.0)
            side = (tx * sy - ty * sx) / max(distance, 1)
            if self.faded >= 2:
                # Break across the line of fire when badly hurt. A
                # quick clear also restores one hit of health.
                return (
                    0.9 * alignment
                    + 0.58 * gap
                    + 8 * max(0.0, 8 - gap)
                    + 0.54 * edge
                    + 3.4 * danger
                    + 4 * side
                )
            return (
                alignment
                + 0.5779 * gap
                + 8.047 * max(0.0, 15 - gap)
                + 0.5409 * edge
                + 2.7689 * danger
                - 0.4901 * side * 0.4
            )

        self.dx, self.dy = min(_MOVES, key=risk)
        return direction(self.dx, self.dy)
