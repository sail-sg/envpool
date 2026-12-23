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

"""Dodge the robots' fire and find an exit in Berzerk."""

from math import hypot

import numpy as np

from envpool.atari._controller import (
    DOWN,
    LEFT,
    RF,
    RIGHT,
    UP,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._paths import distances
from envpool.atari._vision import boxes, window_reduce

_Box = tuple[int, int, int, int]


def _walls(frame: np.ndarray) -> np.ndarray:
    # A wall can show the same grey as part of a robot. Keep only
    # horizontal or vertical runs of at least four grey pixels.
    blue = (frame > 62) & (frame <= 104)
    wall = np.zeros_like(blue)
    for src, dst in ((blue, wall), (blue.T, wall.T)):
        runs = window_reduce(src, 1, 4, np.logical_and)
        for i in range(4):
            dst[:, i : i + runs.shape[1]] |= runs
    return wall


def _margin(mask: np.ndarray, x: int, y: int) -> np.ndarray:
    padded = np.pad(mask, ((y, y), (x, x)))
    return window_reduce(padded, 2 * y + 1, 2 * x + 1, np.logical_or)


def _center(box: _Box) -> tuple[float, float]:
    x, y, w, h = box
    return x + (w - 1) / 2, y + (h - 1) / 2


class Berzerk(Atari):
    """Shoot from the door, then head for the nearest clear route out."""

    task = "Berzerk-v5"

    def _reset(self) -> None:
        self.wall: np.ndarray | None = None
        self.x, self.y = 7.0, 35.0

    def _enter(self, frame: np.ndarray, step: int) -> None:
        self.wall = _walls(frame)
        self.border = _margin(self.wall, 1, 1)
        clear = ~_margin(self.wall, 2, 4)
        clear[[0, -1]] = False
        clear[:, [0, -1]] = False
        exit_cells = np.zeros_like(clear)
        exit_cells[1, 30:53] = True
        self.travel = distances(clear, exit_cells)
        self.entered_at = step

    def move(self, obs: np.ndarray, step: int) -> int:
        """Track the gunman through the doorway and aim along clear lines."""
        f = obs[-1, :72]
        if not (f[2, 10:23] > 80).any():
            if self.wall is not None:
                # A vertical exit puts us at the opposite end of the
                # next room. After a death look near the left entrance.
                if 28 <= self.x <= 56 and self.y <= 11:
                    self.x, self.y = 42.0, 63.0
                elif 28 <= self.x <= 56 and self.y > 61:
                    self.x, self.y = 42.0, 8.0
                else:
                    self.x, self.y = 7.0, 35.0
                self.wall = None
            return RF
        if self.wall is None:
            self._enter(f, step)
        # The entry animation can leave one wall missing on the first
        # frame. Recheck the whole maze before pursuing the last robot.
        elif step == self.entered_at + 240:
            self._enter(f, self.entered_at)
        assert self.wall is not None
        bullets = []
        bodies = []
        probable = []
        for box in boxes((f > 42) & ~self.border, gap=2):
            x, y = _center(box)
            left, top, w, h = box
            if h <= 3:
                if 2 <= w <= 5:
                    bullets.append((x, y))
                continue
            peak = int(f[top : top + h, left : left + w].max())
            distance = hypot(self.x - x, self.y - y)
            bodies.append((
                distance + max(0, 6 - h) * 2 + abs(peak - 173) * 0.1,
                box,
            ))
            # The orange gunman is taller and thinner than a robot,
            # and can overlap a wall or our own shot.
            if 119 <= peak <= 183 and h >= 5:
                probable.append((
                    distance + max(0, 8 - h) * 2.2 + abs(peak - 183) * 0.055,
                    box,
                ))
        if not bodies:
            return RF if step - self.entered_at < 513 else UP
        _, mine = min(probable or bodies)
        self.x, self.y = x, y = _center(mine)
        targets = []
        aim = None
        best = 99.0
        for _, body in bodies:
            if body == mine:
                continue
            u, v = _center(body)
            distance = hypot(u - x, v - y)
            dx, dy = u - x, v - y + 0.69
            targets.append((distance, dx, dy))
            # Prefer a close target and a small perpendicular miss.
            a, b = abs(dx), abs(dy)
            if a < 0.42 * b:
                error = a
                ax = 0.0
                ay = dy
            elif b < 0.35 * a:
                error = b * 0.62
                ax = dx
                ay = 0.0
            else:
                error = abs(b - a * 0.9385) * 0.7
                ax = dx
                ay = dy
            if error > 3.62 or error + 0.07 * distance >= best:
                continue
            for j in range(1, int(distance / 2)):
                if self.wall[
                    round(y + dy * j * 2 / distance),
                    round(x + dx * j * 2 / distance),
                ]:
                    break
            else:
                best = error + 0.07 * distance
                aim = with_fire(direction(ax, ay))
        iy, ix = round(y), round(x)
        for u, v in bullets:
            if (
                abs(u - x) < 2
                and 4 < abs(v - y) < 15
                and self.travel[iy, max(0, ix - 2)] < 255
            ):
                return LEFT if x > 41 or self.wall[iy, ix + 5] else RIGHT
        # Firing holds us in place. Let the robots approach at first,
        # then only interrupt our run for a good shot.
        age = step - self.entered_at
        if aim is not None and (age < 122 or (age < 513 and best <= 6.64)):
            return aim
        if targets and age < 122:
            near, dx, dy = min(targets)
            if near < 12:
                return with_fire(
                    direction(
                        dx if abs(dx) > 2.5 else 0, dy if abs(dy) > 3 else 0
                    )
                )
            return RF
        if 29 <= x <= 54 and (y <= 8 or y >= 63):
            return UP if y < 30 else DOWN
        # Price a step by the remaining walk and the space to dodge.
        options = []
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                if not sx and not sy:
                    continue
                col, row = ix + sx, iy + sy
                if 0 <= col < 84 and 0 <= row < 72:
                    danger = sum(
                        max(0.0, 10 - hypot(u - col - sx * 3, v - row - sy * 3))
                        for u, v in bullets
                    )
                    cost = (
                        3 * danger
                        + float(self.travel[row, col])
                        + 0.1 * (abs(sx) + abs(sy))
                        + 0.01 * abs(col - 42)
                    )
                    options.append((cost, sx, sy))
        _, sx, sy = min(options)
        return direction(sx, sy)
