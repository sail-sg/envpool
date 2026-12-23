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

"""Chase the thief via the department store's lift and escalators."""

from functools import cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import DOWN, LEFT, RIGHT, UP, Atari, with_fire
from envpool.atari._vision import coverage, spans

_AT_DIRECTORY = np.s_[63:69, 21:63]


@cache
def _directory() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The two lights move over static floors and painted escalators."""
    trim = np.array(
        [151] * 3 + [175, 157] + [114, 136, 175, 157] * 3 + [151] * 2,
        np.float32,
    )
    board = np.tile(trim[:, None], (1, 80))
    for floor in range(3):
        for d in range(3):
            x = 75 - d if floor == 1 else 3 + d
            board[13 - 4 * floor + d, x : x + 2] = 0
    rows = coverage(np.arange(187, 206), 1, 250)[:, 63:69]
    cols = coverage(np.arange(40, 120), 1, 160)[:, 21:63]
    blank = np.rint(rows.T @ board @ cols)
    sites = 13 - 4 * np.arange(4)[:, None] + np.arange(3)
    paint = np.array([0, 236], np.float32)[:, None, None, None] - board[sites]
    signal = paint.swapaxes(2, 3) @ rows[sites]
    power = (signal**2).sum(3) * (cols**2).sum(1)
    return blank, cols, signal * 2, power.reshape(2, -1)


def _lights(
    frame: np.ndarray, previous: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    blank, cols, signal, power = _directory()
    delta = cols @ (frame[_AT_DIRECTORY] - blank).T
    score = np.einsum("nfcy,cy->nfc", signal, delta).reshape(2, -1) - power
    out = []
    for marks, last in zip(score, previous, strict=True):
        i = int(marks.argmax())
        out.append(last if marks[i] < 20 else (i // 80, 40 + i % 80))
    return out


@cache
def _wallpaper(floor: int) -> tuple[slice, np.ndarray, np.ndarray]:
    """Draw the empty aisles we visited, masking escalators and lift doors."""
    roof = floor == 3
    walls = np.full((8, 27, 160), 82 if roof else 114, np.float32)
    visible = np.ones_like(walls)
    x = np.arange(160)
    if not roof:
        edge = np.minimum(x, 159 - x)
        twin = (edge >= 28) & (edge < 40)
        if floor == 1:
            twin |= (edge >= 56) & (edge < 68)
        long = (edge >= 40) & (edge < 64)
        panels = np.isin(edge // 4, [7, 15])
        for hall in range(1, 8):
            if hall in (1, 5):
                window = twin
            elif hall in (2, 4, 6):
                if (floor == 1) == (hall == 4):
                    walls[hall, :, panels] = 210
                    continue
                window = long
            elif hall == 7 and floor == 0:
                window = long
            else:
                continue
            walls[hall, 16:18, window] = 124
            walls[hall, 18:, window] = 86
        visible[3, :, 76:84] = 0
    y = np.arange(27)[:, None]
    for hall, levels in ((0, (0, 2)), (7, (1,))):
        tip = x - 75 if hall == 0 else 84 - x
        if floor in levels:
            visible[hall, abs(tip - y) < 13] = 0
        if floor - 1 in levels:
            visible[hall, (y > 16) & (abs(tip) < 25)] = 0

    ground = 182 - 32 * floor
    band = slice(int(np.ceil((ground - 25) * 84 / 250)), ground * 84 // 250)
    rows = coverage(ground - 27 + np.arange(27), 1, 250)[:, band]
    cols = coverage(x, 1, 160)[:, 5:79]
    return band, np.rint(rows.T @ walls @ cols), rows.T @ visible @ cols > 0.96


def _aisle(
    frame: np.ndarray, floor: int, light: int
) -> tuple[int, int, np.ndarray]:
    band, walls, visible = _wallpaper(floor)
    delta = (frame[band, 5:79] - walls) * visible
    offsets = light - (44 + 10 * np.arange(8))
    error = (
        (abs(delta) >= 3).sum((1, 2))
        + abs(offsets) * 0.25
        + 100 * (abs(offsets) > 7)
    )
    i = int(error.argmin())
    return i, 80 + int(offsets[i]) * 16, delta[i]


def _hat(frame: np.ndarray, floor: int) -> float:
    bottom = 62 - 11 * floor
    card = frame[bottom - 12 : bottom, 5:79].astype(np.int16)
    cap, skin, shirt = card[:-4], card[2:-2], card[4:]
    skin = skin - np.maximum(cap, shirt) - abs(shirt - 60)
    skin[cap > 90] = 0
    y, x = np.unravel_index(skin.argmax(), skin.shape)
    if skin[y, x] < 25:
        return -1.0
    start = max(0, x - 2)
    head = skin[y, start : x + 3].clip(0)
    center = start + np.average(np.arange(len(head)), weights=head)
    return float((center + 5.5) * 160 / 84)


class _Visitor(NamedTuple):
    x: float
    kind: str
    contrast: float
    height: int


def _visitors(delta: np.ndarray) -> list[_Visitor]:
    moving = abs(delta).max(0) >= 14
    moving[1:-1] |= moving[2:] & moving[:-2]
    visitors = []
    for left, right in spans(moving):
        if right - left < 2:
            continue
        sprite = delta[:, left:right]
        rows = np.flatnonzero(abs(sprite).max(1) >= 20)
        if not rows.size:
            continue
        center = np.average(np.arange(left, right), weights=abs(sprite).sum(0))
        x = (center + 5.5) * 160 / 84
        high = len(delta) - rows[-1] - 1
        lo, hi = sprite.min(), sprite.max()
        if high >= 4 and hi >= 50:
            kind = "plane"
        elif len(rows) >= 5:
            kind = "person"
        elif abs(x - 80) < 0.55 and not high:
            kind = "radio" if -lo > hi else "gold"
        elif hi > 39:
            kind = "cart"
        else:
            kind = "ball"
        visitors.append(_Visitor(x, kind, hi - lo, high))
    return visitors


def _line_up(distance: int) -> list[int]:
    """Walk onto the exact centerline, using a hop for fractional strides."""
    steps = []
    if distance % 4:
        # Measured from rest, holding back during a jump carries us
        # 34 TV pixels. Releasing the stick carries us 37.
        hop = min(
            (x for x in (34, -34, 37, -37) if (distance - x) % 4 == 0),
            key=lambda x: abs(x - distance),
        )
        forward, back = (RIGHT, LEFT) if hop > 0 else (LEFT, RIGHT)
        steps = [with_fire(forward)] + [back if abs(hop) == 34 else 0] * 9
        distance -= hop
    steps += [RIGHT if distance > 0 else LEFT] * (abs(distance) // 4)
    return [UP] * 4 + steps[::-1]


def _distance(floor: int, light: int) -> int:
    return 80 * floor + (light - 40 if floor % 2 else 119 - light)


class KeystoneKapers(Atari):
    """Follow the directory to intercept the thief, watching for obstacles."""

    task = "KeystoneKapers-v5"
    actions = tuple(range(14))

    def _reset(self) -> None:
        self.lights = [(0, 114), (1, 74)]
        self.cash = b""
        self.ticks = [-10] * 4
        self.room = 7
        self.x = 80.0
        self.pace = 0
        self.settle = 16
        self.aboard = False
        self.leave = self.stops = 0
        self.walk: list[int] = []
        self.object: _Visitor | None = None
        self.speed = self.seen = self.under = 0

    def _chase(self, frame: np.ndarray) -> int:
        (floor, dot), (other, target) = self.lights
        gain = _distance(other, target) - _distance(floor, dot)
        if self.aboard:
            if abs(dot - 74) > 3:
                self.aboard = False
            else:
                y = 54 - 11 * floor
                doors_open = frame[y : y + 6, 41:43].max() >= 124
                if floor and gain >= -8 and doors_open:
                    self.leave = 4
                    self.aboard = False
                else:
                    return UP
        if self.leave:
            self.leave -= 1
            return DOWN
        if floor == 0 and other and self.stops < 3:
            if self.walk:
                return self.walk.pop()
            if self.room != 3:
                return RIGHT if dot < 74 else LEFT
            offset = 80 - round(self.x)
            if abs(offset) >= 10:
                return RIGHT if offset > 0 else LEFT
            if self.pace:
                self.walk = [UP] * 2
            elif not offset:
                self.aboard = True
            else:
                self.stops += 1
                self.walk = _line_up(offset)
            return UP
        left = (floor % 2 == 0) == (gain >= 0)
        return LEFT if left else RIGHT

    def _avoid(self, key: int, t: int, seen: _Visitor | None) -> int:
        if t < self.under:
            return DOWN
        prev = self.object
        if seen and prev and seen.kind == "person" and prev.kind != "person":
            seen = None
        if seen:
            if prev and prev.kind == seen.kind and self.seen < t:
                v = ((seen.x - prev.x + 80) % 160 - 80) / (t - self.seen)
                if 1.4 < abs(v) < 10:
                    if seen.kind == "plane":
                        self.speed = 4 if v > 0 else -4
                    else:
                        self.speed = round(v / 2) * 2
            else:
                self.speed = 0
            self.object, self.seen = seen, t
        obj = self.object
        age = t - self.seen
        if not obj or age >= 9 or obj.kind in ("person", "gold"):
            return key
        run = 4 * ((key == RIGHT) - (key == LEFT))
        horizon = np.arange(0.25, 2.25 if obj.kind == "plane" else 3.25, 0.25)
        next_x = (obj.x + self.speed * (age + horizon)) % 160
        if (abs(next_x - self.x - run * horizon) <= 8).any():
            if obj.kind == "plane":
                # The plane can be obscured as it passes the lift doors.
                self.under = t + 5
                return DOWN
            if obj.kind == "ball" and obj.height >= 5:
                return DOWN
            return with_fire(key)
        return key

    def move(self, obs: np.ndarray, step: int) -> int:
        """Run, board the lift, take the escalator, jump or duck."""
        frame = obs[-1]
        before, beacon = self.lights[0]
        self.lights = _lights(frame, self.lights)
        floor, dot = self.lights[0]
        ink = frame[11:13, 16:37].tobytes()
        if ink != self.cash:
            self.cash = ink
            self.ticks = [*self.ticks[1:], step]
        # An arrest pays out rapidly as the clock runs down.
        paying = step - self.ticks[0] <= 6
        if floor == 0 and (before > 0 or dot > beacon + 25):
            self.stops = self.leave = 0
            self.walk.clear()
            self.aboard = False
            self.settle = step + 2
            self.ticks = [-10] * 4
            paying = False

        room, rough, aisle = _aisle(frame, floor, dot)
        x = self.x + (self.room - room) * 151 + self.pace
        if room != self.room or before != floor:
            self.object = None
        self.room = room
        crew = _visitors(aisle)
        if abs(x - rough) > 28:
            x = rough
        cop = min(crew, key=lambda p: abs(p.x - x), default=None)
        if cop and abs(cop.x - x) <= 20:
            x = cop.x
            crew.remove(cop)
        cap = _hat(frame, floor)
        self.x = cap if cap >= 0 and abs(x - cap) < 5 else x
        other = max(crew, key=lambda p: p.contrast, default=None)
        key = self._avoid(self._chase(frame), step, other)
        if paying or step < self.settle:
            key = 0
        self.pace = 4 * ((key in (RIGHT, 11)) - (key in (LEFT, 12)))
        return key
