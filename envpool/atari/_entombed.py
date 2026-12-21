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

"""Dig a way through the scrolling catacombs of Entombed."""

from collections import deque
from functools import cache, lru_cache
from heapq import heappop, heappush

import numpy as np

from envpool.atari._controller import (
    DOWN,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    Atari,
    with_fire,
)
from envpool.atari._vision import SpriteLocator, coverage, glyph_reader, groups

type _Point = tuple[float, float]
type _Track = tuple[float, float, float, float]

# Work in native pixels with y = 0 just below the lives display.
_COLS, _ROWS = 16, 12
_AREA = _COLS * _ROWS
_LINKS = tuple(
    tuple(
        (cell + dy * _COLS + dx, button, 4 if dy else 2)
        for dx, dy, button in (
            (0, 1, DOWN),
            (1, 0, RIGHT),
            (-1, 0, LEFT),
            (0, -1, UP),
        )
        if 0 <= cell % _COLS + dx < _COLS and 0 <= cell // _COLS + dy < _ROWS
    )
    for cell in range(_AREA)
)

# Fit the horizontal edges of the walls to a grid of pitch 16 to
# follow the maze even during a color change.
_PHASES = np.exp((np.arange(1, 84) * 2.5 - 7) * (2j * np.pi / 16))
_PHASES[:7] = _PHASES[75:] = 0
_EDGES = np.arange(0, 160, 8)
_FIRST = (_EDGES * 84 + 159) // 160
_LAST = (_EDGES + 8) * 84 // 160 - 1
_MIDDLE = (_EDGES[2:-2] + 3) * 84 // 160
_INSIDE = np.minimum(_LAST, _FIRST + np.arange(4)[:, None])
_PAINT = coverage(_EDGES, 8, 160)

DIGITS = bytes.fromhex(
    "1c22222222221c00 0818080808081c00 1c22021c20203e00 1c22020c02221c00"
    "040c14243e040400 3e203c0202221c00 0e10203c22221c00 3e02040810101000"
    "1c22221c22221c00 1c22221e02043800"
)
_tens, _ones, _section = (
    glyph_reader(DIGITS, x, 193, 220) for x in (41, 50, 114)
)


@cache
def _walker() -> SpriteLocator:
    # A moving leg can lose or gain one scanline.
    poses = bytes.fromhex("20a0f828207058c0 2028f8a02070d018")
    bits = np.unpackbits(np.frombuffer(poses, np.uint8)).reshape(2, 8, 8)[
        :, :, :5
    ]
    photos = [np.pad(bits, ((0, 0), (0, 1), (0, 0)))]
    for i in range(8):
        photos.append(np.insert(bits, i, bits[:, i], axis=1))
        photos.append(
            np.pad(np.delete(bits, i, axis=1), ((0, 0), (0, 2), (0, 0)))
        )
    ink = np.unique(np.vstack(photos), axis=0) * 159
    return SpriteLocator(np.pad(ink, ((0, 0), (1, 0), (1, 1))))


def _figures(image: np.ndarray) -> tuple[list[_Point], list[_Point]]:
    # A walker pressed against stone may have no recognizable silhouette.
    # Subtract the masonry, including where it partially covers a pixel.
    stone = image[:, _INSIDE].min(axis=1).astype(np.float32)
    ink = np.abs(image - stone @ _PAINT)
    ink[ink <= 5] = ink[:6] = ink[76:] = 0
    people, charges = [], []
    rows, cols = np.nonzero(ink)
    parts = groups(rows, cols)
    for i in np.flatnonzero(np.bincount(parts) >= 3):
        y, x = rows[parts == i], cols[parts == i]
        w = int(np.ptp(x)) + 1
        if w > 6:
            continue
        h = int(np.ptp(y)) + 1
        light = ink[y, x].astype(np.float64)
        mass = light.sum()
        point = (
            (float(light @ x / mass) + 0.5) * 160 / 84,
            (float(light @ y / mass) + 0.5) * 2.5 - 15,
        )
        if w <= 5 and h >= 6:
            charges.append(point)
        if w >= 2 and 2 <= h <= 5 and mass >= 200:
            people.append(point)
    return people, charges


def _bars(image: np.ndarray, sides: np.ndarray, light: int) -> list[_Point]:
    # Near an entrance the blinking bar can look as bright as the
    # stone above it. Look for its narrow vertical stripe.
    strip = (image[:, _MIDDLE] >= light - 2) & (sides < light / 4)
    row, col = np.nonzero(
        ~strip[6:73] & strip[7:74] & strip[8:75] & strip[9:76]
    )
    return list(
        zip(
            (19.5 + col * 8).tolist(),
            ((row + 9.5) * 2.5 - 15).tolist(),
            strict=True,
        )
    )


def _cell(x: float, y: float) -> int:
    row = max(0, min(_ROWS - 1, round(y / 16)))
    return row * _COLS + max(0, min(_COLS - 1, int(x // 8) - 2))


@lru_cache(256)
def _escape(
    walls: bytes,
    start: int,
    charges: int,
    refill: int,
    phase: int,
    speed: float,
    urgency: int,
    zombie: _Track | None,
) -> int:
    # Don't pay for distant predictions. The zombie can change course
    # at intersections, so let the clearance grow out to 12 steps.
    def risk(cell: int, t: float) -> float:
        if zombie is None or t > 33:
            return 0
        x, y, u, v = zombie
        row, col = divmod(cell, _COLS)
        margin = min(t, 12)
        dx = abs(8 * col + 20 - x - max(-6, min(6, u * t))) / (
            11 + 0.9 * margin
        )
        if dx >= 1.3:
            return 0
        dy = abs(16 * row - (y + v * t)) / (14 + margin)
        return 130 * max(0, 1.3 - max(dx, dy))

    price = 21 / (1 + urgency * 1.3 + max(charges - 6, 0) * 0.8)
    # Spending the last dig leaves us at the mercy of the next maze.
    supply = (3 + max(0, 3 - charges)) * price
    progress = 35 * (1 + urgency)
    limit = (_ROWS - 1) * progress + (supply if refill >= 0 else 0)
    # Keep the cheapest approach to each square before and after
    # picking up the refill. Each route has to afford its own digs.
    cost = [float("inf")] * (_AREA * 2)
    cost[start] = 0
    heap = [(0.0, 0.0, start, min(12, charges), NOOP)]
    best, move = -float("inf"), NOOP
    while heap:
        spent, t, state, stock, first = heappop(heap)
        if limit - spent <= best:
            break
        if cost[state] < spent:
            continue
        loaded, cell = divmod(state, _AREA)
        value = (cell // _COLS) * progress - spent + (supply if loaded else 0)
        if value > best:
            value -= 2 * (risk(cell, t + 4) + risk(cell, t + 10))
            if value > best:
                best, move = value, first
        for target, button, distance in _LINKS[cell]:
            dig = walls[target]
            if stock < dig:
                continue
            grab = target == refill and not loaded
            dest = target + (_AREA if loaded or grab else 0)
            bill = spent + 0.19 * distance
            if dig:
                bill += price * (1 + 0.25 * max(0, 4 - stock))
            if bill >= cost[dest]:
                continue
            # It takes about two decisions to cross a cell. Even on
            # a clear path, the top can overtake us before we get there.
            arrival = t + (1.9 if distance == 4 else 2) + 0.5 * dig
            room = (target // _COLS) * 16 + phase - speed * arrival
            if room < 5 and arrival > 6:
                continue
            bill += risk(target, arrival)
            if room < 36:
                bill += 66 * ((36 - room) / 32) ** 2
            if bill < cost[dest]:
                cost[dest] = bill
                left = stock - dig + 3 * grab
                heappush(heap, (bill, arrival, dest, left, first or button))
    return move


def _nearest(points: list[_Point], hint: _Point) -> _Point:
    return min(points, key=lambda p: abs(p[0] - hint[0]) + abs(p[1] - hint[1]))


def _steer(
    path: int,
    here: int,
    x: float,
    y: float,
    walls: bytes,
    stuck: bool,
    dig: bool,
    last: int,
) -> int:
    if not path:
        return NOOP
    row, col = divmod(here, _COLS)
    dx, dy = x - (20 + 8 * col), y - 16 * row
    target = next(j for j, button, _ in _LINKS[here] if button == path)
    if path in (LEFT, RIGHT):
        if abs(dy) > (1 if stuck else 3.8):
            return UP if dy > 0 else DOWN
    elif abs(dx) > (0.2 if stuck else 2.1):
        # Don't catch a shoulder on the corner.
        side = 1 if dx > 0 else -1
        edge = target + side if 0 <= here % _COLS + side < _COLS else target
        if walls[edge] and last != (RIGHT if dx > 0 else LEFT):
            return LEFT if dx > 0 else RIGHT
    if dig and walls[target]:
        # We move as we dig. Striking an empty square would *add* a wall.
        reach_x = 10 * ((path == RIGHT) - (path == LEFT))
        reach_y = 17.5 * ((path == DOWN) - (path == UP))
        hit = _cell(x + reach_x, y + reach_y)
        if walls[hit]:
            return with_fire(path)
    return path


class Entombed(Atari):
    """Trade dig charges for time and step aside to let each zombie pass."""

    task = "Entombed-v5"

    def _reset(self) -> None:
        self._person: _Point | None = None
        self._zombie: _Track | None = None
        self._refill: tuple[_Point, int] | None = None
        self._phase: int | None = None
        self._past: deque[tuple[float, float, int]] = deque(maxlen=6)
        self._offset = self._entrance = 0
        self._stock = self._sighting = self._lost = 0
        self._section, self._speed = -1, 1.0
        self._button = NOOP

    def _locate(
        self,
        image: np.ndarray,
        people: list[_Point],
        scroll: int,
        u: int,
        v: int,
    ) -> _Point | None:
        hint = self._person or (20, 69)
        self._lost += 1
        y, x, _ = _walker()(image)
        matches = [
            (col + 3.5, row - 10)
            for col, row in zip(x.tolist(), y.tolist(), strict=True)
            if 12 < row < 191
        ]
        if matches or people:
            a, b = _nearest(matches or people, hint)
            if matches or abs(hint[0] - a) + abs(hint[1] - b) < (
                12 if self._zombie else 50
            ):
                self._lost = 0
                return a, b
        if self._person and self._lost <= 4:
            return hint[0] + 4 * u, hint[1] + 4 * v - scroll
        return None

    def _follow(
        self, foes: list[_Point], scroll: int, phase: int, step: int
    ) -> _Track | None:
        if step - self._sighting > 12:
            self._zombie = None
        if foes:
            hint = self._zombie[:2] if self._zombie else (80, 176)
            x, y = _nearest(foes, hint)
            if self._zombie:
                a, b, u, v = self._zombie
                u = (max(-2, min(2, x - a)) + 3 * u) / 4
                v = (max(-2.5, min(2.5, y - (b - scroll))) + 3 * v) / 4
                self._zombie = x, y, u, v
            else:
                self._zombie = x, y, 0, -2
            self._sighting = step
        elif self._zombie:
            x, y, u, v = self._zombie
            self._zombie = x + u, y - scroll + v, u, v
        if self._zombie is None:
            return None
        x, y, u, v = self._zombie
        return round(x / 4) * 4, round((y - phase) / 4) * 4, round(u), round(v)

    def _supplies(
        self, stock: int, bars: list[_Point], phase: int, scroll: int
    ) -> int:
        if bars:
            # Aim for the right edge. Wall subtraction can split one
            # blinking bar into two or three long vertical strips.
            self._refill = max(bars), 0
        elif self._refill:
            (x, y), age = self._refill
            blinking = stock <= self._stock and y >= 0 and age < 8
            self._refill = ((x, y - scroll), age + 1) if blinking else None
        self._stock = stock
        if self._refill and stock < 11:
            x, y = self._refill[0]
            return _cell(x, y - phase)
        return -1

    def move(self, obs: np.ndarray, step: int) -> int:
        """Find a path through the visible maze."""
        image = obs[-1]
        light = int(image[24, 3])
        sides = np.minimum(
            image[:, _FIRST[2:-2]], image[:, _LAST[2:-2]]
        ).astype(np.int16)
        fit = np.abs(np.diff(sides, axis=0)).sum(axis=1) @ _PHASES
        phase = (
            round(np.angle(fit) * 16 / (2 * np.pi)) % 16 - 16
            if abs(fit) > light * 4
            else None
        )
        scroll = (
            (self._phase - phase + 8) % 16 - 8 if self._phase and phase else 0
        )
        self._phase = phase
        fired = self._button >= 10
        last = self._button - 8 if fired else self._button
        u = (last == RIGHT) - (last == LEFT)
        v = (last == DOWN) - (last == UP)
        people, bars = _figures(image)
        if not bars and light:
            bars = _bars(image, sides, light)
        flashes = [*bars, self._refill[0]] if self._refill else bars
        people = [
            (x, y)
            for x, y in people
            if all(abs(x - a) > 5 or abs(y - b) > 8 for a, b in flashes)
        ]
        old = self._person
        self._person = self._locate(image, people, scroll, u, v)
        if self._person is None or phase is None:
            self._button = DOWN
            return DOWN
        x, y = self._person
        foes = [(a, b) for a, b in people if max(abs(x - a), abs(y - b)) > 6]
        zombie = self._follow(foes, scroll, phase, step)
        stock = 10 * _tens(image) + _ones(image)
        refill = self._supplies(stock, bars, phase, scroll)
        self._offset += scroll
        section = _section(image)
        if section != self._section:
            self._section, self._entrance = section, self._offset
        if scroll > 0:
            self._speed += 0.04 * (scroll - self._speed)
        lag = (
            1.8
            if old and abs(x - old[0]) + abs(y - old[1] + scroll) >= 2
            else 0.5
        )
        x = min(139.5, max(19.5, x + lag * u))
        y = min(172, max(3, y + lag * (v - 0.25)))
        self._past.append((x, y + self._offset, last))
        a, b, _ = self._past[0]
        stuck = (
            abs(x - a) + abs(y + self._offset - b) < 3
            and step > 8
            and all(cmd for _, _, cmd in self._past)
        )
        hurry = round(max(0, (44 - y) * 0.04) + stuck)
        rows = ((phase + 15 + 16 * np.arange(_ROWS)) * 2 // 5).clip(6, 75)
        walls = (sides[rows] > 0.75 * light).astype(np.uint8).tobytes()
        cell = _cell(x, y - phase)
        route = _escape(
            walls,
            cell,
            stock,
            refill,
            round(phase / 4) * 4,
            round(self._speed * 2) / 2,
            hurry,
            zombie,
        )
        walk = route
        if not walk and cell < _AREA - _COLS and (hurry or y < 112):
            walk = DOWN
        dig = stock > 0 and not fired
        button = _steer(walk, cell, x, y - phase, walls, stuck, dig, last)
        a, b = self._zombie[:2] if self._zombie else (-160, -210)
        if (
            button == DOWN
            and y > 112
            and refill < 0
            and (abs(y - b) > 32 or abs(x - a) > 27)
        ):
            button = NOOP
        # About 110 pixels into each section a zombie enters from below.
        # Wait high enough on the screen to see which way to dodge.
        if (
            route == DOWN
            and abs(y - b) > 40
            and y > 66 + int(self._speed) * 1.5
            and 54 <= (self._offset - self._entrance) % 192 <= 116
            and (stock or refill < 0)
        ):
            button = NOOP
        self._button = button
        return button
