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

"""Bring the chalice home in Adventure's first kingdom.

Walk through the gray strip at the bottom of the gold castle. It takes
three game frames to move four pixels. A vertical step spans eight
scanlines, so use *pairs* of scanlines as our vertical unit. Our square
is then 4 × 4, and each room is 160 × 96. All measurements and room
connections here are from walking around and observing the screen.
"""

from collections.abc import Iterator
from functools import cache
from itertools import product

import numpy as np

from envpool.atari._controller import FIRE, LEFT, JoystickSequence, direction

type _Point = tuple[int, int]

_FLOOR, _BLUE = 151, 86
_WEST, _MIDDLE, _EAST = 172, 159, 117
_GOLD, _BLACK, _TREASURE = 192, 0, 110  # The bridge is also purple.
_ROSE = 109  # Both the black key's room and the magnet's room.


def _coverage(starts: np.ndarray, width: int, screen: int) -> np.ndarray:
    """Fraction of each output pixel painted by a given interval."""
    edges = np.linspace(0, screen, 85, dtype=np.float32) - starts[:, None]
    return np.diff(edges.clip(0, width)).astype(np.float32) * (84 / screen)


# Sample four rows and a column entirely inside each 4 × 8 masonry block.
_BRICKS_X = _coverage(np.arange(0, 160, 4), 4, 160)
_BRICKS_Y = _coverage(np.arange(14, 110, 8), 8, 125)
_FIRST = (_BRICKS_Y > 0.999).argmax(axis=1)
_LAST = 83 - (_BRICKS_Y[:, ::-1] > 0.999).argmax(axis=1)
_ROWS = np.stack((_FIRST, _FIRST + 1, _LAST - 1, _LAST))
_COLS = (np.arange(2, 160, 4) * 84 / 160).astype(int)
_Y, _X = np.ogrid[:96, :160]


@cache
def _stamp(w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = _coverage(_X[0] - w // 2, w, 160)
    v = _coverage(14 + _Y[:, 0] - h / 2, h, 125)
    norm = (v**2).sum(1)[:, None] * (u**2).sum(1)
    return u, v, norm


def _fit(ink: np.ndarray, w: int, h: int, density: float = 1) -> np.ndarray:
    # Reduction in squared error if we put an object at each possible center.
    u, v, norm = _stamp(w, h)
    area = w * h * 84**2 / (160 * 125)
    return (2 / density * (v @ ink @ u.T) - norm) / area


def _best(fit: np.ndarray, near: _Point | None = None) -> tuple[_Point, float]:
    if near is not None:
        x, y = near
        fit = fit - np.minimum(1.15, ((_X - x) ** 2 + (_Y - y) ** 2) * 0.005)
    y, x = divmod(int(fit.argmax()), 160)
    return (x, y), float(fit[y, x])


class _Screen:
    def __init__(self, gray: np.ndarray) -> None:
        self.color = int(gray[12, 0])
        self.image = gray.astype(np.float32)
        samples = gray[_ROWS[:, :, None], _COLS]
        stone = (samples == self.color).all(0)
        # The matching block on the opposite side is often unobscured.
        self.stone = stone | stone[:, ::-1]
        opacity = _BRICKS_Y.T @ self.stone.astype(np.float32) @ _BRICKS_X
        self.background = _FLOOR + (self.color - _FLOOR) * opacity
        self.bridge: _Point | None = None
        if self.color == _BLUE:
            rails = _fit(self._ink(_TREASURE, self.background), 8, 24, 0.5)
            (x, y), score = _best(np.minimum(rails, np.roll(rails, -24, 1)))
            if score >= 0.12:
                self.bridge = x + 12, y

    def _ink(self, color: int, bg: np.ndarray) -> np.ndarray:
        contrast = color - bg
        opacity = (self.image - bg) * contrast / np.maximum(64, contrast**2)
        ink = (1 - abs(1 - opacity)).clip(0, 1)
        ink[: 16 if self.color in (_GOLD, _BLACK) else 10] = ink[73:] = 0
        return ink

    def player(self, guess: _Point) -> _Point:
        if self.bridge:
            x, y = self.bridge
            if -9 < guess[0] - x < 8 and abs(guess[1] - y) <= 17:
                # We disappear against the blue wall half-way across.
                return max(0, min(159, guess[0])), max(0, min(95, guess[1]))
        ink = self._ink(self.color, self.background)
        return _best(_fit(ink, 4, 4), guess)[0]

    def item(self, player: _Point) -> tuple[_Point, float]:
        if self.color == _TREASURE:
            # The chalice flashes brighter and darker than either dragon.
            flash = np.maximum(
                0, np.maximum(108 - self.image, self.image - 193)
            )
            flash[:10] = flash[73:] = 0
            return _best(_fit(flash / max(12, flash.max()), 8, 9, 0.21))
        u, v, _ = _stamp(4, 4)
        x, y = player
        square = v[y, :, None] * u[x]
        bg = self.background + (self.color - self.background) * square
        key = self._ink(_GOLD if self.color == _GOLD else _BLACK, bg)
        return _best(_fit(key, 8, 3, 0.62))

    def wall(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        solid = self.stone[(y // 8).clip(0, 11), (x // 4).clip(0, 39)]
        if self.color in (_GOLD, _BLACK):
            solid &= (x < 74) | (x >= 86) | (y < 36)  # Gate passage
        if self.bridge:
            dx, dy = x - self.bridge[0], y - self.bridge[1]
            deck = (-16 <= dx) & (dx < 16) & (-12 <= dy) & (dy < 12)
            solid = np.where(deck, (dx < -8) | (dx >= 8), solid)
        return solid


def _distances(space: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Flood the reachable floor, one byte per cell, 255 for unreachable."""
    stride = 8 * space.shape[1]
    free = int.from_bytes(space.tobytes(), "little")
    front = int.from_bytes(goal.tobytes(), "little") & free
    costs = (1 << (8 * space.size)) - 1
    for update in range(255, 0, -1):
        if not front:
            break
        costs -= front * update  # Write the whole layer at once.
        free ^= front
        span = front >> 8 | front | front << 8
        front = (span >> stride | span | span << stride) & free
    result = costs.to_bytes(space.size, "little")
    return np.frombuffer(result, np.uint8).reshape(space.shape)


# If we start just before a double step, three presses give four steps.
_MOTION = tuple(product((-1, 0, 1), repeat=2))
_CHOICES = np.array(list(product(_MOTION, repeat=3)))
_STEPS = _CHOICES[:, [0, 0, 1, 2]]
_DX, _DY = _STEPS.cumsum(1).transpose(2, 0, 1)
_LATERAL = _STEPS[:, :, 0] != 0
_TURNS = abs(np.diff(_CHOICES, axis=1)).max(2).sum(1)


class _Routes:
    def __init__(self, screen: _Screen, here: _Point) -> None:
        # Extend passages past the edges so we stride through doorways.
        # The outer rim stops the flood from wrapping around.
        x, y = here
        self.xs = x % 4 + np.arange(-20, 180, 4)
        self.ys = y % 4 + np.arange(-20, 124, 4)
        self.col, self.row = x // 4 + 5, y // 4 + 5
        self.bridge = screen.bridge
        walls = [
            screen.wall(self.xs + i, self.ys[:, None] + j)
            for i, j in product((-2, 1), repeat=2)
        ]
        self.free = ~np.logical_or.reduce(walls)
        self.free[:, (0, -1)] = self.free[(0, -1), :] = False
        self.free[self.row, self.col] = True

    def maze_exit(self, entered: _Point, home: bool) -> _Point:
        # Only consider exits reachable *inside* this room.
        interior = np.s_[5:29, 5:45]
        floor = np.zeros_like(self.free)
        floor[interior] = self.free[interior]
        here = np.zeros_like(floor)
        here[self.row, self.col] = True
        reached = _distances(floor, here)[interior] < 255

        def doors(edge: np.ndarray, axis: np.ndarray) -> np.ndarray:
            runs = np.flatnonzero(np.diff(np.r_[False, edge, False]))
            return (axis[runs[::2] + 5] + axis[runs[1::2] + 4]) // 2

        clockwise = [
            *((x, -12) for x in doors(reached[0], self.xs)),
            *((172, y) for y in doors(reached[:, -1], self.ys)),
            *((x, 108) for x in doors(reached[-1], self.xs)[::-1]),
            *((-12, y) for y in doors(reached[:, 0], self.ys)[::-1]),
        ]
        if not clockwise:  # e.g. a pooled image of two rooms
            return 80, 108 if home else -12
        entry = abs(np.asarray(clockwise) - entered).sum(1).argmin()
        # Take the rightmost reachable exit on the way out, leftmost
        # on the way home. At the bridge, reverse to use the shortcut.
        turn = 1 if home != bool(self.bridge) else -1
        return clockwise[(entry + turn) % len(clockwise)]

    def steer(self, goal: _Point) -> tuple[list[int], _Point]:
        direct = abs(self.xs - goal[0]) + abs(self.ys[:, None] - goal[1])
        steps = _distances(self.free, direct == direct[self.free].min())
        cols, rows = self.col + _DX, self.row + _DY
        blocked = ~self.free[rows, cols].all(1)
        if self.bridge:
            # Stay in the middle. Touch a rail and you'll pick up the bridge.
            x, y = self.bridge
            deck = (abs(self.xs[cols] - x) <= 9) & (
                abs(self.ys[rows] - y) <= 15
            )
            blocked |= (deck & _LATERAL).any(1)
        end = rows[:, -1], cols[:, -1]
        # Among walks that finish equally close, prefer getting there
        # sooner. Break remaining ties on direct distance, then turns.
        best = ~blocked
        for test in steps[end], steps[rows, cols].sum(1), direct[end], _TURNS:
            best &= test == np.min(test, where=best, initial=test.max())
        i = best.argmax()
        forecast = self.xs[cols[i, -1]], self.ys[rows[i, -1]]
        return [direction(*move) for move in _CHOICES[i]], forecast


def _crossing(goal: _Point, guess: _Point) -> tuple[_Point, _Point]:
    """Remember the doorway we entered by and where to expect the player."""
    u, v = goal
    x, y = guess
    if u >= 160:
        return (-12, v), (max(3, x - 152), y)
    if u < 0:
        return (172, v), (min(157, x + 152), y)
    if v >= 96:
        return (u, -12), (x, max(2, y - 96))
    # Includes walking through a castle gate.
    return (u, 108), (x, min(94, y + 96))


_SOUTH, _NORTH = (80, 108), (80, -12)
# Aim for the side of each hall that gives a short walk in the next one.
# Cross the west hall low and enter the treasury on the right to get
# past the dragons without stopping for the sword.
_ROUTE = {
    "gold key": {},
    "black key": {_GOLD: _SOUTH, _MIDDLE: (172, 80), _EAST: (78, 108)},
    "black gate": {_EAST: (-12, 14), _MIDDLE: (-12, 74)},
    "cup": {_BLACK: (80, 47), _ROSE: (92, -12)},
    "home": {_WEST: (172, 12), _MIDDLE: _NORTH, _GOLD: (80, 50)},
}
_PICK_UP = {
    ("gold key", _GOLD): "gold gate",
    ("black key", _ROSE): "black gate",
    ("cup", _TREASURE): "home",
}


def _gap(a: _Point, b: _Point) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _reach(here: _Point, item: _Point, cup: bool) -> _Point:
    x, y = item
    close = abs(x - here[0]) <= 5 and abs(y - here[1]) <= 6
    if cup:
        return _SOUTH if close else item
    # Walk up through the key so it leads us into the gate.
    return x, y - 12 if close else y + 4


class Adventure(JoystickSequence):
    """Unlock the two gates and use the bridge to cross the blue maze."""

    task = "Adventure-v5"

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if terminated and reward == 1:
            return "chalice_home"
        return super()._outcome(obs, reward, terminated)

    def play(self) -> Iterator[int]:
        """Keep a hand on the wall in the maze and reverse on the way home."""
        # One pooled image shows *both* our old and our new position.
        # Take one more step after that to line up the four-step walks.
        light = []
        for _ in range(3):
            yield LEFT
            light.append(int(self.obs[-1].sum()))
        for _ in range((light.index(max(light)) + 2) % 3):
            yield LEFT

        quest = "gold key"
        item: _Point | None = None
        previous: _Screen | None = None
        goal = entered = _SOUTH
        guess = 56, 75
        while True:
            view = _Screen(self.obs[-1])
            room = view.color
            if previous and (
                room != previous.color
                or (view.stone != previous.stone).sum() > 15
            ):
                entered, guess = _crossing(goal, guess)
            here = view.player(guess)
            routes = _Routes(view, here)
            if next_quest := _PICK_UP.get((quest, room)):
                seen, fit = view.item(here)
                if fit > 0.2:
                    if item is None:
                        item = seen
                    elif _gap(seen, here) <= 16 and _gap(seen, item) > 4:
                        # It's moving with us.
                        quest, item = next_quest, None
            if (
                room == _GOLD
                and quest == "gold gate"
                and view.image[56, 40:43].min() > 138
            ):
                quest = "black key"  # Portcullis lifting
            if room == _BLACK and quest == "black gate":
                quest = "cup"

            if (quest, room) in _PICK_UP:
                seek = (40, 76) if quest == "cup" else here
                goal = _reach(here, item, quest == "cup") if item else seek
            elif quest == "gold gate":
                goal = 80, 75
            elif room == _BLUE:
                goal = routes.maze_exit(entered, quest == "home")
            else:
                onward = _SOUTH if quest == "home" else _NORTH
                goal = _ROUTE[quest].get(room, onward)

            # Leave the gold key off our return path and let the magnet
            # pull the black key aside.
            drop = (
                quest == "black key" and room == _MIDDLE and here[0] > 107
            ) or (quest == "cup" and room == _ROSE)
            buttons, guess = routes.steer(goal)
            previous = view
            if drop:
                buttons = [b + 8 if b else FIRE for b in buttons]
            yield from buttons
