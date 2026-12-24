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

"""Read the masonry, draw the maze and take its treasure to the exit."""

from functools import lru_cache

import numpy as np

from envpool.atari._controller import (
    DOWN,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UF,
    UP,
    Atari,
)
from envpool.atari._paths import Links, distances
from envpool.atari._vision import playfield_residual

_Ink = tuple[tuple[int, ...], int]
_Cell = tuple[int, int]
_Doors = dict[_Cell, tuple[int, _Cell]]
_STEPS = {UP: (-1, 0), RIGHT: (0, 1), LEFT: (0, -1), DOWN: (1, 0)}

# Each row has 40 bricks, each four TV pixels wide and four lines tall.
_CENTERS = (np.arange(84) + 0.5) * 160 / 84 - 0.5
_PICK_X = np.rint((np.arange(40) + 0.5) * 84 / 40 - 0.5).astype(int)
_LINE: np.ndarray = (
    np.arange(420).reshape(84, 5) // 2
)  # two samples per TV line
_ROWS = np.arange(10, 42)
_PICK_Y = np.rint((_ROWS + 0.5) * 4 / 2.5 - 0.5).astype(int)
_COURSE: np.ndarray = _LINE // 4
_SOLID = [np.all(_COURSE[16:68] % 4 == j, axis=1) for j in range(4)]


@lru_cache(8)
def _stripes(colors: _Ink) -> tuple[np.ndarray, np.ndarray]:
    """What a solid wall looks like when still and when scrolling."""
    shades, air = colors
    phase = np.repeat(np.arange(4), 3)[:, None, None]
    second = np.tile([0, -1, 1], 4)[:, None, None]
    stone = np.array(shades)
    a = stone[(_COURSE + phase) % 4]
    b = stone[(_COURSE + phase + second) % 4]
    lines = np.rint(np.maximum(a, b).mean(2)).astype(int)

    # Near an edge the sample may mix two courses on each picture.
    # Consider all patterns of brick and air two courses either side.
    bits = np.arange(32)[:, None, None, None]
    offset = _COURSE[_PICK_Y] - _ROWS[:, None]
    first = np.where((bits >> (2 + offset)) & 1, a[:, _PICK_Y], air)
    last = np.where((bits >> (2 + offset + second)) & 1, b[:, _PICK_Y], air)
    prints = np.rint(np.maximum(first, last).mean(3)).astype(int)
    samples = np.zeros((2, *prints.shape[1:], 256), np.int8)
    pattern, band, row = np.indices(prints.shape)
    samples[(pattern >> 2) & 1, band, row, prints] = 1
    # Zero means unknown, including colors that can be read either way.
    return lines, samples[0] - samples[1]


def _palette(f: np.ndarray) -> _Ink | None:
    """Sample a stationary frame on entering a new maze."""
    view = f[16:68, 5:]
    repeats = view[2:][view[2:] == view[:-2]]
    ground = int(np.bincount(repeats, minlength=256).argmax())
    hist = np.array([
        np.bincount(view[k].ravel(), minlength=256) for k in _SOLID
    ])
    hist[:, ground] = 0
    if np.min(hist.max(1)) < 30:
        return None
    bands = hist.argmax(1)
    stack = np.roll(bands, -bands.argmin())
    return (
        (tuple(stack.tolist()), ground) if np.all(np.diff(stack) > 0) else None
    )


def _uncover(votes: np.ndarray) -> np.ndarray:
    # Rows repeat their first half, sometimes in reverse. Read through
    # a sprite by checking the other copy of the same brick.
    left, right = np.hsplit(votes, 2)
    reverse = (
        np.sum(np.sign(left) * (np.sign(right[:, ::-1]) - np.sign(right)), 1)
        > 0
    )

    def pair(x: np.ndarray) -> np.ndarray:
        return np.where(reverse[:, None], x[:, ::-1], x)

    total = left + pair(right)
    return np.hstack([total, pair(total)])


def _open(floor: np.ndarray) -> np.ndarray:
    # The explorer fits in a gap three courses high and two bricks wide.
    tall = np.zeros_like(floor)
    tall[1:-1] = floor[:-2] & floor[1:-1] & floor[2:]
    wide = tall & np.roll(tall, -1, 1)
    wide[:, [0, -1]] = False
    return wide


def _tunnels(layout: np.ndarray) -> _Doors:
    # T-shaped cuts in the walls are passages. Step toward one T
    # to emerge from its partner on the same row.
    floor = layout > 0
    walk = _open(floor)
    tip = floor & np.roll(floor, 1, 0) & np.roll(floor, -1, 0)
    stem = floor & np.roll(layout < 0, 1, 0) & np.roll(layout < 0, -1, 0)
    right = walk & np.roll(stem, -2, 1) & np.roll(tip, -3, 1)
    left = walk & np.roll(stem, 1, 1) & np.roll(tip, 2, 1)
    pairs = {}
    for y in np.flatnonzero((right.sum(1) == 1) & (left.sum(1) == 1)).tolist():
        west = y, int(left[y].argmax())
        east = y, int(right[y].argmax())
        pairs[east] = RIGHT, west
        pairs[west] = LEFT, east
    return pairs


def _explorer(f: np.ndarray, expected: int | None) -> int | None:
    head, body, feet = f[38:41].astype(int)
    lit = (body >= 148) & (head >= 71) & (feet >= 65) & (body <= 190)
    lit[:3] = False
    if not lit.any():
        return None
    weights = np.maximum(0, f[38:41].astype(int) - 100).sum(0)

    plume = np.convolve(weights, [1, 2, 1], mode="same")
    error = 0 if expected is None else abs(_CENTERS - 4 * expected - 3)
    center = np.where(lit, plume - 36 * error, -np.inf).argmax()
    region = slice(center - 1, center + 2)
    x = float(_CENTERS[region] @ weights[region] / weights[region].sum())
    return max(1, min(38, round((x - 2.5) / 4)))


@lru_cache(maxsize=12)
def _distance(mark: bytes, board: bytes, tunnels: Links) -> np.ndarray:
    floor = np.frombuffer(board, dtype=bool).reshape(-1, 40)
    goal = np.frombuffer(mark, dtype=bool).reshape(floor.shape)
    return distances(floor, goal, tunnels, diagonal=False)


class _Maze:
    def __init__(self, ink: _Ink) -> None:
        self.ink = ink
        self.readings: np.ndarray = np.zeros((256, 40), np.int32)
        self.map = self.readings.copy()
        self.clear = np.zeros_like(self.map)
        self.top = 16
        self.deepest = 16
        self.doors: _Doors = {}
        self.missing = 0
        self.expected: int | None = None

    def read(self, f: np.ndarray) -> tuple[_Cell, int] | None:
        lines, key = _stripes(self.ink)
        bright = f[18:68] != self.ink[1]
        quality = (bright & (f[18:68] == lines[:, 18:68, None])).sum(
            axis=(1, 2)
        )
        i = int(quality.argmax())
        if quality[i] < 200:
            return None
        phase, pool = divmod(i, 3)
        delta = (0, -1, 1)[pool]
        if pool and phase == self.top % 4:
            # Both orders of the two scenes produce the same shades.
            # We've already been to one of the positions.
            phase = (phase + delta) % 4
            delta = -delta
            i = 3 * phase + 3 - pool
        view = f[_PICK_Y]
        bricks = key[i, np.arange(32)[:, None], view[:, _PICK_X]]
        old = self.top
        self.top = r = self.align(bricks, phase)
        self.deepest = max(self.deepest, r)

        detail = abs(playfield_residual(view)) > 2
        bricks[detail[:, _PICK_X] | detail[:, _PICK_X - 1]] = 0
        panel = slice(r - 14, r + 18)
        self.readings[panel] += bricks
        self.map[panel] = _uncover(self.readings[panel])
        predicted = self.expected if abs(r - old) <= 1 else None
        x = _explorer(f, predicted)
        if predicted is not None and (x is None or abs(x - predicted) > 3):
            self.missing += 1
            if self.missing <= 2:
                # A bright keyhole can look like a person.
                # On some scrolls the head appears four lines lower.
                lower = _explorer(f[1:], predicted)
                x = (
                    lower
                    if lower is not None and abs(lower - predicted) <= 1
                    else predicted
                )
        else:
            self.missing = 0
        return ((r, x), delta) if x is not None else None

    def align(self, view: np.ndarray, phase: int) -> int:
        prefer = self.top + (phase - self.top + 2) % 4 - 2
        limit = self.map.shape[0] - 18

        def error(row: int) -> int:
            if row < 14 or row >= limit:
                return 10000
            seen = np.sign(self.map[row - 14 : row + 18]) * view
            return int((seen < 0).sum())

        if error(prefer) < 35:
            return prefer
        # If we lost a life, match the landing to an earlier view.
        return min(
            range(16 + phase, min(limit, self.deepest + 6), 4),
            key=lambda y: 8 * error(y) + abs(prefer - y),
        )

    def step(self, pos: _Cell, direction: int, free: np.ndarray) -> _Cell:
        door = self.doors.get(pos)
        if door and door[0] == direction:
            return door[1]
        v, u = _STEPS.get(direction, (0, 0))
        to = pos[0] + v, pos[1] + u
        return to if free[to] else pos


from dataclasses import dataclass

from envpool.atari._vision import groups


@dataclass
class _Figure:
    y: float
    x: float
    strength: float
    v: float = 0.0
    u: float = 0.0
    shot: bool = False
    still: int = 0


def _tracks(
    maze: _Maze, f: np.ndarray, here: _Cell, earlier: _Cell | None, blur: int
) -> list[_Figure]:
    flecks = abs(playfield_residual(f[16:68]))
    flecks[:, :4] = 0

    def hide(row: int, col: int, strong: bool) -> None:
        x = round((4 * col + 3) * 0.525)
        y = round((row - here[0]) * (4 / 2.5)) + 23
        if -4 < y < len(flecks) + 3:
            radius = 3 if not strong else 5
            flecks[
                max(0, y - 3) : y + 4, max(0, x - radius) : x + radius + 1
            ] = 0

    # Ignore the explorer. A pooled view of a tunnel crossing can
    # show his image at *both* ends.
    hide(*here, True)
    if earlier and abs(earlier[0] - here[0]) <= 1:
        hide(*earlier, True)

    y, x = np.nonzero(flecks > 4)
    px = (x + 0.5) * (40 / 84)
    py = here[0] + (y * 2.5 - 54.75 + 2 * blur) / 4
    # Relics glint in the same place until we pick them up.
    # Monsters enter places we previously saw were empty.
    lit: np.ndarray = np.zeros((40, 42), bool)
    lit[16 + py.astype(int) - here[0], 1 + px.astype(int)] = True
    above = lit[:-2] | lit[1:-1] | lit[2:]
    empty = ~(above[:, 2:] | above[:, 1:-1] | above[:, :-2])[4:30]
    for _, c in (here, earlier or here):
        empty[8:15, max(0, c - 3) : c + 5] = False
    maze.clear[here[0] - 11 : here[0] + 15] += empty
    visible = maze.clear[py.astype(int), np.minimum(px.astype(int), 39)] >= 2
    y, x = y[visible], x[visible]
    labels = groups(y, x, 3, 2)
    ink = flecks[y, x]
    size = np.bincount(labels, ink)
    row = np.bincount(labels, ink * y)
    col = np.bincount(labels, ink * x)
    return [
        _Figure(
            row[k] / m * 2.5 + 4 * here[0] - 54.75 + 2 * blur,
            (col[k] / m + 0.5) * (160 / 84),
            m,
        )
        for k, m in enumerate(size.tolist())
        if m > 50
    ]


# Key, jewelry and final relic, in the order we plan to visit them.
# Locations counted in courses of masonry from the opening hall.
def _mouths(bricks: np.ndarray) -> list[_Cell]:
    """Spot the little monster dens by their one- or two-brick islands."""
    scene = bricks
    pad = np.pad(np.sign(scene), 3, constant_values=-1)

    def offset(y: int, x: int) -> np.ndarray:
        return pad[3 + y : 3 + y + len(scene), 3 + x : 3 + x + 40]

    mouths = []
    for size in (1, 2):
        island = np.ones_like(scene, bool)
        for dx in range(-1, size + 1):
            middle = -1 if 0 <= dx < size else 1
            island &= (
                (offset(-1, dx) > 0)
                & (offset(1, dx) > 0)
                & (offset(0, dx) == middle)
            )
        if not island.any():
            continue
        for dy, dx in _STEPS.values():
            right = (size - 1) if dx > 0 else 0
            opens = island & (offset(2 * dy, 2 * dx + right) > 0)
            for y, x in np.argwhere(opens).tolist():
                mouths.append((y + 3 * dy, x + 3 * dx))
    return mouths


@lru_cache(maxsize=8)
def _chart(
    rows: bytes,
) -> tuple[np.ndarray, _Doors, Links, list[_Cell]]:
    plan = np.frombuffer(rows, np.int8).reshape(-1, 40)
    doors = _tunnels(plan)
    starts = np.array([y * 40 + x for y, x in doors])
    ends = np.array([y * 40 + x for _, (y, x) in doors.values()])
    return _open(plan >= 0), doors, Links(starts, ends), _mouths(plan)


_TOURS = (
    ((23, 13), (47, 25), (67, 17), (79, 2), (97, 23), (125, 4), (172, 5)),
    ((26, 32), (39, 10), (69, 5), (103, 10), (122, 23), (138, 6), (160, 5)),
    ((35, 4), (17, 32), (62, 4), (73, 27), (95, 6), (156, 6), (170, 26)),
    ((21, 36), (49, 32), (120, 14), (145, 16), (171, 19)),
)


class Tutankham(Atari):
    """Collect the relics and take the key through each tomb."""

    task = "Tutankham-v5"
    actions = (NOOP, UP, RIGHT, LEFT, DOWN, UF, RF, LF)

    def _reset(self) -> None:
        self._stage = -1
        self._maze: _Maze | None = None
        self._landing: _Ink | None = None
        self._pending = (NOOP, NOOP)

    def _enter(self, colors: _Ink) -> None:
        self._stage += 1
        self._maze = maze = _Maze(colors)
        self._last: _Cell | None = None
        self._direction = NOOP
        self._delay = 0.0
        self._wait = 0
        self._visits = np.zeros_like(maze.map)
        self._tour = list(_TOURS[self._stage % len(_TOURS)])
        self._figures: list[_Figure] = []

        self._near = 0

    def _advance(
        self, maze: _Maze, free: np.ndarray, pos: _Cell, action: int
    ) -> _Cell:
        next_ = maze.step(pos, action, free)
        return maze.step(pos, self._direction, free) if next_ == pos else next_

    def _forecast(self, maze: _Maze, free: np.ndarray, here: _Cell) -> _Cell:
        # At some timings we see a turn one observation later.
        if here == self._last:
            self._wait += 1
            if self._wait >= 3:
                self._direction = NOOP
        elif self._last is not None:
            self._wait = 0
            now, earlier = [
                self._advance(maze, free, self._last, a) for a in self._pending
            ]
            self._delay = max(
                -2.0,
                min(
                    2.0,
                    0.97 * self._delay
                    + int(here == earlier)
                    - int(here == now),
                ),
            )
            for a in _STEPS:
                if here == maze.step(self._last, a, free):
                    self._direction = a
                    break
        self._last = here
        if self._delay <= 0:
            return here
        return self._advance(maze, free, here, self._pending[0])

    def _route(
        self, tunnels: Links, here: _Cell, floor: np.ndarray
    ) -> np.ndarray:
        if len(self._tour) > 1:
            dy = abs(self._tour[0][0] - here[0])
            dx = abs(self._tour[0][1] - here[1])
            if dy == dx == 0 or (max(dy, dx) <= 1 and self._near >= 3):
                self._tour.pop(0)
                self._near = 0
            elif max(dy, dx) <= 1:
                self._near += 1

        board = floor.tobytes()
        field = np.zeros_like(floor)
        field[here] = True
        traveled = _distance(field.tobytes(), board, tunnels)
        rows, cols = np.mgrid[: len(floor), :40]
        y, x = self._tour[0]
        cost = abs(y - rows) + 0.3 * abs(x - cols)

        rank = cost + 0.04 * traveled + 0.1 * self._visits[: len(floor)]
        mark = float(np.min(rank[traveled < 254]))
        goal = (rank == mark) & (traveled < 254)
        return _distance(goal.tobytes(), board, tunnels)

    def _watch(self, maze: _Maze, f: np.ndarray, at: _Cell, smear: int) -> None:
        figures = _tracks(maze, f, at, self._last, smear)
        used = set()
        for q in figures:
            missing, index = min(
                (
                    (max(abs(q.y - old.y - old.v), abs(q.x - old.x - old.u)), j)
                    for j, old in enumerate(self._figures)
                    if j not in used
                ),
                default=(30, -1),
            )
            if missing <= 14:
                used.add(index)
                old = self._figures[index]
                dy, dx = q.y - old.y, q.x - old.x
                q.still = 1 + old.still if abs(dx) + abs(dy) < 1 else 0
                q.v, q.u = (dy + old.v) * 0.5, (dx + old.u) * 0.5
                q.shot = (abs(dx) > 8 and abs(dy) < 3) or (
                    old.shot and abs(dx) > 4
                )
        self._figures = figures

    def _act(
        self,
        maze: _Maze,
        f: np.ndarray,
        here: _Cell,
        free: np.ndarray,
        trail: np.ndarray,
    ) -> int:
        y, x = here
        if len(self._tour) == 1:
            # With the key we can walk through the carving on the wall.
            row, col = self._tour[0]
            if x == col and 0 < abs(row - y) <= 4:
                return DOWN if y < row else UP

        r, c = 4 * y + 3, 4 * x + 3
        options = {a: maze.step(here, a, free) for a in _STEPS}
        options = {a: p for a, p in options.items() if p != here}

        def progress(action: int) -> float:
            place = options[action]
            return (
                float(trail[place]) * 0.65 if place[0] < len(trail) else 255.0
            )

        slipping_at = options.get(self._direction, here)
        options[LF] = options[RF] = slipping_at
        crowd = [
            q
            for q in self._figures
            if not q.shot
            and q.still < 18
            and max(abs(q.y - r), abs(q.x - c)) < 60
        ]
        # Shoot across a den before the creature comes out.
        cover = {
            LF if j < x else RF
            for i, j in self._mouths
            if abs(i - y) <= 2 and abs(j - x) < 12
        }
        # Each pip at the top buys one smart bomb.
        if np.max(f[10:12, 55:76]) > int(f[8, 9]) + 25:
            options[UF] = here

        def reach(q: _Figure, b: int) -> bool:
            if b != (LF if q.x < c else RF) or abs(q.y - (r - 2)) >= 5:
                return False
            end = max(0, min(39, round((q.x - 3) / 4)))
            return not np.any(maze.map[y, min(end, x) : max(end, x) + 1] < 0)

        def cost(action: int) -> float:
            value = progress(action)
            if action == UF:
                return value + 4.0
            value += 0.5 * (action in (LF, RF))
            hit = False
            for q in crowd:
                caught = reach(q, action)
                cell = options[action]
                gap = np.inf
                # If we're passing close by, look two more steps ahead.
                for t in (1, 2, 3):
                    i, j = cell
                    dy = q.y + t * q.v - (4 * i + 3)
                    dx = q.x + t * q.u - (4 * j + 3)
                    gap = min(gap, max(abs(dy), abs(dx)))
                    if caught or gap >= 24 or t == 3:
                        break
                    cell = maze.step(cell, action, free)
                value += (
                    20 * max(0.0, 1 - gap / 20) ** 2 * (0.3 if caught else 1.0)
                )
                hit |= caught
            return value - hit - 0.65 * (action in cover)

        pick = min(options, key=cost)
        if pick in (LF, RF) and slipping_at == here and self._visits[here] > 12:
            return min(
                (k for k in _STEPS if k in options), key=progress, default=pick
            )
        return pick

    def move(self, obs: np.ndarray, step: int) -> int:
        """Plan a turn from the newest view of the maze."""
        f = obs[-1]
        maze = self._maze
        if (f[16:67] == 236).sum() > 200:
            return NOOP
        if maze is None or (f[20:64] == maze.ink[1]).sum() < 90:
            colors = _palette(f)
            if colors is not None and colors == self._landing:
                self._enter(colors)
                maze = self._maze
            self._landing = colors
        else:
            self._landing = None
        if maze is None:
            return NOOP
        position = maze.read(f)
        if position is None:
            return DOWN
        here, blur = position
        top = np.sign(maze.map[: maze.deepest + 20]).astype(np.int8)
        free, maze.doors, tunnels, self._mouths = _chart(top.tobytes())
        self._visits[here] += 1
        if blur:
            self._delay = -2
        self._watch(maze, f, here, blur)
        pred = self._forecast(maze, free, here)
        stop = min(len(free), max(pred[0] + 2, maze.deepest + 17))
        known = free[:stop].copy()
        known[-1] = known[:15] = False
        known[pred] = True
        trail = self._route(tunnels, pred, known)
        key = self._act(maze, f, pred, free, trail)
        self._pending = key, self._pending[0]
        expected = (
            pred if self._delay > 0 else self._advance(maze, free, pred, key)
        )
        maze.expected = expected[1]
        return key
