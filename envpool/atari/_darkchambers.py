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


"""Find the exit on floor Z. Each staircase lies in a room we explored."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from functools import cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import FIRE, NOOP, Atari, direction, with_fire
from envpool.atari._paths import distances
from envpool.atari._vision import (
    SpriteLocator,
    associate,
    window_reduce,
)

# Heads and shoulders from our games. Each column is a pose.
# The floor ('.') shows through gaps in the figure.
_PORTRAITS = (
    (
        "key",
        (74, 193),
        """
    ........
    ........
    ........
    ........
    ..##....
    .#..####
    ..##.#.#
    ........
""",
    ),
    (
        "skull",
        (74, 170, 192),
        """
    11..1..1
    111.1.11
    11111111
    .11...1.
    ...111..
    ###..###
    ....#...
    ...#....
    """,
    ),
    (
        "skeleton",
        (74, 214),
        """
    .###.... ..###... .###.... ###..... ###..... ...###.. ..###...
    .##..... ..#.#... ..##.... .##..... .##..... ...##... ..##....
    ........ ........ ........ ........ ........ ........ ........
    ..##.... .##.##.. .##..... ##...... ##...... ....##.. ...##...
    .##..... #.....#. ..##.... .##..... .##..... ...##... ..##....
    ..##.... #.###.#. .##.#... ###..... ##...... ..#.##.. ..###...
    .#...... #.....#. #....#.. ...#.... ..#..... .#....#. .#......
    #.#..... #.#.#.#. ..##.... .#..#... .#.#.... ...##... #..#....
    """,
    ),
    (
        "guard",
        (74, 98, 131, 147, 214),
        """
    111111.. 111111.. .111111. 111111.. ...33... ..1111.. 111111.. ..1111.. ..111111 ..1111..
    ..1111.. ..1111.. .1111... 1111.... ..3333.. ..1111.. ..1111.. ..1111.. ..1111.. ..1111..
    .22222.. .22222.. .22222.. 22222... ..3.33.. .222222. .22222.. .222222. ..22222. .222222.
    222222.. 222222.. .222222. 222222.. ..3..33. 22222222 222222.. 22222222 ..222222 22222222
    2222.2.. 222.22.. .22.222. 2.2222.. ..3...3. 22222222 22.222.. 22222222 ..222.22 22222222
    222..2.. 22..22.. .22..22. 2..222.. ..33..3. 22222222 2..222.. 22222222 ..222..2 22222222
    .22222.. .22222.. .22222.. 22222... ...33.3. 22222222 .22222.. .2222222 ..22222. 2222222.
    .#####.. .#####.. .#####.. #####... ...3333. .######. .#####.. .######. ..#####. .######.
    """,
    ),
    (
        "ghost",
        (74, 214),
        """
    ####.... ...#.#.. ..###... ..###... ...#.#.. ....#### ####.... ....####
    ####.... ...#.#.. ..###... ..###... ...#.#.. ....#### ####.... ....####
    .####... ...###.. ..###... ..###... ...###.. ...####. .####... ...####.
    .####... ..#####. .#####.. .#####.. ..#####. ...####. .####... ...####.
    ######.. ..###### #######. #######. ..###### ..###### #####... ...#####
    .#####.. ..#####. .######. .######. ..#####. ..#####. .#####.. ..#####.
    ..#####. .######. .######. .######. .######. ..#####. .#####.. ..#####.
    ..###### .######. ..###### .######. ######.. .#####.. ..#####. .#####..
    """,
    ),
    (
        "wizard",
        (74, 136, 150),
        """
    ..111... ..111... ..111... ..111... ..111... ...111.. ...111.. ..111...
    ..111... ..111... ..111... ..111... ..111... ...111.. ...111.. ..111...
    ..111... ..111... ..111... ..111... ..111... ...111.. ...111.. ..111...
    .#####.. .#####.. ..###... .#####.. ..###... ...###.. ...###.. ..###...
    #######. #######. .#####.. #######. .#####.. ..#####. ..#####. .#####..
    #######. #######. .######. #######. .#####.. ..###### ..#####. ######..
    #######. #######. .######. #######. ######.. ..###### ..###### ######..
    ######.. .######. .#####.. #######. ######.. ..#####. ..###### .#####..
    """,
    ),
    (
        "shade",
        (74, 0),
        """
    .#.#.... ##.###.. .##.###. .#.#.... ...##... ...##...
    .#.#.... .#####.. ..#####. .#.#.... ...###.. ..###...
    ##.##... ..#####. ...##### ##.##... ...###.. ..###...
    ######.. ...####. ....#### ######.. ..####.. ..####..
    ####.##. ...####. ....#### ####.##. ######.. ..######
    ####.... ...####. ....#### ####.... .#####.. ..#####.
    #####... ..#####. ...##### #####... .#####.. ..#####.
    #####... ..####.. ...####. .####... .#####.. ..#####.
    """,
    ),
)


def _images(sheet: str, palette: tuple[int, ...]) -> np.ndarray:
    """Each column of pictures on the sheet shows one pose."""
    height = len(sheet.strip().splitlines())
    rows = [[".#1234".index(pixel) for pixel in line] for line in sheet.split()]
    slots = np.array(rows).reshape(height, -1, 8)
    actors: np.ndarray = np.array(palette, np.uint8)[slots.swapaxes(0, 1)]
    return actors


def _turns(sheet: str, palette: tuple[int, ...]) -> np.ndarray:
    """The DQN input can show two poses at once when someone turns."""
    current = _images(sheet, palette)
    _, h, w = current.shape
    blank = np.full_like(current[:1], 74)
    last = np.pad(
        np.vstack([current, blank]),
        ((0, 0), (1, 1), (1, 1)),
        constant_values=74,
    )
    before = np.vstack([
        last[:, i : i + h, j : j + w] for i in range(3) for j in range(3)
    ])
    result: np.ndarray = np.maximum(current[:, None], before).reshape(-1, h, w)
    return result


@cache
def _templates() -> tuple[SpriteLocator, np.ndarray]:
    votes = []
    labels = []
    for family, palette, sheet in _PORTRAITS:
        patch = _turns(sheet, palette)
        if family == "skull":
            # A ghost behind the skull is visible through its eyes.
            patch = np.vstack((patch, _turns(sheet, (0, *palette[1:]))))
        patch = patch[:, 1:-1, 1:-1]
        kept = np.unique(patch, axis=0)
        # If a black sprite flashes off against the gray floor,
        # max pooling will erase it.
        kept = kept[np.sum(kept != 74, axis=(1, 2)) >= 6]
        votes.append(kept)
        labels.extend([family] * len(kept))
    scan = SpriteLocator(
        np.concatenate(votes).repeat(2, 1), tops=np.arange(13, 145, 2)
    )
    return scan, np.array(labels)


_Sprite = tuple[float, float, str]


def _sprites(f: np.ndarray, hall: _Hall) -> list[_Sprite]:
    assert hall.top is not None
    find, family = _templates()
    y, x, k = find(f)
    label = family[k]
    seen: list[_Sprite] = []
    for r, c, kind in zip(y.tolist(), x.tolist(), label.tolist(), strict=False):
        u = c + 3 + hall.left
        v = (r + hall.top) * 0.5
        if not any(
            m == kind and max(abs(u - a), abs(v - b)) < 3 for a, b, m in seen
        ):
            seen.append((u, v, kind))
    return seen


class _Tracks:
    def __init__(self) -> None:
        self._old: list[tuple[float, float, float, float, str, int]] = []

    def watch(
        self, seen: list[_Sprite], when: int
    ) -> list[tuple[float, float, float, float, bool]]:
        old = self._old

        def near() -> Iterator[tuple[float, int, int, int]]:
            for i, (x, y, u, v, kind, t) in enumerate(old):
                dt = when - t
                for j, (a, b, dress) in enumerate(seen):
                    if kind != dress:
                        continue
                    err = max(abs(x + dt * u - a), abs(y + dt * v - b))
                    if err < 5 + dt:
                        yield err, i, j, dt

        taken, lost, more = associate(len(old), len(seen), near())
        crew = [old[i] for i in lost if when - old[i][-1] <= 10]
        for j in more:
            a, b, k = seen[j]
            crew.append((a, b, 0.0, 0.0, k, when))
        for i, j, dt in taken:
            x, y, u, v, _, _ = old[i]
            a, b, k = seen[j]
            u += 0.3 * ((a - x) / dt - u)
            v += 0.3 * ((b - y) / dt - v)
            crew.append((a, b, u, v, k, when))
        self._old = crew
        return [
            (a + (when - t) * u, b + (when - t) * v, u, v, k == "skull")
            for a, b, u, v, k, t in crew
        ]


_Point = tuple[int, int]
# On screen, the left and right walls have an opening every 128 TV lines.
_LINES: np.ndarray = np.arange(30, 305).reshape(-1, 5) // 2
_STONE = (np.arange(128)[:, None, None] + _LINES - 13 - 71) % 128 >= 24
_STONE = _STONE.sum(2)


def _scroll(view: np.ndarray, wall: int, last: int | None) -> int:
    edges: np.ndarray = (view[6:61, (0, 83)].astype(int) - 74) * 5
    if last is None:
        rows = np.arange(128)
        fee = np.zeros_like(rows)
    else:
        rows = np.arange(last - 6, last + 7)
        fee = abs(rows - last)
    diff = edges[None, :, :] - (wall - 74) * _STONE[rows % 128, :, None]
    mismatch = np.minimum(abs(diff), 2 * abs(wall - 74))
    return int(rows[np.argmin(mismatch.sum((1, 2)) * 20 + fee)])


# Four views of the head and coat from our own game. Each row
# of the figure occupies two TV lines.
_POSES = """
....11.. ..11.... ....11.. ...11...
...444.. ..444... ...###.. ...444..
...444.. ..444... ...###.. ...444..
...444.. ..444... ...444.. ...444..
...333.. ..333... ...333.. ...333..
..33.33. .33.33.. ..33333. ..3.333.
..33.33. .33.33.. ..33333. ..3.333.
..3.333. .333.3.. ..33333. ..33.33.
...333.. ..333... ...333.. ...333..
...222.. ..222... ...222.. ...222..
..22222. .22222.. ...222.. ...222..
"""


@cache
def _tailor(width: int, y: int, n: int) -> SpriteLocator:
    """Recognize the torso when a turn is pooled with the previous pose."""
    x = 4 - width // 2
    readings = _turns(_POSES, (74, 0, 85, 107, 129, 157))[
        :, y : y + n, x : x + width
    ]
    return SpriteLocator(
        np.unique(readings, axis=0).repeat(2, axis=1),
        tops=np.arange(13, 143, 2),
    )


def _hero(f: np.ndarray) -> np.ndarray:
    for w, y, n in ((6, 1, 9), (5, 5, 5), (4, 5, 5)):
        r, c, _ = _tailor(w, y, n)(f)
        if len(r):
            return np.column_stack([c + w // 2, r + 13 - 2 * y])
    return np.empty((0, 2), dtype=int)


class _Hall:
    top: int | None = None
    left = 0
    last: tuple[float, float] | None = None
    pushed = (0.0, 0.0)
    missing = 0

    def find(self, f: np.ndarray, wall: int) -> _Point | None:
        scroll = self.top = _scroll(f, wall, self.top)
        poses = _hero(f)
        x, y = poses.T.astype(float)
        y = (y - 13 + scroll) * 0.5
        if self.last is not None:
            # Unwrap the coordinates across the side of the TV. That way
            # the same instructions work for adjoining halls of any color.
            u, v = self.last
            dx, dy = self.pushed
            if self.missing < 6:
                u += dx
                v += dy
            x += np.round((u - x) / 160) * 160
            error_x = abs(u - x)
            crossing = (x < self.left) | (x >= self.left + 160)
            if min(abs(self.left - edge) for edge in (u, u - 160)) < 17:
                error_x -= np.minimum(error_x, 22) * crossing
            error = np.maximum(error_x, abs(v - y))
            if not len(x) or error.min() > 4 + 2 * self.missing:
                self.last = u, v
                self.missing += 1
                # When someone stands on top of us we may not reappear
                # until we shoot or walk away. Work from our last position.
                return round(u), round(v)
            near = error <= error.min() + 0.5
            x, y = x[near], y[near]
        elif not len(x):
            return None
        r, s = round(float(np.mean(x))), round(float(np.mean(y)))
        self.last = r, s
        self.missing = 0
        self.left = (r // 160) * 160
        return r, s


_STEP = {"N": (0, -1), "E": (1, 0), "W": (-1, 0), "S": (0, 1)}


class _Goal(NamedTuple):
    x: int
    y: int
    kind: str


def _course(start: _Point, guide: str) -> deque[_Goal]:
    i, j = start[0] // 40, start[1] // 64
    points: deque[_Goal] = deque()
    for word in guide.split():
        if "," in word:
            x, y = map(int, word.lstrip("!+").split(","))
            kind = {"!": "hazard", "+": "heal"}.get(word[0], "visit")
            points.append(_Goal(40 * i + x, 64 * j + y, kind))
        else:
            for way in word:
                u, v = _STEP[way]
                i, j = i + u, j + v
                points.append(_Goal(40 * i + 20, 64 * j + 38, "passage"))
    return points


_DZ, _DX = np.mgrid[-1:2, -1:2].reshape(2, -1)
_NORM2 = np.maximum(1, _DX * _DX + _DZ * _DZ)
_EIGHTHS = np.arange(1, 8)


class _Vista:
    """Draw just the rooms and passages that we intend to use."""

    def __init__(self, start: _Point, route: deque[_Goal]) -> None:
        edges: dict[_Point, set[_Point]] = {}
        last = start[0] // 40, start[1] // 64
        edges[last] = set()
        for x, y, _ in route:
            at = x // 40, y // 64
            if at != last:
                edges[last].add(at)
                edges.setdefault(at, set()).add(last)
                last = at

        cols, rows = zip(*edges, strict=False)
        first, top = min(cols) - 1, min(rows) - 1
        wide = max(cols) - first + 2
        high = max(rows) - top + 2
        walls = np.ones((32 * high, 10 * wide), bool)
        ceilings = []
        for (u, v), ways in edges.items():
            i, j = (v - top) * 32, (u - first) * 10
            room = walls[i : i + 32, j : j + 10]
            room[:] = False
            roof = (u, v - 1) not in ways
            if roof:
                ceilings.append((i, j))
            # An opening inside a hall spans the entire partition.
            # Between halls it's a narrow doorway.
            for d, band, door in [
                (-1, room, u % 4 == 0),
                (1, room[:, ::-1], u % 4 == 3),
            ]:
                closed = (u + d, v) not in ways
                if door or closed:
                    n = 2 if door else 1
                    band[:, :n] = True
                    if not closed:
                        band[19:24, :n] = False
                    if roof:
                        band[4:6, n] = True
        for i, j in ceilings:
            walls[i : i + 4, j - 1 : j + 11] = True
        self.rocks = pixels = walls.repeat(2, axis=1)
        self.walk = ~window_reduce(
            np.pad(pixels, ((0, 3), (2, 1)), constant_values=True),
            4,
            4,
            np.maximum,
        )
        self.origin = 40 * first, 64 * top
        for x, y, kind in route:
            if kind != "hazard":
                continue
            r, c = self.cell(x, y)
            self.walk[max(0, r - 7) : r + 4, max(0, c - 5) : c + 6] = False
        self.paths: dict[_Goal, np.ndarray] = {}

    def blocked(self, pos: _Point, attempt: _Point, goal: _Goal) -> None:
        r, c = self.cell(*pos)
        dx, dy = attempt
        i, j = r + dy, c + dx
        if not self.walk[i, j]:
            return
        self.walk[i, j] = False
        self.paths.clear()
        if self.trail(goal)[r, c] == 30000:
            # A flask can stay on the floor under our nose if we're
            # already well. Aim for the nearest tile we can reach.
            connected = self.trail(_Goal(*pos, "passage")) < 30000
            del self.paths[goal]
            self.trail(goal, connected)

    def cell(self, x: int, y: int) -> _Point:
        u, v = self.origin
        h, w = self.walk.shape
        return max(1, min(h - 2, (y - v) // 2)), max(
            1, min(w - 2, (x - u + 1) // 2)
        )

    def trail(
        self, stop: _Goal, within: np.ndarray | None = None
    ) -> np.ndarray:
        if stop not in self.paths:
            r, c = self.cell(stop.x, stop.y)
            y, x = np.ogrid[: self.walk.shape[0], : self.walk.shape[1]]
            gap = np.maximum(abs(y - r), abs(x - c))
            choices = self.walk if within is None else self.walk & within
            start = (gap == np.min(gap[choices])) & choices
            steps = np.full(self.walk.shape, 30000, np.int16)
            unvisited = self.walk.copy()
            at = 0
            while np.any(start):
                chart = distances(unvisited, start)
                fill = chart != 255
                np.add(chart, at, dtype=np.int16, where=fill, out=steps)
                start = chart == 254
                unvisited[fill & ~start] = False
                at += 254
            self.paths[stop] = steps
        return self.paths[stop]


def _entering(f: np.ndarray) -> bool:
    # Two lines through "Entering Level" on the title card. It can
    # be printed in grey on blue, white on black, etc.
    match: bytes = np.packbits(f[(28, 32), 32:64] > f[7, 8]).tobytes()
    return match == bytes.fromhex("effffb00fffeff80")


# Compass letters connect rooms. A comma marks a position inside
# one, such as a tonic to walk over before continuing to the stairs.
_GUIDE = {
    1: "SWWWS 28,56 NWWNENW 12,24 ESWSWWWNWNE 28,56",
    2: "SWW +12,24 SWNWSWSW 12,56",
    3: "NEENNESENE 28,24 WSWNWSWNW 12,56",
    4: "WWWW 36,40",
    5: "WSE 28,56 ESWWWNNW 12,24 SSWWSEE +12,56 EEE 28,56",
    6: "EEE 28,56",
    7: "WNE 28,56 WSEENESEEEEE !12,24 ENEN 28,24 SWWNW +12,24 EENWWWWW 12,56 WWWWSEEEEESW 12,24",
    8: "EESEEEEEE 12,24 WWWW 12,56 WNEENEEEEE 28,24 WWWS +12,56 NWWWN +12,56 EEEEEEEEESWWS 12,56 S 12,56",
    9: "EEEEEENWWWWWNNW 12,24 ESEEEEEESENEENW +12,56 WWWW 12,56",
    10: "E 28,24 EEEENE +28,24 +28,56 WWWWWWWSSEESWWWWWNEENNWWSE !28,24 28,56",
    11: "WWSWNWWWNWSWW 12,24",
    12: "EEES +28,56 WWWSSEENW 12,24 ESEEEEEEEEENNWWSE 28,56",
    13: "ES +28,56 WWSW 28,56 EEEEEEEEEENWWNNW 12,24 28,56",
    14: "WWWW 12,24 SEEEEEE 12,56",
    15: "NWWWSSEENW 12,24",
    16: "EEEESEEENEEEEEESSWWWWWWW 12,56 EEEEEEES +12,56 WWWW 12,56 WWWWWWW +28,56 +28,24 N +28,56 N 12,24",
    17: "EE +12,56 EEEEEEEEEE 12,56 WWWWSEEEESEE 28,56 WWNWWWWWWWWWWWWW 12,24",
    18: "SSEEEEEEEEEENWNEEEEESWSEENNN 12,24",
    19: "ESSSWWWWWWWNNN 12,56 EEESSWWNE 28,24",
    20: "WWWWSSWW +12,56 WWWW 28,56 EEEEEENNWWWWWSEE 28,24",
    21: (
        "EEEEEEEEEEEEEESSSWWNENWWWWWWWWSWWWWW +12,24 N 12,24 "
        "SEEEEEENEESESWWWWWW 12,24"
    ),
    # A short detour on Y gets us the key for the last locked door on Z.
    22: "ESWW 12,24 ESSEEEEEE 12,56",
    23: "WWWWWSEEEEESSWWWWWWWWWWWWWNE 4,40",
}


class Darkchambers(Atari):
    """Read the next turn from the map and look for a clear line of fire."""

    task = "Darkchambers-v5"

    def _reset(self) -> None:
        self._which = 0
        self._stairs()

    def _stairs(self) -> None:
        self._which += 1
        self._landing = True
        self._hall = _Hall()
        self._cast = _Tracks()
        self._post: _Point | None = None
        self._tried_shot = False
        self._digits = b""
        self._fire_until = 0
        self._ready = 0
        self._before: _Point | None = None
        self._try = (0, 0)
        self._held = 0
        self._visited: _Goal | None = None
        self._way: deque[_Goal] = deque()

    def _fight(
        self, f: np.ndarray, here: _Point, vista: _Vista, trail: np.ndarray
    ) -> tuple[int, int, bool]:
        r, c = vista.cell(*here)
        seen = _sprites(f, self._hall)
        last = self._visited
        # A skull can drop its key just after we cross the waypoint.
        if last is not None and any(
            kind == "key" and max(abs(i - last.x), abs(j - last.y)) < 5
            for i, j, kind in seen
        ):
            back = vista.trail(last)
            if 0 < back[r, c] < 30000:
                trail = back
        foes = self._cast.watch([s for s in seen if s[2] != "key"], self._t)
        x, y = here
        u, v = self._hall.pushed
        shifts = trail[r + _DZ, c + _DX].astype(float)
        if shifts.min() >= 30000:
            # We've been pushed out of our planned corridor. Head
            # for the nearest place from which we can rejoin it.
            rr, cc = np.nonzero(trail < 30000)
            k = int(np.argmin(abs(rr - r) + abs(cc - c)))
            shifts = np.maximum(abs(c + _DX - cc[k]), abs(r + _DZ - rr[k]))
        steps = shifts - 0.04 * (_DX * u + _DZ * v)
        arrive = x + _DX * 1.33
        travel = y + _DZ * 1.33
        best = np.zeros(9)
        exposure = float(shifts[4])
        lined_up = np.zeros(9, bool)
        for i, j, a, b, skull in foes:
            eta = max(abs(x - i), abs(y - j)) / 6
            if eta > 15:
                continue
            row, col = vista.cell(int(round(i)), int(round(j)))
            iy = r + (row - r) * _EIGHTHS // 8
            ix = c + (col - c) * _EIGHTHS // 8
            if vista.rocks[iy, ix].any():
                continue

            now = max(abs(x - i), abs(y - j))
            threat = np.maximum(
                abs(arrive - i - a * 2) / 7, abs(travel - j - b * 2) / 11
            )
            approach = 30 * np.maximum(0, 1 - threat / 1.65) ** 2
            if skull:
                approach *= 0.25
            steps += approach
            exposure += float(approach[4])
            h = min(eta, 6) * 0.4
            dx = i + a * h + 1 - x
            dy = j + b * h - y
            across = np.maximum(0, (_DX * dx + _DZ * dy) / _NORM2)
            miss = np.maximum(
                abs(dx - _DX * across) / 4, abs(dy - _DZ * across) / 7
            )
            if skull and 14 <= now <= 48:
                lined_up |= miss < 0.65
            treat = np.maximum(0.0, 1.25 - miss) / (1 + 0.02 * now)
            best = np.maximum(best, treat * (2 if skull else 1))
            # The skulls keep releasing monsters until we destroy them.
            # Try to stand in one of the eight firing lanes.
            ox = abs(dx - _DX * 1.33)
            oy = abs(dy - _DZ * 1.33)
            angled = np.minimum(abs(ox - oy), np.minimum(ox, oy))
            steps += (7 if skull else 0.4) * np.minimum(angled, 9) / (10 + now)
        # We stand still to shoot. Take the shot if it will intercept
        # a monster and it's safe to stand our ground.
        best[4] = 0
        target = int(best.argmax())
        k = int(steps.argmin())
        burst = False
        if self._which >= 22:
            # The last two floors have trapped doorways. Save health
            # by firing down the hall. Stay put if we're scoring hits.
            if (
                self._post is None
                or max(abs(x - self._post[0]), abs(y - self._post[1])) >= 6
            ):
                self._post, self._tried_shot = here, False
            digits = f[65:68, 56:78].tobytes()
            if digits != self._digits or (
                lined_up[target] and not self._tried_shot
            ):
                self._fire_until = self._t + 8
                self._digits = digits
            if lined_up[target]:
                self._tried_shot = True
                burst = self._t < self._fire_until
        if (
            best[target] > 0
            and (burst or self._t >= self._ready)
            and exposure + 0.22 - 6 * best[target] < steps[k]
        ):
            self._ready = self._t + 2
            return int(_DX[target]), int(_DZ[target]), True
        return int(_DX[k]), int(_DZ[k]), False

    def move(self, obs: np.ndarray, step: int) -> int:
        """Follow the route, opening fire when a monster comes into range."""
        f = obs[-1]
        if _entering(f):
            if not self._landing:
                self._stairs()
            return FIRE if step % 2 else NOOP
        if (f[6:61] == 74).sum() < 1700:
            return NOOP
        rim = np.bincount(f[6:61, [0, 83]].ravel(), minlength=256)
        rim[74] = 0
        color = int(rim.argmax())
        if rim[color] < 60:
            return NOOP
        at = self._hall.find(f, color)
        if at is None or self._hall.top is None:
            return NOOP
        if self._landing:
            guide = _GUIDE.get(self._which, "")
            if self._which == 23 and f[65:70, 52].sum() <= 70:
                # If we arrived empty-handed, there is one local key,
                # two rooms west between the two southbound passages.
                guide = guide.replace("SS", "SWW 12,24 EES", 1)
            self._way = _course(at, guide)
            if self._way:
                self._vista = _Vista(at, self._way)
                self._way = deque(
                    q for q in self._way if q.kind in ("visit", "heal")
                )
            self._landing = False
        if not self._way:
            return FIRE

        x, y = at
        while True:
            u, v, kind = self._way[0]
            if len(self._way) == 1 or not (
                (abs(x - u) < 4 and abs(y - v) < 5)
                or (kind == "heal" and f[66, 37] > 50)
            ):
                break
            self._visited = self._way.popleft()
        vista = self._vista
        if x == u and y == v:
            self._held = 0
        if self._before == at and self._try != (0, 0):
            self._held += 1
            if self._held >= 4 and not self._hall.missing:
                vista.blocked(at, self._try, self._way[0])
                self._held = 0
        else:
            self._held = 0
        trail = vista.trail(self._way[0])
        if len(self._way) > 1 and trail[vista.cell(*at)] == 0:
            self._way.popleft()
            trail = vista.trail(self._way[0])
        self._t = step
        dx, dy, shoot = self._fight(f, at, vista, trail)
        self._before = at
        self._try = (0, 0) if shoot else (dx, dy)
        key = direction(dx, dy)
        # Standing still while shooting, including directional fire.
        self._hall.pushed = (0.0, 0.0) if shoot else (4 * dx / 3, 4 * dy / 3)
        return with_fire(key) if shoot else key
