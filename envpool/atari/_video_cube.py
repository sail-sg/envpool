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

"""Deliver each color to its side of the Video Cube.

Try to paint the back blue, for example. Carry blue over the bottom
edge to get a look at two new faces while making our first delivery.
The destination colors are from practice on Cube 1. We learn what's
*on* the cube by walking around it.

A useful measure of progress is how far all the colors still have
to travel. A move can reduce this by at most one. Swapping two
colors at the same site can't reduce it at all.
"""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from heapq import nsmallest
from itertools import pairwise

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    JoystickSequence,
)
from envpool.atari._vision import print_glyphs

type _Axes = tuple[int, int, int]
type _Cells = frozenset[int]
type _Paint = tuple[_Cells, ...]
type _Path = tuple[int, ...]

# Right, down, outward, for the initial view and each of its neighbors.
_FRONT = (1, 2, 3)


def _roll(face: _Axes) -> dict[int, _Axes]:
    x, y, z = face
    return {
        UP: (x, z, -y),
        RIGHT: (-z, y, x),
        LEFT: (z, y, -x),
        DOWN: (x, -z, y),
    }


_FACES = (_FRONT, *_roll(_FRONT).values(), (-1, 2, -3))


def _grid(face: _Axes) -> Iterator[tuple[int, ...]]:
    for y in (-1, 0, 1):
        for x in (-1, 0, 1):
            p = [0] * 3
            for axis, coord in zip(face, (x, y, 2), strict=True):
                p[abs(axis) - 1] = coord if axis > 0 else -coord
            yield tuple(p)


_CUBE = [p for face in _FACES for p in _grid(face)]


@cache
def _side(face: _Axes) -> tuple[int, ...]:
    return tuple(map(_CUBE.index, _grid(face)))


@cache
def _exits(face: _Axes, k: int) -> dict[int, tuple[int, _Axes]]:
    row, col = divmod(k, 3)
    links = {}
    for b, y, x in (
        (UP, row - 1, col),
        (RIGHT, row, col + 1),
        (LEFT, row, col - 1),
        (DOWN, row + 1, col),
    ):
        view = face if 0 <= x < 3 and 0 <= y < 3 else _roll(face)[b]
        links[_side(view)[y % 3 * 3 + x % 3]] = b, view
    return links


_EDGES = [_exits(view, k) for view in _FACES for k in range(9)]
_ALL = frozenset(range(54))
_PALETTE = np.array([90, 148, 132, 169, 107, 104])  # Face colors in our plan.
_GOAL = tuple(frozenset(_side(f)) for f in _FACES)


def _paths(site: int, walls: _Cells = frozenset()) -> dict[int, _Path]:
    routes: dict[int, _Path] = {site: ()}
    queue = deque([site])
    while queue:
        here = queue.popleft()
        for i in _EDGES[here]:
            if i not in routes and i not in walls:
                routes[i] = (*routes[here], i)
                queue.append(i)
    return routes


_DISTANCE = [{j: len(path) for j, path in _paths(i).items()} for i in range(54)]


@dataclass(frozen=True)
class _Cube:
    """What we've seen. Unseen tiles don't belong to any color yet."""

    paint: _Paint
    hand: int
    here: int

    def walks(self) -> dict[int, _Path]:
        # Can't walk on your own color.
        return _paths(self.here, self.paint[self.hand])

    def scout(
        self, unknown: _Cells, started: bool, look: int | None
    ) -> tuple[_Path, int | None]:
        """Make a delivery if we can. Otherwise go see a new tile."""
        if look is None or look not in unknown:
            walks = self.walks()
            holes = walks.keys() & _GOAL[self.hand]
            if not started:
                holes.discard(self.here)  # FIRE doesn't start play.

            def price(i: int) -> tuple[int, int]:
                # Pay a step extra to reach a center before it's sealed in,
                # or to enter an unseen face away from its corners.
                corner = i in unknown and i % 9 in (0, 2, 6, 8)
                return len(walks[i]) + corner - (i % 9 == 4), -i

            if holes:
                return walks[min(holes, key=price)], None
            look = min(unknown, key=_DISTANCE[self.here].__getitem__)
        # If we're blocked, swap and we'll be able to cross.
        path = _paths(self.here)[look]
        return (() if path[0] in self.paint[self.hand] else path), look

    def swap(self, dst: int) -> "_Cube":
        other = next(c for c, tiles in enumerate(self.paint) if dst in tiles)
        after = list(self.paint)
        after[other] -= {dst}
        after[self.hand] |= {dst}
        return _Cube(tuple(after), other, dst)


type _Tour = tuple[_Cube, ...]
type _Delivery = tuple[int, _Tour]


def _priority(delivery: _Delivery) -> tuple[int, int]:
    waste, tour = delivery
    holes = 0
    for i, tiles in enumerate(tour[-1].paint):
        holes += len(_GOAL[i] - tiles)
        center = i * 9 + 4
        if center not in tiles and _EDGES[center].keys() <= tiles:
            waste += 2  # Prefer to paint the center before finishing its rim.
    return waste, holes


def _steps(tour: _Tour) -> dict[_Cube, int]:
    """Compile a tour into joystick prompts, skipping any loops."""
    steps = {}
    for cube, drop in pairwise(tour):
        walk = cube.walks()[drop.here]
        # Asking to move to the current square means "Press FIRE here."
        for a, b in pairwise((cube.here, *walk, drop.here)):
            steps[_Cube(cube.paint, cube.hand, a)] = b
    return steps


def _plan(start: _Cube) -> dict[_Cube, int]:
    """Compare 18 partial tours after each swap."""

    @cache
    def fare(src: _Cells, dst: _Cells) -> int:
        if not dst:
            return 0  # One surplus color stays in our hand.
        j = next(iter(dst))
        return min(_DISTANCE[i][j] + fare(src - {i}, dst - {j}) for i in src)

    @cache
    def postage(pieces: _Cells, goal: _Cells) -> list[int]:
        # Cost of delivering all of this color, including one in hand.
        src, dst = pieces - goal, goal - pieces
        drops = [(j, fare(src, dst - {j})) for j in dst]
        surplus = [fare(src, dst)] if len(src) == len(dst) else []
        return [
            min(surplus + [p + row[j] for j, p in drops]) for row in _DISTANCE
        ]

    beam: list[_Delivery] = [(0, (start,))]
    seen = {start}
    while beam:
        options = []
        for paid, tour in beam:
            cube = tour[-1]
            color = cube.hand
            cost = postage(cube.paint[color], _GOAL[color])
            bids = []
            for dst, path in cube.walks().items():
                # Waste a step if it doesn't pay down the postage.
                waste = paid + len(path) + cost[dst] - cost[cube.here]
                # Waste a swap if we deliver to the wrong face.
                # Waste another if we also remove a finished tile.
                face = dst // 9
                waste += (color != face) + (dst in cube.paint[face])
                bids.append((waste, dst))
            for waste, dst in nsmallest(6, bids):
                after = cube.swap(dst)
                if after not in seen:
                    route = (*tour, after)
                    if after.paint == _GOAL:
                        return _steps(route)
                    options.append((waste, route))
        beam = []
        for paid, tour in sorted(options, key=_priority):
            if tour[-1] not in seen:
                seen.add(tour[-1])
                beam.append((paid, tour))
                if len(beam) == 18:
                    break
    raise ValueError("Couldn't find a delivery route.")


# Pixels inside each square. The first column is clear of Hubie.
_COL = 22 + 14 * np.tile(np.arange(3), 3)
_ROW = 12 + 20 * np.repeat(np.arange(3), 3)
_TILES = np.arange(17) + _ROW[:, None], np.arange(12) + _COL[:, None]


@cache
def _digits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    photos = bytes.fromhex(
        "386cc6c6c66c3800 1838181818187e00 7cc6063ce0c0fe00 "
        "fc06067c0606fc00 ccccccfe0c0c0c00 fcc0c0fc0606fc00 "
        "7cc0c0fcc6c67c00 fe060c1818303000 7cc6c67cc6c67c00 "
        "7cc6c67e06067c00"
    )
    y, x, ink = print_glyphs(photos, np.arange(95, 54, -8), np.full(6, 180))
    # The digits cycle through different colors. Match on shape.
    ink /= np.linalg.norm(ink, axis=(2, 3), keepdims=True)
    return y, x, ink


def _counter(gray: np.ndarray) -> int:
    y, x, ink = _digits()
    lit = gray[y, x].astype(float) - 17  # Background
    digits = (lit[:, None] * ink).sum((2, 3)).argmax(1)
    return int(digits @ (10 ** np.arange(6)))


def _read(gray: np.ndarray) -> tuple[tuple[int, ...], int, int] | None:
    top = gray[_ROW, _COL].astype(np.int16)
    palette = abs(top[:, None] - _PALETTE)
    if palette.min(1).any():
        return None
    tiles = gray[_TILES[0][:, :, None], _TILES[1][:, None, :]].reshape(9, -1)
    diff = abs(tiles - top[:, None])
    k, p = divmod(int(diff.argmax()), diff.shape[1])
    if not diff[k, p]:
        return None
    hand = int(abs(_PALETTE - tiles[k, p]).argmin())
    return tuple(map(int, palette.argmin(1))), k, hand


class VideoCube(JoystickSequence):
    """Scout while carrying paint. Plan the rest once we've seen six faces."""

    task = "VideoCube-v5"

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # The game ends on the winning press. We still see the
        # old tile and counter, with Hubie carrying the last color.
        if terminated and reward == 1 and (photo := _read(obs[-1])):
            tiles, k, held = photo
            if tiles.count(held) == 8 and tiles[k] != held:
                return f"solved_in_{_counter(obs[-1]) + 1}"
        return super()._outcome(obs, reward, terminated)

    def play(self) -> Iterator[int]:
        """Move again once the cube and Hubie have come to rest."""
        f = target = _FRONT
        tiles = np.full(54, -1)
        moves: dict[_Cube, int] = {}
        old = None
        look = None
        counter = 0
        i = 4
        while True:
            gray = self.obs[-1]
            if (
                not np.array_equal(gray, self.obs[-2])
                or (photo := _read(gray)) is None
            ):
                yield NOOP
                continue

            side, k, held = photo
            steps = _counter(gray)
            if old != photo:
                f = target
            elif tiles[i] < 0 and steps == counter + 1:
                # Counter advanced but Hubie didn't. The tile just
                # around the corner must be the color we're holding.
                tiles[i] = held
            counter = steps
            columns = _side(f)
            here = columns[k]
            tiles[list(columns)] = side
            paint = tuple(
                frozenset(map(int, np.flatnonzero(tiles == c)))
                for c in range(6)
            )
            cube = _Cube(paint, held, here)
            if unknown := _ALL.difference(*paint):
                path, look = cube.scout(unknown, steps > 0, look)
                i = path[0] if path else here
            else:
                if cube not in moves:
                    moves = _plan(cube)
                i = moves[cube]
            button, target = (FIRE, f) if i == here else _exits(f, k)[i]
            old = photo
            yield button
            yield NOOP
            yield NOOP
