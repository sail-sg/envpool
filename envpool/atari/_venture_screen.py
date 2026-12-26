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

"""Read Venture at either zoom level.

Use one TV column across and two scan lines down as the unit of travel.
The same doorway can be seen in the miniature and inside a room.
"""

from functools import cache

import numpy as np

from envpool.atari._vision import (
    SpriteLocator,
    bitmap,
    coverage,
    groups,
    print_tiles,
)

# Portraits from our games. Each byte draws two scan lines.
_GUARDS = (
    (73, "18bda5ff3c242466"),
    (111, "38546c397e982466"),
    (104, "c6ca2a4a51210000"),
    (107, "24a55a3c5aa52400"),
    (122, "7b3a0a3e5e921b00"),
    (111, "243cdb7e7e3c42c3"),
    (90, "44aa44febaba286c"),
)
_TREASURES = (
    (122, "18bdff4224180000"),
    (73, "3f213f42fe8282fe"),
    (74, "08107cfefe7c3800"),
    (111, "7c82fe4428100000"),
    (98, "07fda70000000000"),
    (95, "99dbffabff000000"),
    (122, "3c187edfff7e3c00"),
    (111, "99db7e342c2466ff"),
)

_FALLEN = "7293ed5f5c7d56dd"
GUARD, TREASURE, BODY = range(3)
_TILES = np.arange(0, 160, 4)


@cache
def _portraits() -> tuple[SpriteLocator, np.ndarray]:
    album = {}
    for ink, pose in _GUARDS:
        album[ink, pose] = GUARD
        album[ink, _FALLEN] = BODY
    for ink, pose in _TREASURES:
        album[ink, pose] = TREASURE
    photos = np.stack([bitmap(pose, (8, 8)) * ink for ink, pose in album])
    locator = SpriteLocator(photos.repeat(2, 1), tops=np.arange(24, 178))
    return locator, np.array(list(album.values()))


def figures(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the centers and roles of the visible sprites."""
    see, labels = _portraits()
    top, left, pose = see(image)
    sites = np.column_stack((left + 4, 4 + (top / 2).round().astype(int)))
    return sites, labels[pose]


@cache
def _brickwork() -> tuple[np.ndarray, ...]:
    # Each brick contributes to at most three rows and four columns.
    y = coverage(24 + _TILES, 4, 210).T
    x = coverage(_TILES, 4, 160)
    i, j = np.indices((40, 40))
    dy, dx = np.indices((3, 4)).reshape(2, 12, 1, 1)
    rows = (y > 0).argmax(0)[i] + dy
    cols = ((x > 0).argmax(1)[j] + dx).clip(max=83)
    return y, x, rows, cols, y[rows, i] * x[j, cols]


def _tiles(image: np.ndarray, ink: int) -> np.ndarray:
    def neighbors(tiles: np.ndarray) -> np.ndarray:
        return np.add.reduce([
            np.roll(tiles, k, axis) for axis in (0, 1) for k in (-1, 1)
        ])

    # If there were a brick here, even the tiniest corner of it would
    # light up the picture. Include the rounding in the DQN resize.
    _, _, y, x, fraction = _brickwork()
    actual = image[y, x]
    filled = ink * fraction
    possible = np.all(actual >= filled - 0.7, 0)

    # A ghost touching a wall can hide a brick or look like an extra
    # one. Start with good sightings and follow the straight lines.
    white = max(110, int(image[10:].max()) + 1)
    ceiling = filled + white * (1 - fraction)
    match = np.all((fraction == 0) | (actual <= ceiling + 0.7), 0)
    walls = possible & match & (neighbors(possible) >= 1)
    for _ in range(4):
        walls |= possible & (neighbors(walls) >= 2)
    return walls


def _label(wall: np.ndarray) -> np.ndarray:
    """Number the connected regions, starting outside the rooms."""
    labels = np.zeros(wall.shape, int)
    y, x = np.nonzero(~wall)
    labels[y, x] = 1 + groups(y, x)
    return labels


def _gaps(wall: np.ndarray, width: int) -> list[tuple[np.ndarray, np.ndarray]]:
    gaps = []
    for direction, face in ((1, wall.T), (0, wall)):
        i, j = np.nonzero(face)
        close = (np.diff(i) == 0) & (np.diff(j) > 1) & (np.diff(j) <= width + 1)
        for first in np.flatnonzero(close):
            row = i[first]
            cols = np.arange(j[first] + 1, j[first + 1])
            if face[row - 1, cols].any() or face[row + 1, cols].any():
                continue
            cells = np.column_stack((np.full_like(cols, row), cols))
            order = [direction, 1 - direction]
            gaps.append((cells[:, order], np.array([1, 0])[order]))
    return gaps


def _rooms(
    tiles: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Temporarily close the gaps. Keep only those separating a room
    # from the outside. Other gaps might just be narrow passages.
    wall = np.pad(tiles, 1)
    gaps = _gaps(wall, width)
    sealed = wall.copy()
    for cells, _ in gaps:
        sealed[tuple(cells.T)] = True
    region = _label(sealed)
    entries, to, centers = [], [], []
    for cells, step in gaps:
        for inward in (step, -step):
            outside = region[tuple((cells - inward).T)] == 1
            inside = region[tuple((cells + inward).T)] > 1
            if (valid := inside & outside).any():
                wall[tuple(cells.T)] = True
                centers.append((cells.mean(0)[::-1] - 1) * [4, 2] + [2, 13])
                entries.append(tuple(cells[valid][0] + inward))
                to.append(inward[::-1])

    floor = _label(wall)
    rooms = np.array([floor[cell] for cell in entries], int)
    usable = rooms > 1
    return (
        floor[1:-1, 1:-1],
        np.array(centers, int).reshape(-1, 2)[usable],
        np.array(to, int).reshape(-1, 2)[usable],
        rooms[usable],
    )


def enlarge(tiles: np.ndarray) -> np.ndarray:
    """Draw the 40 × 40 bricks at the scale of the player's movement."""
    return np.pad(tiles.repeat(2, 0).repeat(4, 1), ((12, 13), (0, 0)))


@cache
def _faces() -> tuple[np.ndarray, ...]:
    x, y = np.indices((160, 105)).reshape(2, -1)
    face = bitmap("3c5affdb663c", (6, 8)).repeat(2, 0) * 68
    rows, cols, printout = print_tiles(
        np.pad(face, 3)[None], x.clip(7, 153) - 7, y.clip(5, 100) * 2 - 9
    )
    gray = printout.reshape(len(x), -1).round().astype(np.int16)
    sites = (84 * rows + cols).reshape(gray.shape).astype(np.uint16)
    clearest = np.arange(len(x)), gray.argmax(1)
    return gray, sites, sites[clearest], gray[clearest] - 1


_NEAR = np.indices((7, 7)).reshape(2, -1) - 3
_NEAR = _NEAR[:, (_NEAR**2).sum(0).argsort()]


class View:
    """The visible floor, its doorways and the actors on it."""

    def __init__(self, image: np.ndarray, hall_ink: int = 0) -> None:
        blue = np.count_nonzero(image == 85) > np.count_nonzero(image == 95)
        self.ink = 85 if blue else 95
        self.overhead = self.ink != hall_ink
        self.tiles = _tiles(image, self.ink)
        self.floor, self.doors, self.inward, self.rooms = _rooms(
            self.tiles, 1 if self.overhead else 2
        )

        y, x = _brickwork()[:2]
        self._walls = (y @ (self.tiles * self.ink) @ x).round().astype(np.int16)
        solid = np.flatnonzero(self._walls == self.ink)
        sample = np.linspace(0, solid.size - 1, min(solid.size, 40), dtype=int)
        self._sample = solid[sample]
        self._open = enlarge(~self.tiles).T.ravel()
        self._face: np.ndarray | None = None
        self._missing = 0

    def matches(self, image: np.ndarray) -> bool:
        """Can we still see this room?"""
        drawn = image.ravel()[self._sample] >= self.ink - 1
        return bool(drawn.sum() >= 0.9 * self._sample.size)

    def face(self, image: np.ndarray) -> np.ndarray | None:
        """Track the archer, allowing other sprites to touch his outline."""
        photos, sites, peak, lit = _faces()
        ink = (image - self._walls).ravel()
        if self._face is None or self._missing >= 3:
            # Search more cheaply for a single well-lit pixel first.
            places = np.flatnonzero(self._open & (ink[peak] >= lit))
            if not len(places):
                return self._face
        else:
            x, y = (self._face[:, None] + _NEAR).clip(0, [[159], [104]])
            places = 105 * x + y

        surplus = ink[sites[places]] - photos[places]
        extra = surplus.clip(0, 20).sum(1)
        missing = -np.minimum(surplus, 0).sum(1)

        best = (missing * 40 + extra).argmin()
        if missing[best] < 62:
            self._face = np.array(divmod(places[best], 105))
            self._missing = 0
        else:
            self._missing += 1
        return self._face

    def dots(
        self, image: np.ndarray, step: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Find the player and the six monsters on the miniature."""
        ink = image - self._walls
        ink[:9] = 0
        y, x = np.nonzero(ink > 1)
        marks = groups(y, x)
        parts = ink[y, x]
        mass = np.bincount(marks, parts)
        seen = np.flatnonzero(mass)
        tv = np.stack([np.bincount(marks, p * parts) for p in (x, y)], axis=1)[
            seen
        ]
        size = mass[seen]
        centers = (tv / size[:, None] + 0.5) / [0.525, 0.8] - [0.5, 0.25]
        beasts = centers[(size > 100) & (size < 1500)].round().astype(int)

        # Usually a dot of two TV pixels. If it's twice as bright
        # we're seeing two positions pooled together.
        area = 84 * 84 / (160 * 210)
        cursor = np.flatnonzero(
            (size >= 12) & (size <= self.ink * 4 * area + 3)
        )
        if cursor.size != 1:
            return None, beasts
        doubled = size[cursor[0]] > 0.52 * self.ink
        here = centers[cursor[0]] + [0, 0.25] + 0.5 * doubled * step
        return here.round().astype(int).clip(0, [159, 104]), beasts


def gate(image: np.ndarray) -> int | None:
    """Read the two opposing electric bars. Their motions are mirrored."""
    strip = image[38:46].min(0)
    full = np.flatnonzero(strip[49:65] == 107)
    if not full.size or not (strip[19:35] == 107).any():
        return None
    # Use the partly lit column just left of the solid rectangle.
    column = int(full[0]) + 49
    edge = column - int(strip[column - 1]) / 107
    return round(edge * 160 / 84)


def spares(image: np.ndarray) -> int:
    """Count the spare lives in the upper right."""
    strip = image[5, 54:] > 40
    return int(np.count_nonzero(strip[1:] & ~strip[:-1]))
