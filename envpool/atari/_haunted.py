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

"""Bring home the urn in Game 1 of Haunted House using as few matches as possible."""

from collections.abc import Callable, Collection, Iterable, Iterator
from functools import cache, cached_property
from itertools import product
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import FIRE, NOOP, Atari, direction
from envpool.atari._paths import distances
from envpool.atari._vision import coverage, groups, print_glyphs, read_display

# On our survey of the four floors, one step was a column horizontally
# or two scanlines vertically. Put y = 0 in the entrance hall.
type _XY = tuple[float, float]
type _Place = tuple[float, float, int]
type _Room = tuple[int, int, int]

_STEP = {direction(x, y): (x, y) for x, y in product(range(-1, 2), repeat=2)}
_HALLS = (-64, 0, 96)
_ROOMS = {
    letter: (x, y, k)
    for letter, (k, y, x) in zip(
        "ABCDEFGHIJKLMNOPQRSTUVWX",
        product(range(4), _HALLS, (40, 120)),
        strict=True,
    )
}
_ALL_ROOMS = frozenset(_ROOMS.values())
_DOOR = (168, 0, 0)
_URN, _SCEPTER = 7, 8

# Follow a trail from right shard to base to left shard to scepter.
# E.g. picking up the base in the SW room on floor 1 is a hint to
# look for the left piece across the hall in the SE room, on this
# floor or one up. Leads from actual finds, including scepter sightings.
_LEADS = {
    r: to
    for there, to in (
        ("BCP", "EK"),
        ("JV", "QW"),
        ("EQ", "FL"),
        ("KW", "RX"),
        ("FR", "AG"),
        ("LX", "MS"),
        ("H", "U"),
        ("O", "BJ"),
        ("U", "PV"),
    )
    for r in there
}
_TRAILS = tuple(
    {_ROOMS[r]: 1 << i for i, r in enumerate((a, b, c, d))}
    for a, rooms in _LEADS.items()
    for b in rooms
    for c in _LEADS.get(b, "")
    for d in _LEADS.get(c, "")
)


# The walls are vertical stripes, mirrored about x = 80. Read them
# as 0 (outermost) to 3 (innermost). At a doorway, only some are drawn.
def _stripe(x: np.ndarray) -> np.ndarray:
    edge = np.minimum(x, 159 - x)
    return np.choose(np.digitize(edge, (4, 16, 32, 48, 64)), (0, 1, 3, 4, 3, 2))


def _walls(y: np.ndarray) -> np.ndarray:
    side_hall = (abs(y + 64.5) < 8) | (abs(y - 95.5) < 8)
    return np.select(
        [abs(y + 0.5) < 8, side_hall, (y + 120) % 80 < 16], [0, 1, 3], default=2
    )


# Photographed floor numbers and inventory. After assembly, two
# pixels differ from simply drawing the fragments on top of each other.
_DIGITS = (
    "1c3e676363733e1c 0c1c3c0c0c0c1c3e 3e6733033e70607f 1e33070c0633673e "
    "07e66666c6ff060f 1f38303e0333673e 1e3367607e67733e 7fc306060c0c183c "
    "3c66737ecfc3673e 3c6663733f03663c"
).split()
_FONT = dict(zip(_DIGITS, "0123456789", strict=True))
_RELICS = (
    "0000000000000000 00000f0607040000 183c10180818183c 183c1f1d0f1c183c "
    "0000e0a0f0200000 0000efa5f7240000 183cf0b8f838183c 183cffbdff3c183c "
    "9060689028040201"
)
_VIEWS = np.arange(-79, 97)


def _display(x: int, photos: str, raw: bool) -> Callable[[np.ndarray], int]:
    (rows,), (cols,), (ink,) = print_glyphs(
        bytes.fromhex(photos), np.array([x]), np.array([166]), raw=raw
    )
    stamps = 214 * ink
    return lambda pic: int(abs(pic[rows, cols] - stamps).sum((1, 2)).argmin())


def _gap(a: _XY, b: _XY) -> float:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class _Photo(NamedTuple):
    camera: int
    player: _XY
    lit: bool
    foes: tuple[_XY, ...]
    floor: int
    held: int


class _Sight:
    area: slice

    def __init__(self, raw: bool) -> None:
        self.floor = _display(59, " ".join(_DIGITS[1:5]), raw)
        self.hand = _display(91, _RELICS, raw)
        xs = np.arange(160)
        self.stripes = (_stripe(xs) == np.arange(4)[:, None]).astype(np.float32)
        y = _VIEWS[:, None] + np.arange(-40, 39)
        earlier = y - np.arange(-1, 2)[:, None, None]  # Pool during a scroll.
        self.scrolls = np.maximum(_walls(y), _walls(earlier)).astype(np.float32)
        self.sx, self.sy = (1.0, 1.0) if raw else (160 / 84, 105 / 84)
        self.area, self.offset, self.flame = (
            (slice(4, 162, 2), 40, 108) if raw else (slice(65), 42, 129)
        )
        if not raw:
            self.stripes = self.stripes @ coverage(xs, 1, 160)
            self.scrolls = (
                self.scrolls
                @ coverage(np.arange(4, 162, 2), 2, 210)[:, self.area]
            )
        self.bands = [np.flatnonzero(s > 0.999) for s in self.stripes]

    @staticmethod
    def _world(index: np.ndarray, scale: float) -> tuple[float, float]:
        lo, hi = int(index.min()), int(index.max()) + 1
        return (lo + hi) * scale / 2, (hi - lo) * scale

    def _shapes(
        self, mask: np.ndarray, top: int
    ) -> Iterator[tuple[_XY, float, float]]:
        y, x = np.nonzero(mask)
        parts = groups(y, x, dx=3)
        for i in np.flatnonzero(np.bincount(parts) >= 2):
            u, w = self._world(x[parts == i], self.sx)
            v, h = self._world(y[parts == i], self.sy)
            yield (u, v + top - 0.5), w, h

    def read(
        self, pooled: np.ndarray, previous: int, dy: int, expect: _XY
    ) -> _Photo:
        # Take the darkest example of each stripe to see the empty
        # room at its current brightness, even during lightning.
        image = pooled[self.area]
        walls = np.array(
            [image[:, p].min(axis=1) for p in self.bands], np.float32
        )
        count = walls[1:].sum(axis=0) / max(1, walls[0, 30])
        errors = abs(self.scrolls[[1, dy + 1]] - count)
        loss = errors.clip(max=0.32).sum(axis=-1).min(axis=0)
        view = int(_VIEWS[(loss + 0.002 * abs(_VIEWS - previous)).argmin()])
        top = view - self.offset

        ink = image - walls.T @ self.stripes
        eyes = (
            p for p, w, h in self._shapes(ink > 134, top) if w <= 11 and h <= 5
        )
        foes = tuple(
            p
            for p, w, h in self._shapes(ink > 24, top)
            if w <= 13 and 5 < h <= 12
        )
        x, y = min(eyes, key=lambda e: _gap(e, expect), default=expect)

        # With an object drawn over your eyes, look at the match.
        # Trust its center on each axis where it's wide enough.
        row, col = np.nonzero(abs(ink - self.flame) < 1)
        lit = len(row) >= 18
        if lit:
            if _gap((x, y), expect) > 8:
                x, y = expect
            u, w = self._world(col, self.sx)
            v, h = self._world(row, self.sy)
            if w >= 28:
                x = u
            if h >= 25:
                y = v + top
        return _Photo(
            view, (x, y), lit, foes, self.floor(pooled), self.hand(pooled)
        )


# Plan in strides of eight. Leave a closed rim for the flood.
_Y, _X = np.mgrid[-136:153:8, -16:177:8]


def _cell(p: _Place) -> tuple[int, int, int]:
    x, y, k = p
    return k, round((y + 136) / 8), round((x + 16) / 8)


def _reach(x: float, y: float) -> np.ndarray:
    return np.maximum(abs(_X - x), abs(_Y - y))


@cache
def _plan() -> tuple[np.ndarray, np.ndarray]:
    pad = np.arange(-6, 6)[:, None, None]  # Leave room for the player.
    vacant = _stripe(_X + pad).min(0) > _walls(_Y + pad).max(0)
    space = np.tile(vacant & (_Y > -120) & (_Y < 136), (4, 1, 1))
    up = np.zeros_like(space)

    def landing(x: int, y: int, first: int, count: int) -> None:
        if 0 < x < 160:
            cells = (_X == x) & (abs(_Y - y) <= 16) & (_Y >= -128) & (_Y <= 144)
        else:
            cells = (_Y == y) & (abs(_X - x) <= 24) & (_X >= -8) & (_X <= 168)
        space[first : first + count] |= cells

    nw, se = (40, -128), (120, 144)
    ne, sw = (120, -128), (40, 144)
    west, east = (-8, 0), _DOOR[:2]
    for k, stairs in enumerate(((nw, se), (ne, sw, west), (nw, se, east))):
        for x, y in stairs:
            landing(x, y, k, 2)
            up[_cell((x, y, k))] = True
    landing(*_DOOR, 1)
    return space, up


def _walk(
    here: _XY,
    floor: int,
    foes: Iterable[_Place],
    scepter: _Place | None,
    targets: Iterable[_Place],
) -> int:
    space, up = _plan()
    goals = np.zeros_like(space)
    for p in targets:
        goals[_cell(p)] = True
    travel = _reach(*here)
    near = travel <= travel[space[floor]].min() + 8
    base = space
    if scepter is not None:
        x, y, k = scepter
        base = space.copy()
        base[k] &= _reach(x, y) >= 11  # Would swap with our treasure.
    clear = np.full(space.shape, np.inf)
    for x, y, k in foes:
        clear[k] = np.minimum(clear[k], _reach(x, y))
    for margin in (18, 12, 8, 0):
        miles = distances(
            base & (clear >= margin) if margin else space, goals, up
        )[floor]
        options = near & (miles < 255)
        if options.any():
            # Step toward a nearby waypoint that's closer to our goal.
            cost = np.where(options, 8.0 * miles + 0.75 * travel, np.inf)
            row, col = divmod(int(cost.argmin()), _X.shape[1])
            dx, dy = _X[row, col] - here[0], _Y[row, col] - here[1]
            return direction(
                0 if abs(dx) <= 2 else dx, 0 if abs(dy) <= 2 else dy
            )
    return NOOP


class HauntedHouse(Atari):
    """Explore the house, following clues in where we find each piece."""

    task = "HauntedHouse-v5"
    supports_raw = True

    @staticmethod
    def read_result(photo: np.ndarray) -> tuple[int, int]:
        """Read matches used and lives remaining from a native RGB render."""
        text = read_display(photo[:, :, 1] > 150, 176, 36, 45, 109, extra=_FONT)
        return int(text[:2]), int(text[2])

    @cached_property
    def _sight(self) -> _Sight:
        return _Sight(self.raw)

    def _reset(self) -> None:
        self._here = (132.0, 0.0)
        self._view = self._floor = self._held = self._light = 0
        self._facing = self._stick = self._command = NOOP
        self._dropped = 0
        self._last: np.ndarray | None = None
        self._foes: dict[_Place, int] = {}
        self._lost: _Place | None = None
        self._scepter: _Place | None = None
        self._survey: dict[_Room, int] = {}
        self._attempts: dict[_Room, int] = {}
        self._postponed: dict[_Room, int] = {}

    def _read(self, obs: np.ndarray) -> _Photo:
        ink = obs[1] if self.raw else obs[-1]
        if self._last is not None:
            ink = np.maximum(ink, self._last)
        dx, dy = _STEP[self._stick]
        x = min(155, max(5, self._here[0] + 4 * dx))
        y = min(132, max(-116, self._here[1] + 4 * dy))
        # One frame's delay plus half a frame for pooling. Allow one
        # pixel each way when correcting our course from a sighting.
        u, v = 1.5 * dx, 1.5 * dy
        pic = self._sight.read(ink, self._view, dy, (x - u, y - v))
        a, b = pic.player
        self._here = (
            max(a + u - 1, min(a + u + 1, x)),
            max(b + v - 1, min(b + v + 1, y)),
        )
        self._view = pic.camera
        return pic

    def _remember(
        self, pic: _Photo, room: _Room, previous: _XY, frame: int
    ) -> None:
        found, lost = pic.held & ~self._held, self._held & ~pic.held
        if found == _SCEPTER:
            self._scepter = None
        elif found:
            self._lost = None
        if lost:
            # When I dropped a shard on the way down a corridor, I
            # saw it about ten paces behind me. Use the direction
            # before the drop, even if we've just turned.
            dx, dy = _STEP[self._facing]
            behind = previous[0] - 10 * dx, previous[1] - 10 * dy, pic.floor
            if lost == _SCEPTER:
                self._scepter = behind
            else:
                self._lost = behind
            self._dropped |= lost
        self._held = pic.held
        searched = (
            self._stick == NOOP
            and pic.lit
            and _gap(self._here, room[:2]) <= 2.25
        )
        if original := found & ~self._dropped:
            self._survey[room] = original
        elif searched:
            # A pickup can appear in our inventory one frame later.
            self._survey.setdefault(room, 0)
        if pic.lit:
            self._light = frame + 10
        for p, last in tuple(self._foes.items()):
            if p[2] == pic.floor and (
                (frame - last > 8 and abs(p[1] - pic.camera) <= 34)
                or any(_gap(p[:2], q) <= 7 for q in pic.foes)
            ):
                del self._foes[p]
        for x, y in pic.foes:
            self._foes[x, y, pic.floor] = frame

    def _targets(self, frame: int) -> Collection[_Place]:
        if self._lost:
            return {self._lost}
        if self._held == _URN:
            return {_DOOR}
        unseen = _ALL_ROOMS.difference(self._survey) or _ALL_ROOMS
        ready = {r for r in unseen if self._postponed.get(r, 0) <= frame}
        possible = ready or unseen
        # Check across the entrance hall first, then follow what we find.
        if not self._survey and _ROOMS["C"] in possible:
            return {_ROOMS["C"]}
        leads = {
            r
            for t in _TRAILS
            if all(t.get(p, 0) == b for p, b in self._survey.items())
            for r, bit in t.items()
            if bit & (_URN & ~self._held)
        }
        return leads & possible or possible

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose the next room to visit and light a match there if needed."""
        # Walk four paces at a time on both inputs. Read the last two
        # images together since the eyes and match can alternate.
        frame = step * self.skip
        if frame % 4:
            if frame % 4 == 3:
                self._last = obs[1].copy()
            return self._command
        previous = self._here
        pic = self._read(obs)
        x, y = self._here
        room = (
            40 if x < 80 else 120,
            min(_HALLS, key=lambda z: abs(y - z)),
            pic.floor,
        )
        self._remember(pic, room, previous, frame)
        targets = self._targets(frame)
        near = any(
            r[2] == pic.floor and _gap(self._here, r[:2]) <= 20 and r != _DOOR
            for r in targets
        )
        if self._floor != pic.floor:  # Step off the stair into the room.
            self._floor = pic.floor
            cmd = direction(room[0] - x, room[1] - y)
        elif near and self._lost:
            cmd = direction(round(self._lost[0] - x), round(self._lost[1] - y))
        else:
            staff = self._scepter if frame < self._light else None
            cmd = _walk(self._here, pic.floor, self._foes, staff, targets)
        self._facing = self._stick or self._facing
        self._stick = cmd

        if near and frame >= self._light:
            self._light = frame + 18
            # Try elsewhere for a while if a monster keeps the light out.
            if frame - self._attempts.get(room, -500) < 80:
                self._postponed[room] = frame + 320
            self._attempts[room] = frame
            cmd = cmd + 8 if cmd else FIRE
        self._command = cmd
        return cmd

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        image = obs[1] if self.raw else obs[-1]
        if terminated and reward > 0 and self._sight.hand(image) == _URN:
            return "urn_home"
        return super()._outcome(obs, reward, terminated)
