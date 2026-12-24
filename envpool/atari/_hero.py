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


"""Flight and vision measured on rescues in our own games."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import cache, cached_property, lru_cache
from itertools import pairwise, product
from typing import Callable, Iterator, NamedTuple

import numpy as np

from envpool.atari._controller import (
    DOWN,
    LEFT,
    NOOP,
    RIGHT,
    UL,
    UP,
    UR,
    Atari,
    with_fire,
)
from envpool.atari._paths import Links, distances, reflect
from envpool.atari._vision import SpriteLocator, spans

type _Point = tuple[int, int]
type _Index = int | np.ndarray

type _Turn = tuple[str, bool]
type _Plan = tuple[tuple[int, ...], bool]
type _Sight = Iterator[tuple[int, int, int]]

_SPIDER, _BAT, _MOTH, _SNAKE_RIGHT, _SNAKE_LEFT, _LAMP, _MINER = range(1, 8)


# TV coordinates of possible flight positions, including some air
# beyond each edge so we can plan to leave the cave.
_X0, _Y0 = 20, 32
_HEIGHT, _WIDTH = 140 + 2 * _Y0, 160 + 2 * _X0
_Y, _X = (
    np.indices((_HEIGHT, _WIDTH), dtype=np.int16)
    - np.asarray([_Y0, _X0], np.int16)[:, None, None]
).reshape(2, -1)
_ROWS = _Y.reshape(_HEIGHT, _WIDTH)[:, :1]
_COLS = _X[:_WIDTH]
_BANDS = np.arange(20, 140, 40)
_ACTIONS = np.arange(6, dtype=np.int32)
_STEER = _ACTIONS % 3 - 1
_CONTROLS = (LEFT, NOOP, RIGHT, UL, UP, UR)


def _cell(x: _Index, y: _Index) -> _Index:
    return (np.asarray(y, dtype=np.int32) + _Y0) * _WIDTH + x + _X0


def _pack(x: int, y: int, rotor: int, lean: int) -> int:
    # The suit's horizontal center and the top of its propeller.
    # Cache the attitude in the low byte.
    return int(_cell(x, y)) * 256 + rotor * 4 + lean


def _pose(state: int) -> tuple[int, int, int, int]:
    pixel, pitch = divmod(state, 256)
    return int(_X[pixel]), int(_Y[pixel]), pitch // 4, pitch % 4


def _motion_table(*, slow: bool) -> np.ndarray:
    # Record the displacement and new attitude in one number.
    # The rotor speeds up or slows down one notch per video frame.
    contact, attitude, a = np.indices((8, 256, len(_ACTIONS)), dtype=np.int32)
    floor, roof, moving = (
        (contact & 1) != 0,
        (contact & 2) != 0,
        (contact & 4) != 0,
    )
    stick = _STEER[a]
    rotor = np.clip(attitude // 4 + 2 * (a >= 3) - 1, 0, 63)
    dy = (
        np.int16(rotor < 16)
        + ((rotor < 8) & (not slow))
        - (rotor >= 48)
        - (rotor >= 56)
    )
    dy = np.where((floor & (dy > 0)) | (roof & (dy < 0)), 0, dy)
    # On foot we can walk at once. In the air we must bank first.
    bank = attitude % 4
    turn = bank + stick
    walking = floor & (rotor < 48)
    dx = np.where(
        moving,
        2 * (bank > 1) - 1,
        np.where(walking | (turn < 0) | (turn > 3), stick, 0),
    )
    next_bank = np.where(
        walking & (stick != 0), 3 * (stick > 0), turn.clip(0, 3)
    )
    bank = np.where(moving, bank, next_bank)
    return (
        ((dy * _WIDTH + dx) * 256 + rotor * 4 + bank)
        .reshape(-1, 6)
        .astype(np.int32)
    )


_MOTION = tuple(_motion_table(slow=w) for w in (False, True))
WATERLINE = 137


def _contact(
    stone: np.ndarray,
    margin: int = 0,
    *,
    hot: bool = False,
    river: bool = False,
) -> np.ndarray:
    # Occupied cells inside the suit's 8 by 25 rectangle. Each bit
    # represents one horizontal band where the intervals can overlap.
    left = ((_COLS - 8 - 4 - margin) // 4).clip(0, 38)
    right = ((_COLS - 8 + 3 + margin) // 4 + 1).clip(0, 38)
    count = np.pad(stone.cumsum(1), ((0, 0), (1, 0)))
    across = count[:, left] != count[:, right]
    pad = hot + margin
    feet = _ROWS + 24 + pad
    down = (feet >= _BANDS) & (_ROWS - pad < _BANDS + 40)
    bits = np.array([1, 2, 4], np.uint8)
    touch = ((down @ bits)[:, None] & (bits @ across)) != 0
    return touch | (feet >= WATERLINE) if river else touch


def _slide(clear: np.ndarray) -> np.ndarray:
    # If we end a frame partway inside a rock, move back to the
    # nearest place we fit. Each horizontal strip is a set of lanes.
    gap = np.full(clear.shape, np.inf)
    near = np.zeros(clear.shape, np.int32)
    cuts = 1 + np.flatnonzero(np.any(clear[1:] != clear[:-1], 1))
    for top, end in pairwise((0, *cuts, _HEIGHT)):
        lane = _COLS[clear[top]]
        if lane.size:
            x = lane[np.argmin(abs(_COLS[:, None] - lane), 1)]
            y = _ROWS.clip(top - _Y0, end - _Y0 - 1).astype(np.int32)
            dist = np.int32(x - _COLS) ** 2 + (y - _ROWS) ** 2
            np.copyto(near, _cell(x, y), where=dist < gap)
            np.minimum(gap, dist, out=gap)
    return near.ravel()


def _pairs(mask: np.ndarray) -> np.ndarray:
    rows = mask.reshape(-1, _WIDTH)
    return rows[::2] | rows[1::2]


class _Airspace:
    """Flight positions, laser sight lines and clearance from hot rock."""

    def __init__(self, cave: _Cave) -> None:
        # Walking off a riverbank under a solid roof, we measured
        # a terminal descent of one scanline per game frame.
        slow = cave.flooded and not cave.lanes[0]
        self.motion = _MOTION[slow]
        self.braking = _BRAKE - (7 - _SPIN).clip(0) if slow else _BRAKE
        clear = ~_contact(cave.stone)
        self.snap = _slide(clear)
        self.pixel = self.snap << 8
        ground = ~np.roll(clear, -1, 0)
        ceiling = ~np.roll(clear, 1, 0)
        flag = ground + 2 * ceiling + 4 * (_COLS % 4 != 0)
        self.contact = (256 * flag.ravel()[self.snap]).astype(np.int32)
        edge = np.minimum.reduce([_X + 8, 168 - _X, _Y + 12, 148 - _Y])
        self.risk = np.zeros(_X.size, np.float32)
        for pad, cost in ((3, 0.06), (2, 0.16), (1, 0.25), (0, np.inf)):
            hot = _contact(cave.hot, pad, hot=True, river=cave.flooded)
            self.risk[hot.ravel() | (edge <= pad)] = cost
        self.free = clear.ravel() & np.isfinite(self.risk)
        self.landing = False
        lane = 1 + cave.stone.cumsum(1) + 40 * np.arange(3)[:, None]
        self.line = np.pad(lane * ~cave.stone, ((0, 0), (2, 8))).repeat(4, 1)

    def frame(self, state: _Index, action: _Index) -> np.ndarray:
        here = state >> 8
        change = self.motion[
            self.contact[here] + (state & 255), np.asarray(action)
        ]
        return np.asarray(self.pixel[here] + change)

    def price(self, state: _Index) -> np.ndarray:
        cell = state >> 8
        cost = self.risk[cell]
        if self.landing:
            too_fast = (_Y[cell] >= 136) & ((state & 255) < 11 * 4)
            cost = np.where(too_fast, np.inf, cost)
        return cost

    def wave(self, to: np.ndarray) -> np.ndarray:
        # Can move two scan lines for each pixel across.
        count = distances(_pairs(self.free), _pairs(to))
        path = np.where(count < 255, count, np.inf).astype(np.float32)
        return path.repeat(2, 0).ravel()[self.snap]


_SPIN = np.arange(64)
_BRAKE = (
    (15 - _SPIN).clip(0)
    + (7 - _SPIN).clip(0)
    - (_SPIN - 48).clip(0)
    - (_SPIN - 56).clip(0)
)
_LAG = (16 - _SPIN).clip(0) + (_SPIN - 47).clip(0)


@dataclass(eq=False)
class _Stop:
    """A landing, firing position or exit, sometimes at a required speed."""

    air: _Airspace
    goal: np.ndarray
    spin: _Point = (0, 63)
    plant: bool = False
    plans: dict[_Query, tuple[int, ...]] = field(
        default_factory=dict, init=False
    )
    sight_lines: dict[tuple, np.ndarray] = field(
        default_factory=dict, init=False
    )

    def __post_init__(self) -> None:
        self.walk = self.air.wave(self.goal)
        self.top, self.bottom = _Y[self.goal].min(), _Y[self.goal].max()
        self.brake = max(0, 48 - self.spin[1])

    @cached_property
    def dips(self) -> np.ndarray:
        # How deep must we fly to go *under* a hanging rock?
        edges = np.array([60, 100, 140], np.int16)
        shallows = np.stack([_pairs(self.air.free & (_Y < y)) for y in edges])
        blocked = distances(shallows, shallows & _pairs(self.goal)) == 255
        deepest = (
            np
            .where(blocked, edges[:, None, None], self.bottom)
            .max(0)
            .clip(self.bottom)
        )
        return deepest.repeat(2, 0).ravel()[self.air.snap]

    def estimate(
        self,
        state: np.ndarray,
        *,
        detour: bool = False,
        paths: np.ndarray | None = None,
        hit: _Index = 0,
    ) -> np.ndarray:
        place = state >> 8
        rotor = (state >> 2) & 63
        rest = (place + self.air.braking[rotor] * _WIDTH).clip(0, _X.size - 1)
        if paths is None:
            d, after = self.walk[place], self.walk[rest]
        else:
            plane = np.int8(hit != 0)
            d, after = paths[plane, place], paths[plane, rest]
        # When planting above us we need both to climb *and* to
        # spin back down after that climb.
        height = _Y[place]
        rise = (48 - rotor).clip(0) + (height - self.bottom) * 0.5 + self.brake
        fall = (rotor - 15).clip(0) + (self.top - height) * 0.5
        lift = np.where(
            height > self.bottom, rise, np.where(height < self.top, fall, 0)
        )
        if detour:
            via = self.dips[place]
            double = (
                (rotor - 15).clip(0)
                + via
                - (height + self.bottom) * 0.5
                + 33
                + self.brake
            )
            lift = np.where(
                (via > self.bottom) & (height < via),
                np.maximum(double, lift),
                lift,
            )
        tilt = np.maximum(self.spin[0] - rotor, rotor - self.spin[1])
        drift = np.minimum(d + 8, after + 0.5 * _LAG[rotor])
        return (
            np.maximum(np.maximum(d, drift), np.maximum(tilt, lift)) + 0.15 * d
        )

    def reached(self, state: _Index) -> np.ndarray:
        rotor = (state >> 2) & 63
        return (
            self.goal[state >> 8]
            & (rotor >= self.spin[0])
            & (rotor <= self.spin[1])
        )


_COL = (10 + 4 * np.arange(38)) * 84 // 160


def _gate(row: np.ndarray) -> bool:
    if not (row[:14].all() and row[22:].all()):
        return False
    half = row[14:18]
    return np.array_equal(half, row[21:17:-1]) and not np.any(
        half[1:] & ~half[:-1]
    )


@dataclass(frozen=True)
class _Cave:
    rocks: bytes
    lava: bytes
    flooded: bool

    @cached_property
    def stone(self) -> np.ndarray:
        return np.frombuffer(self.rocks, bool).reshape(3, 38)

    @cached_property
    def hot(self) -> np.ndarray:
        return np.frombuffer(self.lava, bool).reshape(3, 38)

    @staticmethod
    def read(image: np.ndarray) -> tuple[_Cave, bool]:
        # Sample the interiors of 4 by 40 rocks. In an unlit room
        # we can still see the outlines and everything that's hot.
        stone = image[8:56, _COL].reshape(3, 16, -1).min(1) > 0
        hot = np.zeros_like(stone)
        pigment = image[30, _COL]
        hot[1] = stone[1] & ((pigment == 68) | (pigment == 90))
        lit = bool(stone[0].any())
        if not stone[[0, 2]].any():
            stone[0] = image[7, _COL] > 0
            stone[2] = (image[55, _COL] > 0) & (image[54, _COL] == 0)
        if _gate(hot[1]):
            # Plan with the gate open. We check its actual width in flight.
            stone[1] = hot[1]
            stone[1, 14:22] = hot[1, 14:22] = False
        flooded = not stone[2].all() and image[55, 5:].all()
        return _Cave(stone.tobytes(), hot.tobytes(), bool(flooded)), lit

    @cached_property
    def lanes(self) -> tuple[tuple[_Point, ...], ...]:
        return tuple(
            tuple((int(a), int(b)) for a, b in 8 + 4 * spans(row))
            for row in ~self.stone
        )

    def outline(self) -> bytes:
        return self.rocks[:38] + self.rocks[-38:] + self.lava[38:76]


@dataclass(eq=False)
class _Passage:
    cave: _Cave
    turn: str
    survey: bool
    air: _Airspace
    exit: _Stop

    miner: _Point | None
    ledges: dict[bytes, _Stop] = field(default_factory=dict)

    @staticmethod
    @lru_cache(maxsize=8)
    def find(cave: _Cave, way: _Turn, miner: _Point | None) -> _Passage | None:
        turn, slow = way
        shaft, bias = turn[-1], "any"
        if shaft in "lrc":
            shaft, bias = turn[-2], shaft
        left, right = _X <= 15, _X >= 151
        if shaft.isdigit():
            down = turn[0] != "^"
            lanes = cave.lanes[2 if down else 0]
            number = int(shaft)
            if number >= len(lanes):
                return None
            a, b = lanes[number]
            if b - a > 12:
                if bias == "l":
                    b = a + 12
                if bias == "r":
                    a = b - 12
                if bias == "c":
                    m = (a + b) // 8 * 4
                    a, b = m - 4, m + 8
            goal = (
                (_X >= a + 4)
                & (_X <= b - 4)
                & ((_Y >= 136) if down else (_Y <= -5))
            )
        elif turn == "M":
            if not miner:
                return None
            goal = (abs(_X - miner[0]) < 5) & (abs(_Y - miner[1]) <= 4)
        else:
            goal = (left if turn == "<" else right) & (_Y >= 59) & (_Y <= 76)
        air = _Airspace(cave)
        if not np.any(goal & air.free):
            return None
        border = left | right | (_Y <= -5) | (_Y >= 136)
        air.risk[border & ~goal] = np.inf
        air.free[border & ~goal] = False
        air.landing = turn[0].isdigit()
        rotor = (11, 17) if air.landing else (0, 63)
        return _Passage(
            cave, turn, slow, air, _Stop(air, goal & air.free, rotor), miner
        )

    def approach(self, pilot: int) -> tuple[_Stop, int | None]:
        here = self.air.snap[pilot >> 8]
        best = self.exit.walk[here]
        if np.isfinite(best):
            return self.exit, None
        start = np.zeros_like(self.air.free)
        start[here] = True
        incoming = self.air.wave(start)
        place, divider = None, None
        # Try blasting the thin walls between neighboring galleries,
        # from a ledge on either side.
        # Between these spots we're still striding. Pressing
        # down can carry us off the ledge without setting a charge.
        stances = np.array([4, 8])
        for (_, a), (b, _) in pairwise(self.cave.lanes[1]):
            if b - a != 8:
                continue
            left = _cell(a - stances, 75)
            right = _cell(b + stances, 75)
            for near, far in ((left, right), (right, left)):
                ledge = np.asarray(near)[
                    self.air.free[near] & (self.air.contact[near] & 256 != 0)
                ]
                if ledge.size:
                    cost = incoming[ledge].min() + self.exit.walk[far].min()
                    if cost < best:
                        best, place, divider = cost, ledge, (a - 8) // 4
        if place is None:
            return self.exit, None
        key = place.tobytes()
        if key not in self.ledges:
            goal = np.zeros_like(start)
            goal[place] = True
            self.ledges[key] = _Stop(self.air, goal, (0, 47), True)
        return self.ledges[key], divider

    def dig(self, column: int) -> _Passage | None:
        walls = self.cave.stone.copy()
        walls[1, column : column + 2] = False
        # The blast can open up new landing positions at the exit.
        return self.find(
            _Cave(
                walls.tobytes(),
                (self.cave.hot & walls).tobytes(),
                self.cave.flooded,
            ),
            (self.turn, self.survey),
            self.miner,
        )


@dataclass(frozen=True)
class _Blast:
    before: _Airspace
    after: _Airspace
    place: _Point

    @cached_property
    def risk(self) -> np.ndarray:
        x, y = self.place
        hit = (abs(_X - x) < 12) & (_Y >= y - 23) & (_Y <= y + 22)
        return np.where(hit, np.inf, 0)

    @cached_property
    def shelter(self) -> _Stop:
        return _Stop(self.before, self.before.free & (self.risk == 0))

    def frame(
        self, age: int, body: _Index, action: _Index
    ) -> tuple[np.ndarray, np.ndarray]:
        room = self.before if age < 43 else self.after
        end = (
            np.asarray(body)
            if age in (35, 36, 43, 44)
            else room.frame(body, action)
        )
        price = room.price(end)
        if 33 <= age <= 47:
            price = price + self.risk[end >> 8]
        return end, price


# A sketchbook of clear sightings on the TV. First row of pictures
# shows spider, bat and moth poses. Second shows snakes, both sides
# of the helmet, a lamp and a miner.
_SKETCHES = """\
....m.... ....m.... ......... ......... ......... ......... ......... .........
....m.... ....m.... ......... ......... ....h.... ...h.h... ..h...h.. .h.....h.
....m.... ....m.... ......... .k.....k. ...mmm... ...m.m... ..mm.mm.. .mm...mm.
....m.... ....m.... ......... .k.k.k.k. ...o.o... ...o.o... ...o.o... ..oo.oo..
....n.... ..n.n.n.. ...j.j... .jj.j.jj. ...j.j... ...j.j... ...j.j... ...j.j...
..k.k.k.. .k.kkk.k. ....g.... .ggg.ggg. ...ggg... ...ggg... ...ggg... ...ggg...
.j.jjj.j. .j.jjj.j. ...ggg... .ggggggg. ..ddddd.. ..ddddd.. ..ddddd.. ..ddddd..
.g.ggg.g. .g..g..g. ..ggggg.. ..ggggg.. ...ggg... ...ggg... ...ggg... ...ggg...
.d..d..d. .d.....d. .gg.g.gg. ....g.... ...j.j... ...j.j... ...j.j... ...j.j...
.d.....d. ......... .jj...jj. ......... ...o.o... ...o.o... ...o.o... ..oo.oo..
......... ......... .k.....k. ......... ...mmm... ...m.m... ..mm.mm.. .mm...mm.
......... ......... ..j...j.. ......... ....h.... ...h.h... ..h...h.. .h.....h.
......... ......... ......... ......... ......... ......... ......... .........
......... ......... ......... ......... ......... ......... ......... .........
......... ......... ......... ......... ......... ......... ......... .........

......... ......... .....ppp... ..ppp...... ......... .........
......... ......... ......p.... ...p....... ......... .........
......... ......... ......p.... ...p....... .....hhh. .........
......... ......... ..bb..b.... ...b..bb... .....h... ..q......
.....cc.. .....cc.. ....d.d.... ...d.d..... ....hhh.. .mmm.....
....ee.e. ....ee.e. ....b.b.... ...b.b..... ...hhhhh. .rr......
.iiiiiii. .iiiiiii. ..bbb.b.... ...b.bbb... ....qqq.. .rr......
.lllll.l. .llll..l. ..bb..b.... ...b..bb... ...hhhhh. .r.......
.iiiiiii. .iiiii... ...ff.ff... ..ff.ff.... ....qqq.. iii......
......e.. .....eee. ..ffffff... ..ffffff... .....q... i.i......
......... ......c.. ..ff.fff... ..fff.ff... ......... i.i......
......... ......... ..ff.fff... ..fff.ff... ......... i.i.i....
......... ......... ..fff.f.... ...ff.f.... ......... mm.mmm...
......... ......... ..f...f.... ...ff..f... ......... mmmm.m...
......... ......... ...ppp..... ....ppp.... ......... .mm..mm.."""


@cache
def _poses() -> list[np.ndarray]:
    ink = dict(
        zip(
            ".abcdefghijklmnopqr",
            [
                0,
                74,
                90,
                98,
                110,
                124,
                130,
                131,
                142,
                147,
                150,
                167,
                169,
                170,
                184,
                192,
                214,
                233,
                146,
            ],
            strict=True,
        )
    )
    return [
        np.array([[ink[c] for c in row] for row in pose], np.uint8)
        for sheet in _SKETCHES.split("\n\n")
        for pose in zip(
            *(line.split() for line in sheet.splitlines()), strict=True
        )
    ]


@cache
def _pilot_lens() -> tuple[SpriteLocator, np.ndarray]:
    photos, labels = [], []
    for side, face in zip((-1, 1), _poses()[10:12], strict=True):
        head = np.pad(face, ((0, 0), (2, 2)))
        flash = head.copy()
        flash[4, slice(9, 15) if side > 0 else slice(5)] = 110
        for dx, dy in product(range(-1, 2), range(-2, 3)):
            top = 1 + max(0, -dy)
            for front, back in product((head, flash), repeat=2):
                # Keep the brighter of two successive pictures.
                new = front[top : top + 9, 3:11]
                old = back[top + dy : top + dy + 9, 3 + dx : 11 + dx]
                photos.append(np.maximum(new, old))
                # Either flight direction gives this same pooled image.
                # The previous sighting will tell us which end is current.
                forward = (4, -top, side, dx, dy)
                reverse = (4 - dx, -top - dy, side, -dx, -dy)
                labels.append((forward, reverse))
    return SpriteLocator(np.array(photos)), np.swapaxes(labels, 0, 1)


def _pilot(f: np.ndarray) -> np.ndarray:
    find, poses = _pilot_lens()
    y, x, index = find(f)
    people = poses[:, index]
    people[..., 0] += x
    people[..., 1] += y
    return people.reshape(-1, 5)


@cache
def _inhabitants() -> Callable[[np.ndarray], _Sight]:
    pages = {}

    def add(kind: int, photo: np.ndarray, reverse: int = 0) -> None:
        pages[kind, photo.tobytes()] = photo, kind
        if reverse:
            add(reverse, photo[:, ::-1])

    art = _poses()
    # Max pooling can overlay different wing positions.
    for kind, poses, across, down in (
        (_SPIDER, art[:2], 0, 0),
        (_BAT, art[2:4], 0, 1),
        (_MOTH, art[4:8], 1, 1),
    ):
        for pose in poses:
            old = np.pad(pose, 2)
            for later, u, v in product(
                poses, range(-across, across + 1), range(-down, down + 1)
            ):
                first = old[3 + v : 16 + v, 3 + u : 10 + u]
                add(kind, np.maximum(first, later[1:14, 1:8]))

    # Snakes poke their heads out from the edge of a rock.
    heads = [img[1:14, 1:8] for img in art[8:10]]

    def expose(img: np.ndarray, width: int) -> np.ndarray:
        return np.pad(img[:, -width:], ((0, 0), (0, 7 - width)))

    for n in range(3, 8):
        for face, back in product(heads, repeat=2):
            for m in range(n - 1, min(n + 1, 7) + 1):
                add(
                    _SNAKE_RIGHT,
                    np.maximum(expose(face, n), expose(back, m)),
                    _SNAKE_LEFT,
                )
    for k, img in zip((_LAMP, _MINER), art[12:], strict=True):
        add(k, img[:13, 1:8], k)

    photos, labels = map(np.asarray, zip(*pages.values(), strict=True))
    silhouettes = (photos != 0) * np.uint8(111)  # In the dark.
    tops = (20 + 40 * np.arange(3)[:, None] + np.arange(28)).ravel()
    find = SpriteLocator(np.concatenate((photos, silhouettes)), tops=tops)
    labels = np.tile(labels, 2)

    def read(image: np.ndarray) -> _Sight:
        y, x, which = find(image)
        for top, left, kind in zip(
            y.tolist(), x.tolist(), labels[which].tolist(), strict=True
        ):
            if kind in (_SNAKE_LEFT, _SNAKE_RIGHT):
                yield left + 7 * (kind == _SNAKE_LEFT), top + 6, kind
            elif kind == _LAMP:
                yield left + 5, top + 8, kind
            elif kind == _MINER:
                yield left + 3, 35 + 40 * ((top - 20) // 40), kind
            else:
                yield left + 3, top + 5, kind

    return read


def _bounce(t: _Index, length: int) -> np.ndarray:
    # Each end position shows for two ticks.
    return reflect(np.asarray(t), -0.5, length - 0.5).astype(np.int32)


def _shift(tick: _Index, kind: int) -> tuple[np.ndarray, np.ndarray]:
    across = _bounce(tick, 23) if kind == _MOTH else 0
    up = _bounce(tick, 8) if kind in (_BAT, _MOTH) else 0
    return np.asarray(across), np.asarray(-up)


class _Track(NamedTuple):
    x: int
    y: int
    kind: int

    @staticmethod
    def seen(tick: int, x: int, y: int, kind: int) -> _Track:
        u, v = _shift(tick, kind)
        return _Track(x - int(u), y - int(v), kind)

    def at(self, tick: _Index) -> tuple[np.ndarray, np.ndarray]:
        u, v = _shift(tick, self.kind)
        return self.x + u, self.y + v

    def target(self, tick: _Index) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.at(tick)
        return x, y - 6 * (self.kind == _SPIDER)

    def phase(self, t: int) -> int:
        # The bat repeats every 16 ticks. The moth uses that same
        # vertical cycle and a 46-tick horizontal one.
        if self.kind == _SPIDER:
            return 0
        return t % (368 if self.kind == _MOTH else 16)


# The visible gap is the narrower of the last two frames. For the
# next action check the narrowest radius during its four frames.
_RADIUS = 4 * abs(np.arange(64) // 8 - 4)
_VISIBLE = np.minimum(_RADIUS, np.roll(_RADIUS, 1))
_CLEARANCE = np.minimum(_RADIUS, np.roll(_RADIUS, -4))


class _Gate:
    """Infer the time of the next opening from the observed width."""

    def __init__(self) -> None:
        self.phases = np.ones(64, bool)
        self.radius = -1
        self.moving = False
        self.steady = 0

    def observe(self, f: np.ndarray) -> None:
        self.phases = np.roll(self.phases, 4)
        rock = f[24:40, _COL].min(0) > 0
        if _gate(rock):
            radius = 2 * int(np.count_nonzero(~rock))
            possible = _VISIBLE == radius
            if not possible.any():
                return
            changed = self.radius != radius
            self.steady = 1 if changed else self.steady + 1
            self.moving = self.steady < 4 and (
                self.moving or (self.radius >= 0 and changed)
            )
            self.radius = radius
            common = self.phases & possible
            self.phases = common if common.any() else possible

    def forecast(self) -> tuple[int, ...]:
        if not self.moving:
            return (self.radius if self.radius >= 0 else 16,) * 55
        then = np.flatnonzero(self.phases)[:, None] + 4 * np.arange(55)
        return tuple(_CLEARANCE[then % 64].min(0).tolist())

    @property
    def uncertain(self) -> bool:
        return not self.moving and self.steady < 4


class _Watch:
    def __init__(self, cave: _Cave, mine: int, elapsed: int | None) -> None:
        self.pause = 0
        self.facing = 0
        self.gate = _Gate() if _gate(cave.hot[1]) else None
        self.lanes = cave.lanes
        # Measured by tracking each insect across consecutive pictures.
        self.speed = 4 if mine >= 18 else 2 if mine >= 10 else 1
        # The first clear view can arrive a decision or two after
        # crossing the threshold. Insects are moving already.
        phase = 2 if mine >= 18 else 0
        if elapsed is not None:
            phase = max(0, elapsed - 1) * self.speed // 4
        self.now = phase - self.speed
        self.tracks: dict[int, _Track] = {}
        self.lamps: set[_Point] = set()

    def in_gallery(self, x: int, band: int, kind: int) -> bool:
        holes = self.lanes[band]
        if self.gate and band == 1 and kind in (_SNAKE_LEFT, _SNAKE_RIGHT):
            gap = self.gate.radius
            holes = ((80 - gap, 80 + gap),)
        if kind == _SNAKE_RIGHT:
            return any(a == x for a, _ in holes)
        if kind == _SNAKE_LEFT:
            return any(b == x for _, b in holes)
        return any(a <= x < b for a, b in holes)

    def changed(
        self, image: np.ndarray, here: _Point, facing: int, hit: bool
    ) -> bool:
        # We can turn before the points for a laser shot appear.
        previous, self.facing = self.facing, facing
        # A laser hit stops the other insects while the points are on
        # screen. The pilot can still fly or hit a hot wall.
        if self.pause:
            self.pause -= 1
        else:
            self.now += self.speed
        alarm = hit
        if self.gate:
            self.gate.observe(image)
            alarm |= self.gate.uncertain
        if hit:
            self.pause = 4
            for band, track in list(self.tracks.items()):
                u, v = track.at(self.now)
                dx = u - here[0]
                along = abs(dx) if facing == -previous else facing * dx
                if -4 < along < 36 and abs(v - here[1] - 4) < 20:
                    del self.tracks[band]
        seen = set()
        for x, y, kind in _inhabitants()(image):
            if kind == _LAMP:
                self.lamps.add((x, y))
            band = (y - 20) // 40
            if (
                kind >= _LAMP
                or band in seen
                or not 0 <= band < 3
                or not self.in_gallery(x, band, kind)
            ):
                continue
            seen.add(band)
            old = self.tracks.get(band)
            sight = _Track.seen(self.now, x, y, kind)
            if (
                old
                and old.kind == kind
                and abs(sight.x - old.x) <= 1
                and abs(sight.y - old.y) <= 1
            ):
                continue
            self.tracks[band] = sight
            alarm = True
        return alarm


class _Query(NamedTuple):
    start: int
    survey: bool
    speed: int
    pause: int
    sightings: tuple[tuple[int, _Track, int], ...]
    widths: tuple[int, ...]
    blast: _Blast | None
    age: int


class _Bug(NamedTuple):
    x: int
    y: int
    left: int
    right: int
    top: int
    bottom: int
    exposed: int


def _trail(clock: np.ndarray, track: _Track) -> list[_Bug]:
    kind = track.kind
    x, y, _ = np.broadcast_arrays(*track.at(clock), clock)
    left, right = x - 3, x + 3
    top = y - (11 if kind == _SPIDER else 6)
    bottom = y + (5 if kind == _SPIDER else 6)
    if kind in (_SNAKE_LEFT, _SNAKE_RIGHT):
        n = _bounce(clock, 8)
        if kind == _SNAKE_RIGHT:
            left, right = x, x + n - 1
        else:
            left, right = x - n, x - 1
        x = left if kind == _SNAKE_LEFT else right
        top, bottom = y - 3, y + 3
    bounds = np.column_stack((
        x,
        y - 6 * (kind == _SPIDER),
        left - 3,
        right + 4,
        top - 24,
        bottom,
        right - left >= 2,
    ))
    return list(map(_Bug._make, bounds.tolist()))


class _Encounter:
    """Forecast one chamber from the insects we've seen so far.

    Allow one per band. In the search, store the three we could
    have shot and which way we're facing in the low four bits.
    """

    def __init__(self, query: _Query, air: _Airspace) -> None:
        self.query, self.air = query, air
        times = query.speed * np.maximum(0, np.arange(55) - query.pause)
        self.bugs = {
            band: _trail(phase + times, track)
            for band, track, phase in query.sightings
        }
        self.moving = bool(query.widths) or any(
            t.kind != _SPIDER for _, t, _ in query.sightings
        )

    def advance(
        self, t: int, start: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # One DQN step per candidate, trying all six steering actions.
        pos = end = start >> 4
        cost: np.ndarray | int = 0
        now = self.query.age + 4 * t
        for dt in range(1, 5):
            if self.query.blast:
                end, fee = self.query.blast.frame(now + dt, end, _ACTIONS)
            else:
                end = self.air.frame(end, _ACTIONS)
                fee = self.air.price(end)
            cost = cost + fee
        side = np.where(_STEER, _STEER, 2 * (start & 1) - 1)
        x, y = _X[pos >> 8], _Y[pos >> 8]
        u, v = _X[end >> 8], _Y[end >> 8]
        if self.query.widths:
            middle = (np.maximum(y, v) >= 35) & (np.minimum(y, v) <= 100)
            offset = np.maximum(abs(x - 80), abs(u - 80))
            cost = np.where(
                middle & (offset > self.query.widths[t] - 4), np.inf, cost
            )
        lines = self.air.line
        if self.query.blast and now < 43:
            lines = self.query.blast.before.line
        kills = start & 14
        for band, trail in self.bugs.items():
            before, after = trail[t : t + 2]
            bit = 2 << band
            alive = (kills & bit) == 0
            hit = False
            if before.exposed and after.exposed:
                ahead = side * (before.x - x)
                level = (abs(y + 4 - before.y) <= 2) & (
                    abs(v + 4 - after.y) <= 3
                )
                hit = (
                    alive
                    & level
                    & (ahead >= 6)
                    & (ahead <= 16)
                    & (lines[band, x] == lines[band, before.x])
                )
                kills = kills | np.where(hit, bit, 0)
            # Is the whole flight to one side of the moving insect?
            gap = np.maximum.reduce((
                np.minimum(before.left - x, after.left - u),
                np.minimum(x - before.right, u - after.right),
                np.minimum(before.top - y, after.top - v),
                np.minimum(y - before.bottom, v - after.bottom),
            ))
            graze = alive * np.maximum(0, 3 - gap)
            cost = np.where(
                alive & (gap < 0), np.inf, cost + (2 * graze**2 - 4 * hit) / 7.5
            )
        return (end << 4) | kills | (side > 0), np.asarray(cost)

    def via_shot(self, goal: _Stop) -> np.ndarray | None:
        # Before the first shot, don't count paths through a spider
        # that's blocking the only shaft. Optimistically assume that
        # one shot clears the cave for the rest of the trip.
        obstacles = []
        for band, track in self.bugs.items():
            low = _Bug(*map(min, zip(*track, strict=True)))
            high = _Bug(*map(max, zip(*track, strict=True)))
            if high.left < low.right:
                obstacles.append((band, low, high))
        if not obstacles:
            return None
        key = tuple(obstacles)
        if key not in goal.sight_lines:
            sky = self.air.free
            opening = sky.copy()
            shot = np.zeros_like(sky)
            for band, lo, hi in obstacles:
                opening &= ~(
                    (_X > hi.left)
                    & (_X < lo.right)
                    & (_Y > hi.top)
                    & (_Y < lo.bottom)
                )
                level = (_Y + 4 >= lo.y - 3) & (_Y + 4 <= hi.y + 3)
                visible = (
                    self.air.line[band, _X]
                    == self.air.line[band, (lo.x + hi.x) // 2]
                )
                shot |= visible & level & (_X >= lo.x - 16) & (_X <= hi.x + 16)
            paths = np.stack((_pairs(opening), _pairs(sky)))
            take = np.flatnonzero(_pairs(opening & shot))
            through = Links(take, take + paths[0].size)
            d = distances(paths, paths & _pairs(goal.goal), through)[0]
            steps = d.repeat(2, 0).ravel()[self.air.snap]
            guide = np.where(steps < 255, steps, goal.walk + 32)
            if len(goal.sight_lines) >= 4:
                goal.sight_lines.clear()
            goal.sight_lines[key] = np.stack((guide, goal.walk))
        return goal.sight_lines[key]


def _backtrack(
    end: _Point | None, layers: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[int, ...]:
    if end is None:
        return ()
    length, index = end
    turns: list[int] = []
    for arc, shot in reversed(layers[:length]):
        if shot[index]:
            turns.clear()
        index, button = divmod(int(arc[index]), 6)
        turns.append(button)
    return tuple(reversed(turns))


def _search(goal: _Stop, flight: _Encounter, *, detour: bool) -> _Plan:
    # Beam search over flight paths about three seconds long.
    survey = flight.query.survey or detour
    states = np.array([flight.query.start], np.int32)
    price = np.zeros(1, np.float32)
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    quickest = nearest = np.inf
    end: _Point | None = None
    blast = flight.query.blast
    until = 35 - flight.query.age if blast else 0
    static_after = (until + 17) // 4 if blast else 0
    via = flight.via_shot(goal) if survey else None
    price_live = 0.0
    if goal.plant and 1 in flight.bugs:
        xs = [v.x for v in flight.bugs[1]]
        ledge = _X[goal.goal]
        gallery = goal.air.line[1]
        if (
            gallery[xs[0]] in gallery[ledge]
            and min(xs) < ledge.max() + 36
            and max(xs) > ledge.min() - 36
        ):
            # Before planting, favor routes that clear our retreat.
            price_live = 112.0
    seen = np.full(16384, -1, np.int32)
    paid = np.zeros_like(seen, np.float32)
    for t in range(55):
        found = np.flatnonzero(goal.reached(states >> 4))
        if 4 * t >= until and found.size:
            due = (
                price + (price_live * ((states & 4) == 0))
                if price_live
                else price
            )
            choice = int(found[due[found].argmin()])
            time = 4 * t + due[choice]
            if time < quickest:
                quickest, end = time, (t, choice)
            price[found[due[found] == price[found]]] = np.inf
        elapsed = 4 * (t + 1)
        if t == 54 or elapsed + price.min() >= quickest:
            break
        proposals, danger = flight.advance(t, states[:, None])
        cost = (7.5 * danger + 0.10 * (_STEER != 0) + price[:, None]).ravel()
        step = proposals.ravel()
        body = step >> 4
        remain = goal.estimate(body, detour=detour, paths=via, hit=step & 14)
        if blast and elapsed < until:
            retreat = blast.shelter.estimate(body)
            late = retreat - (until - elapsed) * 0.65
            remain = remain + 3 * np.maximum(0, late) + retreat * 0.5
        value = remain + cost
        if price_live:
            value += ((step & 4) == 0) * price_live
        keep = np.isfinite(value)
        static = survey and not flight.moving and t + 1 >= static_after
        if static:
            # A hover in a static room. Keep it if it costs less
            # than it did the last time we reached this exact state.
            slot = (step.astype(np.uint32) * np.uint32(2654435761)) >> 18
            keep &= (seen[slot] != step) | (cost + elapsed < paid[slot] - 0.01)
        valid = np.flatnonzero(keep)
        if not valid.size:
            break
        if survey:
            # Spread out over distinct poses and rotor speeds.
            y, x = np.divmod(body >> 8, _WIDTH)
            sector = (y // 3) * _WIDTH + x // 3
            key = (sector << 8) | (body & 240) | (step & 15)
        else:
            key = step if flight.bugs else body
        ranked = valid[np.argsort(value[valid], kind="stable")]
        if goal.plant:
            # It can take several decisions of uninterrupted thrust or
            # braking before the suit visibly rises or falls.
            keep_rotor = (body[ranked] >> 4) & 15
            first = np.unique(keep_rotor, return_index=True)[1]
            ranked = np.r_[ranked[np.sort(first)], ranked]
        elif detour:
            # Keep some routes by time remaining, too. Otherwise
            # they can all end up hovering before a hot spot.
            early = valid[np.lexsort((cost[valid], remain[valid]))]
            heads = np.sort(np.unique(key[early], return_index=True)[1])
            ranked = np.r_[early[heads[:24]], ranked]
        heads = np.sort(np.unique(key[ranked], return_index=True)[1])
        best = ranked[heads[:48]]
        states, price = step[best], cost[best]
        if static:
            seen[slot[best]], paid[slot[best]] = states, price + elapsed
        layers.append((best, states & 14))
        if quickest == np.inf and remain[best[0]] < nearest:
            nearest, end = remain[best[0]], (t + 1, 0)
    return _backtrack(end, layers), quickest < np.inf


_BADGES = np.arange(98, 50, -8) * 84 // 160


class _Note(NamedTuple):
    exit: str = ""
    watch: bool | None = None  # Hover a moment to watch the insects.
    rise: bool = False  # Start by lifting off the ledge.


# By mine, counting screens as we enter them, including return visits.
# Shafts below are numbered from the left, starting at zero. A caret
# means one above. l/r/c mean enter it on the left, right or center.
# With no note, try the rightmost reachable shaft below, then east,
# west and up. Check the door we came through last.
#
# An earlier player used published maps. Here we started the survey
# with an empty map and kept exits that led to rescues in actual play.
# See the source credits in https://github.com/sail-sg/envpool/pull/462.
_FORKS = {
    2: {2: _Note("0")},
    # We only saw the bat under the right shaft after we went down.
    3: {2: _Note("0c"), 3: _Note("0"), 4: _Note(watch=True)},
    4: {6: _Note("0")},
    5: {5: _Note("0"), 7: _Note("0")},
    # The left shaft puts us on the exit side of the red wall below.
    6: {2: _Note("0"), 3: _Note("0c"), 4: _Note("1"), 8: _Note("0")},
    7: {4: _Note("0")},
    8: {
        2: _Note("0c"),
        3: _Note(watch=False),
        4: _Note("0", watch=False),
        7: _Note("0"),
    },
    9: {2: _Note("0"), 15: _Note(watch=True)},
    10: {7: _Note("1l")},
    11: {3: _Note("0"), 6: _Note("^3")},
    12: {2: _Note("0", watch=False)},
    13: {6: _Note("0"), 8: _Note("1c"), 11: _Note("0")},
    14: {5: _Note("1")},
    15: {2: _Note("0"), 9: _Note("1"), 14: _Note(watch=False)},
    16: {5: _Note("0"), 6: _Note(watch=False)},
    17: {4: _Note("0l")},
    18: {
        1: _Note("0c"),
        2: _Note("3"),
        3: _Note("1"),
        4: _Note("0c", watch=False),
        7: _Note("0l"),
        11: _Note("^3"),
    },
    19: {2: _Note("0"), 16: _Note(rise=True)},
    20: {
        3: _Note("0c"),
        4: _Note("0l"),
        8: _Note("1l"),
        9: _Note(watch=False),
        14: _Note(rise=True),
    },
}


class Hero(Atari):
    """Fly to the miners, then carry on into Pro mode."""

    task = "Hero-v5"

    def _reset(self) -> None:
        self._empty = True
        self._fuel = 0
        self._next_mine(1)

    def _next_mine(self, mine: int) -> None:
        # After mine 20 the rooms and insect speeds start over at mine 13.
        self._mine = 13 if mine == 21 else mine
        self._chart: dict[int, _Passage] = {}  # Includes our excavations.
        self._outlines: dict[bytes, _Cave] = {}  # Still useful in the dark.
        self._spares = self._room = self._last_safe = 0
        self._rise = False
        self._scored = -10
        self._digits = b""
        self._restart(from_death=False)

    def _restart(self, *, from_death: bool) -> None:
        self._again = from_death
        self._ready = self._crossing = self._starting = False
        self._still: set[tuple[int, int, int]] = set()
        self._pending: deque[int] = deque(maxlen=8)
        self._blast: _Blast | None = None
        self._path: tuple[int, ...] = ()
        self._lost = 0
        self._facing = self._button = 1

    def _use(self, path: _Passage) -> None:
        self._map = self._chart[self._room] = path
        self._outlines[path.cave.outline()] = path.cave
        self._goal, self._divider = path.approach(self._pose)
        self._path = ()

    def _new_view(self, obs: np.ndarray, cave: _Cave, lit: bool) -> bool:
        # A pooled observation can superimpose *both* chambers.
        previous = self._map.cave
        bands = [0, 1, 2] if lit else [0, 2]
        a, b = previous.stone[bands], cave.stone[bands]
        if self._lit and np.any(a & ~b):
            return True
        double, _ = _Cave.read(obs[-2])
        if double.rocks != cave.rocks:
            return False
        if np.array_equal(a, b):
            gap = abs(_pilot(obs[-1])[:, :2] - _pose(self._pose)[:2])
            return bool(np.any(gap.sum(1) < 38))
        return True

    def _choose(
        self, cave: _Cave, miner: _Point | None, down: bool
    ) -> _Passage | None:
        """Prefer a visible miner, then an opening we've flown through."""
        entry = ""
        if self._crossing:
            last = self._map.turn
            if last in ("<", ">"):
                entry = "<" if last == ">" else ">"
            else:
                # Going down, we enter through this room's ceiling.
                descending = not last.startswith("^")
                ceiling, _, floor = cave.lanes
                x = _pose(self._pose)[0]
                for i, (left, right) in enumerate(
                    ceiling if descending else floor
                ):
                    if left <= x < right:
                        entry = f"^{i}" if descending else str(i)
                        break

        note = _FORKS.get(self._mine, {}).get(self._room + 1, _Note())
        watch = note.watch if note.watch is not None else bool(cave.hot.any())
        below = (
            [str(i) for i in reversed(range(len(cave.lanes[2])))]
            if down
            else []
        )
        above = [f"^{i}" for i in range(len(cave.lanes[0]))]
        doors = (["M"] if miner else []) + ([note.exit] if note.exit else [])
        defaults = [*below, ">", "<", *above]
        doors += sorted(defaults, key=lambda d: d == entry)
        for door in dict.fromkeys(doors):
            path = _Passage.find(cave, (door, watch), miner)
            if path:
                ledge, _ = path.approach(self._pose)
                position = path.air.snap[self._pose >> 8]
                if np.isfinite(ledge.walk[position]):
                    self._rise = note.rise
                    return path
        return None

    def _read_map(self, obs: np.ndarray) -> bool:
        if not self._crossing and self._room in self._chart:
            path = self._chart[self._room]
        else:
            cave, lit = _Cave.read(obs[-1])
            if not cave.stone[[0, 2]].any():
                return False
            if self._crossing and not self._new_view(obs, cave, lit):
                return False
            if not lit:
                cave = self._outlines.get(cave.outline(), cave)
            people = _inhabitants()(obs[-1])
            miner = next(((x, y) for x, y, k in people if k == _MINER), None)
            candidate = self._choose(cave, miner, not obs[-1, 55, 5:].all())
            if candidate is None:
                return False
            path = candidate
        elapsed = len(self._pending) if self._crossing else None
        self._watch = _Watch(path.cave, self._mine, elapsed)
        self._crossing = False
        self._use(path)
        return True

    def _start(self, obs: np.ndarray) -> bool:
        # Wait out the title, new-mine or respawn animation.
        full = obs[-1, 58, 66] > 177
        now = {
            (int(x), int(y), int(d))
            for x, y, d, u, v in _pilot(obs[-1])
            if u == v == 0
            and (self._again or (full and x == 36 and 60 <= y <= 64))
        }
        pair = now & self._still
        self._still = now
        if not pair:
            return False
        x, y, self._facing = min(pair, key=lambda p: abs(p[1] - 62))
        self._pose = _pack(x, y, 31, 3 * (self._facing > 0))
        self._ready = self._read_map(obs)
        return self._ready

    def _fly(self, tick: int) -> _Point:
        old = self._pose >> 8
        if self._blast:
            new, _ = self._blast.frame(
                tick - self._planted, self._pose, self._button
            )
            if tick - self._planted >= 47:
                self._blast = None
        else:
            new = self._map.air.frame(self._pose, self._button)
        self._pose = int(new)
        x, y, spin, bank = _pose(self._pose)
        drift = x - int(_X[old]), y - int(_Y[old])
        outside = self._goal.goal[self._pose >> 8]
        if self._divider is None and outside and self._map.turn != "M":
            if y >= 136:
                y = -2
            elif y <= -5:
                y = 131
            else:
                x = 19 if x >= 151 else 148
            self._room += 1
            self._crossing = True
            self._cross_spin = spin
            self._blast = None
            self._path = ()
        elif not (2 <= x <= 158 and -5 <= y <= 138):
            x, y = max(2, min(158, x)), max(-5, min(138, y))
        self._pose = _pack(x, y, spin, bank)
        return drift

    def _cross(self) -> int:
        # Can't see enough of the next chamber yet. Keep flying.
        rotor = self._cross_spin
        down = self._map.turn[0].isdigit()
        if self._map.turn.startswith("^"):
            self._button = 4
        elif down:
            self._button = 4 if rotor < 11 else 1
        else:
            self._button = 2 * (self._map.turn == ">") + 3 * (rotor < 31)
        return _CONTROLS[self._button]

    def _check_position(
        self, f: np.ndarray, drift: _Point, origin: int | None, frames: int
    ) -> None:
        seen = _pilot(f)
        self._lost += 1
        if not len(seen):
            return
        x, y, rotor, lean = _pose(self._pose)
        apart = abs(seen[:, :2] - (x, y)).sum(1)
        movement = abs(seen[:, 3:] - drift).sum(1)
        k = (apart + 2 * movement).argmin()
        if apart[k] > 9 + 3 * self._lost:
            return
        a, b, self._facing, dx, _ = map(int, seen[k])
        self._lost = 0
        if origin is not None and apart[k] + movement[k]:
            # The suit sometimes falls faster than expected. Check which
            # rotor speeds could have produced the motion just observed.
            air = self._map.air
            hypotheses = (origin & ~252) + 4 * np.arange(64)
            for _ in range(frames):
                prev = hypotheses >> 8
                hypotheses = air.frame(hypotheses, self._button)
            end = hypotheses >> 8
            spin = (hypotheses & 252) // 4
            dxs, dys = _X[end] - _X[prev], _Y[end] - _Y[prev]
            error = (
                abs(_X[end] - a)
                + abs(_Y[end] - b)
                + abs(dxs - dx)
                + abs(dys - seen[k, 4])
            )
            best = int((error + abs(spin - rotor) / 64).argmin())
            if not error[best]:
                rotor = int(spin[best])
        if dx and lean in (1, 2) and a % 4:
            lean = 3 if dx > 0 else 0
        self._pose = _pack(a, b, rotor, lean)

    def _advance(self, obs: np.ndarray, tick: int, hit: bool) -> bool:
        drift = (0, 0)
        pause = 2 if hit else int(self._starting)
        self._starting = False
        was = self._map
        origin = None if self._blast or self._crossing else self._pose
        for t in range(tick - 3 + pause, tick + 1):
            if self._crossing:
                self._cross_spin += 1 if self._button >= 3 else -1
                self._pending.append(self._button)
            else:
                drift = self._fly(t)
        if self._crossing:
            if self._room > self._last_safe + 2 or not self._read_map(obs):
                return False
            for command in self._pending:
                self._button = command
                drift = self._fly(tick)
            self._pending.clear()
            if self._crossing:
                return False
        prediction = self._pose
        self._check_position(
            obs[-1], drift, origin if self._map is was else None, 4 - pause
        )
        if prediction != self._pose:
            self._path = ()
        return True

    def _plan(self, tick: int) -> tuple[int, ...]:
        w = self._watch
        bugs = tuple((i, t, t.phase(w.now)) for i, t in w.tracks.items())
        query = _Query(
            (self._pose << 4) | int(self._facing > 0),
            self._map.survey,
            w.speed,
            w.pause,
            bugs,
            w.gate.forecast() if w.gate else (),
            self._blast,
            tick - self._planted if self._blast else 0,
        )
        goal = self._goal
        if query not in goal.plans:
            flight = _Encounter(query, goal.air)
            path, direct = _search(goal, flight, detour=False)
            if not direct:
                other, found = _search(goal, flight, detour=True)
                if found:
                    path = other
            if len(goal.plans) >= 64:
                goal.plans.clear()
            goal.plans[query] = path
        return goal.plans[query]

    def _steer(self, tick: int) -> int:
        if self._rise:
            self._rise = False
            self._button = 4
            self._path = ()
            return UP
        at = _pose(self._pose)[:2]
        if self._goal.plant and not self._path:
            self._path = self._plan(tick)
        if (
            self._divider is not None
            and not self._lost
            and not self._path
            and not self._blast
            and self._goal.reached(self._pose)
        ):
            dug = self._map.dig(self._divider)
            if dug:
                self._planted = tick
                self._blast = _Blast(self._map.air, dug.air, at)
                self._use(dug)
                self._button = 1
                return DOWN

        w = self._watch
        ledge, look = 17, max(0, 3 - len(w.tracks))
        if self._mine >= 13:
            ledge = 21
            if 1 not in w.tracks and w.gate is not None:
                look = 9
        if (
            self._map.survey
            and not self._blast
            and at[1] < ledge
            and w.now < w.speed * look
        ):
            self._path = ()
            # Stay in this room while watching the gate. Holding UP
            # continuously would carry us back out through the ceiling.
            rotor = _pose(self._pose)[2]
            self._button = 4 if rotor < 32 else 1
            return _CONTROLS[self._button]

        if not self._path:
            self._path = self._plan(tick)
        self._button = self._path[0] if self._path else 1
        self._path = self._path[1:]
        self._facing = int(_STEER[self._button]) or self._facing
        x, y = at
        if self._map.survey:
            when = w.now if w.pause else w.now + w.speed
            targets = (t.target(when) for t in w.tracks.values())
            shoot = any(
                3 < (u - x) * self._facing <= 24 and abs(y + 4 - v) < 10
                for u, v in targets
            )
        else:
            shoot = bool(w.tracks) or not any(
                (u - x) * self._facing >= 0 and abs(y + 4 - v) <= 7
                for u, v in w.lamps
            )
        cmd = _CONTROLS[self._button]
        return with_fire(cmd) if shoot else cmd

    def move(self, obs: np.ndarray, step: int) -> int:
        """Check for a rescue or respawn, then pilot the current cave."""
        f = obs[-1]
        fuel = int(np.count_nonzero(f[58, 25:68] > 176))
        if self._empty and fuel >= 4 and fuel > self._fuel:
            saved = self._ready and self._map.turn == "M"
            self._next_mine(self._mine + saved)
            self._empty = False
        self._fuel = fuel
        if not fuel:
            self._empty = True
        men = int(
            np.count_nonzero(
                np.maximum(f[61, _BADGES], f[61, _BADGES + 1]) > 135
            )
        )
        if men < self._spares:
            self._room = self._last_safe
            self._restart(from_death=True)
        self._spares = men
        starting = not self._ready
        digits = f[71:76, 25:56].tobytes()
        scored = self._digits != digits and not starting
        self._digits = digits
        hit = scored and step - self._scored >= 3 and not self._blast
        if scored:
            self._scored = step
        tick = 4 * step
        if starting:
            if not self._start(obs):
                return NOOP
        elif not self._advance(obs, tick, hit):
            return self._cross()
        if not self._lost:
            self._last_safe = self._room
            self._chart = {
                i: v for i, v in self._chart.items() if i >= self._room - 1
            }
        if self._watch.changed(f, _pose(self._pose)[:2], self._facing, hit):
            self._path = ()
        self._lit = bool(f[8:24, _COL].min(0).any())
        button = self._steer(tick)
        if starting:
            self._starting = True
            self._path = ()
            if self._button == 1:
                self._button = 4
            return _CONTROLS[self._button]
        return button
