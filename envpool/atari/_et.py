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

"""Get E.T. home using the DQN picture.

On a new planet, look for a familiar arrangement of powers as we
walk across each field. The signs in the east give us clues about
where the three phone parts might be. If we lose a piece, raise
E.T.'s head on a question mark and watch for a flash in one of
the other wells.

We need privacy to call home. Lead visitors to another field and
use the time on the clock to collect candy. Back in the forest, be
alone on the landing pad when the clock runs out.

We read the manual and saw hints on getting out of wells and using
power zones. We drew the fields below from our own games. See
https://github.com/sail-sg/envpool/pull/462#user-content-strategy-sources
for the sources we used.
"""

from bisect import bisect_left
from collections.abc import Iterator
from functools import cache, lru_cache

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._paths import Links, distances
from envpool.atari._vision import (
    bitmap,
    fixed_display,
    glyph_reader,
    window_reduce,
)

# Map coordinates are TV pixels horizontally and pairs of TV lines
# vertically. The four fields lie between the forest and Washington.
_N, _E, _S, _W, _FOREST, _CITY, _PIT = range(7)
_SWEET = 6 * 16
_WELL = _SWEET + 4


def _wells() -> tuple[np.ndarray, np.ndarray, list[int]]:
    rims: np.ndarray = np.zeros((6, 105, 160), dtype=np.uint8)
    field = np.zeros_like(rims)
    labels: list[int] = []

    def draw(
        side: int,
        tops: tuple[int, ...],
        centers: tuple[int, ...],
        widths: str,
        bend: tuple[int, ...] = (),
    ) -> None:
        # Read each silhouette in blocks four pixels wide. Mark
        # everywhere E.T.'s body could touch one with his feet at (x, y).
        for y in tops:
            for x in centers:
                for i, blocks in enumerate(widths):
                    u = x + (bend[i] if bend else 0)
                    w = 2 * int(blocks, 16)
                    left, right = max(16, u - w), min(144, u + w)
                    rim = _WELL + len(labels)
                    field[side, y + i, left:right] = rim
                    rims[side, y + i - 1 : y + i + 9, left - 5 : right + 5] = (
                        rim
                    )
                labels.append(side)

    tip = "1" * 5 + "3" * 8
    draw(_N, (29,), (42, 118), tip + "5" * 12 + tip[::-1])
    draw(_N, (32, 57), (80,), "2466642")
    edge = (16, 80, 144)
    draw(_E, (24,), edge, "48aaa62")
    draw(_E, (44,), (48, 112), "24688642")
    draw(_E, (65,), edge, "26aaa84")
    wing = (16, 16, 12, 8, 4, 0, 4, 8, 12, 16, 16)
    draw(_S, (32,), (40,), "4" * len(wing), wing)
    draw(_S, (32,), (120,), "4" * len(wing), tuple(-x for x in wing))
    draw(_S, (59,), (46, 114), "15751")
    draw(_W, (27, 59), (48, 112), "2468aa8642")
    return rims, field, labels


_AXES = np.array(((0, -1), (1, 0), (0, 1), (-1, 0)))
_HEADINGS = np.vstack((_AXES, _AXES + np.roll(_AXES, 1, axis=0)))
_NEIGHBORS = np.array(
    [(_FOREST, (i - 1) % 4, _CITY, (i + 1) % 4) for i in range(4)]
    + [(_N, _E, _S, _W), (_N, _W, _S, _E)]
)

_Z, _Y, _X = np.mgrid[:6, 18:87:2, 16:145:2]
_INTERIOR = (_Y >= 24) & (_Y <= 78) & (_X >= 22) & (_X <= 138)
_OWNERS = np.repeat(np.arange(6), 16)


def _cell(
    side: np.ndarray | int, u: np.ndarray | int, v: np.ndarray | int
) -> np.ndarray:
    return np.asarray(
        np.ravel_multi_index(
            (side, (v - 17) // 2, (u - 15) // 2),
            _X.shape,
            mode="clip",
        )
    )


def _door(room: int, edge: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    side = _NEIGHBORS[room, edge]
    if room >= _FOREST:
        col = x if edge % 2 == 0 else 78 if edge == _E else 88
        return _cell(side, col, 27 if room == _FOREST else 77)
    if edge % 2:
        return _cell(side, 22 if edge == _E else 138, y)
    if room in (_N, _S):
        return _cell(side, x, 28 if room == _N else 77)
    if side == _FOREST:
        return _cell(side, 136 if room == _E else 24, 58)
    return _cell(side, 24 if room == _E else 136, 53)


# Sample the dark part of the picture every few pixels.
_VIEW = np.s_[18:62:4, 10:75:4]


# Sixteen distinct arrangements of the sixteen power squares,
# drawn row by row from previous games. The last two entries
# are clues for the east field. If it matched either arrangement,
# we usually found parts in these three wells (in drawing order)
# and could make the call on this side of the planet.
_FIELDS = (
    ("!RD.UR?.TXLLUDEc XDEcR.URU.?L!LDT", (3, 8, 13), _N),
    ("c.RTXLR?DUEU!.DL LRX.cL!ETDUURD.?", (10, 14, 17), _E),
    (".L.!XUDRLU?ERcDT c?E!TUUL.RDRD.LX", (0, 8, 15), _S),
    ("U.LUD.!T?XERcRDL UL.RL!EDDU.TXRc?", (7, 14, 19), _W),
    ("EUXDc?!.RLL.TUDR RUU!D?LXDc..LTRE", (3, 8, 13), _FOREST),
    ("LLTDUUE?Rc!RX..D URLXRU.!DDT.E?cL", (10, 14, 17), _CITY),
    ("DRUTc?.ULLX!ERD. U!.LDTRLR?UX.EDc", (1, 10, 16), _S),
    ("cUDTL.LEU?DR!X.R DUX?RDcLULT!E.R.", (2, 8, 15), _W),
)


class _Atlas:
    """Find walks to signs and pickups, including those on other screens."""

    def __init__(self) -> None:
        rims, self._holes, faces = _wells()
        # Identify flashing wells at observation scale. Sample each
        # 2 × 4 window at its center.
        y, x = np.mgrid[13:64, 11:74]
        self.blips = self._holes[:, y * 105 // 84, x * 160 // 84]

        y, x = np.mgrid[_VIEW]
        self.silhouette = (
            self._holes[:4, (2 * y + 1) * 105 // 168, (2 * x + 1) * 160 // 168]
            > 0
        )
        self.faces = np.r_[_OWNERS, :4, faces]
        self.dots = _cell(np.arange(4), np.array([76, 76, 54, 54]), 54)
        self._hazards = rims[_Z, _Y, _X]

        # Aim for clear ground well inside the power square. Near
        # the edge we might be reading the sign from next door.
        i, dx = np.divmod(_X - 20, 32)
        j, dy = np.divmod(2 * (_Y - 23), 31)
        square = (16 * _Z + 4 * j + i).clip(0, _SWEET - 1)
        margin = np.minimum.reduce([dx, 32 - dx, dy, 31 - dy]).clip(max=10)
        safe = _INTERIOR & (self._hazards == 0)
        best = np.zeros(_SWEET)
        np.maximum.at(best, square[safe], margin[safe])
        signs = np.where(safe & (margin == best[square]), square, -1)

        # For wells, aim to place our body over the opening.
        room = np.zeros_like(rims, bool)
        room[:, 1:-1, 1:-1] = True
        body = (_Z, _Y - 4, _X)
        opening = self._holes[body]
        depth = distances(room, self._holes == 0)[body]
        centers = np.zeros(len(self.faces))
        np.maximum.at(centers, opening[_INTERIOR], depth[_INTERIOR])
        enter = (opening != 0) & (depth == centers[opening])
        self._targets = np.where(enter, opening, signs)

        # Where we'll arrive after walking off the screen.
        side, v, u = np.indices(rims.shape)
        self.at = _cell(side, u, v)
        for edge, gate in enumerate((u < 22, v > 78, u > 138, v < 24)):
            for face in range(6):
                opening = gate & (side == face)
                self.at[opening] = _door(face, 3 - edge, u[opening], v[opening])

        paths = []
        for dx, dy in 2 * _AXES:
            dest = self.at[_Z, _Y + dy, _X + dx]
            exits = np.flatnonzero(_INTERIOR & (_Z != _Z.flat[dest]))
            paths.append((exits, dest.flat[exits]))
        self._links = Links(*np.hstack(paths))
        self.routes = np.stack([self.trip(k) for k in range(len(self.faces))])
        self.detour = lru_cache(64)(self.trip)

        fields, wells, self.calls = zip(*_FIELDS, strict=True)
        cards = np.array([list(face) for face in " ".join(fields).split()])
        self.maps = np.tile(cards, (6, 1, 1))
        # A square can be blank where the power isn't available.
        for side, missing in enumerate(("X", "X", "X", "X", "?E", "?X")):
            face = self.maps[side]
            face[np.isin(face, list(missing))] = "."

        self.sites = np.full((len(wells), len(self.faces) - _WELL), ".")
        self.sites[np.arange(len(wells))[:, None], wells] = "p"
        self.odds = lru_cache(128)(self._infer)

    def trip(
        self, stop: int, avoid: tuple[int, int, int] | None = None
    ) -> np.ndarray:
        goal = self._targets == stop
        if _SWEET <= stop < _WELL:
            goal.flat[self.dots[stop - _SWEET]] = True
        # Avoid every well except the one we're heading for.
        floor = _INTERIOR & ((self._hazards == 0) | (self._hazards == stop))
        if avoid:
            room, u, v = avoid
            floor[room] &= (abs(_X[room] - u) > 20) | (abs(_Y[room] - v) > 20)
        return distances(floor, goal, self._links).ravel()

    def _infer(self, seen: bytes, sign: str) -> np.ndarray:
        """How promising is each place we could look?"""
        notes = np.frombuffer(seen, self.maps.dtype)
        signs = notes[:_SWEET].reshape(6, 1, 16)
        # Match each side independently. A sign can lag behind E.T.
        # as we cross a boundary, so allow a few disagreements.
        agrees = (signs == self.maps) | ((signs == ".") & (self.maps == "T"))
        weights = 24.0 ** agrees.sum(2)
        weights /= weights.sum(1, keepdims=True)
        odds = np.zeros(len(notes))
        if sign in ("p", "T"):
            east = weights[_E].reshape(-1, 2).sum(1)
            # A prediction becomes less likely each time we search
            # a well that was supposed to hold a part and find it empty.
            found = (self.sites == notes[_WELL:]).sum(1)
            parts = (1 + 64 * east) * 32.0**found
            parts /= parts.sum()
            if sign == "p":
                odds[_WELL:] = parts @ (self.sites == "p")
                return odds
        squares = np.einsum("ij,ijk->ik", weights, self.maps == sign)
        if sign == "T":
            # The phone square is active on just one side. Which of
            # the squares we haven't ruled out looks most promising?
            typical = np.bincount(self.calls, (parts + east) * 0.5, minlength=6)
            squares *= 1 + 100 * typical[:, None]
            squares[signs[:, 0] == "."] /= 24
            squares /= squares.sum()
        odds[:_SWEET] = squares.ravel()
        return odds

    def well(self, room: int, x: int, y: int) -> int:
        field = self._holes[room]
        v, u = np.nonzero(field)
        gap = np.maximum(abs(v - y), abs(u - x))
        return int(field[v, u][gap == gap.min()].min())


_world = cache(_Atlas)


# Power signs displayed above each field. Use ? for the well scanner,
# T to make the call, X for the landing pad, c for candy and ! to
# keep an agent from approaching us.
_SIGNS = "^X.URD!LcET?"
_PLATES = bytes.fromhex(
    "183c7e18181800ff 7f495d775d497f00 0000000000000000 "
    "183c7edb18181818 180c06ffff060c18 18181818db7e3c18 "
    "7f3e2a2a2a2a7f7f 183060ffff603018 3c66c39999c37e00 "
    "0162f4d0f7c07402 243c5affbd7e2442 3c7e660e1c380038"
)

_POWER = fixed_display([
    (78, 11, _SIGNS, 74 + 94 * bitmap(_PLATES, (-1, 8, 8)))
])

_DIGITS = bytes.fromhex(
    "fe8282868686fe00 0808081818181800 fe8202fec0c0fe00 fe82027e0686fe00 "
    "80808282fe060600 fe8280fe0686fe00 f88880fe8686fe00 fe02020606060600 "
    "7c4444fe8282fe00 fe8282fe06060600 0000000000000000"
)
_CANDY = glyph_reader(_DIGITS, 55, 173, 40, 150)
_THOUSANDS = glyph_reader(_DIGITS, 71, 173, 40, 150)
# Walk one pixel, or run four. Holding the button after
# using a power leaves us walking even with a running input.
_STRIDE = {
    **{direction(u, v): (int(u), int(v)) for u, v in _HEADINGS},
    **{
        with_fire(direction(u, v)): (4 * int(u), 4 * int(v))
        for u, v in _HEADINGS
    },
}

_COLS = np.arange(2, 83) * 160 / 84
_LINES = np.arange(18, 65) * 105 / 84 - 1
_EVERYWHERE: np.ndarray = np.ones(6, bool)
_PAD = np.arange(6) == _FOREST


def _screen(f: np.ndarray) -> int:
    # First identify the border, then the silhouette of the wells.
    edge = f[32, 1]
    if edge < 20:
        return _PIT
    if edge > 123:
        return _CITY
    dark = f[_VIEW] <= 74
    if np.count_nonzero(dark) > dark.size * 0.4:
        return _FOREST
    # A visitor's feet can look like another well. Compare the
    # outlines over the whole field.
    errors = np.count_nonzero(_world().silhouette != dark, (1, 2))
    return int(errors.argmin())


def _locate(
    f: np.ndarray,
    background: np.ndarray | int,
    fuel: int,
    expected: tuple[int, int] | None,
) -> tuple[int, int]:
    skin = 223 if fuel < 2 else 203 if fuel < 4 else 181
    field = f[12:64]
    ink = np.maximum(field.astype(np.float32) - background, 0)
    ink /= skin - background
    ink[field > skin] = -5
    # A human can fill more of the box, especially when E.T.'s
    # neck is out. Look for a patch as bright as E.T.'s skin.
    ink += field == skin
    light = window_reduce(ink, 2, 4, np.add)
    body = light[:-4] + light[2:-2] + light[4:]
    if expected is not None:
        x, y = expected
        dist = abs(_COLS - x) + abs(_LINES[:, None] - y)
        body -= np.minimum(6, dist / 6)
    row, col = divmod(int(body.argmax()), body.shape[1])
    if expected is not None and body[row, col] < 1.4:
        return expected
    return round(_COLS[col]), round(_LINES[row])


def _person(
    f: np.ndarray, sky: np.ndarray | int, x: int, y: int
) -> tuple[int, int] | None:
    # There's at most one human on screen.
    actors = f[12:64] > sky + 12
    i, j = round(x * 84 / 160), round(y * 84 / 105) - 12
    actors[max(0, j - 13) : j + 3, max(0, i - 4) : i + 4] = 0
    rows, cols = np.nonzero(actors)
    if not rows.size or np.ptp(rows) < 3 or np.ptp(cols) >= 8:
        return None
    left, right = int(cols.min()), int(cols.max()) + 1
    return round((left + right) * 80 / 84), round(
        (int(rows[-1]) + 13) * 105 / 84
    )


def _sweet(f: np.ndarray, room: int) -> bool:
    # A dim speck two TV lines high, always in the same place.
    return (
        abs(int(f[38, 39]) - 80) <= 1
        if room < 2
        else abs(int(f[39, 28]) - 70) <= 1
    )


class Et(Atari):
    """Find parts, call the ship and cross the planet for another rescue."""

    task = "Et-v5"

    def _reset(self) -> None:
        self._world = _world()
        self._buildings: np.ndarray = np.zeros((52, 84), np.float32)
        self._land(0)
        # The first round always starts at the same site. The next
        # planet will have to be charted afresh.
        self._signs[16 * _FOREST + 5] = "T"
        self._signs[16 * _FOREST + 11] = "X"
        self._parts.update(
            self._world.well(side, x, y)
            for side, x, y in ((_N, 118, 48), (_W, 112, 64), (_E, 48, 48))
        )
        self._button = NOOP

    def _land(self, step: int) -> None:
        self._plan = self._play()
        self._departed = False
        self._start = self._progress = self._pickup = step
        self._room, self._age = _FOREST, 0
        self._x, self._y = self._expected = 80, 59
        self._icon = ""
        self._notes = np.full(len(self._world.faces), "")
        self._signs = self._notes[:_SWEET]
        self._intact = True
        self._clarity = np.zeros(_SWEET)
        self._parts: set[int] = set()
        self._clear_until = np.zeros(6, int)
        self._checked: set[int] = set()
        self._questioned: np.ndarray = np.zeros(4, int)
        self._blocked: np.ndarray = np.zeros(len(self._world.faces), int)
        self._goal = -1
        self._best = 256
        self._pieces = self._tally = self._scans = 0
        self._explored = False
        self._visited: set[int] = set()
        self._call = 0
        self._shown, self._snack = -500, _S

    def _wave(self) -> int:
        # Moving with the button down would just sprint.
        return NOOP if self._button else FIRE

    def _observe(self) -> None:
        room = _screen(self._f)
        self._age = self._age + 1 if room == self._room else 0
        self._room = room
        self._fuel = _THOUSANDS(self._f) % 10
        sky: np.ndarray | int = 142 if room == _PIT else 104
        if room == _CITY:
            field = self._f[12:64]
            mirror = field[:, ::-1]
            if self._age >= 2:
                # The two buildings are mirror images. Remember
                # any masonry we see unobstructed on both sides.
                np.copyto(
                    self._buildings,
                    field,
                    where=(field == mirror) & (field <= 170) & (field >= 64),
                )
            free = np.minimum(170, np.minimum(field, mirror))
            sky = np.where(self._buildings, self._buildings, free)
        prior = self._expected if self._age >= 2 else None
        x, y = self._x, self._y
        self._x, self._y = self._expected = _locate(
            self._f, sky, self._fuel, prior
        )
        self._person = (
            _person(self._f, sky, self._x, self._y) if room != _PIT else None
        )
        self._inventory()

        before = self._icon
        self._icon = _POWER(self._f)
        self._explored |= room != _FOREST
        if self._age < 2 or self._icon != before or before in ("^", "*"):
            return
        if room == _PIT or not self._explored:
            return
        # On the move, the displayed sign lags a little behind E.T.
        i, u = divmod(self._x + x - 40, 64)
        j, v = divmod(self._y + y - 46, 31)
        if 0 <= i < 4 and 0 <= j < 4:
            quality = min(u / 2, (64 - u) / 2, v, 31 - v) / 2
            cell = 16 * room + 4 * j + i
            if quality >= max(1, self._clarity[cell] - 0.25):
                self._signs[cell], self._clarity[cell] = self._icon, quality

    def _inventory(self) -> None:
        phone = int(self._f[4:8, 25:30].sum()) - 74 * 20
        count = bisect_left((90, 180, 350), phone)
        if self._pieces != count and self._tally == count:
            if count < self._pieces:
                # The FBI can take a piece and hide it in another well.
                self._intact = False
                self._checked.clear()
                self._questioned[:] = 0
            self._pieces, self._scans, self._pickup = count, 0, self._step
        self._tally = count
        self._candy = _CANDY(self._f) % 10
        if (
            self._room < _FOREST
            and self._candy < 9
            and _sweet(self._f, self._room)
        ):
            self._snack, self._shown = self._room, self._step

        if self._call and self._step - self._call > 684:
            self._call = 0
        elif (
            not self._call
            and self._pieces == 3
            and self._f[4:8, 57:65].max() > 78
        ):
            self._call = self._step

    def _aim(self, tile: int, stops: np.ndarray, sign: str) -> int:
        # Where would we look first? Favor a nearby square that
        # is likely to have the power we want.
        m, room, step = self._world, self._room, self._step
        candidates = stops[self._blocked[stops] <= step]
        if candidates.size:
            effort = m.routes[candidates, tile].astype(float)
            if sign:
                odds = m.odds(self._notes.tobytes(), sign)[candidates]
                effort = (effort + 5) / (0.01 + odds)
            goal = int(candidates[effort.argmin()])
        else:
            # Lead a pursuer elsewhere and try again later.
            goal = _SWEET + (int(m.faces[stops[0]]) + 2) % 4
        if self._call:
            return goal
        if self._person and self._clear_until[room] <= step:
            # Losing a part could mean another trip around the planet.
            # It may pay to stop him coming any closer.
            local = np.arange(16 * room, 16 * room + 16)
            chance = m.odds(self._notes.tobytes(), "!")[local]
            chance[self._signs[local] == "!"] = 1
            chance[self._blocked[local] > step] = 0
            bids = (m.routes[local, tile].astype(float) + 6) / (0.01 + chance)
            offer = bids.argmin()
            if bids[offer] < 32:
                return int(local[offer])
        if self._shown >= step - 3:
            # Take candy if it's on our way.
            candy = _SWEET + self._snack
            via = int(m.routes[candy, tile]) + int(
                m.routes[goal, m.dots[self._snack]]
            )
            if via <= int(m.routes[goal, tile]) + 9:
                return candy
        return goal

    def _walk(self, stops: list[int] | np.ndarray, sign: str = "") -> int:
        step, m, here = self._step, self._world, self._room
        if (
            self._person
            and self._icon == "!"
            and step >= self._clear_until[here]
        ):
            key = self._wave()
            if key == FIRE:
                self._clear_until[here] = step + 28
            return key

        page = m.at[here]
        x = min(138, max(22, self._x))
        y = min(78, max(24, self._y))
        tile = int(page[y, x])
        goal = self._aim(tile, np.asarray(stops), sign)
        cost = m.routes[goal]
        du, dv = _HEADINGS.T
        i, j = _X.flat[tile], _Y.flat[tile]
        neighbor = page[j + 2 * dv, i + 2 * du]
        sprint = page[y + 4 * dv, x + 4 * du]
        risk: np.ndarray | float = 0
        if self._person is not None:
            u, v = (v // 6 * 6 for v in self._person)
            plan = m.detour(goal, (here, u, v))
            if plan[tile] < 255:
                cost = plan
            inside = sprint // _X[0].size == here
            gap = np.maximum(abs(x + 4 * du - u), abs(y + 4 * dv - v))
            risk = inside * np.maximum(9 - gap, 0)

        if goal != self._goal or cost[tile] < self._best:
            self._goal, self._best, self._progress = goal, int(cost[tile]), step
        elif step - self._progress > 24:
            self._blocked[goal], self._best = step + 32, 256

        # Stop on the square to let the sign settle.
        if goal < _SWEET and cost[tile] == 0:
            return direction(i - x, j - y)
        nearby = cost[neighbor]
        if nearby.min() == 255:
            # Just out of a well? Aim for the nearest solid ground.
            local = cost.reshape(_X.shape)[here]
            gap = np.maximum(abs(_X[here] - x), abs(_Y[here] - y))
            k = int((gap + (local == 255) * 256 + 0.001 * local).argmin())
            return direction(_X[here].flat[k] - x, _Y[here].flat[k] - y)

        # A sprint is worth the energy if it gets us closer.
        stretch = cost[sprint] < nearby
        merit = nearby + risk - 0.2 * stretch
        choice = int(merit.argmin())
        u, v = _HEADINGS[choice]
        if stretch[choice] and self._button != FIRE:
            return with_fire(direction(u, v))
        return direction(i + 2 * u - x, j + 2 * v - y)

    def _seek(self, sign: str, rooms: np.ndarray) -> int:
        allowed = rooms[_OWNERS]
        known = np.flatnonzero(
            (self._signs == sign)
            & allowed
            & (self._blocked[:_SWEET] <= self._step)
        )
        if known.size:
            return self._walk(known)
        unknown = np.flatnonzero((self._signs == "") & allowed)
        if not unknown.size:
            # Our last sighting can be wrong if we were carried or hidden.
            # Give every square another look.
            self._signs[allowed] = ""
            self._clarity[allowed] = 0
            return NOOP
        return self._walk(unknown, sign)

    def _part_below(self) -> bool:
        return bool(self._room == _PIT and self._f[52:55, 30:34].max() >= 155)

    def _levitate(self) -> Iterator[int]:
        count = self._pieces
        visible = self._part_below()
        # Fall close to the part before catching ourselves, so that
        # we don't spend energy floating all the way down.
        while self._part_below() and self._y < 40 and self._age < 120:
            yield NOOP
        while self._room == _PIT:
            if self._button != NOOP:
                yield NOOP
            yield FIRE
            while (
                self._part_below() and self._pieces == count and self._age < 120
            ):
                yield direction(-1 if self._x >= 61 else 0, 1)
            highest, last = 100, self._step
            while self._room == _PIT and self._step - last <= 10:
                if self._y < highest:
                    highest, last = self._y, self._step
                yield UP

        if self._room < _FOREST:
            # A door can drop us straight into a well. Look where
            # we surfaced to know for sure which one we searched.
            searched = self._world.well(self._room, self._x, self._y - 4)
            if self._intact and searched not in self._visited:
                self._notes[searched] = (
                    "p"
                    if visible
                    or self._pieces > count
                    or searched in self._parts
                    else "."
                )
            self._checked.add(searched)
            self._visited.add(searched)
            self._parts.discard(searched)

        bank = DOWN
        if self._person:
            u, v = self._person
            if abs(u - self._x) < 20 and v > self._y:
                bank = RIGHT if self._x >= u else LEFT
        grounded = 0
        while True:
            grounded = grounded + 1 if self._icon != "^" else 0
            if grounded >= 3:
                return
            yield bank

    def _scan(self) -> Iterator[int]:
        if self._button != NOOP:
            yield NOOP
            if self._room >= _FOREST or self._icon != "?":
                return
        room = self._room
        yield FIRE
        # His neck lights up first, even over an empty well.
        # Look for the piece after he finishes stretching.
        for age in range(1, 10):
            if self._room != room:
                break
            if age <= 5:
                yield NOOP
                continue
            # A part lights up twice in the same spot. Pooling
            # sometimes holds the light on between the flashes.
            before, first, middle, second = self._sky.astype(np.int16)
            dark = np.minimum(before, middle)
            ink = (np.minimum(first, second) - dark).clip(0)
            energy = window_reduce(ink * (dark < 66), 2, 4, np.add)
            # Four TV pixels by two lines of green in a dark
            # well add about 237 units of light in the observation.
            labels = self._world.blips[room][energy >= 200]
            parts = labels[labels != 0].tolist()
            if self._intact:
                self._notes[parts] = "p"
            self._parts.update(parts)
            self._checked.difference_update(parts)
            yield NOOP
        self._questioned[room] = self._step
        self._scans += 1

    def _dial(self) -> Iterator[int]:
        phone = self._room
        for _ in range(9):
            if self._call or self._pieces < 3 or self._icon != "T":
                return
            if self._person is not None:
                break
            yield self._wave()

        # Make the call in private. Either lead a visitor elsewhere
        # or wait for him to leave before trying the booth again.
        away = _SWEET + (phone + 2) % 4
        visitor = self._person is not None
        clear = 0
        for _ in range(80):
            if self._pieces != 3 or self._call or clear >= 3:
                return
            if self._room == phone:
                visitor |= self._person is not None
                alone = visitor and self._person is None
            else:
                alone = self._person is not None
            clear = clear + 1 if alone else 0
            yield self._walk([away])

    def _meet(self) -> int:
        if self._step - self._call >= 461:
            if self._room == _FOREST and self._icon == "X":
                return NOOP
            return self._seek("X", _PAD)
        # Pick up candy for the bonus while leading people away.
        if self._snack == self._room and self._step - self._shown < 4:
            return self._walk([_SWEET + self._snack])
        return self._walk([_SWEET + (_W if self._room == _S else _S)])

    def _assemble(self) -> Iterator[int]:
        wells = self._parts
        late = self._step - self._pickup >= 400
        if not wells and self._start and not late:
            chance = self._world.odds(self._notes.tobytes(), "p")
            wells = set(np.flatnonzero(chance > 0.8).tolist()) - self._visited
        if not wells and (late or self._scans >= 5):
            # Even a scanner can miss the tiny flash. Try them all.
            wells = set(range(_WELL, len(self._world.faces))) - self._checked
            if not wells:
                self._checked.clear()
                self._scans, self._pickup = 0, self._step
        if wells:
            yield self._walk(sorted(wells))
            return

        due = self._questioned <= self._questioned.min() + 20
        if self._room < _FOREST and due[self._room] and self._icon == "?":
            yield from self._scan()
        else:
            if self._start and not self._visited and due[_E]:
                # Which phone parts to expect depends on the east field.
                due[[_N, _S, _W]] = False
            yield self._seek("?", np.r_[due, False, False])

    def _play(self, *, lift: bool = False) -> Iterator[int]:
        if lift:
            yield from self._levitate()
        while True:
            if self._call:
                yield self._meet()
            elif self._fuel < 3 and self._candy and self._icon == "c":
                yield self._wave()
            elif self._pieces != 3:
                yield from self._assemble()
            elif self._icon == "T":
                yield from self._dial()
            else:
                yield self._seek("T", _EVERYWHERE)

    def move(self, obs: np.ndarray, step: int) -> int:
        """Watch the signs and steer to the next pickup or power square."""
        self._sky = obs[:, 12:64, 9:75]
        self._f, self._step = obs[-1], step
        if self._f[32, 3] == 49 and self._f[39, 25] == 32:
            # Advance past the bonus screen at Elliott's house.
            self._departed = True
            self._button = self._wave()
        else:
            if self._departed:
                self._land(step)
            self._observe()
            if self._room == _PIT and not self._age:
                self._plan = self._play(lift=True)
            if not self._age or step - self._start < 70:
                self._button = NOOP
            else:
                self._button = next(self._plan)
        dx, dy = _STRIDE.get(self._button, (0, 0))
        self._expected = (self._x + dx, self._y + dy)
        return self._button
