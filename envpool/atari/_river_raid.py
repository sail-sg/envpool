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

"""Brake to refuel and slip past traffic in River Raid."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import FIRE, Atari, direction, with_fire
from envpool.atari._paths import reflect
from envpool.atari._turret import Laser, Mount, _gun, fire_from
from envpool.atari._vision import SpriteLocator, associate, bitmap, boxes

# These playfield cells are four TV columns wide. Read a sample
# wholly inside each, then use the mirror symmetry of the banks
# to see past boats and houses.
_CELL = np.floor((np.arange(40) + 0.5) * 2.1).astype(int)
_X = (np.arange(84) + 0.5) * 160 / 84 - 0.5
_SKY = np.floor(_X / 4).astype(int)

_JET = Mount(
    145,
    150,
    (
        (3, "101010387cfefed69210387c54"),
        (2, "2020203078f8f8e8a0203078e880"),
        (2, "20202060f0f8f8b8282060f0b808"),
    ),
    9,
    149,
)
_ROCKET = Laser(120, 8, 150, 6)


_VESSEL, _DEPOT, _FIGHTER, _BRIDGE = range(4)


class _Contact(NamedTuple):
    x: float
    y: float
    w: float
    h: float
    kind: int = _VESSEL
    dx: float = 0.0
    missing: int = 0


def _span(image: np.ndarray) -> _Contact | None:
    # The intact deck joins the abutments on both banks.
    deck = image[:65, 36]
    wood = (deck > 93) & (deck <= 134) & (image[:65, 45] == deck)
    intact = np.nonzero(
        wood & (image[:65, 14] == 170) & (image[:65, 63] == 170)
    )[0]
    if not intact.size:
        return None
    return _Contact(80.0, 1.25 * (intact[0] + intact[-1]), 15.0, 9.0, _BRIDGE)


def _last_bank(land: np.ndarray) -> np.ndarray:
    """Last row of land at or above each cell."""
    rows = np.arange(len(land))[:, None]
    return np.maximum.accumulate(np.where(land, rows, -30), axis=0)


def _river(view: np.ndarray) -> np.ndarray:
    patch = view[:, _CELL]
    land = (patch == 132) | (patch == 74)
    # A sprite on open water can have the same gray as the bank,
    # often lasting for just one of our smaller pixels.
    wide = land & (
        (patch == view[:, _CELL - 1]) | (patch == view[:, _CELL + 1])
    )
    land = land | land[:, ::-1]
    wet = (patch == 64) | (patch == 68)
    wet |= wet[:, ::-1]
    # Look above and below a hole in the bank. An island may
    # show a house here, but a branch of the river shows water.
    scanline = np.arange(len(view))[:, None]
    far = _last_bank(land)
    near = np.minimum.accumulate(np.where(land, scanline, 99)[::-1], axis=0)[
        ::-1
    ]

    # Where a road crosses both banks, project the far shore through it.
    left, right = view[:, 6:7], view[:, -4:-3]
    road = (left == right) & (left != 132) & (left != 74)
    hidden_bank = road & (far > _last_bank(wet))
    land = (land | (near - far <= 9) | hidden_bank) & ~wet
    land |= wide | wide[:, ::-1]
    land[:, :3] = land[:, -2:] = True
    return land


def _sign(water: int) -> np.ndarray:
    blank = (
        "823820302020"  # F
        "002828283800"  # U
        "382030203800"  # E
        "202020203800"  # L
    )
    holes = bitmap(blank, (24, 8))[:, :7]
    return np.where(
        holes, water, np.array([128, 214] * 2).repeat(6)[:, None]
    ).astype("u1")


@lru_cache
def _depots() -> tuple[SpriteLocator, np.ndarray]:
    art = []
    scroll = []
    for w in (64, 68):
        mark = np.pad(_sign(w), ((0, 2), (0, 0)), constant_values=w)
        for dy in range(3):
            art.append(np.maximum(mark, np.roll(mark, dy, axis=0))[:24])
            scroll.append(dy)
    return SpriteLocator(np.asarray(art)), np.array(scroll)


@lru_cache
def _fighters() -> tuple[SpriteLocator, np.ndarray]:
    bits = bitmap("0163fff21c0c", (6, 8))
    ink = np.repeat([137, 168, 182], 2)[:, None]
    cards = []
    speeds = []
    for bg in (64, 68, 74, 132):
        for side in (-1, 1):
            photo = np.pad(
                np.where(bits[:, ::-side], ink, bg), 3, constant_values=bg
            )
            for scroll in (0, 1, 2):
                for dx in (0, side) if not scroll else (side,):
                    pair = np.maximum(
                        photo, np.roll(photo, (-scroll, -dx), (0, 1))
                    )
                    cards.append(pair[2:-2, 2:-2])
                    speeds.append(4 * side)
    return SpriteLocator(np.asarray(cards)), np.asarray(speeds)


def _fleet(
    image: np.ndarray, view: np.ndarray, land: np.ndarray
) -> list[_Contact]:
    close = land[:, _SKY]
    beside = close.copy()
    beside[:, 1:] |= close[:, :-1]
    beside[:, :-1] |= close[:, 1:]
    dark = (view < 57) & ~beside
    fleet = []
    things = ((view < 61) | (view >= 69)) & ~beside
    for x, y, w, h in boxes(things):
        if 2 <= w <= 16 and 1 <= h <= 10 and dark[y : y + h, x : x + w].any():
            fleet.append(
                _Contact(
                    (x + w * 0.5) * 160 / 84,
                    2.5 * (y + h * 0.5),
                    min(8, w * 0.96),
                    min(6, h * 1.25),
                )
            )
    scan, shift = _depots()
    y, cols, ids = scan(image)
    fleet.extend(
        _Contact(i + 3, j + 11.5, 4, 12, _DEPOT)
        for i, j in sorted(set(zip(cols, y + shift[ids], strict=True)))
        if j < 153
    )
    scan, velocity = _fighters()
    y, cols, ids = scan(image)
    for i, j, v in sorted(set(zip(cols, y, velocity[ids], strict=True))):
        if j + 1 < 153:
            fleet.append(
                _Contact(int(i) + 4.5, int(j) + 3.5, 4, 3, _FIGHTER, int(v))
            )
    return fleet


def _pursuit(
    old: list[_Contact], fresh: list[_Contact], distance: float, x: int
) -> None:
    options = []
    for i, p in enumerate(old):
        for j, q in enumerate(fresh):
            cost = abs(q.x - p.x - p.dx) + abs(q.y - p.y - distance)
            if cost <= 7 and q.kind == p.kind:
                options.append((cost, i, j, q))
    taken, unseen, _ = associate(len(old), len(fresh), options)
    for i, j, q in taken:
        if q.kind != _VESSEL:
            continue
        dx = np.clip(q.x - old[i].x, -4, 4)
        fresh[j] = q._replace(dx=(old[i].dx + dx) * 0.5)

    for i in unseen:
        p = old[i]
        refuelling = p.kind == _DEPOT and 118 < p.y < 154 and abs(x - p.x) < 10
        over_bank = p.kind == _FIGHTER and p.missing < 3 and p.y < 159
        if refuelling or over_bank:
            fresh.append(
                p._replace(
                    x=p.x + p.dx, y=p.y + distance, missing=p.missing + 1
                )
            )


# Distance from rest after n frames holding either horizontal direction.
# A reversal doesn't require spending the first frames speeding up again.
_FRAMES = np.arange(37)
_RISE = np.minimum(32, _FRAMES)
_FROM_REST = (_RISE * (_RISE + 1) + 63) // 64 + np.maximum(0, _FRAMES - 32)
_SPEEDS = 9
_AIR = np.arange(_JET.left, _JET.right + 1)
_KEY = np.array([-1, 0, 1])
_N = np.arange(25)[:, None] + 1


@lru_cache
def _corridors() -> tuple[np.ndarray, np.ndarray]:
    x = np.repeat(_AIR, _SPEEDS)
    speed = np.tile(np.arange(_SPEEDS), len(_AIR))
    hop = _FROM_REST[speed * 4 + 4] - _FROM_REST[speed * 4]
    go = np.clip(x + hop * _KEY[:, None], _JET.left, _JET.right)
    new = np.minimum(8, speed + 1) * abs(_KEY[:, None])
    links = (go - _JET.left) * _SPEEDS + new
    return x - _JET.left, links


def _read_needle(frame: np.ndarray) -> float | None:
    light = frame[72:75, 35:54].max(0).astype(int)
    return 67 + 1.9 * int(light.argmax()) if light.max() > 150 else None


@lru_cache
def _trail() -> SpriteLocator:
    photos = []
    for shade in (64, 68):
        fresh = np.full((14, 7), shade)
        fresh[:8, 3] = 214
        photos.append(fresh)
        for d in range(-1, 2):
            streak = fresh.copy()
            streak[6:, 3 - d] = 214
            photos.append(streak)
    return SpriteLocator(np.asarray(photos), tops=np.arange(0, 121))


def _shell(view: np.ndarray, x: int) -> int | None:
    row, left, _ = _trail()(view)
    yes = abs(left + 3 - x) < 1
    if yes.any():
        return int(row[yes].min())
    return None


@lru_cache
def _voyage(pace: float, gear: int) -> tuple[float, np.ndarray, np.ndarray]:
    # Braking from top to bottom takes 24 decisions.
    speed = np.clip(pace - 0.25 * gear * np.arange(len(_N) + 1), 2.0, 8.0)
    track = ((speed[:-1] + speed[1:]) * 0.5).cumsum()
    # Cover the nose, both wings and the tail, from the start to
    # the end of each step. The inside bank often clips a wing.
    high = np.maximum(0, 144 - track)
    low = np.maximum(0, 158 - track + speed[:-1])
    scan = (np.linspace(high, low, 6) * 0.4).astype(int)
    return float(speed[1]), track[:, None], scan


_HULL = (_AIR + np.array([-4, 0, 4])[:, None]) // 4
_TIPS = (_AIR + np.array([-7, 7])[:, None]) // 4
_RETAIN = 1 / (1 + 0.08 * _N)


def _wake(p: _Contact, land: np.ndarray) -> np.ndarray:
    if p.kind != _VESSEL:
        return p.x + p.dx * _N
    v = 2 * np.sign(p.dx) if abs(p.dx) > 0.75 else 0.0
    course = p.x + v * _N
    col = int(p.x // 4)
    bank = land[int(p.y // 2.5)]
    if not v or bank[col]:
        return course
    # A boat reverses as its bow reaches the bank.
    left = (bank[:col].nonzero()[0][-1] + 1) * 4 + p.w
    right = (col + bank[col:].argmax()) * 4 - p.w
    return reflect(course, left, right) if left < right else course


class Riverraid(Atari):
    """Compare flying fast and braking before each bend."""

    task = "Riverraid-v5"

    def _reset(self) -> None:
        self._ships: list[_Contact] = []
        self._held = self._key = 0
        self._x = 80
        self._fuel = 99.0
        self._pace = 4.0
        self._parked = False

    def _price(
        self,
        land: np.ndarray,
        banks: np.ndarray,
        gear: int,
        refuel: _Contact | None,
        ray: int | None,
        at: int,
        wakes: list[np.ndarray],
        span: _Contact | None,
    ) -> tuple[float, int, int, float]:
        rate, trip, view = _voyage(self._pace, gear)
        solid = land[view].any(0)
        cost = 3000.0 * solid[:, _HULL].any(1) + 0.9 * solid[:, _TIPS].any(1)
        pursuit = np.full_like(cost, np.inf)
        nearest = banks[view[0, :, None], _AIR // 4] * 2.5
        lock = np.zeros_like(cost)
        targets = list(zip(self._ships, wakes, strict=True))
        if span is not None:
            targets.append((span, span.x + 0.0 * _N))
        paths: list[tuple[np.ndarray, np.ndarray | None]] = [(pursuit, None)]
        for p, x in targets:
            y = p.y + trip
            gap = abs(_AIR - x) - p.w
            escape = abs(y - 151) - p.h
            blocks_bridge = (
                span is not None
                and p.kind == _VESSEL
                and span.y < p.y < 132
                and abs(p.x - span.x) < p.w + 16
                and (refuel is None or abs(refuel.x - p.x) > 16)
            )
            if blocks_bridge:
                without_boat = cost.copy()
            if p is span:
                # Line up with the opening we'll make.
                cost += 15 * ((y > 80) & (y < 170) & (gap > -5))
            elif p.kind != _DEPOT:
                cost += 180 * ((gap < 4) & (escape < 9))
                cost += (gap < 8) & (escape < 12)
                if p.kind == _VESSEL and abs(p.dx) <= 0.75:
                    # A boat passing under us can still set off sideways at
                    # two pixels per step. Leave room on both sides of it.
                    cost += 28 * ((gap < 6 + 2 * _N) & (escape < 9) & (_N <= 8))
                    if not p.dx and not land[60, 20]:
                        # Choose the unblocked channel while we're upstream of the fork.
                        lane = solid[:, 20, None] & (
                            (_AIR >= 80) == (p.x >= 80)
                        )
                        cost += 35 * (lane & (escape < 18))
            if refuel is p:
                # Stay over the sign longer if we take this pass slowly.
                end = abs(y - 151) <= 14
                bonus = 150 * (1 + gear * 0.25)
            else:
                if refuel is not None and p.kind == _DEPOT:
                    continue
                # Missiles follow our steering. If the live shot
                # has passed this target, allow for another launch.
                top = ray if ray is not None else 122
                delay = (
                    1 + top / 24 if ray is not None and ray < p.y - p.h else 0.0
                )
                if delay:
                    top = 122
                crosses = top - 24 * (_N - delay) + 12
                # At a fork, a boat can be on the other side of an
                # island even when we're in its column.
                clear = (nearest <= p.y + p.h) & (y < 136)
                end = clear & (_N >= delay) & (abs(crosses - y) < p.h + 17)
                bonus = (60, 80, 100, 100)[p.kind]
                # Stay in the firing lane for a turn, even when a
                # more valuable target appears on the other bank.
                if refuel is None:
                    center = np.maximum(0, 1 - abs(_AIR - x) / (p.w + 2))
                    np.maximum(lock, clear * center, out=lock)
            price = _RETAIN * (np.maximum(0, gap + 1) * 20 - bonus)
            if blocks_bridge:
                hit = end & (gap <= -1.5) & (abs(crosses - y) <= 14)
                # If we can shoot the boat on our approach, the
                # channel behind it will be open on subsequent turns.
                offer = np.where(hit, price - 50, np.inf)
                paths.append((offer, (cost - without_boat) * _RETAIN))
            np.minimum(pursuit, np.where(end, price, np.inf), out=pursuit)
        cost -= 12 * lock
        cost *= _RETAIN
        cost += 0.001 * abs(_AIR - 80)
        src, links = _corridors()
        parking = np.zeros(links.shape[1])
        travel = cost[:, src]
        routes = (
            fire_from(
                links,
                at,
                travel,
                goal[:, src],
                parking,
                0.0,
                after=None if boat is None else travel - boat[:, src],
            )
            for goal, boat in paths
        )
        k, _, score = min(routes, key=lambda route: route[2])
        return score - 0.45 * float(trip[-1, 0]), k - 1, gear, rate

    def move(self, obs: np.ndarray, step: int) -> int:
        """Shoot boats and aircraft, lifting off the trigger to refuel."""
        image = obs[-1]
        # Don't mistake a sunlit road or bank for the plane.
        shade = image[:, 6:7]
        background = np.where(image == shade, shade, 64)
        ink = np.maximum(0, image.astype(np.int16) - background)
        x = _gun(ink, _JET, _ROCKET, self._key, self._x)
        if x is None:
            self._reset()
            return FIRE
        surface = image[:65].copy()
        surface[55:] = np.minimum(surface[55:], ink[55:65] + background[55:65])
        land = _river(surface)
        vessels = _fleet(image, surface, land)
        _pursuit(self._ships, vessels, self._pace, x)
        self._ships = vessels
        valid = _read_needle(image)
        if valid is not None:
            self._fuel = valid
        ray = _shell(image, x)
        span = _span(surface)
        service: _Contact | None = None
        if self._fuel <= (98 if self._parked else 89):
            good = [
                p
                for p in vessels
                if p.kind == _DEPOT
                and abs(x - p.x) < 9 + 4 * (157 - p.y) / self._pace
            ]
            service = max(good, key=lambda p: p.y, default=None)
        base = self._held
        lag = int(_FROM_REST[base] - _FROM_REST[base - 1]) if base else 0
        here = max(_JET.left, min(_JET.right, x + self._key * lag))
        at = (here - _JET.left) * _SPEEDS + base // 4
        wakes = [_wake(p, land) for p in vessels]
        banks = _last_bank(land)
        # Plan once holding up (accelerate), once holding down.
        _, self._key, gear, self._pace = min(
            self._price(land, banks, gear, service, ray, at, wakes, span)
            for gear in (-1, 1)
        )
        self._held = min(32, (base + 4) * abs(self._key))
        self._x = min(
            _JET.right,
            max(
                _JET.left,
                here + self._key * int(_FROM_REST[base + 3] - _FROM_REST[base]),
            ),
        )
        self._parked = service is not None and service.y > 90
        key = direction(self._key, gear)
        if service is None:
            return with_fire(key)
        # Could a shot reach this fuel stop, even if launched at
        # the end of our move and steered back at it afterwards?
        separation = (
            min(abs(x - service.x), abs(self._x - service.x)) - service.w
        )

        frames = (151 + service.h - service.y) / 6.5
        return with_fire(key) if separation > 1 + frames or frames < -1 else key
