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

"""Navigate between sectors and pick up stranded people in Solaris."""

from collections import Counter
from collections.abc import Iterator
from functools import cache, lru_cache
from heapq import heappop, heappush
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import FIRE, NOOP, Atari, direction, with_fire
from envpool.atari._vision import associate, bitmap, boxes, print_tiles

_Cell = tuple[int, int]
# Sector background shade and position on its scanner.
_Site = tuple[int, _Cell]
_Print = tuple[np.ndarray, np.ndarray, np.ndarray]
_ICONS = (
    # In order, starting with boundary, empty cell and cursor.
    "0010810010008108 0000000000000000 0000663c183c6600 "
    "008000ff72604080 001899c3e7c39918 0000c399ff99c300 00082a1c7f1c2a08 "
    "00183cff18ff3c18 00e080bbaaba80ff 00001f395a98e800 "
    "0008eb9dff9deb08 009cb6e703081c08 000e18181c4e261c"
)
_UNKNOWN = len(_ICONS.split())
_EMPTY, _CURSOR, _FUEL, _RESCUE = 1, 2, 6, 9
_FLEETS = (4, 5)
_N, _S, _E, _W = (2, 0), (2, 7), (5, 3), (0, 3)
_GATES = (_N, _S, _E, _W)
_STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0))
# Trips we've flown from the starting sector to planets with people on them.
_WEST = ((17, _W), (59, _N))
_TRIPS = (
    ((17, _E), (59, (0, 1))),
    ((17, _N), (68, (0, 4))),
    (*_WEST, (132, (4, 7))),
    (*_WEST, (132, (4, 2))),
)
_BACK = {59: (_E, _W), 132: (_S,), 68: (_S,), 43: (_N,)}
# Scanner's seven internal horizontal grid lines, in the 84-pixel image.
_GRID = ((42.5 + 13 * np.arange(1, 8)) / 2.5).astype(int)
_COLUMNS = np.arange(28, 136)


@cache
def _scanner() -> _Print:
    x, y = np.meshgrid(36 + 16 * np.arange(6), 45 + 13 * np.arange(8))
    stamps = np.pad(bitmap(_ICONS, (-1, 8, 8)), ((0, 0), (2, 2), (3, 4)))
    return print_tiles(stamps, x.ravel() - 3, y.ravel() - 2)


def _read(f: np.ndarray) -> np.ndarray | None:
    bg = float(f[38, 10])
    lines = np.median(f[_GRID, 16:68], 1) - bg
    if (abs(lines) > 8).sum() < 6:
        return None
    i, j, stamps = _scanner()
    ink = f[i, j] - bg
    scale = 1.03 * ink.flat[np.argmax(abs(ink))]
    loss = np.mean(abs(ink[:, None] - stamps * scale), (2, 3))
    error = loss.min(1)
    if abs(scale) < 12 or np.median(error) > 4:
        return None
    return np.where(error < 4.5, loss.argmin(1), _UNKNOWN).reshape(8, 6)


def _fuel(f: np.ndarray) -> int:
    return int(np.count_nonzero(f[78, 65:82] > int(f[78, 45]) + 5))


class _Leg(NamedTuple):
    stop: _Cell
    length: int
    key: int


@lru_cache(64)
def _paths(chart: bytes, here: _Cell) -> dict[_Cell, _Leg]:
    """An occupied cell interrupts the trip and requires a jump."""
    none = (-1, -1)
    routes: dict[_Cell, _Leg] = {}
    queue = [(0, here, none, -1)]
    while queue:
        d, spot, first, turn = heappop(queue)
        if spot in routes:
            continue
        key = direction(*_STEPS[turn]) if turn >= 0 else NOOP
        routes[spot] = _Leg(spot if first == none else first, d, key)
        x, y = spot
        if chart[6 * y + x] > _EMPTY:
            d += 20
            if first == none:
                first = spot
        for n, (u, v) in enumerate(_STEPS):
            a, b = there = x + u, y + v
            if (
                0 <= a < 6
                and 0 <= b < 8
                and chart[6 * b + a]
                and there not in routes
            ):
                heappush(queue, (d + 1, there, first, turn if turn >= 0 else n))
    return routes


class _Contact(NamedTuple):
    x: float
    y: float
    width: int
    height: int
    contrast: int
    flat: bool
    u: float = 0.0
    v: float = 0.0
    track: int = 0
    age: int = 0


def _contacts(f: np.ndarray, self_x: float) -> Iterator[_Contact]:
    pic = f[10:68]
    floor = np.median(pic, 1)
    land = np.median(floor[-20:]) > 0 and (floor[-20:] < 150).any()
    shade = pic.astype(int) - floor[:, None]
    for bright in [True, False] if land else [True]:
        mask = shade > 9 if bright else shade < -9
        mask[:, :5] = False
        for i, j, w, h in boxes(mask):
            if w > 21 or h > 17 or w + h < 4:
                continue
            x = (i + 0.5 * w) * 160 / 84
            y = (j + 10 + 0.5 * h) * 2.5
            # The thruster flickers several rows behind the hull.
            if 137 < y < 162 and abs(x - self_x) < 9:
                continue
            view = shade[j : j + h, i : i + w]
            if abs(view.sum()) < 90:
                continue
            flat = (
                w >= 4
                and h >= 4
                and (np.ptp(view[1:-1, 1:-1], axis=1) <= 3).all()
            )
            yield _Contact(
                x,
                y,
                w,
                h,
                int(view.max() if bright else view.min()),
                bool(flat),
            )


def _track(old: list[_Contact], seen: list[_Contact]) -> list[_Contact]:
    costs = []
    for i, p in enumerate(old):
        for j, q in enumerate(seen):
            u, v = q.x - p.x, q.y - p.y
            gap = (
                abs(u - p.u)
                + 0.6 * abs(v - p.v)
                + abs(p.width - q.width)
                + 0.025 * abs(p.contrast - q.contrast)
            )
            if gap < 13:
                costs.append((gap, i, j, (u, v)))
    pairs, lost, _ = associate(len(old), len(seen), costs)
    for i, j, (dx, dy) in pairs:
        a, b = old[i], seen[j]
        w = 0.4 if a.track else 0.0
        seen[j] = b._replace(
            u=w * a.u + (1 - w) * dx,
            v=w * a.v + (1 - w) * dy,
            track=a.track + 1,
            flat=b.flat or (a.flat and b.width > 4),
        )
    for i in lost:
        # Close contacts can merge with the tip of our ship.
        a = old[i]
        if a.age < 3 and a.track and a.v > 0:
            seen.append(a._replace(x=a.x + a.u, y=a.y + a.v, age=a.age + 1))
    return seen


@cache
def _hulls() -> _Print:
    # Banking both ways and flying level, on successive lines of the TV.
    hull = bitmap(
        (
            "080008000c001c001e003f003f807f80e400d800"
            "0800080018001c003c007e00fe00ff0037800d80"
            "080008001c001c003e003e007f00ff80e3c00000"
        ),
        (3, 10, 16),
    )
    pen = np.array([40, 69, 60, 64, 64, 96, 116, 143, 159, 159])
    stamp = np.pad(
        pen[None, :, None] * hull[:, :, :10], ((0, 0), (4, 1), (4, 3))
    )
    figures = np.concatenate((stamp, np.maximum(stamp, np.roll(stamp, -1, 2))))
    i, j, pic = print_tiles(figures, _COLUMNS - 8, np.full(len(_COLUMNS), 138))
    return (i, j, pic / np.linalg.norm(pic, axis=(2, 3), keepdims=True))


def _position(f: np.ndarray, guess: float) -> float:
    i, j, prints = _hulls()
    region = f[55:62]
    clear = np.maximum(0.0, region - np.median(region, axis=1, keepdims=True))
    spots = clear[i - 55, j]
    dot = (prints * spots[:, None]).sum((2, 3)).max(1)
    quality = dot / np.maximum(55.0, np.linalg.norm(spots, axis=(1, 2)))
    score = quality - 0.0009 * abs(_COLUMNS - guess)
    best = int(score.argmax())
    if quality[best] > 0.76:
        return float(_COLUMNS[best])
    return float(guess)


class Solaris(Atari):
    """Fly towards the closest person or plan a trip to another sector."""

    task = "Solaris-v5"

    def _reset(self) -> None:
        self._visits: Counter[_Site] = Counter()
        self._searched: set[_Site] = set()
        self._sky: np.ndarray | None = None
        self._via: _Site | None = None
        self._stop: _Cell | None = None
        self._kind = _EMPTY
        self._reading = self._jump = self._chart = -1000
        self._x, self._v = 77.0, 0.0
        self._fleet: list[_Contact] = []
        self._aim, self._seen = 77.0, 0

    def _pick(
        self,
        chart: np.ndarray,
        routes: dict[_Cell, _Leg],
        sector: int,
        low: bool,
    ) -> _Cell | None:
        offers: list[tuple[float, int, _Cell]] = []

        def price(goal: _Cell, value: float) -> None:
            if leg := routes.get(goal):
                visits = self._visits[sector, leg.stop]
                score = value / (1 + 0.5 * visits + 0.025 * leg.length)
                offers.append((score, -leg.length, leg.stop))

        for trip in _TRIPS:
            if trip[-1] not in self._searched:
                goal = dict(trip).get(sector)
                if goal is not None and goal in routes:
                    price(goal, 170)
                else:
                    for gate in _BACK.get(sector, ()):
                        price(gate, 130)
                break
        for spot in routes:
            x, y = spot
            kind = chart[y, x]
            if (kind == _RESCUE and (sector, spot) not in self._searched) or (
                kind == _FUEL and low
            ):
                price(spot, 280)
            elif kind >= 10:
                price(spot, 75)
            elif spot in _GATES:
                price(spot, 30)
            elif kind > _CURSOR:
                price(spot, 3)
        return max(offers)[2] if offers else None

    def _navigate(self, f: np.ndarray, chart: np.ndarray, t: int) -> int:
        if t - self._reading > 5:
            self._sky = self._stop = None
            self._chart = t
        self._reading = t
        i, j = np.nonzero(chart == _CURSOR)
        if i.size != 1 or t - self._chart < 6:
            return NOOP
        here = int(j[0]), int(i[0])
        if self._sky is None:
            self._sky = np.where(chart == _CURSOR, _EMPTY, chart)
            if self._via:
                self._visits[self._via] += 1
                if self._kind == _RESCUE:
                    self._searched.add(self._via)
                self._via = None
        else:
            # While the cursor blinks, remember the symbol underneath it.
            np.copyto(
                self._sky, chart, where=(chart != _CURSOR) & (chart != _UNKNOWN)
            )
        sky = self._sky
        routes = _paths(sky.astype(np.uint8).tobytes(), here)
        sector = int(f[38, 10])
        # On returning from a planet, the cursor hides its beacon.
        # A beacon that's still lit once uncovered needs another visit.
        self._searched.difference_update(
            (sector, (col, row)) for row, col in np.argwhere(chart == _RESCUE)
        )
        if self._stop:
            x, y = self._stop
            if (
                self._stop not in routes
                or routes[self._stop].stop != self._stop
                or (sky[y, x] == _EMPTY and self._stop not in _GATES)
            ):
                self._stop = None
        if self._stop is None:
            self._stop = self._pick(sky, routes, sector, _fuel(f) < 9)
        if self._stop is None:
            return NOOP
        if here != self._stop:
            return routes[self._stop].key
        self._via = sector, here
        x, y = here
        self._kind = int(sky[y, x])
        self._jump = t
        self._x, self._v = 77.0, 0.0
        self._fleet.clear()
        return FIRE

    def _fly(self, f: np.ndarray, t: int) -> int:
        surface = self._kind in (_RESCUE, _FUEL) and bool(
            np.median(f[49:67]) > 4
        )
        rescue = surface and self._kind == _RESCUE
        x = _position(f, min(118.0, max(44.0, self._x + self._v)))
        self._v = min(4.0, max(-4.0, 0.5 * (self._v + x - self._x)))
        self._x = x
        self._fleet = _track(self._fleet, list(_contacts(f, x)))
        shots = []
        turns = np.arange(-1, 2)
        risk = np.zeros(3)
        for p in self._fleet:
            if p.y > 159 or (rescue and p.y < 96):
                continue
            rock = p.contrast < 0 if surface else p.flat
            bolt = not surface and p.width <= 3 and p.height <= 3
            closing = not surface and p.y >= 108 and (not p.track or p.v > 0)
            if rock or bolt or closing:
                if p.y < 108 or (not rock and p.track and p.v < 0):
                    continue
                # Steer for clearance where this obstacle crosses our row.
                dt = min(8.0, max(0.0, (146 - p.y) / max(1.2, p.v)))
                a = p.x + p.u * dt
                if abs(a - x) >= 28 or (rescue and dt > 2):
                    continue
                later = x + self._v * (dt + 1) + turns * 0.4 * (dt + 0.5) ** 2
                later = later.clip(44.0, 118.0)
                reach = 15 if rock else 9 if bolt else 13
                risk += np.maximum(0, reach - abs(later - a)) / (1 + dt)
            elif p.y <= 150 and (not rescue or not p.track or p.v >= -1.8):
                flight = (
                    0.0
                    if surface
                    else 0.75 + max(0.0, (141 - p.y) / max(4.0, 14 + p.v))
                )
                at = p.x + p.u * flight
                shots.append((
                    p.y - (0.1 if rescue else 0.35) * abs(at - x),
                    at,
                ))
        if shots:
            self._aim, self._seen = max(shots)[1], t
        elif t - self._seen >= (24 if surface else 4):
            self._aim = 78.0

        gap = self._aim - (x + 4 * self._v)
        turn = int(gap > 2) - int(gap < -2)
        turn = int(turns[np.argmin(abs(turns - turn) + 9 * risk)])
        # Slow down so we have time to line up with a passenger.
        brake = not surface or rescue
        # Fly faster in these battles, where the enemies can otherwise
        # come at us one at a time until we're out of fuel.
        accelerate = self._kind in _FLEETS and np.max(risk) <= 0.5
        key = direction(turn, -1 if accelerate else int(brake))
        # At a filling station, firing can end the stop before we've refueled.
        docked = surface and not rescue and _fuel(f) <= 14
        return with_fire(key) if t % 3 and not docked else key

    def move(self, obs: np.ndarray, step: int) -> int:
        """Use the scanner to plan jumps and fly by sight between them."""
        if not step:
            return FIRE
        f = obs[-1]
        if (chart := _read(f)) is not None:
            return self._navigate(f, chart, step)
        if (self._jump < 0 and step < 200) or step - self._jump < 87:
            return NOOP
        return self._fly(f, step)
