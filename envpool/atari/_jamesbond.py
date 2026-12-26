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

"""James Bond 007. Jump the craters, land on the rig and fight underwater."""

from collections.abc import Iterable
from functools import cache
from itertools import product

import numpy as np

from envpool.atari._controller import FIRE, Atari, direction, with_fire
from envpool.atari._vision import SpriteLocator, bitmap, boxes, spans


def _photo(bits: str, colors: int | list[int], width: int = 8) -> np.ndarray:
    # Colors of the painted rows, top to bottom. -1 denotes a hole.
    ink = bitmap(bits, (-1, (width + 7) // 8 * 8))[:, :width]
    return np.where(ink, np.asarray(colors).reshape(-1, 1), -1)


def _exposures(
    poses: list[np.ndarray],
    background: int | np.ndarray,
    horizontal: tuple[int, ...],
    vertical: tuple[int, ...] = (0,),
    box: tuple[int, int] = (8, 8),
) -> Iterable[tuple[np.ndarray, int, int]]:
    """Pool two views, allowing the object to move and change pose."""
    h, w = box
    views = []
    for art in poses:
        y, x = art.shape
        view = np.full((20, 20), -1, np.int16)
        v, u = 10 - y // 2, 10 - x // 2
        view[v : v + y, u : u + x] = art
        views.append(view)
    r, c = 10 - h // 2, 10 - w // 2
    for a, dx, dy, b in product(views, horizontal, vertical, views):
        now = a[r : r + h, c : c + w]
        prev = b[r + dy : r + dy + h, c + dx : c + dx + w]
        yield (
            np.maximum(
                np.where(now < 0, background, now),
                np.where(prev < 0, background, prev),
            ),
            dx,
            dy,
        )


@cache
def _open_sea(sea: int) -> tuple[SpriteLocator, np.ndarray]:
    """Sub, rocket on the seabed, rocket in flight, bomb, shot, torpedo."""
    sky = 104 if sea == 60 else 74
    sub = [
        _photo(
            "0f000f003f00ff000ff00ffc3fff3fff0ffc0c00" + tail,
            [170, 0, 170, 170, 170, 170, 49, 170, 49, 172, 172],
            16,
        )
        for tail in ("0f00", "f000")
    ]
    if sea == 60:
        lit = _photo(
            "2020207050d8d8f8707020", [142] * 7 + [107] * 2 + [193] * 2, 5
        )
        base = [_photo("2020207050d8f8", 142, 5), lit[:8]]
    else:
        lit = _photo(
            "1818183c3c246666ffdb7e3c3c18",
            [
                192,
                142,
                130,
                142,
                142,
                168,
                168,
                168,
                142,
                168,
                142,
                172,
                90,
                172,
            ],
        )
        base = [lit[:11], lit[:12]]
    bomb, torpedo = [
        [
            _photo("60f0f0f060", [k, k, 0, k, k], 4),
            _photo("c0c0c0c0c0", [k, k, 0, k, k], 2),
        ]
        for k in (90, 172)
    ]
    shot = [_photo("80808080", 220, 1)]
    pages = {}
    labels = []
    for kind, (poses, where, horizontal, vertical) in enumerate((
        (sub, (sea,), (0, 1, 2), (0,)),
        (base, (sea,), (0, -1), (0, -1)),
        ([lit], (sea, sky), (0, -1), (0, -1)),
        (bomb, (sky,), (0, -1), (0, 2)),
        (shot, (sky, sea), (0, 1, -1, 2, -2), (0, 1, 2, -1)),
        (torpedo, (sea,), (-2, -1, 0, 1, 2), (0,)),
    )):
        for bg in where:
            for f, dx, dy in _exposures(poses, bg, horizontal, vertical):
                if (key := f.tobytes()) not in pages:
                    pages[key] = f
                    labels.append((kind, dx, dy))
    return SpriteLocator(np.stack(list(pages.values()))), np.array(labels)


_Echo = tuple[int, int, int, int]


def _echoes(f: np.ndarray, sea: int) -> list[set[_Echo]]:
    read, labels = _open_sea(sea)
    y, x, k = read(f)
    found: list[set[_Echo]] = [set() for _ in range(6)]
    for (j, dx, dy), u, v in zip(
        labels[k].tolist(), x.tolist(), y.tolist(), strict=True
    ):
        found[j].add((u + 4, v + 4, dx, dy))
    return found


def _landmark(
    poses: list[np.ndarray],
    backgrounds: tuple[int, ...],
    horizontal: tuple[int, ...],
    top: int,
    box: tuple[int, int],
) -> SpriteLocator:
    pages = [
        f
        for bg in backgrounds
        for f, _, _ in _exposures(poses, bg, horizontal, box=box)
    ]
    return SpriteLocator(np.unique(pages, axis=0), tops=np.array([top]))


@cache
def _satellite() -> SpriteLocator:
    tint = [149] * 3 + [132] * 2 + [115] * 2 + [95] * 2
    art = [
        _photo("6060f0f0f0f0f0f0f0", tint, 4),
        _photo("183c7e6aebebeb6a7e", tint),
    ]
    return _landmark(art, (74, 142, 111, 0), (0, 1, 2), 57, (9, 8))


@cache
def _tanker() -> SpriteLocator:
    ship = _photo(
        "5656ff55d5ffff7e7e", [142, 142, 68, 68, 172, 172, 68, 68, 68]
    ).repeat(2, 1)
    return _landmark([ship], (104,), (0, -1), 112, (9, 11))


@cache
def _capsule() -> SpriteLocator:
    pod = _photo(
        "10387ce6c2e67c381010", [147, 147, 124, 124, 98, 98, 98, 71, 71, 147]
    )
    return _landmark([pod], (60,), (-1, 0, 1), 137, (10, 6))


@cache
def _esprit(sea: int) -> tuple[SpriteLocator, SpriteLocator]:
    car = [_photo("1ca27f3a", 167)]
    cruising: list[np.ndarray] = []
    free: list[np.ndarray] = []
    for sky in sorted({0, 74, 104, 142, 170, 192, sea}):
        horizon = np.full((7, 1), sky)
        horizon[3:] = sea
        for where, pages in ((sky, free), (horizon, cruising)):
            pages.extend(
                f[:, :9]
                for f, _, _ in _exposures(
                    car, where, (-1, 0, 1), (-1, 0, 1), (7, 10)
                )
            )
    return (
        SpriteLocator(np.unique(cruising, axis=0), tops=np.array([118])),
        SpriteLocator(np.unique(free, axis=0)),
    )


def _fix(
    f: np.ndarray, sea: int, x: float, y: float
) -> tuple[float, float] | None:
    for read in _esprit(sea):
        rows, cols, _ = read(f)
        spot = (rows >= 90) & (rows <= 161) & (cols >= 4) & (cols <= 74)
        a, b = cols[spot] + 5, rows[spot] + 3
        if a.size:
            i = ((a - x) ** 2 + (b - y) ** 2).argmin()
            return float(a[i]), float(b[i])
    return None


# The Esprit moves right twice as fast as it moves left. A dive
# lasts about 28 decisions and a jump lasts 34. Compare paths taking
# the current arc to its end, with options for the next launch time.
_H = 32
_T = np.arange(1, _H + 1, dtype=np.float32)
_FIRST, _SECOND, _VERTICAL, _WAIT = np.array([
    (a, b, v, t)
    for a, b in product((0, 1, -1), repeat=2)
    for t in (0, 5, 11, 18)
    for v in ((0, -1, 1) if not t else (-1, 1))
]).T
_PHASES = np.r_[0:28, -33:0]


def _depth(t: np.ndarray, heading: int | np.ndarray) -> np.ndarray:
    peak = np.where(heading > 0, 14, 17)
    height = np.where(heading > 0, 21, -25) * (heading != 0)
    return 121 + height * np.maximum(0, 1 - (t / peak - 1) ** 2)


_Y = _depth(abs(_PHASES), _PHASES)
_V = _Y - _depth(abs(_PHASES) - 1, _PHASES)


@cache
def _drive(coast: bool) -> np.ndarray:
    start = np.arange(86)[:, None, None]

    # At the left of the coast the next visible position after 12 is 18.
    # Predict distance travelled continuously, then map back to the screen.
    lo, hi = (8, 72) if coast else (10, 78)
    if coast:
        start = start - 5 * (start >= 18)

    def travel(v: np.ndarray, t: np.ndarray) -> np.ndarray:
        return (v + (v > 0))[:, None] * t

    corner = np.clip(start + travel(_FIRST, np.minimum(_T, 9)), lo, hi)
    xs = np.clip(corner + travel(_SECOND, np.maximum(0, _T - 9)), lo, hi)
    if coast:
        xs += 5 * (xs >= 13)
    return xs.astype(np.float32)


@cache
def _dives() -> np.ndarray:
    ys = np.empty((len(_PHASES), len(_FIRST), _H), np.float32)
    for i in _PHASES.tolist():
        left = 28 - i if i > 0 else 34 + i if i < 0 else 0
        ys[i] = np.where(
            _T <= left,
            _depth(abs(i) + _T, i),
            _depth(_T - left - _WAIT[:, None], _VERTICAL[:, None]),
        )
    return ys


def _when(hits: np.ndarray) -> np.ndarray:
    """First contact along each path."""
    return np.where(hits, _T, _H + 1).min(1)


type _Array = float | np.ndarray


class _Paths:
    def __init__(self, x: float, phase: int, coast: bool = False) -> None:
        self.x = _drive(coast)[min(85, max(0, round(x)))]
        self.y = _dives()[phase]
        self.launch = _VERTICAL * (_WAIT == 0) * int(not phase)
        self.clearance = np.full_like(self.x, np.inf)

    def avoid(
        self, x: _Array, y: _Array, half_width: _Array, half_height: _Array
    ) -> None:
        gap = np.maximum(
            abs(self.x - x) - half_width, abs(self.y - y) - half_height
        )
        np.minimum(self.clearance, gap, out=self.clearance)

    def rate(
        self,
        cost: np.ndarray,
        *,
        goal: np.ndarray | None = None,
    ) -> int:
        free = _when(self.clearance < 0)
        points = (
            free.astype(float) * 1000
            + 5 * np.minimum(22, self.clearance.min(1))
            - cost
        )
        if goal is not None:
            when = _when(goal)
            points += (when < free) * (_H + 1 - when) * 50000
        return int(points.argmax())

    def move(self, k: int) -> tuple[int, int]:
        return int(_FIRST[k]), int(self.launch[k])


_CX = (np.arange(40) + 4) * 160 / 84
_CY = (np.arange(32) + 36) * 2.5


def _glint(f: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Find the car against the changing desert sky."""
    view = f[35:68]
    floor = np.sort(view[:, [47, 61, 78]], axis=1)[:, 1, None]
    # Its roof and tires fill roughly half this window.
    ink = np.clip(
        (view[:, 2:45].astype(np.float32) - floor)
        / np.maximum(15.0, 167.0 - floor),
        0,
        1,
    )
    both = ink[:-1] + ink[1:]
    window = both[:, :-3] + both[:, 1:-2] + both[:, 2:-1] + both[:, 3:]
    painted = abs(window - 4.3) + 0.25 * abs(both[:, :-3] - both[:, 3:])
    near = 0.035 * (_CX - x) ** 2 + 0.025 * (_CY[:, None] - y) ** 2
    i, j = divmod(
        int((painted + np.minimum(2.5, 0.44 * near)).argmin()), len(_CX)
    )
    return (float(_CX[j]), float(_CY[i])) if painted[i, j] < 1.6 else (x, y)


class _Esprit:
    """Follow the car through jumps, dives and flashes of light."""

    def __init__(self) -> None:
        self.x, self.y = 32.0, 121.0
        self.vy = 0.0
        self.drive = self.launch = self.phase = 0

    def see(self, f: np.ndarray, scene: int, first: bool) -> None:
        x = min(77.0, max(9.0, self.x + self.drive + (self.drive > 0)))
        y = self.y + self.vy
        sea = scene >= 1
        exact = _fix(f, {1: 64, 2: 41, 3: 60}[scene], x, y) if sea else None
        self.x, now = exact or _glint(f, x, y)
        if sea:
            if first:
                i = 0
            elif self.phase:
                i = self.phase + (1 if self.phase > 0 else -1)
            else:
                i = self.launch
            if i >= 28 or i <= -34:
                i = 0
            if abs(now - float(_Y[i])) >= 4:
                if abs(now - 121) < 3:
                    i = 0
                else:
                    speed = min(
                        3.0, max(-3.0, now - (121 if first else self.y))
                    )
                    i = int(_PHASES[(abs(now - _Y) + abs(speed - _V)).argmin()])
            self.phase = i
        self.vy = min(4.0, max(-4.0, 0.45 * self.vy + 0.55 * (now - self.y)))
        self.y = now

    def steer(self, v: tuple[int, int], shoot: bool) -> int:
        self.drive, self.launch = v
        if self.launch:
            self.vy = 3.0 * self.launch
        b = direction(*v)
        return with_fire(b) if shoot else b


def _charge_miss(
    x: _Array, y: _Array, target: _Array, depth: float, drift: float
) -> _Array:
    """Aim a depth charge. It moves two pixels right and four down."""
    flight = np.maximum(0, (depth - y) / 4)
    return abs(x + 9 + (2 - drift) * flight - target)


def _intercept(
    x: _Array, y: _Array, rocket_x: _Array, rocket_y: _Array
) -> tuple[_Array, _Array, _Array]:
    """Aim at a rising rocket. Our shot goes eight right and eight up."""
    flight = (rocket_x - x - 6) / 9
    height = y - 4 - 8 * flight
    return flight, height, np.abs(height - (rocket_y - 4 * flight))


class _Rockets:
    """Follow each rocket up, then follow the bomb it drops."""

    def __init__(self) -> None:
        self._rockets: list[tuple[int, int, bool, int]] = []
        self._bombs: set[tuple[int, int, int]] = set()

    def see(
        self, base: set[_Echo], jets: set[_Echo], bombs: set[_Echo]
    ) -> None:
        lit = {(x, y) for x, y, _, dy in jets if dy < 0}
        sites = {(x, y) for x, y, _, _ in jets} | {
            (x, y + 2) for x, y, _, _ in base
        }
        now = []
        for x, y, lift, age in self._rockets:
            x -= 1
            cost, u, v, rise = min(
                (
                    (abs(a - x) + abs(b - y + 4 * j), a, b, j)
                    for j in (True, False)
                    if j or not lift
                    for a, b in sites
                ),
                default=(100, x, y, lift),
            )
            if cost <= 4:
                now.append((u, v, rise, 0))
                sites = {
                    (a, b) for a, b in sites if abs(a - u) + abs(b - v) > 5
                }
            elif age < 6:
                if lift and y <= 69:
                    self._bombs.add((x, y, 0))
                else:
                    now.append((x, y - 4 * lift, lift, age + 1))
        # If several sightings could be the same new rocket, prefer
        # the one whose plume we actually saw moving up.
        for x, y in sorted(sites, key=lambda p: (p not in lit, p)):
            if all(abs(x - a) + abs(y - b) > 5 for a, b, _, _ in now):
                rise = y < 130 or any(
                    abs(x - a) + abs(y - b) <= 2 for a, b in lit
                )
                now.append((x, y, rise, 0))
        self._rockets = now
        fresh = {(x, y, 0) for x, y, _, _ in bombs}
        falling = fresh.copy()
        for x, y, age in self._bombs:
            x -= 1
            y = min(119, y + 4)
            linger = 14 if y == 119 else 6
            if age < linger and all(
                abs(x - a) + abs(y - b) > 4 for a, b, _ in fresh
            ):
                falling.add((x, y, age + 1))
        self._bombs = falling

    def in_range(self, car: _Esprit) -> bool:
        for x, y, _, _ in self._rockets:
            flight, _, miss = _intercept(car.x, car.y, x, y)
            if flight >= 0 and miss < 8:
                return True
        return False

    def mark(self, path: _Paths, poison: bool) -> None:
        for x, y, rising, _ in self._rockets:
            depth: _Array = y
            if rising:
                up = y - 4 * _T
                if poison:
                    # Allow time to reload and look for two chances
                    # to hit before the rocket vents.
                    flight, height, miss = _intercept(
                        path.x, path.y, x - _T, up
                    )
                    window = (
                        (_T >= 3) & (flight >= 0) & (miss < 6) & (height > 73)
                    )
                    second = window & (window.cumsum(axis=1) > 1)
                    hit = np.min(np.where(second, _T + flight, np.inf), axis=1)
                    up = np.where(_T >= hit[:, None], np.inf, up)

                    air = np.maximum(abs(up - 69) - 10, path.y - 124)
                    np.minimum(path.clearance, air, out=path.clearance)
                depth = np.where(up >= 69, up, np.minimum(119, 138 - up))
            path.avoid(x - _T, depth, 9, 9)
        for x, y, _ in self._bombs:
            path.avoid(x - _T, np.minimum(119, y + 4 * _T), 7, 7)


class _Submarine:
    def __init__(self) -> None:
        self.x, self.t = -500, -500
        self._torpedo: tuple[float, int] | None = None

    def see(
        self, t: int, subs: set[_Echo], torps: set[_Echo], shots: set[_Echo]
    ) -> set[_Echo]:
        if subs:
            x = max(a for a, _, _, _ in subs)
            if x < 48 and abs(x - self.x) > 18:
                self._torpedo = None
            self.x, self.t = x, t
        else:
            self.x += 3
        fired = {
            p
            for p in shots
            if p[1] >= 125 and t - self.t <= 4 and -42 <= p[0] - self.x <= 0
        }
        horizontal = [x for x, y, _, _ in torps if abs(y - 126) <= 3]
        if horizontal:
            self._torpedo = (min(horizontal), t)
        elif fired:
            # It rises four pixels for every eight to the left.
            # When it levels off it travels five pixels per decision.
            x, y = min(p[:2] for p in fired)
            self._torpedo = (x - 3 * max(0, y - 126) * 0.25 - 6, t)
        return shots - fired

    def mark(self, path: _Paths, t: int, moon: bool) -> None:
        out = t - self.t > 4 or self.x > 166
        active = False
        hull = 4.0 if out else float(self.x)
        if self._torpedo is not None:
            u, seen = self._torpedo
            age = t - seen
            if age <= 6:
                path.avoid(u - 5 * (age + _T), 126, 7, 7)
            if seen >= self.t - 4:
                active = True
                # Estimate when the next sub could enter on our left.
                if out:
                    hull -= 3 * max(0, 7 + (u - 8) * 0.2 - age)
        bow = hull + 3 * _T
        path.avoid(bow, 142 if moon else 139, 11, 6 if moon else 9)
        if not active:
            fires = (bow - path.x >= 60) & (bow < 158)
            opens = _when(fires)[:, None]
            flight = _T - opens - 3
            x = hull + 3 * opens - 32 - flight * 5
            path.avoid(np.where(flight >= 0, x, -500), 126, 7, 7)


class _Bullet:
    def __init__(self) -> None:
        self.x = self.y = self.vx = self.vy = 0.0
        self.seen = -500

    def see(self, spots: set[_Echo], t: int) -> None:
        if not spots:
            return
        x, y, u, v = max(spots, key=lambda p: (abs(p[2]) + p[3], p))
        a, b = float(u * 4), float(v * 4)
        n = t - self.seen
        if (
            0 < n <= 2
            and abs(a * n + self.x - x) + abs(b * n + self.y - y) <= 10
        ):
            a, b = (x - self.x) / n, (y - self.y) / n
        self.x, self.y, self.vx, self.vy, self.seen = x, y, a, b, t

    def mark(self, path: _Paths, t: int) -> None:
        if t - self.seen <= 11:
            dt = t - self.seen + _T
            path.avoid(self.x + dt * self.vx, self.y + dt * self.vy, 6, 6)


class _Satellite:
    def __init__(self) -> None:
        self.x: float | None = None
        self.t = 0

    def fire(self, f: np.ndarray, car: _Esprit, t: int, pulse: bool) -> bool:
        if (xs := _satellite()(f)[1]).size:
            self.x, self.t = float(xs.mean() + 4), t
        if self.x is None:
            return pulse
        age = t - self.t
        if age < 4:
            # Our shot travels right just a little faster than the
            # satellite. Allow for its height and the muzzle offset.
            dt = (car.y - 62) / 8
            lead = self.x + 7 * age - car.x - dt - 5
            if lead <= 15:
                return -4 <= lead <= 5
        # Have a shot ready when the next one passes.
        return pulse and (age + (self.x - 8) / 7) % 64 < 55

    def opportunity(self, path: _Paths, t: int) -> np.ndarray:
        assert self.x is not None
        # Missiles and satellites both move right. Give us enough
        # time to get a shot up to altitude before it leaves the TV.
        elapsed = t - self.t + _T
        laps = np.floor((elapsed + (self.x - 8) / 7) / 64)
        sat = self.x + 7 * (elapsed - 64 * laps)
        travel = (path.y - 62) / 8
        lead = sat - path.x - 5 - travel
        chance = (abs(lead - 3) <= 4) & (sat >= 8) & (sat + 7 * travel <= 158)
        return 3 * (_H + 1 - _when(chance))


class _Rescue:
    def __init__(self) -> None:
        self.target = -500.0
        self.ship = -500.0
        self.buoy = self.drift = 0.0
        self.seen = -500

    def ports(
        self, f: np.ndarray, t: int, path: _Paths, cost: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        # A tanker patrols at the surface. Drop charges on the
        # laboratory below it, then pick up Anya's green capsule.
        self.ship = max(
            (float(x + 5) for x in _tanker()(f)[1]), default=self.ship - 2.5
        )
        path.avoid(self.ship - 2.5 * _T, 107, 13, 16)
        if (spots := _capsule()(f)[1]).size:
            v = float(spots.mean() + 3)
            if (interval := t - self.seen) <= 3:
                self.drift = 0.5 * (
                    self.drift + min(1.0, max(-1.0, (v - self.buoy) / interval))
                )
            self.buoy, self.seen = v, t
        if (age := t - self.seen) <= 12:
            dx = path.x - self.buoy - (age + _T) * self.drift
            dy = path.y - 142
            return 6 * np.hypot(dx[:, 16], dy[:, 16]), (abs(dx) < 5) & (
                abs(dy) < 4
            )
        # Two bright decks at the bottom of the screen.
        self.target -= 1
        for start, end in spans(f[64, 5:] >= 110).tolist():
            if 10 <= end - start <= 15:
                self.target = (start + end + 10) * 80 / 84
                break
        if self.target >= 8:
            miss = _charge_miss(path.x, path.y, self.target - _T, 164, -1)
            cost = cost - 6 * np.maximum(0, 10 - miss).sum(1)
        return cost, None


class _Water:
    def __init__(self, moon: bool) -> None:
        self.moon = moon
        self.rockets = _Rockets()
        self.sub = _Submarine()
        self.bullet = _Bullet()
        self.satellite = _Satellite()
        self.rescue = _Rescue()

    def act(self, f: np.ndarray, t: int, pulse: bool, car: _Esprit) -> int:
        moon = self.moon
        paths = _Paths(car.x, car.phase)
        subs, base, jets, bombs, shots, torps = _echoes(f, 41 if moon else 60)
        self.rockets.see(base, jets, bombs)
        self.bullet.see(self.sub.see(t, subs, torps, shots), t)
        self.rockets.mark(paths, moon)
        self.bullet.mark(paths, t)
        self.sub.mark(paths, t, moon)
        # In Moonraker, we can get past one missile only to surface in
        # the next one's exhaust. Compare depths later in the dive.
        at = 29 if moon else 24
        cost = abs(paths.x[:, 16] - (40 if moon else 48)) + 3 * abs(
            paths.y[:, at] - (141 if moon else 136)
        )
        if moon:
            pulse = self.satellite.fire(f, car, t, pulse)
            if self.satellite.x is not None:
                cost -= self.satellite.opportunity(paths, t)
            goal = None
        else:
            age = t - self.sub.t
            if age <= 3:
                miss = _charge_miss(
                    paths.x, paths.y, self.sub.x + 3 * _T, 146, 3
                )
                cost -= 3 * np.maximum(0, 8 - miss).sum(1)
            cost, goal = self.rescue.ports(f, t, paths, cost)
            # Keep firing as we approach the lab or capsule. Elsewhere
            # wait until a sub or rocket is in range.
            pulse = pulse and (
                self.rescue.target >= 8
                or t - self.rescue.seen <= 14
                or (
                    age <= 4
                    and _charge_miss(car.x, car.y, self.sub.x, 146, 3) <= 8
                )
                or self.rockets.in_range(car)
            )
        k = paths.rate(cost, goal=goal)
        return car.steer(paths.move(k), bool(pulse))


_TURNS = np.array([1, 0, -1])
_LOOKAHEAD = np.arange(0.5, 5.5, 0.5)


class _Coast:
    """Dodge the blasts. Once the rig is in sight, set up a landing."""

    def __init__(self) -> None:
        self._pad = -500.0
        self._last = -500
        self._specks: list[tuple[float, float]] = []
        self._seen = -500
        self._shots = np.empty((0, 4))

    def _deck(self, f: np.ndarray) -> None:
        self._pad -= 1
        roof = f[43:45, 5:].astype(np.int16)
        marks = abs(roof - np.median(roof, axis=1, keepdims=True)) >= 5
        for a, b in spans(marks.all(0)).tolist():
            if 7 <= b - a <= 11:
                self._pad = (a + b + 10) * 80 / 84 + 7
                break

    def _lasers(self, f: np.ndarray, t: int) -> None:
        # The sky changes brightness as we shoot diamonds.
        sky = f[19:55]
        bg = np.median(sky[:, [15, 38, 57, 69, 77]], axis=1, keepdims=True)
        bright = sky[:, 5:] >= bg + np.maximum(6, 0.083 * (220 - bg))
        before = self._specks
        self._specks = [
            ((i + 5 + w / 2) * 160 / 84, (j + 19 + h / 2) * 2.5 + 1)
            for i, j, w, h in boxes(bright)
            if w <= 3 and 2 <= h <= 4
        ]
        if not before:
            return
        # Match tiny streaks by their speed. Include our own shots
        # and stationary features so they don't look like falling lasers.
        velocities = ((0, 4), (0, 8), (-4, 8), (4, 8), (8, -8), (0, 0))
        shots = []
        for x, y in self._specks:
            cost, u, v = min(
                (abs(a + u - x) + abs(b + v - y), u, v)
                for a, b in before
                for u, v in velocities
            )
            if cost <= 2.6 and v > 0:
                shots.append((x, y, u, v))
        if shots:
            self._shots = np.array(shots)
            self._seen = t

    def _rig(self, f: np.ndarray, t: int, car: _Esprit) -> tuple[int, int]:
        self._deck(f)
        plan = _Paths(car.x, car.phase, coast=True)
        # A white crest forms where a bomb hits the water. There are
        # narrower, dimmer targets underneath it. Both drift to the left.
        for top, bottom, depth, rx, ry in (
            (50, 54, 128, 20, 12),
            (54, 59, 139, 5, 9),
        ):
            deep = top == 54
            strip = f[top:bottom, 5:]
            bright = strip >= 66
            if deep:
                bright &= strip <= 78
            waves: list[tuple[float, float]] = []
            for a, b in spans(np.any(bright, axis=0)).tolist():
                lo, hi = (a + 5) * 160 / 84, (b + 5) * 160 / 84
                if (
                    abs(depth - car.y) < 10
                    and lo >= car.x - 6
                    and hi <= car.x + 6
                ):
                    continue
                if waves and lo - waves[-1][1] <= (3 if deep else 6):
                    lo = waves.pop()[0]
                waves.append((lo, hi))
            for lo, hi in waves:
                if lo <= 135 and hi - lo >= (3 if deep else 9):
                    plan.avoid((lo + hi) / 2 - _T, depth, rx, ry)

        age = t - self._seen
        if age <= 6:
            dt = age + _T
            for x, y, u, v in self._shots:
                plan.avoid(x + u * dt, y + v * dt, 7, 7)
                if not u and v == 4:
                    # The splash lasts about 120 TV frames. It starts
                    # to the right of the bomb as it reaches the water.
                    delay = dt - (121 - y) / v
                    splash = np.where(
                        (delay >= -1) & (delay <= 26), x + 10 - delay, -500
                    )
                    plan.avoid(splash, 128, 20, 12)
        want = 32.0
        goal = None
        if self._pad >= 4:
            # Touch the right end of the deck on the way down.
            deck = self._pad - 2 - _T
            descending = np.diff(plan.y, axis=1, prepend=_Y[car.phase]) > 0
            goal = (abs(plan.x - deck) <= 2) & (plan.y <= 101) & descending
            plan.avoid(deck - 7, 114, 7, 14)
            want = min(77.0, max(want, self._pad - 66))
        cost = abs(plan.x[:, 16] - want) + 3 * abs(plan.y[:, 16] - 121)
        return plan.move(plan.rate(cost, goal=goal))

    def _beach(self, f: np.ndarray, t: int, car: _Esprit) -> tuple[int, int]:
        x, y = car.x, car.y
        elapsed = t - self._last
        ready = elapsed >= 31 or (y >= 119 and elapsed > 24)
        sand = f[57].astype(np.int16)
        jump = ready and any(
            end > 6
            and end - start >= 2
            and end * 160 / 84 >= x
            and start * 160 / 84 < x + 47
            for start, end in spans(
                abs(sand - np.median(sand[4:])) > 8
            ).tolist()
        )
        if jump:
            self._last = t
        dx = 1 if t - self._last < 27 else int(x < 13) - int(x > 15)
        dy = -int(jump)
        if (age := t - self._seen) <= 3:
            a, b, u, v = self._shots.T[..., None]
            dt = _LOOKAHEAD
            drop = 2.8 * dy if ready else car.vy
            ride = np.minimum(121, y + drop * dt)
            # Compare trajectories for right, straight and left.
            speed = (_TURNS + (_TURNS > 0))[:, None, None]
            lanes = (x + dt * speed).clip(10, 77)
            across = abs(a + (age + dt) * u - lanes)
            above = abs(b + (age + dt) * v - ride)
            gap = np.maximum(across, above) + 0.2 * dt
            cost = np.maximum(0, 8 - gap.min((1, 2)))
            i = np.lexsort((abs(_TURNS - dx), cost))[0]
            dx = int(_TURNS[i])
        return dx, dy

    def act(
        self, f: np.ndarray, t: int, pulse: bool, car: _Esprit, wet: bool
    ) -> int:
        self._lasers(f, t)
        turn = self._rig(f, t, car) if wet else self._beach(f, t, car)
        # Save our fire for the surface and underwater targets. This
        # still lights up the sky in time to see the deck.
        return car.steer(turn, pulse and (not wet or car.y >= 118))


class Jamesbond(Atari):
    """Cross the desert, land on the oil rig and finish both sea missions."""

    task = "Jamesbond-v5"

    def _reset(self) -> None:
        self._car = _Esprit()
        self._coast = _Coast()
        self._water: _Water | None = None
        self._scene = -1
        self._arrival = 0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Recognize the mission by the color of the sea."""
        f = obs[-1]
        terrain = np.bincount(f[60, 5:])
        ink = int(terrain.argmax())
        # The sea goes black for the rating and title screens. Press
        # the trigger to start the next game.
        if self._scene == 3 and not ink:
            return FIRE
        entered = False
        if ink and terrain[ink] >= 36:
            scene = {64: 1, 41: 2, 60: 3}.get(ink, 0)
            if scene != self._scene:
                self._water = _Water(scene == 2) if scene >= 2 else None
                if scene <= 1:
                    self._coast = _Coast()
                self._scene, self._arrival = scene, step if scene else 0
                entered = True
        self._car.see(f, self._scene, entered)
        pulse = (step - self._arrival) % 2 == 0
        if self._water:
            return self._water.act(f, step, pulse, self._car)
        return self._coast.act(f, step, pulse, self._car, self._scene == 1)
