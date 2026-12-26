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

"""Bite through the shield and intercept a flying Qotile with the cannon."""

from functools import cache

import numpy as np

from envpool.atari._controller import FIRE, Atari, direction, with_fire
from envpool.atari._vision import (
    SpriteLocator,
    bitmap,
    boxes,
    playfield_residual,
    print_tiles,
    spans,
    window_reduce,
)


def _gap[T: (float, np.ndarray)](rows: T) -> T:
    return (rows + 86) % 172 - 86


# Each wingbeat moves the Yar on one axis. Straight flight
# alternates a four-pixel move with a stationary exposure.
_PRINTS = (
    (0, -1, "241824247e5adb3c 2499a5e71818183c"),
    (0, 1, "3cdb5a7e24241824 3c181818e7a59924"),
    (1, 0, "1c1099e6e699101c 407099e6e6997040"),
    (-1, 0, "3808996767990838 020e996767990e02"),
    (1, -1, "04ec372234ffe160 040cb7e234fce86c"),
    (-1, -1, "2037ec442cff8706 2030ed472c3f1736"),
    (1, 1, "60e1ff342237ec04 6ce8fc34e2b70c04"),
    (-1, 1, "0687ff2c44ec3720 36173f2c47ed3020"),
)


@cache
def _wings() -> SpriteLocator:
    photos = []
    for u, v, pics in _PRINTS:
        rate = 2 if u and v else 4
        a, b = np.pad(
            bitmap(pics, (2, 8, 8)).repeat(2, 1), ((0, 0), (4, 4), (4, 4))
        )
        states = [a, b, a | b]
        states.append(
            a | np.roll(b, (0 if u else -v * rate, -u * rate), (0, 1))
        )
        if u and v:
            states.append(b | np.roll(a, -v * rate, axis=0))
        photos.extend(states)
    return SpriteLocator(153 * np.stack(photos), tops=np.arange(1, 180, 2))


# Photographed from the score cards.
FIVE_TO_NINE = 153 * bitmap(
    "fe8280fe0686fe f88880fe8686fe fe020206060606 "
    "7c4444fe8282fe fe8282fe060606",
    (-1, 7, 8),
)


@cache
def _tens() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return print_tiles(FIVE_TO_NINE, np.array([63]), np.array([48]))


def _at_rest(f: np.ndarray, expected: float) -> float | None:
    """Look for the solid vertical back of the Q."""
    # In the DQN picture this column also picks up 5% background.
    edge, sky = f[:, -2:].astype(float).T
    solid = (edge - 0.05 * sky) / 0.95
    visible = abs(edge - sky) >= 2
    sightings = []
    for top, end in spans(abs(np.diff(solid)) <= 1.15):
        if end - top < 4:
            continue
        ink = np.flatnonzero(visible[top : end + 1])
        if ink.size and ink[-1] - ink[0] < 10:
            row = 1.25 * (2 * top + 2 + ink[0] + ink[-1])
            sightings.append((len(ink), -abs(row - expected), float(row)))
    return max(sightings)[-1] if sightings else None


def _through_wall(
    f: np.ndarray, x: float, y: float
) -> tuple[float, float, float]:
    # Each brick has four equal columns. Look for finer detail,
    # ignoring our own wingbeats. Require it in two vertically
    # separated windows so a lone dart doesn't look like the swirl.
    detail = abs(playfield_residual(f[:78]))
    right: np.ndarray = np.zeros((78, 42), np.float32)
    right[:, :38] = detail[:, 46:]
    right[
        max(0, int((y - 12) / 2.5)) : int((y + 13) / 2.5),
        max(0, int((x - 10) * 84 / 160) - 46) : max(
            0, int((x + 11) * 84 / 160) - 45
        ),
    ] = 0.0
    span = window_reduce(right, 1, 6, np.add)
    half = window_reduce(span, 3, 1, np.add)
    top, base = half[:-4], half[4:]
    total = top + base + span[3:-3]
    vote = np.minimum(top, base) + 0.2 * total
    i, j = divmod(int(vote.argmax()), vote.shape[1])
    u = max(0, i - 1)
    v = max(0, j - 1)
    tile = right[u : i + 8, v : j + 8]
    mass = max(1.0, float(tile.sum()))
    a = (
        (46 + v + 0.5 + tile.sum(0) @ np.arange(tile.shape[1]) / mass)
        * 160
        / 84
    )
    b = (u + 0.5 + tile.sum(1) @ np.arange(tile.shape[0]) / mass) * 2.5
    return a, b, vote[i, j]


# Observed flight directions, in native pixels per decision.
_VY = (10 / 3) * np.arange(-4, 5)
_VX = abs(_VY) - 40 / 3


class _Flights:
    """Straight flight, a turn, and a tap followed by a stop."""

    def __init__(self, when: np.ndarray) -> None:
        self.t = when
        self.dt = np.diff(when, prepend=0.0)
        directions = np.mgrid[-1:2, -1:2].reshape(2, -1).T.tolist()
        times = tuple(k for k in (1, 2, 4) if k < when[-1])
        moves = [
            (a, b, k)
            for a in directions
            for b in directions
            for k in ((1,) if a == b else times)
        ]
        first, last, switch = map(np.asarray, zip(*moves, strict=True))
        self.first = first
        before = np.minimum(when, switch[:, None])
        hit, drop = self._travel(first, before)
        land, fall = self._travel(last, when - before)
        self._before, self._after, self._vertical = hit, land, drop + fall

    @staticmethod
    def _travel(move: np.ndarray, duration: np.ndarray) -> np.ndarray:
        # A diagonal wingbeat alternates horizontal and vertical moves.
        pace = np.where(np.all(move != 0, 1), 4, 8)
        return (move.T * pace)[:, :, None] * duration

    def positions(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        turn = (x + self._before).clip(3.0, 156.0)
        return (turn + self._after).clip(3.0, 156.0), 15.0 + (
            y - 15.0 + self._vertical
        ) % 172


_APPROACH = _Flights(np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]))
_DUEL = _Flights(np.arange(0.5, 14.0, 1.0))


class YarsRevenge(Atari):
    """Earn extra lives by killing the Qotile in flight."""

    task = "YarsRevenge-v5"

    def _reset(self) -> None:
        self._fast = False
        self._life()

    def _life(self) -> None:
        self._x, self._y = 8.0, 110.0
        self._row = 90.0
        self._bite = 177.0
        self._charged = self._seen = -100
        self._sent, self._beam = -100.0, 0.0
        self._step = (0, 0)
        self._out = self._back = False
        self._dart: tuple[float, float, int] | None = None
        self._swirl: tuple[float, float, float, float, int] | None = None
        self._onset = (0.0, 0.0, -100)

    def _vision(self, f: np.ndarray, t: int) -> None:
        self._band = np.count_nonzero(f[6:76, 27:42]) >= 90
        self._speed = 2.0 if self._fast else 2.0 / 3.0
        i, j, _ = _wings()(f)
        if len(i):
            cost = abs(_gap(i + 12 - self._y)) + 0.6 * abs(j + 8 - self._x)
            k = np.argmin(cost)
            self._x, self._y = float(j[k] + 8), float(i[k] + 12)
        sky = f > 0
        if self._band:
            sky[:, 27:42] = False
        dots = []
        for x, y, w, h in boxes(sky):
            if x <= 1 and 2 <= h <= 5 and w <= 7:
                # Before we fire, the charge indicator follows our altitude.
                self._y = 2.5 * (y + h / 2) + 1
                self._charged = t
            if 3 <= w <= 4 and h <= 2 and x >= 4:
                pic = f[y : y + h, x : x + w]
                cols = pic.sum(0, dtype=float)
                light = cols.sum()
                peak = cols.max()
                # Four TV columns project to 2.1 columns here. This
                # distinguishes the dart from a piece of our own wing.
                if abs(light - 2.1 * peak) <= 2.6:
                    a = 2 + (x + 1 - cols[0] / peak) * 160 / 84
                    b = 2.5 * (y + (np.arange(h) + 0.5) @ pic.sum(1) / light)
                    dots.append((float(round(a)), float(round(b))))
        self._pursuer(dots, t)
        self._qotile(f, t)

        if self._fast and self._x > 98:
            # In later rooms the bottom of the wall can be missing. Use its
            # shade to pick a bite near our route across the screen edge.
            wall = f[:, 67:]
            counts = np.bincount(wall.ravel(), minlength=256)
            ink = 1 + counts[1:].argmax()
            if counts[ink] >= 10:
                solid = (wall == ink).sum(1) >= 2
                rows = 1 + np.flatnonzero(solid[1:-1] & solid[:-2])
                if rows.size:
                    heights = 2.5 * rows
                    self._bite = float(heights[np.argmin(abs(heights - 177))])

    def _pursuer(self, dots: list[tuple[float, float]], t: int) -> None:
        if self._dart is None:
            if dots:
                self._dart = (*dots[0], t)
            return
        x, y, last = self._dart
        x += self._speed * float(np.sign(self._x + 1 - x))
        y += 2 * self._speed * float(np.sign(self._y - y))
        if dots:
            error, a, b = min((abs(x - a) + abs(y - b), a, b) for a, b in dots)
            if error < 4 + 0.3 * (t - last) or t - last > 3:
                self._dart = a, b, t
                return
        self._dart = (x, y, last) if t - last < 120 else None

    def _qotile(self, f: np.ndarray, t: int) -> None:
        if (height := _at_rest(f, self._row)) is not None:
            self._row = height
            self._seen = t
        if self._swirl:
            x, y, u, v, last = self._swirl
            if x + u * (t - last) < -8 or t - last >= 48:
                self._swirl = None
        if self._swirl is None and self._seen == t:
            return
        a, b, detail = _through_wall(f, self._x, self._y)
        if detail < 65:
            return
        if a >= 153:
            self._row, self._seen, self._swirl = b, t, None
        elif self._swirl is None:
            elapsed = min(9, t - self._seen)
            if (
                a >= 154.0 - 15.0 * elapsed
                and abs(b - self._row) < 11.0 + 8 * elapsed
            ):
                # It aims at us when it takes off. Once airborne
                # it can't turn; refine that estimate as we see it.
                dy = self._y - b
                k = round(4 * dy / max(1.0, 154.0 - self._x + abs(dy)))
                i = min(8, max(0, k + 4))
                self._swirl = a, b, _VX[i], _VY[i], t
                self._onset = a, b, t
        else:
            x, y, u, v, last = self._swirl
            if (
                abs(a - x - u * (t - last)) <= 16
                and abs(b - y - v * (t - last)) <= 17
                and a <= x + 2
            ):
                x, y, when = self._onset
                error = np.hypot(
                    x + _VX * (t - when) - a, y + _VY * (t - when) - b
                )
                i = error.argmin()
                self._swirl = a, b, _VX[i], _VY[i], t

    def _course(self, charged: bool) -> tuple[int, int]:
        if charged:
            # Stage just outside the band so we can release the cannon.
            if self._fast and self._x > 79:
                return -1, int(not self._back)
            return self._steer(43.0 - self._x), self._steer(
                _gap(self._row - self._y)
            )
        if self._fast:
            up = _gap(177.0 - self._y)
            if abs(up) <= 4:
                self._out = True
            if not self._out:
                return 1, -1
            if self._x >= 98:
                up = _gap(self._bite - self._y)
            return 1, self._steer(up)
        return 1, self._steer(_gap(self._row - self._y)) if self._x > 151 else 0

    @staticmethod
    def _steer(gap: float | np.ndarray) -> int:
        return int(gap > 4) - int(gap < -4)

    def _travel(
        self, paths: _Flights
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y = paths.positions(self._x, self._y)
        cost = np.zeros_like(x)
        if self._dart is None:
            return x, y, cost
        a: float | np.ndarray
        b: float | np.ndarray
        a, b = self._dart[:2]
        # The dart follows the Yar, even when we cross the seam.
        # It can't cross it and has to take the long way round.
        for i, d in enumerate(self._speed * paths.dt):
            a = np.maximum(a - d, np.minimum(a + d, x[:, i] + 2))
            b = np.maximum(b - 2 * d, np.minimum(b + 2 * d, y[:, i]))
            space = np.maximum(abs(x[:, i] - a) - 7.0, abs(y[:, i] - b) - 9.0)
            cost[:, i] = np.maximum(0.0, 5.0 - space)
        if self._band:
            cost *= (x < 52) | (x > 78)
        return x, y, cost

    def _approach(self, u: int, v: int, charged: bool) -> tuple[int, int]:
        if self._dart is None:
            return u, v
        a, b, _ = self._dart
        if abs(a - self._x) > 52 or abs(_gap(b - self._y)) > 70:
            return u, v
        routes = _APPROACH
        x, y, risk = self._travel(routes)
        cost = 3.0 * np.max(risk / (1.0 + routes.t), 1)
        cost += abs(routes.first - (u, v)).sum(1) + 0.07 * abs(
            routes.first - self._step
        ).sum(1)
        if charged:
            cost += 0.15 * np.maximum(0.0, abs(x[:, -1] - 64) - 8)
        else:
            ahead = min(156.0, max(3.0, self._x + 24 * u))
            cost += 0.025 * np.hypot(
                x[:, -2] - ahead, _gap(y[:, -2] - self._y - 24 * v)
            )
        du, dv = routes.first[cost.argmin()].tolist()
        return du, dv

    def _duel(self, t: int, ready: bool) -> tuple[int, int, bool]:
        paths = _DUEL
        x, y, risk = self._travel(paths)
        if self._sent > self._charged:
            beam = 6.0 + 8.0 * (paths.t + t - self._sent - 0.5)
            risk += self._burn(x - beam, y - self._beam)
        if self._swirl is not None:
            sx, sy, u, v, last = self._swirl
            since = paths.t + t - last + 0.375
            a, b = sx + since * u, sy + since * v
            gap = np.maximum(abs(x - a) - 8.0, abs(y - b) - 11.0)
            risk += np.maximum(0.0, 4.0 - gap)
        # Compare just dodging with releasing the charge on the way.
        turn = -0.01 * abs(paths.first - self._step).sum(1)
        discount = 1.0 + 0.1 * paths.t
        cost = np.maximum.accumulate(risk / discount, axis=1)
        close = (
            abs(x[:, -1] - 64.0) if ready else np.maximum(0.0, 124.0 - x[:, -1])
        )
        free = turn - cost[:, -1] - 0.003 * close
        best = int(free.argmax())
        fire = False
        if ready and self._swirl is not None:
            travel = (a - 6.0) / (8.0 - u)
            # Our beam flies horizontally from the left edge, no
            # matter which side of the band we launch from.
            miss = abs(y - 1.0 - b - v * travel)
            clear = (travel >= 0) & (travel < 14.0) & (miss < 8.0)
            if self._band:
                clear &= (x <= 45) | (x >= 85)
            lane, release = np.nonzero(clear)
            if len(lane):
                hit = paths.t[release] + travel[release]
                end = np.minimum(
                    np.searchsorted(paths.t, hit), paths.t.size - 1
                )
                elapsed = paths.t - paths.t[release, None]
                beam = 6.0 + 8.0 * elapsed
                dy = y[lane] - y[lane, release, None]
                cross = self._burn(x[lane] - beam, dy) / discount
                live = (elapsed >= 0) & (paths.t < hit[:, None])
                hazard = cost[lane, end] + np.max(cross * live, 1)
                aim = 1.0 - miss[lane, release] / 8.0
                chance = aim + turn[lane] - hazard - 0.03 * paths.t[release]
                i = chance.argmax()
                if chance[i] > free[best]:
                    best = int(lane[i])
                    fire = release[i] == 0
                    if fire:
                        self._sent, self._beam = (
                            t + 0.1,
                            float(y[best, 0] - 1.0),
                        )
        du, dv = paths.first[best].tolist()
        return du, dv, bool(fire)

    @staticmethod
    def _burn(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, 3.0 - np.maximum(abs(dx) - 7.0, abs(dy) - 10.0))

    def move(self, obs: np.ndarray, step: int) -> int:
        """Keep an eye on the seeking dart while flying to or from the wall."""
        f = obs[-1]
        card = (
            not f[:, :15].any()
            and not f[:, 65:].any()
            and f[18:64, 25:57].any()
        )
        if card:
            i, j, prints = _tens()
            if (
                np.min(abs(f[i, j] - prints).sum((2, 3))) <= 4
                or f[20:22, 29:32].max() > 40
            ):
                self._fast = True
        if (
            not step
            or card
            or not f[:, 42:].any()
            or np.count_nonzero(f) > f.size / 2
        ):
            self._life()
            return FIRE
        self._vision(f, step)
        charge = step <= self._charged + 3
        shot = self._sent > max(self._charged, step - 10)
        if self._swirl is not None or shot:
            u, v, fire = self._duel(step, step <= self._charged + 1)
        else:
            u, v = self._course(charge)
            u, v = self._approach(u, v, charge)
            fire = False
        self._step = u, v
        stride = 4 if u and v else 8
        self._x = min(156.0, max(3.0, self._x + u * stride))
        if charge and self._y + v * stride >= 187:
            self._back = True
        self._y = 15.0 + (self._y + v * stride - 15.0) % 172
        key = direction(u, v)
        return with_fire(key) if fire else key
