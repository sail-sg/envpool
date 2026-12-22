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

"""Drill through both layers of the mother ship's armor."""

from functools import lru_cache
from itertools import product

import numpy as np

from envpool.atari._controller import DF, DOWN, HORIZONTAL, LF, RF
from envpool.atari._turret import _NOW, Laser, Mount, Turret
from envpool.atari._vision import coverage, print_tiles


@lru_cache
def _wings() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge = np.arange(74, 142)
    outline = np.arange(20) >= np.repeat([16, 12, 8, 4, 0], 3)[:, None]
    pix, samples = [], []
    for x, wing in ((56, outline), (84, outline[:, ::-1])):
        v, u, light = print_tiles(
            157 * wing[None], np.full_like(edge, x), edge - 15
        )
        pix.append((v * 84 + u).reshape(len(edge), -1))
        samples.append(light.reshape(len(edge), -1))
    return edge, np.hstack(pix), np.hstack(samples)


@lru_cache
def _layers(edge: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Sample inside each column of armor. Red bricks are three
    # rows tall. Each blue plate starts four rows tall and takes two hits.
    y = np.arange((2 * edge + 4) // 5, 2 * (edge + 25) // 5)
    x = np.ceil(np.arange(40, 120, 4) * 84 / 160).astype(int)
    plates, bricks = np.array(list(product(range(3), range(8)))).T
    a = np.stack([coverage(np.asarray(edge), n, 210) for n in range(0, 5, 2)])
    b = np.stack([
        coverage(np.asarray(edge + 4), n, 210) for n in range(0, 22, 3)
    ])
    paint = 85 * a[plates] + 68 * b[bricks]
    return x[:, None] + 84 * y, paint[:, y], plates, bricks


def _armor(f: np.ndarray) -> tuple[int, np.ndarray, np.ndarray] | None:
    if ((f[20:64, 37] == 157) & (f[20:64, 46] == 157)).sum() < 2:
        return None
    ends, pix, stamps = _wings()
    costs = abs(f.ravel()[pix] - stamps).mean(1)
    i = int(costs.argmin())
    if costs[i] > 12:
        return None
    edge = int(ends[i])
    cells, coats, plates, bricks = _layers(edge)
    match = abs(f.ravel()[cells][:, None, :] - coats).sum(2).argmin(1)
    return edge, plates[match], bricks[match]


_STATIONS = np.arange(20)
# In the two central columns, aim toward the pilot.
_SIGHT = 41.5 + 4 * _STATIONS + (_STATIONS == 9) - (_STATIONS == 10)
_CROSSING = np.ceil(abs(_SIGHT[:, None] - _SIGHT) / 4).astype(int)
_ROTATION = 16 * (_STATIONS - _STATIONS[:, None])


def _flight(y: int | np.ndarray) -> np.ndarray:
    # TV frames from pressing FIRE to hitting row y.
    return np.asarray(2 + (175 - y) // 6)


def _reload(flight: np.ndarray) -> np.ndarray:
    # Release the trigger and wait until the previous shot lands.
    return np.maximum(2, (flight + 5) // 4)


def _breach(
    x: int,
    edge: int,
    plates: np.ndarray,
    bricks: np.ndarray,
    phase: int,
    reload: int,
    frozen: int,
) -> tuple[float, int]:
    """Plan the pilot shot through a particular moving plate."""
    # Each row follows one plate. Each column is a place we can
    # shoot it. Price a visit to drill, hit it once and move on.
    travel = np.ceil(np.maximum(0, abs(_SIGHT - x) - 2.5) / 4).astype(int)
    start = np.maximum(reload, travel + frozen * (travel > 0))
    cost = _reload(_flight(edge + 4 + 3 * np.arange(1, 8)))
    drill = np.r_[0, cost.cumsum()][bricks]

    at = np.zeros((20, 20), int)
    gun = np.broadcast_to(_STATIONS, at.shape)
    when = at
    flight = _flight(edge + 3)
    for strength in (2, 1, 0):
        # If a plate is already damaged, we can skip a visit.
        earlier = (plates > strength)[:, None]
        step = np.maximum(_CROSSING, _reload(flight))
        leg = step + drill * (_CROSSING > 0)
        routes = at[:, :, None] + leg
        via = routes.argmin(1)
        at = np.where(earlier, routes.min(1), start + drill)

        # Allow two TV frames on either side of a rotation
        # for uncertainty about which plate we'll hit.
        flight = _flight(edge + max(1, 2 * strength - 1))
        late = (phase + 4 * at + flight - _ROTATION - 2) % 320
        at += np.where(late < 12, 0, (323 - late) // 4)
        gun = np.where(earlier, gun[_STATIONS[:, None], via], _STATIONS)
        when = np.where(
            earlier,
            when[_STATIONS[:, None], via],
            np.where(bricks > 0, start, at),
        )

    price = at + 0.01 * travel[gun]
    plate, k = divmod(int(price[:, 9:11].argmin()), 2)
    return float(_SIGHT[gun[plate, k + 9]]), int(when[plate, k + 9])


class _Hull:
    def __init__(self, tick: int):
        self.spin = tick - 2
        self.prev: np.ndarray | None = None
        self.hit: tuple[int, int, bool, int] | None = None
        self.seen = tick
        self.ready = tick

    def _turns(self, a: int, b: int) -> int:
        return (b - self.spin) // 16 - (a - self.spin) // 16

    def read(
        self,
        tick: int,
        image: tuple[int, np.ndarray, np.ndarray],
        x: int,
        frozen: int,
    ) -> tuple[float, int]:
        """Account for the shot that's on its way."""
        edge, plates, bricks = image
        if self.prev is not None and tick == self.seen + 4:
            moved = np.count_nonzero(np.roll(self.prev, 1) != plates)
            if moved <= 1 and moved < np.count_nonzero(self.prev != plates):
                self.spin = tick - 2
        self.seen = tick
        self.prev = plates.copy()
        if self.hit is not None:
            t, k, red, health = self.hit
            if tick < t + 3:
                if red:
                    bricks[k] = min(bricks[k], health)
                else:
                    i = (k + self._turns(t, tick)) % 20
                    plates[i] = min(plates[i], health)
        delay = max(0, (self.ready - tick + 3) // 4)
        return _breach(
            x, edge, plates, bricks, (tick - self.spin) % 16, delay, frozen
        )

    def shoot(
        self, tick: int, x: int, image: tuple[int, np.ndarray, np.ndarray]
    ) -> None:
        edge, plates, bricks = image
        k = (x - 40) // 4
        n = int(bricks[k])
        t = tick + int(_flight(edge + (4 + 3 * n if n else 2)))
        before = n or int(plates[(k - self._turns(tick, t)) % 20])
        self.hit = t, k, bool(n), max(0, before - 1)
        self.ready = t + 2


class Phoenix(Turret):
    """Shoot the pilot while the hole we made in the ring passes by."""

    task = "Phoenix-v5"
    actions = (*HORIZONTAL, DOWN, RF, LF, DF)
    gun = Mount(
        173,
        148,
        ((2, "20a8f8a87070f8a8a888"), (3, "1092d65438387cd69282")),
        15,
        140,
        1,
    )
    laser = Laser(170, 6, 181, 6, lag=0)
    field = slice(9, 73), slice(None)
    alternate = True
    margin = 8
    lead = 7
    defer = 20
    approach = 0.001

    def _reset(self) -> None:
        super()._reset()
        self._step = 0
        self._end = 0
        self._raised = False
        self._expires = 0
        self._charged = 0
        self._boss: _Hull | None = None
        self._order: tuple[float, int] | None = None

    def _locate(self, sky: np.ndarray) -> int | None:
        if self._raised:
            x0 = (self._x - 8) * 84 // 160
            x1 = ((self._x + 10) * 84 + 159) // 160
            if np.any(sky[68:73, x0:x1] > 190):
                # The shield protects the gun but immobilizes it.
                sky[67:75, x0:x1] = 0
                return self._x
            self._raised = False
            self._end = self._step
            self._charged = self._end + 64
        return super()._locate(sky)

    def _aim(
        self, muzzle: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, float | np.ndarray]:
        if self._order is None:
            return super()._aim(muzzle, targets)
        x, deadline = self._order
        price = 4 * abs(muzzle - x) + 3 * np.maximum(
            0, deadline - _NOW[:, :, None]
        )
        return price + 0.5 * _NOW[:, :, None], 500

    def move(self, obs: np.ndarray, step: int) -> int:
        """Cross behind the shield if a dive cuts off our escape."""
        self._step = step
        tick = 4 * step
        self._order = None
        sample = _armor(obs[-1])
        # On this wave our shot is drawn in the color of the red armor.
        self._shade = self.laser.gray if sample is None else 68
        if not self._scene(obs[-1], sample is not None):
            return self._press(0, True)

        boss = self._boss
        if sample is not None:
            if boss is None or boss.seen < tick - 24:
                boss = self._boss = _Hull(tick)
            frozen = max(0, self._expires - step) if self._raised else 0
            self._order = boss.read(tick, sample, self._x, frozen)

        side, pull, risk = self._plan()
        cover = step >= self._charged and risk > 125
        if cover:
            self._raised = True
            self._expires = step + 17 + (self._end - step - 1) % 16
            self._charged = self._expires + 64
        if self._raised:
            side, pull = 0, not self._fire
        if self._order is not None and boss is not None and sample is not None:
            spot, due = self._order
            col = self._x + side
            pull = (
                not self._fire
                and due == 0
                and (col - 40) // 4 == (spot - 40) // 4
            )
            if pull:
                boss.shoot(tick, col, sample)

        return self._press(side, pull, cover)
