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

"""Steer so a plane crosses the path of our shot."""

from functools import lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    FIRE,
    FOUR_WAY,
    NOOP,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._vision import (
    associate,
    boxes,
    coverage,
    print_tiles,
    roundings,
)

# Compass order, starting at twelve o'clock.
_NOZZLE = np.asarray([
    [79, 92],
    [85, 96],
    [86, 104],
    [85, 112],
    [79, 114],
    [74, 112],
    [73, 104],
    [73, 96],
])


_E, _S = np.sign(_NOZZLE - [79, 104]).T
_INK = {141: 98, 95: 0, 142: 68}


@lru_cache
def _photos() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shapes = np.unpackbits(
        np.frombuffer(
            bytes.fromhex(
                "10103838286c7cfefe5410387c10"
                "000001071b72fefe3cfccc4c0000"
                "000020b0f8feff3c783020000000"
                "0000206c7c3cfef2fa3f0f030000"
            ),
            np.uint8,
        )
    ).reshape(4, 14, 8)
    # Point the same plane south, then mirror the three easterly poses.
    shapes = np.concatenate((shapes, shapes[:1, ::-1], shapes[:0:-1, :, ::-1]))
    pairs = [
        (shapes[k], shapes[(k + turn) % 8])
        for k in range(8)
        for turn in (-1, 0, 1)
    ]
    # On a light background only the intersection of the two
    # silhouettes survives pooling. On a dark one, use their union.
    together = np.stack([
        op(a, b) for op in (np.maximum, np.minimum) for a, b in pairs
    ])
    padded = np.pad(together, ((0, 0), (2, 3), (4, 4)))
    v, u, light = print_tiles(padded, np.array([72]), np.array([96]))
    union, common = light.reshape(2, 24, -1)
    return ((v - 14) * 84 + u).ravel(), union, common


@lru_cache
def _cloud(scale: int, shade: int) -> np.ndarray:
    # The sky is drawn on four-by-two tiles. Pooling two frames
    # preserves that grid. A resized pixel straddles at most four
    # tiles, so there are at most sixteen possible intensities.
    a = coverage(np.arange(-1, 210, 2), 2, 210).max(0)[:, None]
    b = coverage(np.arange(0, 160, 4), 4, 160).max(0)
    weights = np.stack((a * b, a * (1 - b), (1 - a) * b, (1 - a) * (1 - b)))
    # Four observation rows span ten TV scanlines.
    # Twenty-one columns span forty TV pixels.
    choices = np.array(list(product((scale, shade), repeat=4)))
    stamps = weights[:, :4, :21].reshape(4, -1).T @ choices.T
    # Include either rounding at a tie.
    table = np.zeros((4 * 21, 256), bool)
    possible = roundings(stamps.reshape(-1, 1)).reshape(len(table), -1)
    table[np.arange(len(table))[:, None], possible] = True
    return table


_GRID = (np.arange(84) % 4)[:, None] * 21 + np.arange(84) % 21


class _Flight(NamedTuple):
    x: float
    y: float
    w: float
    h: float
    plane: bool
    u: float = 0
    v: float = 0
    known: bool = False
    missed: int = 0


def _track(
    previous: list[_Flight], now: list[_Flight], face: int
) -> list[_Flight]:
    east, south = 4 * _E[face], 4 * _S[face]
    offers = []
    for i, p in enumerate(previous):
        for j, q in enumerate(now):
            u, v = q.x - p.x + east, q.y - p.y + south
            error = (
                abs(u - p.u)
                + abs(v - p.v)
                + abs(q.w - p.w)
                + abs(q.h - p.h)
                + 5 * (p.plane != q.plane)
            )
            if error <= 26:
                offers.append((error, i, j, (u, v)))
    found, missing, _ = associate(len(previous), len(now), offers)
    for i, j, (u, v) in found:
        p = previous[i]
        gain = (0.65 if p.known else 1) / (1 + p.missed)
        now[j] = now[j]._replace(
            u=p.u + gain * (u - p.u), v=p.v + gain * (v - p.v), known=True
        )
    for i in missing:
        p = previous[i]
        if p.known and p.missed < 1:
            now.append(
                p._replace(
                    x=p.x + p.u - east, y=p.y + p.v - south, missed=p.missed + 1
                )
            )
    return now


# The plane gets a new heading and flies four pixels every
# eight TV frames. Try three turns, then fly our new heading.
_CAST = np.array(list(product((0, -1, 1), repeat=3))).T
_TIME = np.arange(1, 8)[:, None, None]
_PRESS = np.arange(4)
_FIRING = _TIME - (1 + _PRESS[:, None, None, None])
_BEFORE = _FIRING < 0
_DELAY = 0.12 * _TIME**1.6
_SEARCH = (np.arange(4)[:, None, None] + np.arange(3)[:, None]) % 4 == 0
_OFF_COURSE = ((_SEARCH != _CAST) / np.arange(1, 4)[:, None]).sum(1)


@lru_cache
def _routes(
    start: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    steer = (start + np.pad(_CAST, ((0, 4), (0, 0))).cumsum(0)) % 8
    dx, dy = _E[steer, None], _S[steer, None]
    x, y = 4 * dx.cumsum(0), 4 * dy.cumsum(0)

    # A shot keeps its direction on *screen*, even as we turn.
    # Try a fresh FIRE press on each of the next four turns.
    launch = steer[:4, None, :, None]
    cols = _NOZZLE[launch, 0] + 8 * _FIRING * _E[launch]
    rows = _NOZZLE[launch, 1] + 8 * _FIRING * _S[launch]
    return x, y, cols, rows


class TimePilot(Atari):
    """Pick a flight path and time a shot along it."""

    task = "TimePilot-v5"
    actions = (NOOP, FIRE, *FOUR_WAY, *map(with_fire, FOUR_WAY))

    def _reset(self) -> None:
        self._face = self._want = self._two_poses = self._search = 0
        self._last_sky: tuple[np.ndarray, np.ndarray] | None = None
        self._paint = self._clock = -1
        self._light = 0.0
        self._key = FIRE
        self._button = self._held = False
        self._ammo: tuple[float, float, int] | None = None
        self._left: list[_Flight] = []
        self._right: list[_Flight] = []

    def _shot(self, step: int) -> None:
        # A fresh press replaces the shot. Holding FIRE doesn't.
        fired = False
        if step % 2 == self._clock % 2:
            fired = self._button and not self._held
            self._held = self._button
        if fired:
            d = self._face
            x, y = _NOZZLE[d]
        elif self._ammo is not None:
            x, y, d = self._ammo
        else:
            return
        stride = 1.5 if fired else 4
        x, y = x + stride * _E[d], y + stride * _S[d]
        self._ammo = (x, y, d) if 4 <= x < 160 and 32 <= y < 174 else None

    def _look(self, f: np.ndarray, step: int) -> list[_Flight]:
        # The clouds repeat 80 pixels to the right. Read their two
        # colors where we can see both copies.
        sky = f[14:70]
        left, right = np.split(sky, 2, axis=1)
        clear = left == right
        counts = np.bincount(left[clear], minlength=256)
        bg = int(counts.argmax())
        counts[bg] = 0
        plain = _cloud(bg, int(counts.argmax()))[_GRID[14:70], sky]

        sites, wide, thin = _photos()
        twin = np.roll(sky, 42, axis=1)
        backing = twin.ravel()[sites]
        own = _INK.get(bg, 104)
        contrast = own - backing
        ink = contrast * np.where(contrast >= 0, wide, thin)
        diff = sky - twin
        error = (
            np.minimum(35, abs(diff.ravel()[sites] - ink)).sum(1).reshape(8, 3)
        )
        # Did both exposures show different headings? This also
        # tells us how well we'll be able to see enemy planes later.
        best = error.min()
        if best < 120 and error[:, 1].min() > best + 70:
            self._two_poses = min(3, self._two_poses + 1)
        # A turn from east to northeast has the same print as a turn
        # from northeast to east. Break ties with our last input.
        error[[self._face, self._want]] -= 15
        back = (self._face - self._want + 1) % 8
        if back < 3:
            error[self._want, back] -= 5
        pose = int(error.argmin())
        face = pose // 3

        # We scroll and get a new heading only every other decision.
        moved = face != self._face and error.flat[pose] < 125
        seen = clear & plain[:, :42]
        if self._last_sky is not None and bg == self._paint and not moved:
            old, valid = self._last_sky
            moved = np.count_nonzero((left - old > 8) & seen & valid) > 10
        self._face, self._paint = face, bg
        self._last_sky = left.copy(), seen
        if moved:
            self._clock = step % 2
        self._shot(step)

        if bg == 141:
            # Sometimes all that survives of a black fighter is the
            # cloud it obscures. Look for that shadow too.
            active = diff < -2
        else:
            active = (abs(diff) > 2) & ~plain
        visible = sites[wide[pose] > 0]
        rows, cols = divmod(visible, 84)
        active[rows, cols] = active[rows, (cols + 42) % 84] = False
        active[:, :5] = False
        fleet = []
        for i, j, w, h in boxes(active):
            if w > 12 or h > 12:
                continue
            x, y = (i + w / 2) * 160 / 84 - 0.5, (j + 14 + h / 2) * 2.5 - 0.5
            if w <= 2 and h <= 2:
                if self._ammo is not None:
                    a, b, d = self._ammo
                    if abs(x - a) + abs(y - b) <= 4:
                        self._ammo = x + 0.5 * _E[d], y - 0.5 + 0.5 * _S[d], d
                        continue
                # Our own muzzle flash or shot against plain sky.
                light = float(diff[j : j + h, i : i + w].sum())
                if abs(light - 0.42 * (own - bg)) <= 3:
                    continue
            fleet.append(_Flight(x, y, w * 0.94, h * 1.25, w + h >= 6))
        return fleet

    def _engage(self, fleet: list[_Flight], unseen: float) -> tuple[int, bool]:
        x, y, w, h, plane, u, v, _, _ = np.asarray(fleet).T
        dx, dy, cols, rows = _routes(self._face)
        left, top = x + u * _TIME - dx, y + v * _TIME - dy

        def hit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            # Distance from shot to target, allowing for its wingspan.
            miss = np.maximum(abs(a - left) - w, abs(b - top) - h)
            return plane / (1 + (np.maximum(0, miss) * 0.4) ** 2 + _DELAY)

        fired = hit(cols, rows)
        if self._ammo is not None:
            a, b, d = self._ammo
            flight = 8 * _TIME - 2.5
            flying = hit(a + flight * _E[d], b + flight * _S[d])
        else:
            flying = np.array(0.0)
        # A plane hit by the flying shot before we fire again still counts.
        shots = np.where(_BEFORE, flying, fired)
        aim = shots.max(1)
        first = aim.max(2)
        reward = first + 0.1 * (aim.sum(2) - first)

        # Leave room for our own plane, which stays at screen center.
        gap = np.maximum(abs(left - 80) - w, abs(top - 105) - h)
        close = np.maximum(0, 13 - gap[:4])
        danger = close.max((0, 2))
        loss = danger**2.5 - 25 * reward
        if unseen:
            off = _OFF_COURSE[self._search % 4]
            late = _PRESS[:, None] != -self._search % 3
            loss += unseen * 6 * (off + late)
        if self._held:
            loss[0] = np.inf
        press, path = np.unravel_index(loss.argmin(), loss.shape)
        return int(_CAST[0, path]), bool(press == 0)

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose a turn and which way we'll face when we fire."""
        now = self._look(obs[-1].astype(np.int16), step)
        # Pair sightings eight TV frames apart so there's exactly one scroll.
        fleet = _track(self._left, now, self._face)
        self._left, self._right = self._right, fleet
        if self._clock == step % 2:
            return self._key

        # When we see a plane in two poses, a black enemy can
        # disappear completely against the brighter background.
        # Search in a circle, shooting across our old course.
        dark = self._paint == 141 and self._two_poses >= 3
        unseen = 0.0
        if dark:
            pixels = np.count_nonzero(obs[-1, 14:70, 5:] < 61)
            self._light = 0.875 * self._light + 0.125 * pixels
            unseen = max(0.0, 1 - self._light / 3)
        else:
            self._light = 0.0
        if fleet:
            steer, self._button = self._engage(fleet, unseen)
        elif unseen:
            steer = int(self._search % 4 == 0)
            self._button = self._search % 3 == 0
        else:
            steer = int(step % 20 == 0)
            self._button = not self._held
        self._search = self._search + 1 if dark else 0

        self._want = (self._face + steer) % 8
        # A cardinal key one or two headings away makes the same turn.
        d = (self._want + (self._want % 2) * steer) % 8
        stick = direction(_E[d], _S[d]) if steer else NOOP
        self._key = with_fire(stick) if self._button else stick
        return self._key
