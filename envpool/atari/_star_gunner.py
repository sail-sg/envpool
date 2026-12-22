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

"""Fire into the closing rectangles where new aliens materialize."""

from collections.abc import Iterable
from functools import lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import FIRE, NOOP, Atari, direction, with_fire
from envpool.atari._vision import SpriteLocator, boxes


class _Ship(NamedTuple):
    x: int
    y: int
    heading: int
    dx: int = 0
    dy: int = 0


@lru_cache
def _exposure(heading: int, dx: int, dy: int) -> np.ndarray:
    # The observed silhouette includes the ship one game frame earlier.
    tile: np.ndarray = np.zeros((15, 16), np.uint8)
    shape = (np.arange(8) < np.array([1, 2, 4, 8])[:, None])[:, ::heading]
    tile[5:9, 3:11] = shape
    tile[5 - dy : 9 - dy, 3 - dx : 11 - dx] |= shape
    return tile * 128


@lru_cache
def _finder() -> tuple[SpriteLocator, list[tuple[int, int, int]]]:
    poses: list[tuple[int, int, int]] = list(
        product((-1, 1), (-1, 0, 1), (-2, 0, 2))
    )
    return SpriteLocator(np.stack([_exposure(*pose) for pose in poses])), poses


def _at_ship(image: np.ndarray, ship: _Ship) -> tuple[np.ndarray, np.ndarray]:
    x, y, face, dx, dy = ship
    # Also works at the screen edge, where dy can be just one row.
    finder, _ = _finder()
    rows, cols, ink = finder.project(_exposure(face, dx, dy), x - 3, y - 5)
    return image[rows, cols], ink.round().astype(np.int16)


class _Dot(NamedTuple):
    x: float
    y: float
    alien: bool
    vx: float = 0
    vy: float = 0
    tracked: bool = False
    unseen: bool = False


def _track(previous: list[_Dot], sky: list[_Dot]) -> list[_Dot]:
    # Bridge one missing exposure when a different alien was drawn.
    pairs = []
    for i, old in enumerate(previous):
        dt = old.unseen + 1
        for j, new in enumerate(sky):
            dx, dy = new.x - old.x, new.y - old.y
            # The aliens wrap over a wider range than our ship.
            if old.alien and abs(dx) > 104:
                dx += -125 if dx > 0 else 125
            error = (
                abs(dx - dt * old.vx)
                + abs(dy - dt * old.vy)
                + 2 * (new.alien != old.alien)
            )
            if error <= 16 + 2 * old.unseen:
                pairs.append((error, i, j, dx / dt, dy / dt))
    tracks: list[_Dot] = []
    matched: set[int] = set()
    seen: set[int] = set()

    for _, i, j, dx, dy in sorted(pairs):
        if i in matched or j in seen:
            continue
        old, new = previous[i], sky[j]
        blend = 0.55 if old.tracked else 1.0
        tracks.append(
            _Dot(
                new.x,
                new.y,
                new.alien or old.alien and abs(dy - 8) > 2,
                old.vx + (dx - old.vx) * blend,
                old.vy + (dy - old.vy) * blend,
                True,
            )
        )
        matched.add(i)
        seen.add(j)
    tracks.extend(new for j, new in enumerate(sky) if j not in seen)
    tracks.extend(
        old._replace(unseen=True)
        for i, old in enumerate(previous)
        if i not in matched and old.tracked and not old.unseen
    )
    return tracks


_Pos = tuple[float, float]
_Arrival = tuple[float, float, float]


def _arrivals(
    now: list[_Pos], before: list[_Pos], arrivals: list[_Arrival]
) -> list[_Arrival]:
    """Estimate where and when each rectangle will close."""
    pending = [(x, y, eta - 1) for x, y, eta in arrivals if eta >= 0.5]
    for (x, y), (left, row) in product(now, repeat=2):
        # One vertical edge stays put. The other wraps across a
        # 140-pixel span. Correct for the last frame of motion.
        gap = (x - left - 2) % 140
        if abs(row - y) > 4 or not 5 < gap < 69:
            continue
        for sign in (-1, 1):
            # All four corners move vertically at 8 pixels/decision.
            # If the top is offscreen, the bottom two suffice.
            edge = (row + y) / 2
            xs = [a for a, b in before if abs(b - edge + 8 * sign) < 3]
            closed = edge + sign * (gap + 1)
            if not 51 <= closed <= 184 or not any(abs(u - x) < 3 for u in xs):
                continue
            if not any(abs((u - left + 8 + 70) % 140 - 70) < 3 for u in xs):
                continue
            cy, due = closed + 4, gap / 8
            for i, (u, v, eta) in enumerate(pending):
                if abs(u - x) < 5 and abs(v - cy) < 9 and abs(eta - due) < 1.4:
                    pending[i] = ((x + u) / 2, (cy + v) / 2, (eta + due) / 2)
                    break
            else:
                pending.append((x, cy, due))
    return pending


# Try each pair of directions over the next eight game frames.
_MOVES = np.array([
    (0, 0),
    (0, -1),
    (0, 1),
    (1, 0),
    (-1, 0),
    (1, -1),
    (-1, -1),
    (1, 1),
    (-1, 1),
])
_TIME = np.arange(1, 9)[:, None, None] / 4
_FIRST = 4 * np.minimum(_TIME, 1)
_SECOND = 4 * _TIME - _FIRST


@lru_cache(maxsize=None)
def _across(start: int) -> np.ndarray:
    dx = _MOVES[:, 0]
    return (start - 8 + _FIRST * dx[:, None] + _SECOND * dx) % 120 + 12


@lru_cache(maxsize=None)
def _climb(start: int) -> np.ndarray:
    dy = 2 * _MOVES[:, 1]
    y = (start + _FIRST * dy[:, None]).clip(56, 182)
    return (y + _SECOND * dy).clip(56, 182) + 2


@lru_cache
def _face(heading: int) -> np.ndarray:
    keys = _MOVES[:, 0]
    first = np.where(keys, keys, heading)
    second = np.where(keys, keys, first[:, None])
    return np.stack((np.broadcast_to(first[:, None], second.shape), second))


class StarGunner(Atari):
    """Shoot both the flying aliens and the ones about to appear."""

    task = "StarGunner-v5"

    def _reset(self) -> None:
        """Wait for the ship to leave the launch shaft."""
        self._active = self._trigger = False
        self._ship = _Ship(70, 118, 1)
        self._missing = 0
        self._tracks: list[_Dot] = []
        self._corners: list[_Pos] = []
        self._incoming: list[_Arrival] = []

    def _sky(self, obs: np.ndarray) -> np.ndarray:
        """Keep enemy ink where it would merge with our ship's silhouette."""
        sky: np.ndarray = obs.astype(np.int16)
        view, ink = _at_ship(sky, self._ship)
        visible = np.minimum(view, ink).sum()
        if not self._missing and 4 * visible >= 3 * ink.sum():
            view -= ink
            return sky
        finder, poses = _finder()
        v, u, ids = finder(obs)
        x, y = u + 3, v + 5
        ok = np.flatnonzero((x >= 8) & (x < 128) & (y >= 56) & (y <= 182))
        if ok.size:
            nearest = abs(x[ok] - self._ship.x) + abs(y[ok] - self._ship.y)
            i = ok[nearest.argmin()]
            self._ship = _Ship(int(x[i]), int(y[i]), *poses[ids[i]])
            self._missing = 0
            view, ink = _at_ship(sky, self._ship)
            view -= ink
        elif 2 * visible < ink.sum():
            self._missing += 1
        return sky

    def _observe(self, sky: np.ndarray) -> None:
        flashes = []
        dots = []
        for left, t, w, h in boxes(sky[19:75] > 6):
            x, y = (left + w / 2) * 160 / 84, (19 + t + h / 2) * 2.5
            if h <= 3 and 4 <= w <= 9:
                flashes.append((x, y))
            if w > 12 or h > 14 or w >= 4 and h < 3:
                continue
            alien = h >= 4 or h >= 3 and w >= 3
            dots.append(_Dot(x, y, alien, vy=0 if alien else 8))
        self._tracks = _track(self._tracks, dots)
        self._incoming = _arrivals(flashes, self._corners, self._incoming)
        self._corners = flashes

    def _targets(self) -> Iterable[tuple[_Dot, float]]:
        for dot in self._tracks:
            yield dot, -2
        for x, y, eta in self._incoming:
            yield _Dot(x, y, True), eta

    def _intercept(self) -> tuple[int, int, bool]:
        """Value a shot after either move and keep clear along the whole path."""
        left, top, face, _, _ = self._ship
        x, y = left + 3.5, top + 2
        xs, ys = _across(left), _climb(top)
        px = xs[3::4]
        py: np.ndarray = ys[3::4] + 1
        risk = np.zeros((9, 9))
        outbound = np.full((2, 9, 9), 60.0)
        fire = False
        for p, eta in self._targets():
            # The detected center averages the last two frames.
            vx, vy = p.vx, p.vy
            u = p.x + (p.unseen + 0.125) * vx
            v = p.y + (p.unseen + 0.125) * vy

            if abs(v - y) < 35 and eta <= 2.25:
                dx = abs(xs - u - _TIME * vx)
                if p.alien and (u < 32 and vx <= 0 or u > 120 and vx >= 0):
                    dx = np.minimum(dx, abs(dx - 125))
                w, h = (8, 7) if p.alien else (5, 2.5)
                gap = np.maximum(dx - w, abs(ys - v - _TIME * vy) - h)
                close = np.where(_TIME >= eta - 0.125, 10 + _TIME / 2 - gap, 0)
                np.maximum(risk, close.max(0), out=risk)

            if not p.alien:
                continue
            delay = _TIME[3::4] + abs(v - py) / 8
            off = u + delay * vx - px
            side = np.sign(off)
            dist = abs(off)
            travel = np.maximum(
                0.25, (dist - 8) / np.maximum(1, 16 - side * vx)
            )
            intercept = v + (delay + travel) * vy
            turns = _face(face) * side < 0
            # Fight at a distance so there's room to dodge.
            cost = (
                abs(intercept - py) / 8
                + 0.4 * np.maximum(travel, eta - delay)
                + 2 * turns
                + np.maximum(0, 40 - dist) / 12
            )
            np.minimum(outbound, cost, out=outbound)

            # The laser leaves at our current height and heading,
            # even if we turn while pressing the trigger.
            reach = (u - x) * face
            if reach > 0:
                flight = max(0.25, (reach - 8) / max(2, 16 - face * vx))
                miss = abs(v + vy * flight - y - 1)
                if flight - 0.25 >= eta and miss <= 3 + 0.3 * abs(vy):
                    fire = True
        loss = risk**3 + outbound[0] + 0.7 * outbound[1]
        dx1, dy1 = _MOVES[loss.argmin() // 9]
        return int(dx1), int(dy1), fire

    def move(self, obs: np.ndarray, step: int) -> int:
        """Lead the target and release the trigger between shots."""
        f = obs[-1]
        if not self._active:
            if not f[15:19].any():
                return FIRE
            self._active = True
        self._observe(self._sky(f))
        if self._missing >= 5:
            self._trigger = False
            return FIRE if step % 2 == 0 else NOOP

        dx, dy, fire = self._intercept()
        self._trigger = fire and not self._trigger
        x, y, face, _, _ = self._ship
        top = max(56, min(182, y + 8 * dy))
        lift = top - max(56, min(182, y + 6 * dy))
        left = (x - 8 + 4 * dx) % 120 + 8
        # The old silhouette may be on the opposite side of the screen.
        shift = dx if 8 <= left - dx < 128 else 0
        self._ship = _Ship(left, top, dx or face, shift, lift)
        key = direction(dx, dy)
        return with_fire(key) if self._trigger else key
