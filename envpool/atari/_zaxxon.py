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

"""Slip through the fortress walls and shoot the tanks to refuel."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import Atari, direction, with_fire
from envpool.atari._vision import SpriteLocator, associate, bitmap, boxes, spans

_ROW = np.arange(25, 190, 2.5) + 1.25
_COL = (np.arange(84) + 0.5) * 160 / 84
_FIELD = abs(_COL - 80) < 10 + 0.42 * _ROW[:, None]
_DECKS = np.array([69, 60, 110, 0, 74])


@lru_cache
def _wings() -> SpriteLocator:
    # Banking left and right, climbing, diving and flying level.
    # Each pixel in these photographs covers a 2×2 square on the TV.
    vertical = (-2, 0, 2)
    poses: list[np.ndarray] = []
    for ink, dx, climb in (
        ("0b0e1c38681c", (0, -1), vertical),
        ("68381c0e0b1c", (0, 1), vertical),
        ("08081c3e7f08", (0,), (-2, 0)),
        ("0808087f081c", (0,), (2, 0)),
        ("081c7f081c", (0,), (0,)),
    ):
        tile = bitmap(ink, (-1, 8))[:, 1:].repeat(2, 0).repeat(2, 1)
        shape = np.zeros((16, 16), np.uint8)
        shape[2 : 2 + len(tile), 1:15] = tile
        poses.extend(
            shape | np.roll(shape, (-v, -u), (0, 1)) for u in dx for v in climb
        )
    prints = np.concatenate([np.where(poses, 148, c) for c in _DECKS])
    return SpriteLocator(prints.astype(np.uint8), tops=np.arange(97, 180))


def _position(
    f: np.ndarray, expected: float, start: bool, space: bool
) -> tuple[float, float]:
    height = 61 if space else int(np.argmax(f[49:76, 5] >= 51)) + 49
    y = height * 2.5 - 7
    row, col, _ = _wings()(f)
    found = col[abs(row + 7 - y) <= 4] + 8
    if found.size:
        return float(found[abs(found - expected).argmin()]), y

    # Through explosions we may only see part of the nose and wings
    # at the altitude shown by the gauge.
    stripe = f[height - 5 : height - 2].astype(float)
    luma = np.minimum(stripe, 296 - stripe)
    base = np.minimum(135, f[height - 6 : height + 1].min(0))
    wing = np.convolve((luma[2] - base).clip(0), np.ones(7), "same")
    nose = (luma[:2] - 135).clip(0).sum(0)
    x = float(
        _COL[(0.2 * wing + 2 * nose - 0.28 * abs(_COL - expected)).argmax()]
    )
    station = 2 * round(x / 2)
    if start:
        return station, y
    if abs(x - expected) > 6:
        expected += min(2.0, max(-2.0, station - expected))
    return expected, y


@lru_cache
def _helmet() -> SpriteLocator:
    # Use the slot in the bright visor as a landmark for its arm.
    face = np.full((9, 14), 60, np.uint8)
    face[1:, 1:13] = 148
    face[3:5, 5:9] = 60
    return SpriteLocator(face[None], tops=np.arange(20, 130))


@lru_cache
def _bullets() -> SpriteLocator:
    poses: list[np.ndarray] = []
    for c in _DECKS:
        for u in (-1, 0, 1):
            for v in (0, 8):
                streak = np.full((22, 9), c, np.uint8)
                streak[3:11, 4 - u] = 167
                streak[3 + v : 11 + v, 4] = 167
                poses.append(streak)
    return SpriteLocator(np.stack(poses))


class _Contact(NamedTuple):
    x: float
    y: float
    half: float
    shadow: float
    tone: int
    may_fly: bool
    drift: float = 0.0
    bullet: bool = False
    lost: int = 0

    @property
    def speed(self) -> float:
        return 8.0 if self.bullet else 2.5


def _contacts(f: np.ndarray, own: float, height: float) -> list[_Contact]:
    photos = f[10:76]
    votes = (photos == _DECKS[:, None, None]) & _FIELD
    bg = _DECKS[votes.sum(2).argmax(0), None]
    difference = photos.astype(int) - bg
    own_ship = (abs(_COL - own) <= 8) & (abs(_ROW[:, None] - height) <= 7)
    traffic = (difference >= 9) & _FIELD & ~own_ship
    traffic[traffic.sum(1) > 25] = False  # Edges of platforms.

    found = []
    for x, y, w, h in boxes(traffic):
        if not (3 <= w <= 12 and h <= 21 and h + w >= 5):
            continue
        tone = int(photos[y : y + h, x : x + w].max())
        if tone == 110 and bg[y, 0] == 0 and w > 5:
            continue
        # Short bright objects may be airborne. Look for a shadow
        # before estimating their altitude.
        air = 122 <= tone <= 151 and h <= 1.8 * w
        depth = y + h
        if air:
            shade = np.flatnonzero(
                (difference[depth : depth + 30, x : x + w] < -14).any(1)
            )
            if shade.size:
                breaks = np.flatnonzero(np.diff(shade) > 2)
                depth += 1 + int(shade[breaks[0] if breaks.size else -1])
        found.append(
            _Contact(
                (x + w / 2) * 160 / 84,
                25 + (y + h / 2) * 2.5,
                0.95 * w,
                25 + 2.5 * depth,
                tone,
                air,
            )
        )

    a, b, i = _bullets()(f)
    points = set(zip(b + 4, a + 7 + 8 * (i % 2), strict=True))
    found.extend(
        _Contact(x, y, 0.5, y, 167, True, (x - 75) / 35, True)
        for x, y in sorted(points)
        if 30 <= x <= 130 and 30 <= y <= 185
    )
    return found


def _track(old: list[_Contact], seen: list[_Contact]) -> list[_Contact]:
    matches = []
    for i, p in enumerate(old):
        for j, q in enumerate(seen):
            if p.bullet == q.bullet:
                v = q.x - p.x
                error = (
                    abs(v - p.drift)
                    + abs(q.y - p.y - p.speed)
                    + 0.1 * abs(q.tone - p.tone)
                )
                if error < 8:
                    matches.append((error, i, j, v))
    linked, missed, _ = associate(len(old), len(seen), matches)
    for i, j, dx in linked:
        fade, limit = (0.35, 1.8) if old[i].bullet else (0.75, 1.0)
        drift = fade * old[i].drift + (1 - fade) * dx
        seen[j] = seen[j]._replace(drift=max(-limit, min(limit, drift)))
    for i in missed:
        p = old[i]
        if p.lost < 2:
            seen.append(
                p._replace(
                    x=p.x + p.drift,
                    y=p.y + p.speed,
                    shadow=p.shadow + p.speed,
                    lost=p.lost + 1,
                )
            )
    return seen


class _Wall(NamedTuple):
    top: float
    bottom: float
    x: float
    height: float
    room: float
    wired: bool = False


def _door(f: np.ndarray, x: float, old: _Wall | None) -> _Wall | None:
    if old:
        old = old._replace(top=old.top + 3.5, bottom=old.bottom + 3.5)
        if old.bottom > 188:
            old = None
    stone = f == 110
    rows = np.zeros(84, dtype=bool)
    rows[10:76] = stone[10:76, 8:76].sum(1) >= 10
    rows[11:75] |= rows[10:74] & rows[12:76]
    for horizon, base in reversed(spans(rows)):
        top, bottom = 2.5 * horizon, 2.5 * base
        if (
            base - horizon < 3
            or bottom >= 188
            or (old and bottom < old.bottom - 14)
        ):
            continue
        same = old if old and abs(bottom - old.bottom) < 20 else None
        # A nearby wall will outgrow the picture. Stick to the
        # last clear reading of its notch.
        if same and same.bottom >= 151:
            return same
        wire = spans((f[horizon - 4 : horizon] == 133).sum(0) >= 2)
        edge = np.flatnonzero(stone[horizon:base].any(0))
        a, b = edge[0], edge[-1] + 1
        wired = bool(len(wire) >= 3 and wire[-1][1] - wire[0][0] > 20)
        if wired:
            a, b = min(a, wire[0][0]), max(b, wire[-1][1])

        # The wire overhead rules out simply flying over the wall.
        # Compare the half-widths of all visible openings in it.
        openers = ~stone[horizon : horizon + 2, a:b].any(0)
        best = None
        rank = np.inf
        for left, right in spans(openers):
            lane = 160 * (a + 0.5 * (left + right)) / 84
            clear = min(122.0, max(38.0, lane))
            room = 80 * (right - left) / 84 - abs(clear - lane)
            cost = (
                abs(clear - x)
                + abs(clear - (same.x if same else x))
                - min(18.0, room)
            )
            if room < 4 or cost >= rank:
                continue
            level = 116.0
            if wired:
                mid = a + (left + right) // 2
                sill = np.flatnonzero(stone[horizon:base, mid])
                gap = 2.5 * sill[0] if sill.size else bottom - top
                level = min(178.0, max(116.0, 174.0 - bottom + top + 0.5 * gap))
            best = _Wall(top, bottom, clear, level, room, wired)
            rank = cost
        if best or same:
            return best or same
        if not wired:
            return _Wall(top, bottom, x, 116.0, 40.0)
    return old


def _aim(x: float, time: float) -> float:
    # Our shots converge toward x=74. Where must we launch from?
    return 74 + (x - 74) / (1 - time / 16)


def _mark(x: float, fleet: list[_Contact]) -> tuple[float, float]:
    foes = [p for p in fleet if not p.bullet and p.shadow < 158 and not p.lost]
    if not foes:
        return 80.0, 174.0
    first = max(
        foes, key=lambda p: p.shadow - 0.6 * abs(x - p.x) - 15 * p.may_fly
    )
    height = (
        180 - min(64, max(0.0, first.shadow - first.y))
        if first.may_fly
        else 174.0
    )
    meet = max(2.0, (182 - first.shadow) / 2.5)
    cross = first.x + first.drift * meet
    delay = 2 + 0.5 * abs(x - first.x)
    flight = max(0.0, (height - 7 - first.y - 2.5 * delay) / 18.5)
    impact = first.x + first.drift * (delay + flight)
    return cross + 0.5 * (_aim(impact, flight) - cross), height


def _risk(
    p: _Contact,
    time: np.ndarray,
    path: np.ndarray,
    level: float | np.ndarray,
    *,
    in_space: bool = False,
) -> np.ndarray:
    speed, flak, margin, discount = (
        (3.2, 9, 5, 0.1) if in_space else (2.75, 12, 8, 0.2)
    )
    a = abs(path - p.x - p.drift * time) - p.half - 7
    b = abs(level - p.y - (p.speed if p.bullet else speed) * time) - (
        flak if p.bullet else 12
    )
    close = np.maximum(0, margin - np.maximum(a, b))
    return (close**2 / (1 + discount * time)).max(0)


def _space(x: float, fleet: list[_Contact]) -> int:
    lanes = np.r_[x, np.arange(40, 121, 4)]
    aim = np.full(lanes.shape, 240.0)
    risk = np.zeros_like(lanes)
    t = np.arange(0.5, 21)[:, None]
    path = np.clip(lanes, x - 2 * t, x + 2 * t)
    for p in fleet:
        np.maximum(risk, _risk(p, t, path, 145.0, in_space=True), out=risk)
        if p.tone != 148 and p.y < 142 and p.half > 1.5:
            flight = max(0.0, (137 - p.y) / 20)
            shot = lanes - (lanes - 74) * flight / 16
            dt = 0.5 * abs(lanes - x) + flight
            miss = abs(shot - p.x - p.drift * dt) - p.half
            np.minimum(aim, np.maximum(0, miss) + 1.1 * dt, out=aim)
    lane = lanes[(risk + aim + 0.002 * abs(lanes - 80)).argmin()]
    return int(np.sign(lane - x))


def _course(
    x: float,
    y: float,
    gate: _Wall | None,
    arm: tuple[float, float] | None,
    fleet: list[_Contact],
) -> tuple[float, float]:
    if gate:
        need = max(
            0.5 * (abs(gate.x - x) - max(0.0, gate.room - 8)),
            abs(gate.height - y) / 4,
        )
        if need + 4 >= (174 - gate.bottom) / 3.5:
            return gate.x, gate.height
    if arm:
        return arm
    if gate:
        target, height = gate.x, gate.height
        if gate.wired:
            # Short pieces of the wire look like airborne enemies.
            fleet = [
                p
                for p in fleet
                if p.tone != 133 or not gate.top - 10 < p.y < gate.top + 2
            ]
    else:
        target, height = _mark(x, fleet)

    # Fly toward each candidate lane and altitude. Price near misses
    # over the entire approach to a bullet or a flying enemy.
    lanes = np.r_[np.arange(38, 127, 8), target][:, None]
    levels = np.array([115.0, 147.0, 180.0, height])
    cost = abs(lanes - target) + 0.6 * abs(levels - height)
    if gate:
        cost += 4 * abs(levels - height)
    t = np.arange(1, 16, 2)[:, None, None]
    risk = np.zeros_like(cost)
    ground = []
    flight = None
    for p in fleet:
        if p.bullet or (p.may_fly and p.shadow < 189):
            if flight is None:
                flight = (
                    np.clip(lanes, x - 2 * t, x + 2 * t),
                    np.clip(levels, y - 4 * t, y + 4 * t),
                )
            np.maximum(risk, _risk(p, t, *flight), out=risk)
        elif p.shadow >= 125:
            ground.append(p)
    cost += 15 * risk
    for p in ground:
        dt = min(16.0, max(0.0, (174 - p.shadow) / 2.6))
        across = np.clip(lanes, x - 2 * dt, x + 2 * dt)
        z = np.clip(levels, y - 4 * dt, y + 4 * dt)
        beside = abs(p.x + p.drift * dt - across)
        above = abs(z - 180 + p.shadow - p.y) - 20 if p.may_fly else 132 - z
        cost += (
            15
            * np.maximum(0, np.minimum(23 - beside, 18 - above))
            / (1 + 0.3 * dt)
        )
    i, j = np.unravel_index(cost.argmin(), cost.shape)
    return float(lanes[i, 0]), float(levels[j])


class Zaxxon(Atari):
    """Use shadows for altitude and the wall profile for clearance."""

    task = "Zaxxon-v5"

    def _reset(self) -> None:
        self._expected = 38.0
        self._gate: _Wall | None = None
        self._fleet: list[_Contact] = []
        self._seen = -5
        self._wind = self._robot = 0.0

    def _arm(
        self, f: np.ndarray, x: float, t: int
    ) -> tuple[float, float] | None:
        _, posts, _ = _helmet()(f)
        if posts.size:
            site = float(np.median(posts))
            age = t - self._seen
            self._wind = (
                0.5 * self._wind + 0.5 * (site - self._robot) / age
                if age < 5
                else 0.0
            )
            self._seen, self._robot = t, site
        if t - self._seen >= 4:
            return None
        hand = self._robot + 10
        flight = (156.0 - 97.0) / 16
        dt = t - self._seen + flight + 1.5 + min(8.0, 0.5 * abs(hand - x))
        return _aim(hand + self._wind * dt, flight), 156.0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Bank and climb to line up a shot or pass an obstacle."""
        f = obs[-1]
        space = bool(
            not np.any(f[49:76, 5]) and np.count_nonzero(f[50:73]) < 400
        )
        x, y = _position(f, self._expected, step == 0, space)
        self._fleet = _track(self._fleet, _contacts(f, x, y))
        if space:
            u, v = _space(x, self._fleet), 0
            self._expected = x + 2 * u
        else:
            self._gate = _door(f, x, self._gate)
            a, b = _course(x, y, self._gate, self._arm(f, x, step), self._fleet)
            u = int(np.sign(a - x)) if abs(a - x) > 1 else 0
            # Pull back to climb.
            v = int(np.sign(y - b)) if abs(y - b) > 1.5 else 0
            # If we lose sight of the plane, favor the same lanes
            # we'd steer through a notch.
            self._expected = min(122.0, max(38.0, x + 2 * u))
        stick = direction(u, v)
        return with_fire(stick) if step % 3 < 2 else stick
