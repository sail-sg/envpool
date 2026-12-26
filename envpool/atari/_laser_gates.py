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

"""Read each approaching gate and choose when to fly through it."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import Atari, direction, with_fire
from envpool.atari._paths import reflect
from envpool.atari._vision import (
    SpriteLocator,
    associate,
    bitmap,
    boxes,
    coverage,
    spans,
)

_ROW = np.arange(12, 26)
_DY = 250 / 84
_DX = 160 / 84


@lru_cache
def _ship() -> SpriteLocator:
    front = np.zeros((14, 14), np.uint8)
    body = bitmap("e04cfa7f4ee0", (6, 8))
    front[4:10, 3:11] = 131 * body
    poses = [
        front | np.roll(front, (-v, -u), (0, 1))
        for u in (-1, 0, 1)
        for v in (-1, 0, 1)
    ]
    return SpriteLocator(np.stack(poses), 250, tops=np.arange(5, 90))


@lru_cache
def _cycles() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Three kinds of gate. Tabulate the opening at each phase."""
    charts: list[tuple[np.ndarray, ...]] = []
    # A flashing barrier, two jaws closing, or a moving window.
    waves = [(0, 74, 37.0, 0.0)]
    for pause in (1, 2, 4):
        waves.extend([
            (1, round(70 / pause), 37.5, 55.5),
            (2, 256 // pause, 32, 64),
        ])
    for kind, n, a, b in waves:
        t = np.arange(n)
        y = np.floor(a + (b - a) * reflect(t, 0.0, n / 2) * (2 / n) + 0.5)
        if not kind:
            low = np.where(t >= a, 0.0, 56.0)
            high = np.where(t >= a, 128.0, 56.0)
        else:
            low = y
            high = 113 - y if kind == 1 else y + 15
        start = sum(len(w[0]) for w in charts)
        charts.append((t, np.full(n, n), np.full(n, start), low, high))
    q, total, first, low, high = [
        np.concatenate(col) for col in zip(*charts, strict=True)
    ]
    # An observed row is dark only if it lies entirely inside the
    # opening in both of the last two frames.
    ago = first + (q - 1) % total
    top = np.maximum(low, low[ago])[:, None]
    bot = np.minimum(high, high[ago])[:, None]
    dark = (
        np.minimum(bot, _DY * (_ROW + 1)) - np.maximum(top, _DY * _ROW)
    ).clip(0, _DY)
    lit = (2 - 2 * dark / _DY).clip(0, 1)
    previous = first + (q - 4) % total
    # Forecast an interval which remains open for the entire move.
    index = (
        first[:, None, None]
        + (q[:, None, None] + 4 * np.arange(60)[:, None] + np.arange(5))
        % total[:, None, None]
    )
    return previous, lit, low[index].max(2), high[index].min(2)


@lru_cache
def _core() -> SpriteLocator:
    note = (
        "7e7effffffff7e7e7e7e665e425ae7ffc3df427a427e425a5a"
        "5ac3ffc3fb7276767e7e7e7e7effffffff7e7e"
    )
    face = np.zeros((44, 14), np.uint8)
    face[:, 3:11] = 118 * bitmap(note, (44, 8))
    return SpriteLocator(
        np.stack((face, face | np.roll(face, 1, axis=1))),
        250,
        tops=np.array([34]),
    )


@lru_cache
def _rows() -> np.ndarray:
    # A shot chips away a band four scanlines high. Recover the
    # brightness of each band from the resized picture.
    footprints = coverage(np.arange(24, 92, 4), 4, 250)[:, 9:30]
    return np.linalg.pinv(footprints.T.astype(float))


def _steer(y: float, goal: float) -> int:
    return min(1, max(-1, round((min(77.0, max(35.0, goal)) - y) / 4)))


@dataclass
class _Gate:
    x: float
    width: int
    error: np.ndarray = field(
        default_factory=lambda: np.zeros(len(_cycles()[0]))
    )
    tall: bool = False
    sightings: int = 0
    cleared: set[int] = field(default_factory=set)
    tunnel: float | None = None
    solid: bool = False

    def observe(self, frame: np.ndarray, x: float, y: float) -> None:
        mid = min(82, max(1, round(self.x / _DX)))
        stripe = frame[12:26, mid - 1 : mid + 1].min(1)
        ink = stripe > 0
        if ink[:2].all() and ink[-2:].all():
            self.tall = True
        if ink.sum() >= 9:
            self.sightings += 1
        if self.solid:
            return
        ship = (abs(self.x - x) < 11) & (abs((_ROW + 0.5) * _DY - y) <= 6)
        previous, lit, _, _ = _cycles()
        self.error = 0.94 * self.error[previous] + lit @ np.where(
            ship, 0.0, np.where(ink, -1.0, 1.0)
        )
        self.error -= self.error.min()
        # Drilling walls are a solid color. Moving gates are striped.
        colors = np.bincount(stripe[ink & ~ship])
        self.solid = bool(
            colors.max(initial=0) >= 7 and np.count_nonzero(colors) <= 3
        )

    def drill(
        self, frame: np.ndarray, x: float, y: float
    ) -> tuple[int, int, bool]:
        if self.tunnel is None:
            self.tunnel = y + 4 * round((56 - y) / 4)
        goal = self.tunnel
        radius = 4 if self.width < 7 else 8
        front, back = self.x - radius, self.x + radius
        if front >= 8 and back <= 157:
            a, b = int((front - 1) / _DX), int(np.ceil((back + 1) / _DX))
            ink = (_rows() @ frame[9:30, a:b]).max(1)
            self.cleared.update(
                24 + 4 * int(j) for j in np.flatnonzero(ink <= 23)
            )
        hull = range(4 * int((goal - 3) // 4), int(goal + 2) + 1, 4)
        todo = set(hull) - self.cleared
        commit = not todo or self.x < 34
        if not commit:
            # We can change height in multiples of four scanlines.
            lanes = (r + goal % 4 for r in sorted(todo))
            goal = min(lanes, key=lambda lane: abs(lane - y))
        # Hold position while drilling. Firing through a cleared row
        # ties up our only ray, so line up with the next one first.
        return (
            int(commit or self.x - x >= 23),
            _steer(y, goal),
            abs(y - goal) <= 1,
        )

    def cross(
        self, x: float, y: float, pace: float, pending: float
    ) -> tuple[int, int]:
        horizon = max(10, min(60, int((self.x - 23) / pace + 8)))
        near = self.error <= 0.8
        _, _, top, bottom = _cycles()
        roof = top[near, :horizon].max(0)
        floor = bottom[near, :horizon].min(0)
        # Approach the gate, hover, then fly through. Try increasing
        # waits. We drift left with the rock until reaching the edge.
        approach = max(0, int((self.x - x - 14) // (4 + pace)))
        t = np.arange(horizon + 1)
        delay = t[:-1, None]
        stop = x + 4 * np.minimum(t, approach)
        elapsed = np.maximum(0, t - approach)
        hover = np.maximum(
            23, np.minimum(131, stop) - pace * np.minimum(delay, elapsed)
        )
        dash = hover + 4 * np.maximum(0, elapsed - delay)
        rush = (
            0.25
            * pace
            * (np.maximum(0, dash - 131) + np.maximum(0, stop - 131))
        )
        gap = np.minimum(131, dash) + pace * t + rush + pending - self.x
        inside = (gap[:, :-1] < 8.5 - 1e-6) & (gap[:, 1:] > -8.5)
        j = t[1:]
        for room in (4.5, 2.6, 1.0):
            upper = np.where(inside, np.maximum(35.0, roof + room), 35.0)
            lower = np.where(inside, np.minimum(77.0, floor - room), 77.0)
            lo = np.maximum(-j, np.ceil((upper - y) / 4))
            hi = np.minimum(j, np.floor((lower - y) / 4))
            # Reachable heights after each move, in units of one
            # press. Each previous limit expands by one per move.
            low = np.maximum.accumulate(lo + j, 1) - j
            high = np.minimum.accumulate(hi - j, 1) + j
            valid = (low <= high).all(1) & (gap[:, -1] > 8.5)
            if valid.any():
                i = int(valid.argmax())
                # Which first moves leave the rest of this path open?
                a = max(-1, int((lo[i] - (j - 1)).max()))
                b = min(1, int((hi[i] + j - 1).min()))
                steer = _steer(y, 0.5 * (upper[i, 0] + lower[i, 0]))
                return int(approach > 0 or i == 0), min(b, max(a, steer))
        goal = min(75.0, max(37.0, 0.5 * (roof[0] + floor[0])))
        return int(self.x - x > 15 or self.x < x + 7), _steer(y, goal)


def _barriers(
    frame: np.ndarray,
    mask: np.ndarray,
    x: float,
    y: float,
    tracked: list[_Gate],
    scroll: float,
) -> list[_Gate]:
    spots = [
        (0.5 * (a + b) * _DX, b - a)
        for a, b in spans(mask[9:28].sum(0) >= 8)
        if 3 <= b - a <= 10
    ]
    tracked = [g for g in tracked if g.x > x - 20]
    for g in tracked:
        g.x -= scroll
    choices = (
        (abs(g.x - c), i, j, None)
        for i, g in enumerate(tracked)
        for j, (c, _) in enumerate(spots)
        if abs(g.x - c) < 4
    )
    pairs, _, new = associate(len(tracked), len(spots), choices)
    for i, j, _ in pairs:
        g = tracked[i]
        now, width = spots[j]
        g.x += 0.2 * (now - g.x)
        g.width = max(g.width, width)
    tracked.extend(_Gate(*spots[j]) for j in new if spots[j][0] > x - 9)
    for g in tracked:
        g.observe(frame, x, y)
    return [g for g in tracked if g.x > x - 20]


class _Contact(NamedTuple):
    x: float
    y: float
    shot: bool
    fuel: int
    u: float = 0.0
    v: float = 0.0
    missed: int = 0


def _cell(tile: np.ndarray) -> bool:
    # A fuel pod is a solid rectangle, 6 × 4 TV pixels, flashing
    # between two brightnesses. Its middle columns look identical.
    h, w = tile.shape
    if not (4 <= w <= 6 and 2 <= h <= 3):
        return False
    peak = float(tile.sum(0).max())
    light = peak * _DY / 4
    return bool(
        5.8 < _DX * tile.sum() / peak < 7.2
        and min(abs(light - 118), abs(light - 159)) < 4.0
        and np.all(np.ptp(tile[:, 1:-1], axis=1) <= 3)
    )


def _contacts(
    frame: np.ndarray, mask: np.ndarray, x: float, y: float, gates: list[_Gate]
) -> Iterator[_Contact]:
    for i, j, w, h in boxes(mask):
        a, b = (i + 0.5 * w) * _DX, (j + 0.5 * h) * _DY
        if (
            a < x - 15
            or not 2 <= w <= 9
            or h > 18
            or (abs(x - a) <= 5 and abs(y - b) <= 5)
        ):
            continue
        if any(g.tall and abs(g.x - a) < 7 for g in gates):
            continue
        tile = frame[j : j + h, i : i + w]
        light = int(tile.max())
        if light < 12:
            continue
        mass = float(tile.sum()) / light
        if mass < 1.16:
            continue
        if h >= 5:
            # Aim at the end of the turret protruding into the cave.
            b += (h / 2 - 1) * _DY * (-1 if b > 56 else 1)
        cell = _cell(tile)
        shot = not cell and (h <= 1 or (mass < 3.7 and h <= 2))
        yield _Contact(a, b, shot, int(cell))


def _matches(
    old: list[_Contact], seen: list[_Contact], scroll: float
) -> Iterator[tuple[float, int, int, tuple[float, float]]]:
    for i, p in enumerate(old):
        for j, q in enumerate(seen):
            u = q.x - p.x + scroll
            v = q.y - p.y
            error = abs(p.u - u) + abs(p.v - v) + 2 * (p.shot != q.shot)
            if error < 10 and abs(u) < 12:
                yield error, i, j, (u, v)


_HILLS = np.exp(2j * np.pi * np.arange(42) / 42)
_COURSES = np.arange(-1, 2)
_DT = np.arange(0.5, 4.5, 0.5)


class LaserGates(Atari):
    """Break through the defenses and destroy each core before time runs out."""

    task = "LaserGates-v5"

    def _reset(self) -> None:
        self._x, self._y = 32.0, 42.0
        self._stick = 0, 0
        self._held = False
        self._scroll = self._pace = 2.0
        self._ridge: float | None = None
        self._shifts: deque[float] = deque(maxlen=24)
        self._gates: list[_Gate] = []
        self._sky: list[_Contact] = []
        self._pod: tuple[float, float] | None = None
        self._core = -200.0
        self._sighted = -24

    def _locate(self, frame: np.ndarray) -> tuple[float, float]:
        i, j, pose = _ship()(frame)
        if not len(j):
            return self._x, self._y
        u, v = self._stick
        dx, dy = pose // 3 - 1, pose % 3 - 1
        heading = abs(np.clip(dx - (u or -0.5), -1, 1)) + abs(dy - v)
        distance = abs(j + 7 - self._x) + abs(i + 7 - self._y)
        n = int((6 * heading + distance).argmin())
        return float(j[n] + 7), float(i[n] + 7)

    def _speed(self, frame: np.ndarray, x: float) -> None:
        # The cave repeats every 80 TV pixels. Track the phase of
        # the ceiling to measure how fast we're scrolling.
        ridge = np.minimum(*np.split(frame[6:11], 2, axis=1)).sum(0) @ _HILLS
        if abs(ridge) <= 800:
            self._ridge = None
            return
        phase = float(np.angle(ridge) * 40 / np.pi)
        if self._ridge is not None:
            shift = (self._ridge - phase + 40) % 80 - 40
            if -1 < shift < 5.5:
                self._shifts.append(shift)
                if len(self._shifts) == 24:
                    self._pace = min(4, max(2, round(sum(self._shifts) / 24)))
        self._ridge = phase if x <= 125 else None

    def _track(self, seen: list[_Contact], x: float) -> None:
        scroll = self._scroll
        if self._pod:
            a, b = self._pod
            self._pod = a - scroll, b
        edges = _matches(self._sky, seen, scroll)
        pairs, gone, new = associate(len(self._sky), len(seen), edges)
        sky = []
        for i, j, (u, v) in pairs:
            p, q = self._sky[i], seen[j]
            fuel = min(3, p.fuel + 1) if q.fuel else max(0, p.fuel - 1)
            if q.fuel and p.fuel:
                self._pod = q.x, q.y
            sky.append(
                _Contact(
                    q.x,
                    q.y,
                    q.shot,
                    fuel,
                    0.65 * u + 0.35 * p.u,
                    0.65 * v + 0.35 * p.v,
                )
            )
        for i in gone:
            p = self._sky[i]
            if p.missed < 3 and p.x > x - 15:
                sky.append(
                    p._replace(
                        x=p.x + p.u - scroll, y=p.y + p.v, missed=p.missed + 1
                    )
                )
        sky.extend(seen[i] for i in new)
        self._sky = sky

    def _combat(
        self, x: float, y: float, pending: float
    ) -> tuple[int, int, bool]:
        pods = [(p.x, p.y) for p in self._sky if p.fuel >= 2 and p.x >= x - 5]
        if self._pod:
            pods.append(self._pod)
        target = min(
            (
                (p.x, p.y, p.u, p.v)
                for p in self._sky
                if not (p.shot or p.fuel or p.missed) and p.x > x + 5
            ),
            default=None,
        )
        goal = 56.0
        if pods:
            _, goal = min(pods)
        elif target:
            a, b, _, v = target
            goal = b + v * (0.6 + (a - x) / 24)
        u = int(x < 52)
        intended = _steer(y, goal)
        if not self._sky:
            return u, intended, False
        # If a shot or enemy is about to pass, compare the
        # clearance if we climb, dive or hold this altitude.
        ours = np.clip(y + 4 * _DT * _COURSES[:, None], 35.0, 77.0)
        advance = (4 + self._pace) * u
        hazard = np.zeros(3)
        for p in self._sky:
            if p.fuel or p.missed > 1 or p.x < x - 12:
                continue
            if p.shot and (p.u > 0 or not (p.u or p.v)):
                continue
            dx = p.x + p.u * (_DT + 0.25) - x - pending - advance * _DT
            near = abs(dx) < 8
            if near.any():
                row = p.y + p.v * (_DT + 0.25)
                if not p.shot:
                    row = reflect(row, 33.0, 79.0)
                danger = np.maximum(0.0, 12 - 2 * p.shot - abs(row - ours))
                hazard += np.max(
                    np.where(near, danger / (_DT + 1), 0.0), axis=1
                )
        edge = np.maximum(0.0, abs(y + _COURSES * 4 - 56) - 23.0)
        cost = 15 * hazard + abs(_COURSES - intended) + 20 * edge
        return u, int(_COURSES[cost.argmin()]), bool(target and not pods)

    def _head(
        self,
        frame: np.ndarray,
        t: int,
        now: tuple[float, float],
        x: float,
        y: float,
        pending: float,
    ) -> tuple[int, int, bool]:
        objects = frame.astype(int) - np.roll(frame, 42, axis=1) > 2
        objects[11:26] = frame[11:26] > 0
        objects[:7] = objects[31:] = False
        objects[:11, 42:47] = objects[26:, 42:47] = False
        objects[:, :4] = False
        if objects[11:26].mean() > 0.5:
            self._gates.clear()
            return 0, 0, False

        bars = _barriers(frame, objects, *now, self._gates, self._scroll)
        _, tower, _ = _core()(frame)
        self._core -= self._scroll
        if len(tower):
            self._sighted = t
            self._core = float(np.median(tower)) + 7
        self._gates = [g for g in bars if abs(g.x - self._core) > 11]
        if t - self._sighted < 8:
            row = min((38.0, 50.0, 62.0, 74.0), key=lambda h: abs(y - h))
            return 0, _steer(y, row), not self._held

        self._track(list(_contacts(frame, objects, *now, self._gates)), now[0])
        if self._pod and self._pod[0] < x - 6:
            self._pod = None
        ahead = (
            g
            for g in self._gates
            if (g.tall or g.sightings >= 4) and g.x > x - 9
        )
        if gate := min(ahead, key=lambda g: g.x, default=None):
            if gate.solid:
                return gate.drill(frame, x, y)
            return *gate.cross(x, y, self._pace, pending), False

        u, v, fire = self._combat(x, y, pending)
        return u, v, fire and not self._held

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose a course through the cave in the latest frame."""
        frame = obs[-1]
        now = self._locate(frame)
        self._speed(frame, now[0])
        # The next TV frame still uses the old press. Idle ships
        # drift with the cave. Flying past the right edge speeds it up.
        drift = self._pace / 4
        a, b = self._stick
        last = now[0] + (a or -drift)
        pending = drift * (1 + max(0.0, last - 131))
        x = min(131.0, max(23.0, last))
        y = now[1] + b
        u, v, self._held = self._head(frame, step, now, x, y, pending)
        end = x + 3 * (u or -drift)
        self._scroll = pending + drift * (3 + max(0.0, end - 131))
        self._x = min(131.0, max(23.0, end))
        self._y = min(89.0, max(23.0, y + 3 * v))
        self._stick = u, v
        d = direction(u, v)
        return with_fire(d) if self._held else d
