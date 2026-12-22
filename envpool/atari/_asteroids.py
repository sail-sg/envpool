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

"""Frame a moving rock in the next firing lane."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    FOUR_WAY,
    NOOP,
    UL,
    UR,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._vision import SpriteLocator, associate, boxes, coverage

# The sixteen attitudes clockwise from twelve o'clock.
_CODE = np.unpackbits(
    np.frombuffer(
        bytes.fromhex(
            "101038387c 040c1c3c0c 020c3c1808 00027c3830"
            " 20383f3820 30387c0200 08183c0c02 0c3c1c0c04"
            " 3e1c1c0808 303c383020 10183c3040 0c1c3e4000"
            " 041cfc1c04 00403e1c0c 40303c1810 2030383c30"
        ),
        dtype=np.uint8,
    )
).reshape(16, 5, 8)
_HULL = np.pad(np.repeat(_CODE, 2, axis=1), ((0, 0), (4, 4), (3, 3))) * 161


@lru_cache
def _camera() -> SpriteLocator:
    return SpriteLocator(_HULL)


class Debris(NamedTuple):
    """A rock or a saucer. Measure heights in pairs of TV rows."""

    x: float
    y: float
    w: float
    h: float
    vx: float = 0
    vy: float = 0
    seen: int = 1
    gone: int = 0
    origin: float = 0


_TV = (np.arange(84) + 0.5) * 160 / 84 - 0.5
_ROW = (np.arange(84) + 0.5) * 1.25 - 0.25


def _frame(sky: np.ndarray) -> list[Debris]:
    scene = []
    # Join halves of a rock crossing the TV seam. Start near
    # the middle, where we keep a channel clear.
    sky = np.roll(sky, 42, axis=1)
    for i, top, w, h in boxes(sky[7:78] > 3):
        j = top + 7
        view = sky[j : j + h, i : i + w]
        light = float(view.sum())
        if light < 85:
            continue
        # Subpixel displacement matters for a long shot.
        x = float(_TV[i : i + w] @ view.sum(0) / light)
        y = float(_ROW[j : j + h] @ view.sum(1) / light)
        if w + h >= 4:
            x = (x + 72) % 160 + 8
            scene.append(
                Debris(x, y, min(8, w * 0.84), min(7, h * 0.55), origin=x)
            )
    return scene


def _track(previous: list[Debris], new: list[Debris]) -> list[Debris]:
    proposals = []
    for i, p in enumerate(previous):
        for j, q in enumerate(new):
            dx = (q.x - p.x - 2 * p.vx + 80) % 160 - 80
            dy = (q.y - p.y - 2 * p.vy + 44.5) % 89 - 44.5
            cost = abs(dx) + abs(dy) + 0.6 * (abs(p.w - q.w) + abs(p.h - q.h))
            if cost <= 7:
                proposals.append((cost, i, j, dy))
    taken, missed, _ = associate(len(previous), len(new), proposals)
    for i, j, dy in taken:
        p, q = previous[i], new[j]
        # A rock crosses a row (two scanlines) every other
        # frame, but may take over a dozen frames to move sideways.
        # Measure drift over the whole track.
        drift = (q.x - p.origin + 80) % 160 - 80
        elapsed = p.seen + p.gone
        vx = max(-0.18, min(0.18, drift / (2 * elapsed)))
        rise = 2 * p.vy + dy
        new[j] = q._replace(
            vx=vx,
            vy=-1 if rise < -0.8 else 1 if rise > 0.8 else p.vy,
            seen=elapsed + 1,
            origin=p.origin,
        )
    for i in missed:
        p = previous[i]
        if p.seen >= 3 and p.gone < 2:
            new.append(
                p._replace(x=p.x + 2 * p.vx, y=p.y + 2 * p.vy, gone=p.gone + 1)
            )
    return new


# Per pair of frames. In the two exposures the TV shows the
# rocks, then the ship and one of the two missiles.
_AIM = np.arange(16)
_SX = np.array([0, 2, 4, 4, 5, 4, 4, 2, 0, -1, -3, -3, -4, -3, -3, -1])
_SY = np.array([-4, -3, -3, -1, 0, 1, 3, 3, 4, 3, 3, 1, 0, -1, -3, -3])
_TRIPS = np.arange(1, 38)
_WAIT = 2
# Time to turn, hold the shot, then see it traverse the whole field.
_LAST = 2 * (len(_AIM) // 2 + _WAIT) + len(_TRIPS)
_FUTURE = np.arange(_LAST + 1)[:, None] - 0.25


def _cast(
    x: float | np.ndarray,
    y: float | np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    east = np.asarray(x)[..., None] + u[:, None] * _TRIPS
    south = np.asarray(y)[..., None] + v[:, None] * _TRIPS
    # Rocks wrap, but a shot stops at the edge of the field.
    return east, south, (east >= 8) & (east < 168) & (south >= 9) & (south < 97)


@lru_cache
def _guns(
    x: float, y: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    east, south, valid = _cast(x, y, _SX, _SY)
    heading, wait, t = np.nonzero(
        np.repeat(valid[:, None, :], _WAIT + 1, axis=1)
    )
    return heading, wait, t + 1, east[heading, t], south[heading, t]


@lru_cache
def _glow() -> tuple[np.ndarray, np.ndarray]:
    """Brightest observation pixel of each 1-by-2 torpedo."""
    rows = coverage(np.arange(209), 2, 210)
    cols = coverage(np.arange(160), 1, 160)
    return (
        84 * rows.argmax(1)[:, None] + cols.argmax(1),
        161 * rows.max(1)[:, None] * cols.max(1),
    )


_Shell = tuple[int, float, int, int]


def _split(p: Debris) -> list[Debris]:
    # The pieces continue together in the parent's vertical direction.
    if p.w >= 5.5 and p.h >= 4.5:
        return [
            p._replace(x=p.x - 5, y=p.y + offset, w=4, h=3.5)
            for offset in (-4.5, 5.5)
        ]
    if p.w > 3 and p.h > 2.5:
        return [p._replace(x=p.x - 2, y=p.y - 1.5, w=2, h=2)]
    return []


class _Field:
    """Follow the belt, including the pieces our shots will produce."""

    def __init__(self, belt: list[Debris], shells: list[_Shell]) -> None:
        self._place(belt)
        self.birth = np.zeros(len(belt))
        self.finish = np.full(len(belt), np.inf)
        if not shells:
            return

        east, south, valid = _cast(*np.asarray(shells).T)
        tick, ray = np.nonzero(valid.T)
        x, y, t = east[ray, tick], south[ray, tick], tick + 1
        # Resolve the first impact before looking up the next one.
        # Two shots in flight can hit parent and child.
        while len(t):
            hit = self.present(t) & (self.miss(t, x, y) <= 0.25)
            if not hit.any():
                break
            j, rock = divmod(int(hit.argmax()), len(belt))
            self.finish[rock] = t[j]
            parts = _split(belt[rock])
            if parts:
                belt = belt + parts
                self._place(belt)
                self.birth = np.append(
                    self.birth, np.full(len(parts), t[j] + 1)
                )
                self.finish = np.append(
                    self.finish, np.full(len(parts), np.inf)
                )
            keep = (ray != ray[j]) & (t >= t[j])
            x, y, ray, t = x[keep], y[keep], ray[keep], t[keep]

    def _place(self, belt: list[Debris]) -> None:
        x, y, self.w, self.h, u, v, _, self.gone, _ = np.asarray(belt).T
        self.east = (x + _FUTURE * u - 8) % 160 + 8
        self.south = (y + _FUTURE * v - 9) % 89 + 9

    def present(self, t: np.ndarray) -> np.ndarray:
        return np.asarray(
            (t[:, None] >= self.birth) & (t[:, None] < self.finish)
        )

    def miss(
        self, time: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        # Judging by which passing shots actually score, the hit region
        # is centered a little above the middle of a rock's picture.
        gap: np.ndarray = np.maximum(
            abs(x[:, None] - self.east[time]) - self.w,
            abs(y[:, None] - self.south[time] + 1.75) - self.h,
        )
        return gap


class Asteroids(Atari):
    """Line up a close shot. Jump if a fragment gets through."""

    task = "Asteroids-v5"
    actions = (
        NOOP,
        FIRE,
        *FOUR_WAY,
        UR,
        UL,
        *map(with_fire, (*FOUR_WAY, UR, UL)),
    )

    def _reset(self) -> None:
        self._locked = False
        self._launch: tuple[int, int, int, int] | None = None
        self._timing = 0
        self._pose = (83, 100, 0)
        self._shells: list[_Shell] = []
        self._belt: list[Debris] = []
        self._trigger = False

    def _erase(self, field: np.ndarray) -> bool:
        x, y, i = self._pose
        v, u, stamp = _camera().project(_HULL[i], x - 3, y - 4)
        view = field[v, u]
        if 1.25 * np.minimum(stamp, view).sum() < stamp.sum():
            return False
        field[v, u] = np.maximum(0, view - stamp)
        return True

    def _read(self, scene: np.ndarray) -> bool:
        if self._locked and self._erase(scene):
            return True
        ys, xs, ids = _camera()(scene)
        if not len(ids):
            return False
        j = (abs(xs + 3 - self._pose[0]) + abs(ys + 4 - self._pose[1])).argmin()
        self._pose = (int(xs[j] + 3), int(ys[j] + 4), int(ids[j]))
        return self._erase(scene)

    def _order(self, turn: int, fire: bool) -> int:
        x, y, first = self._pose
        last = (first + turn) % 16
        self._pose = (x, y, last)
        # When firing on a turn the bullet can take either heading.
        self._launch = (x, y, first, last) if self._locked and fire else None
        self._trigger = fire
        key = direction(turn, 0)
        return with_fire(key) if fire else key

    def _confirm(self, screen: np.ndarray) -> None:
        site, light = _glow()
        pixels = screen.ravel()

        def see(
            x: int, y: float, u: int, v: int
        ) -> tuple[float, _Shell] | None:
            x += 2 * u
            y += 2 * v
            if 8 <= x < 168 and 9 <= y < 98:
                cell = int(2 * y), x % 160
                excess = float(pixels[site[cell]]) - float(light[cell])
                if excess >= -1:
                    return excess, (x, y, u, v)
            return None

        visible = [
            hit for ray in self._shells if (hit := see(*ray)) is not None
        ]
        if self._launch is not None:
            x, y, first, last = self._launch
            col, row = (x - 6) % 160 + 8, y / 2 + 2.5
            before = see(col, row, int(_SX[first]), int(_SY[first]))
            after = (
                see(col, row, int(_SX[last]), int(_SY[last]))
                if first != last
                else before
            )
            change = int(after is not None and after[0] <= 1) - int(
                before is not None and before[0] <= 1
            )
            self._timing = max(-5, min(5, self._timing + change))
            hit = after if (change or self._timing) >= 0 else before
            if hit is not None:
                visible.append(hit)
        self._shells = [ray for _, ray in sorted(visible)[:2]]

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose the next rotation from the field of fire."""
        self._confirm(obs[-1])
        scene = obs[-1].copy()
        self._locked = self._read(scene)
        rocks = _frame(scene)
        turns_first = self._timing >= 0
        self._belt = _track(self._belt, rocks)
        if not self._belt or not self._locked:
            return self._order(1, not self._trigger)
        x, y, pose = self._pose
        fx, fy = (x + 2 - 8) % 160 + 8, y * 0.5 + 2.5
        field = _Field(self._belt, self._shells)
        times = np.arange(24)
        side = abs(field.east[:24] - fx - 1) - field.w
        height = abs(field.south[:24] - fy) - field.h
        trouble = (np.maximum(side, height) <= 3) & field.present(times)
        impact = np.where(trouble, times[:, None], np.inf).min(0)
        value = 6 / (1 + impact / 6) + 1 / (field.w + 1)
        value += np.where(field.birth > 0, 2, -field.gone)

        yaw = (_AIM - pose + 8) % 16 - 8
        bearings, wait, flight, east, south = _guns(fx, fy)
        due = np.maximum(abs(yaw[bearings]) - turns_first, self._trigger) + wait
        clock = 2 * due + flight
        miss = field.miss(clock, east, south)
        loss = (
            (due + 0.28 * flight)[:, None]
            - value
            + 24 * np.isfinite(field.finish)
            + 35 * (clock[:, None] < field.birth)
            + 6 * np.maximum(0, miss)
        )
        ray, enemy = divmod(int(loss.argmin()), len(field.w))
        time = clock[ray]
        # If the rocks will overrun us before our next decision,
        # we need to shoot one right now or leave.
        threat = impact.argmin()
        if impact[threat] <= 3 and (enemy != threat or time >= impact[threat]):
            self._trigger = False
            self._launch = None
            self._locked = False
            self._shells.clear()
            return DOWN
        fire = not due[ray]
        if fire and not turns_first:
            # Start turning toward the next rock while we shoot.
            loss[:, enemy] += 6
            ray = int(loss.argmin()) // len(field.w)
        return self._order(int(np.sign(yaw[bearings[ray]])), fire)
