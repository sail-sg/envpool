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

"""Track Pegasus, joust with the defenders and reach the dragon."""

from functools import cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    DF,
    DLF,
    DRF,
    FIRE,
    HORIZONTAL_FIRE,
    LEFT,
    LF,
    RF,
    RIGHT,
    UF,
    ULF,
    URF,
    Atari,
)
from envpool.atari._vision import associate, groups


class _Rider(NamedTuple):
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0


def _wrap[T: (float, np.ndarray)](x: T) -> T:
    return (x + 80) % 160 - 80


def _locate(f: np.ndarray, expected: _Rider | None) -> _Rider | None:
    # The white horse always stands out against the sky. Use its
    # previous flight to pick a coherent blob in the pooled picture.
    y, x = np.nonzero(f[:65] > 175)
    if not x.size:
        return expected
    u = (x + 0.5) * (160 / 84)
    v = (y + 0.5) * (250 / 84)
    light = f[y, x].astype(float)
    if expected:
        dx = _wrap(u - expected.x)
        dy = v - expected.y
        peak = int(
            np.argmax(light - np.minimum(55.0, 0.5 * (dx * dx + dy * dy)))
        )
    else:
        peak = int(light.argmax())
    dx = _wrap(u - u[peak])
    mass = (light - 165) * ((abs(dx) <= 6) & (abs(v - v[peak]) <= 6))
    mass /= mass.sum()
    pose = _Rider((u[peak] + dx @ mass) % 160, v @ mass - 1.0)
    if not expected:
        return pose
    # An exposure shows the horse about half a game frame ago.
    rx = _wrap(pose.x - (expected.x - 0.5 * expected.vx))
    ry = pose.y - (expected.y - 0.5 * expected.vy)
    if abs(rx) > 18 or abs(ry) > 22:
        return pose
    return _Rider(
        (expected.x + 0.7 * rx) % 160,
        expected.y + 0.7 * ry,
        expected.vx + 0.04 * rx,
        expected.vy + 0.04 * ry,
    )


def _heading(b: int) -> int:
    if b in (RF, URF, DRF, RIGHT):
        return 1
    if b in (LF, ULF, DLF, LEFT):
        return -1
    return 0


def _lift(b: int) -> float:
    return (
        0.0
        if b in (LEFT, RIGHT)
        else 0.415
        if b in (UF, URF, ULF)
        else 0.184
        if b in (DF, DRF, DLF)
        else 0.314
    )


def _flap(r: _Rider, b: int) -> _Rider:
    rise = _lift(b)
    vx = max(-3.125, min(3.125, r.vx + (0.39 * _heading(b) if rise else 0)))
    return _Rider(r.x, r.y, vx, max(-3.125, r.vy - rise))


def _fly(r: _Rider, room: bool) -> _Rider:
    # Gravity and horizontal drag over four frames. Flight wraps
    # around outdoors, but the magical wall and ceiling bounce us back.
    x, y, vx, vy = r
    x += 3.96 * vx
    y = y + 4 * vy + 0.08
    vy = min(3.125, vy + 0.034)
    vx *= 0.985
    ceiling = 51 if room else 28
    if y < ceiling:
        y, vy = 2 * ceiling - y, abs(vy)
    if y >= 186:
        y, vy = 186.0, 0.0
    if room:
        if x > 152:
            x, vx = 152.0, -0.5 * abs(vx)
        if x < 7:
            x, vx = 7.0, 0.5 * abs(vx)
    return _Rider(x % 160, y, vx, vy)


class _Tactics(NamedTuple):
    buttons: tuple[int, ...]
    hold: int
    contrast: int
    eyes: int
    side: int
    height: int
    risk: float
    dragon: int


# The discrete game gives each beat the same lift. The analog stick
# also allows a low pass or a steep climb, and faster turns in a joust.
_ANALOG = _Tactics(
    (RIGHT, LEFT, RF, LF, URF, ULF, DRF, DLF, FIRE, UF, DF),
    0,
    3,
    3,
    11,
    1,
    260.0,
    47,
)
_DISCRETE = _Tactics((RIGHT, LEFT, RF, LF, FIRE), 2, 6, 1, 16, 5, 150.0, 49)


def _foes(
    f: np.ndarray, us: _Rider, room: bool, night: bool, tactics: _Tactics
) -> list[_Rider]:
    if room:
        # Only the dragon moves along this strip above the wall.
        area = f[9:14, 4:80].astype(np.int16)
        contrast = abs(np.median(area, axis=1, keepdims=True) - area).sum(
            axis=0
        )
        if contrast.max() <= 2:
            return []
        j = contrast.argmax()
        dx = np.arange(len(contrast)) - j
        weight = contrast * (abs(dx) <= 5)
        x = (j + 4.5 + weight @ dx / weight.sum()) * (160 / 84)
        return [_Rider(x, 51.0)]
    # The last defenders are nearly invisible apart from their eyes.
    sky = int(np.median(f[22]))
    y, x = np.nonzero(f[:50] > sky + (tactics.contrast if night else 28))
    if not len(y):
        return []
    u = (x + 0.5) * 160 / 84
    v = (y + 0.5) * 250 / 84
    apart = (_wrap(u - us.x) ** 2 + (v - us.y) ** 2) > 52
    # Cut the picture in a gap so an enemy crossing the seam
    # won't be counted twice.
    xs = np.unique(x)
    gap = np.diff(xs, append=xs[0] + 84)
    start = xs[gap.argmax()] + 1
    xx = (x[apart] - start) % 84
    yy = y[apart]
    take = (yy * 84 + xx).argsort()
    ids = groups(yy[take], xx[take], 2, 2)
    light = (f[yy, x[apart]].astype(np.int16) - sky)[take]
    mass = np.bincount(ids, light)
    px = np.bincount(ids, xx[take] * light) / mass
    py = np.bincount(ids, v[apart][take] * light) / mass
    return [
        _Rider(
            ((a + start + 0.5) * 160 / 84) % 160,
            b + (tactics.eyes if night else 0),
        )
        for a, b, k in zip(px.tolist(), py.tolist(), mass, strict=True)
        if k >= (10 if night else 72)
    ]


def _track(
    previous: list[tuple[_Rider, int]], now: list[_Rider], hold: int
) -> list[tuple[_Rider, int]]:
    # Nearest predicted positions, with one match per defender.
    candidates = []
    for i, (p, _) in enumerate(previous):
        for j, q in enumerate(now):
            dx, dy = q.x - p.x, q.y - p.y
            miss = _wrap(dx - 4 * p.vx) ** 2 + (dy - 4 * p.vy) ** 2
            if miss <= 170:
                candidates.append((miss, i, j, (dx, dy)))
    pairs, missing, _ = associate(len(previous), len(now), candidates)
    for i, j, (dx, dy) in pairs:
        p, q = previous[i][0], now[j]
        now[j] = _Rider(q.x, q.y, p.vx / 2 + _wrap(dx) / 8, p.vy / 2 + dy / 8)

    keep = [
        (_Rider((p.x + 4 * p.vx) % 160, p.y + 4 * p.vy, p.vx, p.vy), age + 1)
        for p, age in (previous[i] for i in missing)
        if age < hold
    ]
    return keep + [(p, 0) for p in now]


_CHECK = np.arange(0.0, 33.0)
_SIDE = np.array([-1, 1]).reshape(1, 1, 2, 1)
_T = np.arange(2, 90, 3)
_GLIDE = -np.expm1(-0.004 * _T) / 0.004


def _risk(
    us: _Rider,
    foes: list[_Rider],
    ux: np.ndarray,
    uy: np.ndarray,
    lance: np.ndarray,
    risk: float,
) -> np.ndarray:
    # At the first contact point we must be facing the enemy, and
    # higher than it if we meet head on. Check three contact distances
    # to leave room for small errors in tracking the two riders.
    t = _CHECK
    fx, fy, vx, vy = np.array(foes).T[:, :, None]
    dx = _wrap(us.x - fx + t * (ux.reshape(-1, 1, 1) + us.vx - vx))
    dy = us.y - fy + t * (uy.reshape(-1, 1, 1) + us.vy - vy + 0.004 * t)
    x2, y2 = np.square(dx / 7.0), np.square((dy - 4.0) / 10.0)
    square = x2 * x2 + y2 * y2
    overlap = square[:, :, None, :] < np.array([0.6, 1.0, 1.7])[:, None]
    eta = overlap.argmax(axis=-1)
    x = np.take_along_axis(dx, eta, axis=-1)
    y = np.take_along_axis(dy, eta, axis=-1)
    turned = np.clip(0.5 - x * lance * 0.35, 0.0, 1.0)
    armed = np.maximum(turned, np.minimum(1.0, eta * 0.10 - 0.4))
    above = np.clip((3.0 - y) / 6.0, 0.0, 1.0)
    win = armed * above
    rate = overlap.any(axis=-1) * (1 - eta / 38.0)
    return (rate * (risk * (1.0 - win) - 16.0 * win)).sum(axis=1).mean(axis=1)


@cache
def _reach(buttons: tuple[int, ...], face: int) -> tuple[np.ndarray, ...]:
    # Estimate the range of subsequent flaps. After each flap,
    # the player has to release the fire button for one turn.
    impulses = np.array([_flap(_Rider(0, 0), b)[2:] for b in buttons])
    ux, uy = impulses.T[:, :, None, None, None]
    lance = np.array([_heading(b) or face for b in buttons])
    wrong = (_SIDE == lance[:, None, None, None]) * (_T <= 4)
    follow = np.where(uy != 0, 8, 4)
    taps = np.maximum(0, (_T - follow)[..., None] - np.arange(0, 84, 8)).sum(-1)
    return ux, uy, wrong, 0.37 * taps, 0.40 * taps, lance[:, None, None]


def _meet(
    us: _Rider,
    foes: list[_Rider],
    ready: bool,
    face: int,
    room: bool,
    tactics: _Tactics,
) -> int:
    # Try to intercept each opponent from both sides, factoring in
    # the momentum we already have and how quickly we can turn.
    if not foes:
        return (UF if tactics is _ANALOG else FIRE) if ready else LEFT
    buttons = tactics.buttons if ready else tactics.buttons[:2]
    ux, uy, turned, width, rise, lance = _reach(buttons, face)
    sx = np.clip(ux + us.vx, -3.125, 3.125)
    sy = np.clip(uy + us.vy, -3.125, 3.125)
    if room and tactics is _DISCRETE:
        dragon = foes[0]
        gap = us.y - tactics.dragon
        dy = np.sqrt(0.09 + 0.017 * abs(gap)) * (-1 if gap >= -2 else 1)
        # Its body spans 24 pixels. Aim at the leading end. Chasing
        # a projected position past the edge misses it when it turns.
        heading = np.sign(dragon.vx or us.x - dragon.x)
        x = min(152, max(8, dragon.x + 12 * heading))
        if gap > 0:
            # Fly up beside the dragon. If we'd hit a wall going
            # around him, take the other side.
            edge = 28 * heading
            aim = x + edge if 8 <= x + edge <= 152 else x - edge
            dx = (aim - us.x) / 8
        else:
            aim = x - 8 * us.vx
            dx = dragon.vx + (aim - us.x) / 12
        side = 1 if aim >= us.x else -1
        penalty = (
            5 * abs(sy.ravel() - dy)
            + abs(sx.ravel() - dx)
            + 2.5 * (lance.ravel() != side)
        )
        return buttons[penalty.argmin()]
    fx, fy, vx, vy = np.array(foes).T[:, :, None, None]
    approach = (us.y > fy + 2) & (not room)
    tx = fx + vx * _T + _SIDE * (5 + tactics.side * approach)
    ty = (
        tactics.dragon
        if room
        else fy + vy * _T - (tactics.height + 11 * approach)
    )
    y = us.y + (sy + 0.0043 * (_T + 1)) * _T
    if tactics is _DISCRETE:
        # Include the return trip after a bounce off the ceiling.
        y = 28 + abs(y - 28)
        ty = np.maximum(ty, 28)
    dx = abs(_wrap(tx - (us.x + sx * _GLIDE)))
    lift = y - ty
    miss = np.maximum(
        0, np.maximum(lift - rise, 0.48 * np.minimum(dx, width) - lift)
    )
    penalty = miss**2 + np.maximum(dx - width, 0) ** 2
    cost = _T + 0.8 * penalty + 0.08 * dx + 0.05 * abs(lift) + 150 * turned
    best = cost.reshape(len(sx), -1).min(axis=1)
    if not room:
        best += _risk(us, foes, ux, uy, lance, tactics.risk)
    return buttons[best.argmin()]


def _sweep(us: _Rider, foes: list[_Rider], ready: bool, analog: bool) -> int:
    # Make a pass across the dark sky. Aim above the highest pair
    # of eyes at the apex of the next flap.
    left = not analog and us.vx < 0
    glide = LEFT if left else RIGHT
    if not ready:
        return glide
    target = max(29.0, min((q.y for q in foes), default=0.0) - 10.0)

    def cost(b: int) -> float:
        impulse = _lift(b)
        vy = us.vy - impulse
        apex = us.y - vy * vy / (2 * 0.0085) if vy < 0 else us.y + 24 * vy
        forward = -us.vx if left else us.vx
        speed = abs(forward + 0.39 * bool(impulse) - 3.125)
        return abs(apex - target) + 0.5 * speed + 0.2 * impulse

    beats = (DRF, URF) if analog else (LF if left else RF,)
    return min((glide, *beats), key=cost)


class SirLancelot(Atari):
    """Outfly the defenders and spear the dragon above each barrier."""

    task = "SirLancelot-v5"
    actions = HORIZONTAL_FIRE

    def _reset(self) -> None:
        self._face = -1
        self._ready = True
        self._here: _Rider | None = None
        self._tracks: list[tuple[_Rider, int]] = []
        self._tactics = _ANALOG if self.continuous else _DISCRETE
        self._room = False

    def move(self, obs: np.ndarray, step: int) -> int:
        """Alternate wing beats with glides to set up a joust."""
        f = obs[-1]
        room = bool(f[3, 40])
        if room != self._room:
            self._tracks = []
            self._here = None
            self._room = room
        us = _locate(f, self._here) or _Rider(145.0, 186.0)
        night = not room and f[58:61, 18:30].min() == 68
        seen = _foes(f, us, room, night, self._tactics)
        hold = 0 if room and seen else self._tactics.hold
        self._tracks = _track(self._tracks, seen, hold)
        foes = [q for q, _ in self._tracks]
        if night:
            b = _sweep(us, foes, self._ready, self.continuous)
        else:
            b = _meet(us, foes, self._ready, self._face, room, self._tactics)
        self._here = _fly(_flap(us, b), room)
        self._face = _heading(b) or self._face
        self._ready = b in (RIGHT, LEFT)
        return b
