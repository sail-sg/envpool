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

"""Shoot between the mushrooms and dodge insects across the lower lanes."""

from functools import cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import Atari, direction, with_fire
from envpool.atari._paths import reflect
from envpool.atari._vision import associate, coverage, spans

_HEIGHTS = np.array([y for y in range(145, 177) if y % 9 in (1, 5, 7)])
_PHASES = np.arange(8)
_CAPS = np.rint((18 + 4 * np.arange(32)) * 84 / 160 - 0.5).astype(int)
_FLIGHT = np.arange(40)[:, None]
_DODGE = slice(1, 25)


@cache
def _garden() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Twenty lanes, nine scanlines apart. A mushroom cap occupies
    # the last three scanlines. The wand and its shots light all nine.
    # Fit their brightness independently in each column, then subtract
    # them to see the insects. This works when the level changes color.
    lanes = 9 * np.arange(20)
    caps = coverage(7 + lanes, 3, 210)
    sparks = coverage(1 + lanes, 9, 210)
    stamps = np.concatenate((caps, sparks))[:, :73].T
    insects = coverage(5 + lanes, 6, 210)[:, :73]
    return stamps, np.linalg.pinv(stamps), insects


class _Ink(NamedTuple):
    x: np.ndarray
    row: np.ndarray
    pixels: np.ndarray
    full: np.ndarray
    foot: np.ndarray
    peak: np.ndarray
    light: np.ndarray


@cache
def _stencils() -> _Ink:
    # A 4 × 9 wand touches at most 4 × 5 pixels of our input. We can
    # sometimes see just the foot. The color changes and insects can
    # overlap it, so check for *at least* the light it would contribute.
    row, col = np.indices((_HEIGHTS.size, 125)).reshape(2, -1)
    x = col + 18
    left, top = x - 2, _HEIGHTS[row] - 4
    a = left[:, None] * 84 // 160 + np.repeat(np.arange(4), 5)
    b = top[:, None] * 84 // 210 + np.tile(np.arange(5), 4)
    i = np.arange(x.size)[:, None]
    wide = coverage(left, 4, 160)[i, a]
    full = wide * coverage(top, 9, 210)[i, b]
    foot = wide * coverage(top + 5, 4, 210)[i, b]
    at = b * 84 + a
    peak = at[i[:, 0], foot.argmax(1)]
    return _Ink(x, row, at, full, foot, peak, foot.max(1))


def _stance(
    x: int | np.ndarray, u: int | np.ndarray, t: np.ndarray
) -> np.ndarray:
    return np.asarray(x - 18 + 125 * ((u + 3) * 8 + t))


class _Walk(NamedTuple):
    x: np.ndarray
    step: np.ndarray
    across: np.ndarray
    along: np.ndarray


@cache
def _walk() -> _Walk:
    # Accelerating or reversing? It matters where the game is in its
    # eight-frame cycle. On release we can still slide to the next post.
    speed, phase, col = np.indices((7, 8, 125)).reshape(3, -1)
    x, u = col + 18, speed - 3
    steer = np.arange(-1, 2)[:, None]
    faster = (steer + u * (np.sign(u) == steer)).clip(-3, 3)
    v = np.where((steer != 0) & (phase == 0), faster, u)
    v *= (steer != 0) | (col % 4 != 0)
    dx = np.where(steer != 0, steer * abs(v), np.sign(v))
    after = _stance((x + dx).clip(18, 142), v, (phase + 1) % 8)

    # Steer once more six game frames from now. Nine plans on each axis.
    here = np.arange(x.size)[:, None]
    row = np.arange(_HEIGHTS.size)[:, None]
    plan = np.indices((3, 3)).reshape(2, -1)
    across, along = [], []
    for t in _FLIGHT[_DODGE, 0]:
        d = plan[int(t > 6)]
        here = after[d, here]
        row = (row + d - 1).clip(0, _HEIGHTS.size - 1)
        across.append(x[here].astype(np.int16))
        along.append(_HEIGHTS[row].astype(np.int16))
    return _Walk(x, after, np.stack(across, -1), np.stack(along, -1))


class _Wand:
    def __init__(self) -> None:
        self.walk = _walk()
        self.state = _stance(78, 0, _PHASES)
        self.row = np.full(8, _HEIGHTS.size - 1)
        self.u = self.v = np.zeros(8, int)
        self.cost = np.zeros(8)
        self.ink = np.full((_HEIGHTS.size + 2) * 160, -1)

    def match(self, f: np.ndarray, light: float) -> int:
        s = _stencils()
        view = (f.ravel() + 1.05) / light
        sites = np.flatnonzero(view[s.peak] >= s.light)
        seen = view[s.pixels[sites]]
        fits = (seen >= s.foot[sites]).all(1)
        i = sites[fits]
        if i.size:
            x, y = s.x[i], s.row[i]
            tall = (seen[fits] >= s.full[i]).all(1)
            # Two TV frames are pooled. Does the wand fit a game frame
            # earlier too, given its speed? Prefer at least one full wand.
            pos = x + 160 * y
            self.ink[pos] = tall
            prev = self.ink[pos[:, None] - (self.u + 160 * self.v)]
            self.ink[pos] = -1
            short = ~tall[:, None] & (prev != 1)
            delta = x[:, None] - self.walk.x[self.state]
            dist = abs(delta) + 2 * abs(y[:, None] - self.row)
            error = np.minimum(dist, 18) + 4 * (prev == -1) + 2 * short
            best = error.argmin(0)
            self.row = y[best]
            self.state += delta[best, _PHASES]
            cost = 0.9 * self.cost + error[best, _PHASES]
            self.cost = np.minimum(cost - cost.min(), 12)
        return int(self.cost.argmin())

    def step(self, dx: int, dy: int) -> None:
        for _ in range(4):
            prev = self.state
            self.state = self.walk.step[dx + 1, prev]
        self.u = self.walk.x[self.state] - self.walk.x[prev]
        row = (self.row + 3 * dy).clip(0, _HEIGHTS.size - 1)
        self.row = (row + dy).clip(0, _HEIGHTS.size - 1)
        self.v = self.row - row

    def insects(
        self, signal: np.ndarray, lanes: np.ndarray, p: int
    ) -> np.ndarray:
        """Find insects in the light left after removing the wand."""
        at, h = self.walk.x[self.state[p]], self.row[p]
        footprints = np.ravel_multi_index(
            ([h, h - self.v[p]], [at - 18, at - 18 - self.u[p]]),
            (_HEIGHTS.size, 125),
            mode="clip",
        )
        s = _stencils()
        # Erase just the wand's footprint in the two pooled frames.
        # An insect on the next row may still be visible beside it.
        covered = s.pixels[footprints][s.full[footprints] > 0]
        signal.flat[covered] = 0
        signal = lanes @ signal
        occupied = np.zeros((20, 85), bool)
        occupied[:, :84] = signal > 5
        bugs = []
        for a, b in spans(occupied.ravel()):
            row, i = divmod(int(a), 85)
            j = i + int(b - a)
            if signal[row, i:j].sum() >= 13:
                x = (i + j) * 80 / 84 - 0.5
                y, w = 8 + 9 * row, (j - i) * 80 / 84
                bugs.append((x, y, w))
        return np.asarray(bugs).reshape(-1, 3).T


def _follow(seen: np.ndarray, previous: np.ndarray, wand: int) -> np.ndarray:
    x, y, w = seen
    a, b, width, u, v, n, age = previous
    # It can change direction as it drops to the next row.
    reverses = ((x - a[:, None]) * u[:, None] < 0) & (y == b[:, None])
    error = (
        abs((a + u)[:, None] - x)
        + abs((b + v)[:, None] - y)
        + 0.5 * abs(width[:, None] - w)
        + 4 * reverses
    )
    pairs, lost, _ = associate(
        len(a),
        len(x),
        (
            (float(error[i, j] + age[i]), i, j, ())
            for i, j in zip(*np.where(error < 20), strict=True)
        ),
    )
    tracks = np.zeros((7, len(x)))
    tracks[:3] = seen
    for i, j, _ in pairs:
        gain = 0.6 if n[i] else 1
        tracks[3:6, j] = (
            u[i] + gain * (x[j] - a[i] - u[i]),
            v[i] + 0.35 * (y[j] - b[i] - v[i]),
            n[i] + 1,
        )
    # A moving insect can flicker out of both frames of an input.
    # Follow it for up to two more decisions in the bottom two rows.
    if len(lost):
        keep = [
            i
            for i in lost
            if b[i] >= 170
            and age[i] < 2
            and abs(u[i]) >= 1
            and 17 <= a[i] + u[i] <= 142
            and abs(wand - a[i]) <= 32
            and not ((y == b[i]) & (abs(x - a[i] - u[i]) <= width[i])).any()
        ]
        if keep:
            unseen = previous[:, keep]
            unseen[0] += unseen[3]
            unseen[6] += 1
            return np.column_stack((tracks, unseen))
    return tracks


def _reload(spark: np.ndarray, caps: np.ndarray) -> int:
    # A shot lights two adjacent lanes in a narrow column.
    ends = np.maximum(spark[:, :-4], spark[:, 4:])
    thin = spark[:, 2:-2] - ends
    both = np.minimum(spark[1:, 2:-2], spark[:-1, 2:-2])
    strength = np.minimum(both, np.maximum(thin[1:], thin[:-1]))
    row, j = divmod(int(strength.argmax()), 80)
    if strength[row, j] < 11:
        return 1
    x = (j + 2.5) * 160 / 84 - 0.5
    col = min(31, max(0, int((x - 16) // 4)))
    roof = max(np.flatnonzero(caps[:row, col]), default=-1)
    # Can't fire again until it hits something or leaves the garden.
    return int(1 + row - roof)


def _overlap(
    path: np.ndarray,
    target: np.ndarray,
    spread: np.ndarray,
    width: np.ndarray | float,
) -> np.ndarray:
    # Uniform uncertainty on either side of the forecast.
    error = abs(path[:, :, None] - target)
    both = np.minimum(2 * np.minimum(width, spread), width + spread - error)
    return np.maximum(0, both / (2 * spread))


class _Flight:
    def __init__(self, bugs: np.ndarray) -> None:
        x, y, self.width, u, v, track, self.age = bugs
        self.x = reflect(x + u * _FLIGHT / 4, 17, 141)
        self.y = reflect(y + v * _FLIGHT / 4, 7, 179)
        doubt = 0.1 + 0.5 * (abs(u) <= 1.2)
        self.dx = 1 + self.age + (track < 2) * 0.5 + doubt * _FLIGHT
        self.dy = 2 + 2 * self.age + 0.11 * _FLIGHT
        self.urgent = 1 + 0.02 * (y - 128).clip(0, 48)

    def collision(self, across: np.ndarray, along: np.ndarray) -> np.ndarray:
        d = _DODGE
        x = _overlap(across, self.x[d], self.dx[d], self.width + 3)
        y = _overlap(along, self.y[d], self.dy[d], 6)
        x /= 1 + self.age
        y /= 1 + 0.12 * _FLIGHT[d]
        return np.sqrt(x.reshape(9, -1) @ y.reshape(9, -1).T)

    def shoot(
        self, x: np.ndarray, y: np.ndarray, t: int, walls: np.ndarray
    ) -> np.ndarray:
        # Estimate when the shot and insect will cross. It travels
        # one lane per TV frame once launched.
        bugs = np.arange(self.width.size)
        height = self.y[t]
        for _ in range(2):
            aim = height
            dt = np.rint((y[:, None] - aim) / 9).astype(int)
            j = t + np.maximum(dt - 1, 0)
            height = self.y[j, bugs]
        miss = abs(x[:, None, None] - 1 - self.x[j, bugs])
        col = (x[:, None, None] - 17) // 4
        lo, hi = y[:, None] // 9, (aim // 9).astype(int) + 1
        costs = np.maximum(0, walls[lo, col] - walls[hi, col])
        width = self.width + 1.6
        wide = np.maximum(0, miss - width + 1) / 3
        chance = width / (width + 0.1 * self.dx[j, bugs] + wide**2)
        close = 1 / (1 + 0.48 * np.maximum(0, dt))
        hit = self.urgent * (chance * close / (1 + costs) ** 2)
        return (hit / (1 + 2 * np.maximum(0, 1 - dt))).max(2)


class Centipede(Atari):
    """Pick a firing lane we can escape after the shot."""

    task = "Centipede-v5"

    def _reset(self) -> None:
        self._wand = _Wand()
        self._caps = np.zeros((20, 32), bool)
        self._bugs = np.empty((7, 0))

    def _choose(self, p: int, t: int) -> tuple[int, int]:
        state = self._wand.state[p]
        walk = self._wand.walk
        if not self._bugs.size:
            return int(np.sign(78 - walk.x[state])), 1

        x, y = walk.across[state], walk.along[self._wand.row[p]]
        walls = np.zeros((21, 32), int)
        np.cumsum(self._caps, 0, out=walls[1:])
        flight = _Flight(self._bugs)
        worth = flight.shoot(x[:, t - 1], y[:, t - 1], t, walls)
        worth -= 2 * flight.collision(x, y)
        worth += (y.mean(1) - 176) / 6 - 0.0005 * abs(x[:, -1:] - 78)
        # At the wall, two plans can be the very same walk. Keep ties
        # from being decided by roundoff in the collision estimate.
        a, b = divmod(int(worth.round(9).argmax()), 9)
        return a // 3 - 1, b // 3 - 1

    def move(self, obs: np.ndarray, step: int) -> int:
        """See who's moving between the mushrooms, lead them and dodge."""
        background, lens, lanes = _garden()
        sky = obs[-1, :73]
        emit = lens @ sky
        stain = abs(sky - background @ emit)
        # A dark gap next to a mushroom can give a large residual.
        # Only count light we can actually see in that pixel.
        light = np.maximum(0, np.minimum(sky, stain) - 1.5)
        caps, spark = emit[:20, _CAPS], emit[20:]
        drawn = caps[caps > 33]
        ink = max(35, float(np.median(drawn)) - 3) if drawn.size else 45
        covered = (lanes @ light[:, _CAPS] > 5) | (spark[:, _CAPS] > 0.18 * ink)
        np.copyto(self._caps, caps > 0.6 * ink, where=~covered)
        p = self._wand.match(obs[-1], ink)
        self._bugs = _follow(
            self._wand.insects(light, lanes, p),
            self._bugs,
            self._wand.walk.x[self._wand.state[p]],
        )
        t = _reload(spark - lanes @ stain, self._caps)
        dx, dy = self._choose(p, t)
        self._wand.step(dx, dy)
        return with_fire(direction(dx, dy))
