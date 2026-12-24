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

"""Read the cube colors and plan hops in Q*bert.

The sides of the cubes stay fixed. Subtract them and the estimated color
of each top to find the moving sprites. Plan in units of one hop. A
cube is only safe if we can get off it before an enemy lands there.
"""

from functools import lru_cache

import numpy as np

from envpool.atari._controller import (
    FIRE,
    FOUR_WAY,
    LEFT,
    NOOP,
    UP,
    Atari,
)
from envpool.atari._paths import earlier_visits, walks
from envpool.atari._vision import groups

_TILES = tuple((r, c) for r in range(6) for c in range(r + 1))
_XY = np.array([
    (78 + 12 * d + (4 if d > 0 else 0), 35 + 29 * r + (r == 0))
    for r, c in _TILES
    for d in [2 * c - r]
])
_ADJACENT = np.array([
    [
        _TILES.index(p) if p in _TILES else -1
        for p in ((r - 1, c), (r + 1, c + 1), (r - 1, c - 1), (r + 1, c))
    ]
    for r, c in _TILES
])

_DISTANCE = abs(
    np.subtract.outer([c for r, c in _TILES], [c for r, c in _TILES])
) + abs(
    np.subtract.outer([r - c for r, c in _TILES], [r - c for r, c in _TILES])
)


@lru_cache(maxsize=128)
def _routes(tile: int, depth: int) -> tuple[np.ndarray, np.ndarray]:
    paths = walks(_ADJACENT, [tile], depth + 1)[:, 1:]
    return paths, earlier_visits(paths).sum(2)


def _area(n: int, out: int) -> np.ndarray:
    edges = np.linspace(0, n, out + 1)[:, None]
    x = np.arange(n)
    return np.maximum(
        0, np.minimum(edges[1:], x + 1) - np.maximum(edges[:-1], x)
    ) * (out / n)


@lru_cache
def _tops(raw: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Each diamond's five scanlines are 4, 12, 20, 12 and 4 pixels wide.
    masks = np.zeros((len(_XY), 210, 160))
    for tile, (x, y) in zip(masks, _XY, strict=True):
        for j in range(-2, 3):
            w = 10 - 4 * abs(j)
            tile[y + j, x - w : x + w] = 1
    if not raw:
        masks = _area(210, 84) @ masks @ _area(160, 84).T
    alpha = masks.max(0).astype(np.float32)
    index = masks.argmax(0)
    # Use the most fully covered pixels on each cube to estimate its color.
    probes = masks.reshape(len(_XY), -1).argsort(axis=1)[:, -10:]
    return index, alpha, probes


class Qbert(Atari):
    """Paint the pyramid, planning one hop per landing."""

    task = "Qbert-v5"
    actions = (NOOP, FIRE, *FOUR_WAY)
    supports_raw = True

    def _reset(self) -> None:
        """Learn the static background from the opening board."""
        self._ids, self._alpha, self._probes = _tops(self.raw)
        self._sx, self._sy = (1.0, 1.0) if self.raw else (84 / 160, 0.4)
        self._walls: np.ndarray | None = None
        self._goal = 0.0
        self._tile = -1
        self._landing: tuple[int, int, np.ndarray, float] | None = None
        self._undo = 0
        self._queued = 0
        self._cmd = NOOP
        self._last = -64
        self._seen = -64
        self._enemy_seen = -64
        self._change = -64
        self._snake = False
        self._bonus, self._bonus_seen = -1, -1
        self._foe = 0
        self._tempo = 64
        self._pausing = False
        self._riding = -512
        self._x, self._y = map(float, _XY[0])

    def _read(self, obs: np.ndarray) -> bool:
        f = obs[0 if self.raw else -1].astype(np.float32)
        # A patch of the outer cube's side is never obscured by a sprite.
        side = float(f[int(198 * self._sy), int(14 * self._sx)])
        if self._walls is None:
            if not side:
                return False
            color = np.median(
                f.ravel()[self._probes[:, -1]]
                / self._alpha.ravel()[self._probes[:, -1]]
            )
            self._walls = (f - color * self._alpha) / side
            self._walls[: int(32 * self._sy)] = 0
        surface = self._walls * side
        tops = (f - surface).ravel()[self._probes] / self._alpha.ravel()[
            self._probes
        ]
        self._colors = np.median(tops, axis=1)
        # The score is printed in the target color. It disappears near
        # the apex, and the whole screen flashes at the end of a board.
        # Check for both ink and black background before updating.
        tv = obs if self.raw else obs[-1:]
        if self.raw:
            digits, paper, ink = (
                tv[:, 6:13, 32:48],
                tv[:, 12, 29],
                tv[:, 11, 70],
            )
        else:
            digits, paper, ink = tv[:, 2:5, 18:26], tv[:, 4, 16], tv[:, 4, 36]
        if ink.any() and not paper.any() and digits.any():
            # This stroke of the last digit (0 or 5) covers 35% of
            # pixel (4, 36) after downsampling.
            self._goal = float(ink[0]) / (1 if self.raw else 0.35)
        board = surface + self._colors[self._ids] * self._alpha
        moving = abs(f - board) > (2 if self.raw else 4)
        moving[: round(14 * self._sy)] = False
        moving[: round(31 * self._sy), : round(66 * self._sx)] = False
        disks = slice(int(137 * self._sy), round(141 * self._sy))
        self._disks = (
            np.max(f[disks, : round(20 * self._sx)]) > 25,
            np.max(f[disks, round(140 * self._sx) :]) > 25,
        )
        moving[disks, : round(21 * self._sx)] = False
        moving[disks, round(138 * self._sx) :] = False
        j, i = np.nonzero(moving)
        ids = groups(j, i, dx=2, dy=3 if self.raw else 2)
        count = np.bincount(ids)
        xmin = np.full(len(count), 999)
        ymin = xmin.copy()
        xmax = -xmin
        ymax = -xmin
        for val, low, high in ((i, xmin, xmax), (j, ymin, ymax)):
            np.minimum.at(low, ids, val)
            np.maximum.at(high, ids, val)
        bright = np.zeros(len(count))
        flat = board[j, i] < 2
        np.maximum.at(bright, ids[flat], f[j[flat], i[flat]])
        width = (xmax - xmin + 1) / self._sx
        significant = (count >= (16 if self.raw else 4)) & (width >= 4)
        self._sprites = np.array([
            (xmin + xmax + 1) * 0.5 / self._sx,
            (ymax + 1) / self._sy,
            (ymax - ymin + 1) / self._sy,
            bright,
        ])[:, significant]
        return True

    def _track(self, t: int) -> bool:
        x, y, h, color = self._sprites
        if not x.size:
            return False
        dt = t - self._seen
        late = t - self._last >= 27
        hint = abs(x - self._x) + 0.55 * abs(y - self._y)
        if late and dt <= 24:
            cx, cy = _XY[self._queued]
            hint = np.minimum(hint, 3 + abs(x - cx) + abs(y - cy))
        walk = np.maximum(0, hint - dt * 1.5)
        if self.raw:
            miss = (color != 181) * 60
        else:
            # After a fall, a flashing disc can be closer to our last
            # sighting than Q*bert. It looks just as bright but is shorter.
            tint = np.minimum(abs(color - 107), 4.0)
            miss = np.where((h < 9) | (color > 116), 40, tint)
        loss = 3 * walk + abs(h - 18) + miss
        hero = int(np.argmin(loss))
        self._enemies = self._sprites[:, np.arange(len(x)) != hero]
        if loss[hero] > 22:
            return False
        self._x, self._y = x[hero], y[hero]
        self._seen = t
        return True

    def _identify(self, t: int) -> None:

        x, y, h, color = self._enemies
        recent = t - self._enemy_seen < 32
        dx = abs(x - _XY[:, 0, None])
        dy = abs(y + 4 - _XY[:, 1, None])
        error = dx * 2 + dy
        tile = error.argmin(0)
        err = error[tile, np.arange(x.size)]
        plausible = (
            (y > 30)
            & (h < 29)
            & (color < (230 if self.raw else 170))
            & (err <= 28)
        )
        # Keep sight of a snake even while we're chasing a bonus.
        green = (color == 50) if self.raw else ((color >= 97) & (color <= 99))
        bonuses = np.flatnonzero(plausible & green)
        if bonuses.size:
            self._bonus = int(tile[bonuses[err[bonuses].argmin()]])
            self._bonus_seen = t
        possible = np.flatnonzero(plausible & ~green)
        if not possible.size:
            return
        loss = err + 10 * recent * _DISTANCE[tile, self._foe]
        pick = possible[loss[possible].argmin()]
        i = int(tile[pick])
        if not recent or _DISTANCE[i, self._foe] > 1:
            self._change = t
        if i != self._foe:
            dt = t - self._change
            if 12 <= dt <= 68:
                self._tempo = round(0.4 * self._tempo + 0.6 * dt)
            self._change = t
        self._enemy_seen, self._foe = t, i
        self._snake = bool(
            h[pick] >= 14 and (not self.raw or color[pick] == 146)
        )

    depth = 6
    hunt = 4.0
    lure = 7.0
    early = 8.0
    guard = 1.0
    hop = 30.0

    def _work(self, t: int, at: int) -> np.ndarray:
        """Look back at the tile we've just uncovered."""
        work = abs(self._colors - self._goal) > 7
        here = True  # If its old color was hidden, assume we just painted it.
        if self._landing is not None:
            then, prev, old, goal = self._landing
            if abs(goal - self._goal) > 7 or (old != work).sum() > 6:
                self._undo = 0
            elif prev == at:
                here = bool(old[at])
            elif t - then < 128 and _DISTANCE[prev, at] == 1:
                here = bool(old[at])
                if not old[prev]:
                    # Did a finished tile stay painted when we stepped on it?
                    if not work[prev]:
                        self._undo = max(0, self._undo - 1)
                    elif (
                        abs(self._colors - self._colors[prev]) <= 3
                    ).sum() >= 2:
                        self._undo = min(3, self._undo + 1)
        work[at] = here
        self._landing = t, at, work.copy(), self._goal
        work[at] = bool(self._undo and not here)
        return work

    def _plan(self, t: int, at: int) -> int:
        paths, earlier = _routes(at, self.depth)
        work = self._work(t, at)
        if self._undo:
            paint = np.where(work[paths] ^ (earlier % 2 != 0), 1, -1)
        else:
            paint = work[paths] & (earlier == 0)
        k = np.arange(1, self.depth + 1)
        weights = 0.96 ** (k - 1)
        merit = (paint * weights).sum(1)
        remaining = _DISTANCE @ work
        left = remaining[paths[:, -1]] - (
            paint * _DISTANCE[paths[:, -1:], paths]
        ).sum(1)
        merit -= 0.09 * left
        if self._undo:
            # Estimate the hops left to finish. On these boards, even a
            # route to the last unfinished cube can undo previous work.
            todo = work.sum() - paint.cumsum(1)
            finish = np.where(todo == 0, k, self.depth + todo[:, -1:]).min(1)
            merit = 0.12 * merit - 1.4 * finish
        if self._bonus_seen >= max(0, t - 16):
            merit += self.hunt * (
                ((paths == self._bonus) * 0.6 ** (k - 1)).max(1)
            )
        if self._enemy_seen >= max(0, t - 128):
            d = _DISTANCE[self._foe]
            # If it's still here for longer than expected, it could leave
            # at any moment. If it's out of sight, it may already have left.
            until = max(self._enemy_seen, self._change + self._tempo) - t
            # A cube remains dangerous until we have jumped clear of it.
            clear = self.hop * k + 28 + self.early
            reach = np.maximum(0, 1 + np.floor((clear - until) / self._tempo))
            possible = d <= reach[:, None]
            if not self._snake:
                possible &= _XY[:, 1] >= _XY[self._foe, 1]
            unsafe = possible[k - 1, paths]
            penalty = self.guard * (0.56 ** (k - 2))
            if self._snake:
                launches = np.zeros(len(work), bool)
                launches[[10, 14]] = self._disks
                escape = launches[paths] & ~unsafe
                merit += self.lure * (escape * weights).max(1)
                unsafe &= escape.cumsum(1) == 0
            if self._undo:
                unsafe &= k <= finish[:, None]
            # A safe first hop can lead into a corner. When a snake
            # is chasing us, rank routes by their first unsafe landing.
            look = 3 if self._snake else 1
            merit -= 100 * (unsafe[:, :look] * k[look - 1 :: -1]).max(1)
            merit -= (unsafe * penalty).sum(1)
        landing = paths[np.argmax(merit), 0]
        return int(np.argmax(_ADJACENT[at] == landing))

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose the next cube just as Q*bert lands."""
        t = step * self.skip
        # Release after launching. Held through a disc ride or board
        # change, an upward command makes us jump right off the apex.
        if t - self._last >= 16:
            self._cmd = NOOP
        if not self._read(obs) or not self._track(t):
            return self._cmd
        self._identify(t)
        dt = t - self._last
        cx, cy = _XY.T
        distance = np.maximum(1.5 * abs(cx - self._x), abs(cy - self._y))
        at = int(distance.argmin())
        if distance[at] >= 7:
            return self._cmd
        if t - self._riding < 360:
            if at == 0:
                self._riding = -512
            else:
                return self._cmd
        if at == self._tile and dt < 42 and not self._pausing:
            return self._cmd
        if (
            self._snake
            and t - self._enemy_seen <= 24
            and at in (10, 14)
            and self._disks[int(at == 14)]
        ):
            if _DISTANCE[self._foe, at] > 1:
                self._pausing = True
                self._cmd = NOOP
                return NOOP
            self._riding = self._last = t
            self._cmd = LEFT if at == 10 else UP
            return self._cmd
        self._pausing = False
        direction = self._plan(t, at)
        self._queued = _ADJACENT[at, direction]
        self._cmd = FOUR_WAY[direction]
        self._tile, self._last = at, t
        return self._cmd
