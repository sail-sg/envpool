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

"""Plan routes in Ms. Pac-Man.

Between junctions a ghost usually keeps its heading. At a fork we may
see too few pixels to tell which way it turned. Split its probability
between the exits and score our route by the chance we meet. A power
pellet on the way can turn a dangerous encounter into a ghost bonus.
"""

from functools import lru_cache

import numpy as np

from envpool.atari._controller import (
    DOWN,
    EIGHT_WAY,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    Atari,
)
from envpool.atari._paths import first_visits, walks
from envpool.atari._vision import groups

# At the seam between the two halves of the screen, there is an extra
# four-pixel gap between dots.
_X = np.r_[2:80:8, 86:160:8]
_Y = np.arange(8, 170, 12)
_WIDTH = len(_X)
_CX, _CY = (a.ravel() for a in np.meshgrid(_X, _Y))
_INDEX = np.arange(len(_CX))
_MIRROR = _INDEX.reshape(-1, _WIDTH)[:, ::-1].ravel()
_LAIR = (_CY > 56) & (_CY < 104) & (abs(_CX - 80) < 17)
_LAYOUT = _INDEX.reshape(len(_Y), -1)
_DIRS = (UP, RIGHT, DOWN, LEFT)
_STEPS = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)])
_NEXT = np.stack(
    [
        np.roll(_LAYOUT, -d, axis).ravel()
        for axis, d in ((0, -1), (1, 1), (0, 1), (1, -1))
    ],
    1,
)
_DX = (_CX[_NEXT] - _CX[:, None] + 80) % 160 - 80
_DY = _CY[_NEXT] - _CY[:, None]
_LENGTH = abs(_DX) * 1.5 + abs(_DY)
_MID_X, _MID_Y = ((_CX[:, None] + _DX * 0.5) % 160), (_CY[:, None] + _DY * 0.5)
_POWER = np.isin(_CY, [20, 152]) & np.isin(_CX, [10, 150])
_INF = 10000
_DISCOUNT = 0.95 ** np.arange(14)


class _Maze:
    """Shortest travel times along the aisles, including the tunnels."""

    def __init__(self, links: np.ndarray):
        self.open = links.any(1)
        cost = np.where(links, _LENGTH, _INF)
        d = np.full((len(links), len(links)), _INF, dtype=np.int16)
        d[_INDEX[:, None], _NEXT] = cost
        np.fill_diagonal(d, 0)
        for row in _INDEX[self.open]:
            np.minimum(d, d[row] + d[:, row, None], out=d)
        self.dist = d
        self._src, self.heading = i, k = np.nonzero(links)
        self._unit = _STEPS[k]
        edges = np.full_like(_NEXT, -1)
        edges[i, k] = np.arange(len(i))
        self.dest = _NEXT[i, k]
        self.length = _LENGTH[i, k].astype(np.int16)
        self.reverse = edges[self.dest, (k + 2) % 4]
        dead_end = links.sum(1) == 1

        # Each ghost advances through the same network of aisles.
        # Time is measured in units of half a tile.
        dt = self.length // 6
        choices = edges[self.dest]
        legal = (choices >= 0) & (
            (choices != self.reverse[:, None]) | dead_end[self.dest, None]
        )
        self._successors = np.where(legal, choices, -1)
        probability = legal / legal.sum(1, keepdims=True)
        mass = np.zeros((49, len(i), len(_INDEX)), np.float32)
        mass[dt, np.arange(len(i)), self.dest] = 1
        for t in range(2, len(mass)):
            for j in range(4):
                prior = mass[np.maximum(0, t - dt), choices[:, j]]
                mass[t] += prior * probability[:, j, None]
        mass[0, np.arange(len(i)), i] = 1
        # Contact is possible when we get there up to a tile early
        # or late. Include encounters midway along a corridor.
        halo = mass.copy()
        for offset in (1, 2):
            halo[offset:] += mass[:-offset]
            halo[:-offset] += mass[offset:]
        np.minimum(halo, 1, out=halo)
        halo *= 255
        self.contact = halo.astype(np.uint8)

        self._walks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def locate(
        self, x: np.ndarray, y: np.ndarray, h: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Project each sprite onto the nearest segment. Break ties in
        # favor of the segment matching its observed heading.
        dx = ((x[..., None] - _CX[self._src] + 80) % 160 - 80) * 1.5
        dy = y[..., None] - _CY[self._src]
        vx, vy = self._unit.T
        along = dx * vx + dy * vy
        d = np.clip(along, 0, self.length)
        cost = abs(along - d) + abs(dx * vy - dy * vx)
        edge = (cost + 2 * (self.heading != h[..., None])).argmin(-1)
        return edge, np.take_along_axis(d, edge[..., None], -1)[..., 0]

    def routes(self, edge: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if edge not in self._walks:
            paths = walks(
                self._successors,
                [edge, int(self.reverse[edge])],
                len(_DISCOUNT),
            )
            self._walks[edge] = (
                paths,
                first_visits(self.dest[paths]),
                self.length[paths].cumsum(1),
            )
        return self._walks[edge]


@lru_cache(maxsize=4)
def _graph(packed: bytes) -> _Maze:
    return _Maze(np.frombuffer(packed, bool).reshape(_NEXT.shape))


class MsPacman(Atari):
    """Clear dots and line up power-pill runs before the ghosts close in."""

    task = "MsPacman-v5"
    actions = (NOOP, *EIGHT_WAY)
    supports_raw = True

    def _reset(self) -> None:
        self._maze: _Maze | None = None
        self._sx, self._sy = (1.0, 1.0) if self.raw else (0.525, 0.4)
        self._x, self._y = 80.0, 104.0
        self._heading = 3
        self._last_x, self._last_y = self._x, self._y
        self._cmd = LEFT
        self._enemies = np.empty((0, 7))
        self._now = 0

    def _probe(
        self, x: np.ndarray, y: np.ndarray, field: np.ndarray
    ) -> np.ndarray:
        i = (((x - 0.25) % 160) * self._sx).astype(int)
        j = ((y - 0.25) * self._sy).astype(int)
        return field[j, i]

    def _decode(self, f: np.ndarray) -> bool:
        counts = np.bincount(f.ravel(), minlength=256)
        bg = counts.argmax()
        counts[bg] = 0
        wall = counts.argmax()
        if abs(wall - bg) < 15:
            return False
        contrast = (f.astype(np.float32) - bg) / (wall - bg)
        free = (
            np.minimum(
                self._probe(_CX, _CY - 2, contrast),
                self._probe(_CX, _CY + 3, contrast),
            )
            < 0.87
        )
        free |= free[_MIRROR] | _POWER
        free[_LAIR] = False
        seam = self._probe(_MID_X, _MID_Y, contrast) < 0.82
        seam |= seam[_MIRROR][:, [0, 3, 2, 1]]
        links = seam & free[:, None] & free[_NEXT] & (abs(_DY) <= 12)
        links &= links[_NEXT, [2, 3, 0, 1]]
        if links.sum() < 200:
            return False
        self._maze = _graph(links.tobytes())
        self._bg, self._wall = int(bg), int(wall)
        # Only sample a pellet as eaten while the original outer
        # wall is on screen. Win and death animations can blank the maze.
        self._checks = np.unravel_index(
            np.flatnonzero(f[1::8, :2] == wall), f[1::8, :2].shape
        )

        self._dots = self._maze.open & (abs(_CX - 80) < 76)
        colors = (
            [200, 198, 84, 180, 66, 214]
            if self.raw
            else [110, 131, 151, 132, 109, 214]
        )
        self._hues = np.isin(np.arange(256), colors)
        self._backdrop = f.copy()
        self._backdrop[self._backdrop == colors[0]] = bg
        self._xs = (np.arange(f.shape[1]) + 0.5) / self._sx
        self._ys = (np.arange(f.shape[0]) + 0.5) / self._sy
        self._powered = -10000
        return True

    def _sprites(self, f: np.ndarray) -> np.ndarray:
        # Look for horizontal bands of solid color, for instance the
        # stripe under a ghost's eyes.
        self._backdrop[f == self._bg] = self._bg
        center = f[:, 1:-1]
        valid = self._hues[center] & (center != self._backdrop[:, 1:-1])
        stripe = valid & (center == f[:, 2:]) & (center == f[:, :-2])
        if self.raw:
            stripe = stripe[:, 2:-2] & stripe[:, :-4] & stripe[:, 4:]
        j, i = np.nonzero(stripe)
        i += 3 if self.raw else 1
        # Group nearby bands of the same shade. Keep distinct shades
        # separate where two ghosts pass one another.
        shades = f[j, i].astype(int)
        c = j + len(f) * shades
        perm = np.argsort(c, kind="stable")
        ids = groups(c[perm], i[perm], dx=2, dy=1)
        n = np.bincount(ids)
        x = np.bincount(ids, self._xs[i[perm]]) / n
        y = np.bincount(ids, self._ys[j[perm]]) / n - 2
        tint = np.bincount(ids, shades[perm]) / n
        return np.column_stack([x, y, tint])

    def _track(self, f: np.ndarray) -> None:
        objs = self._sprites(f)
        xs, ys, _ = objs.T
        target = 210 if self.raw else 167
        j, i = np.nonzero(f == target if self.raw else (f > 151) & (f <= 167))
        if i.size:
            dx = (self._xs[i] - self._x + 80) % 160 - 80
            dy = self._ys[j] - self._y
            proximity = (
                abs(dx) * 1.5 + abs(dy) + abs(f[j, i].astype(float) - target)
            )
            k = proximity.argmin()
            nearby = (abs(dx - dx[k]) < 8) & (abs(dy - dy[k]) < 11)
            self._x = float((self._x + dx[nearby].mean()) % 160)
            self._y += float(dy[nearby].mean())

        # Hold the last reliable heading through a few ambiguous pixels.
        dx = (self._x - self._last_x + 80) % 160 - 80
        dy = self._y - self._last_y
        if max(abs(dx), abs(dy)) >= 3:
            self._heading = self._direction(dx, dy)
            self._last_x, self._last_y = self._x, self._y

        seen = objs[~((abs(xs - 80) < 13) & (ys > 64) & (ys < 96)), :3]
        x, y, ink = seen.T
        memory = self._enemies
        heading = np.full(len(seen), -1)
        history = seen[:, :2].copy()
        if memory.size and x.size:
            u, v, c, _, last, *_ = memory.T
            dist = abs((x - u[:, None] + 80) % 160 - 80) * 1.5 + abs(
                y - v[:, None]
            )
            prev = (dist + 0.1 * abs(c[:, None] - ink)).argmin(0)
            ok = dist[prev, np.arange(len(x))] < 15
            heading[ok] = last[prev[ok]]
            history[ok] = memory[prev[ok], -2:]
            for i in np.flatnonzero(ok):
                dx = (x[i] - history[i, 0] + 80) % 160 - 80
                dy = y[i] - history[i, 1]
                if max(abs(dx), abs(dy)) >= 3.5:
                    heading[i] = self._direction(dx, dy)
                    history[i] = seen[i, :2]
            memory = np.delete(memory, np.unique(prev[ok]), axis=0)
        alive = self._now - memory[:, 3] < 12
        new = np.column_stack([
            seen,
            np.full(len(x), self._now),
            heading,
            history,
        ])
        self._enemies = np.vstack([memory[alive], new])

    @staticmethod
    def _direction(dx: float, dy: float) -> int:
        if abs(dx) * 1.5 > abs(dy):
            return 1 if dx > 0 else 3
        return 2 if dy > 0 else 0

    risk = 32.0
    hunt = 55.0
    finish = 0.05
    inertia = 0.8
    frightened = 360

    def _plan(self) -> int:
        maze = self._maze
        assert maze is not None
        x, y, c, seen, h, *_ = self._enemies.T
        edges, used = maze.locate(
            np.append(x, self._x),
            np.append(y, self._y),
            np.append(h, self._heading),
        )
        edge = int(edges[-1])
        paths, fresh, duration = maze.routes(edge)
        tiles = maze.dest[paths]
        rows = np.arange(len(tiles))[:, None]
        passed = np.where(
            paths[:, 0] == edge, used[-1], maze.length[edge] - used[-1]
        )
        t = duration - passed[:, None]
        dots = self._dots[tiles] & fresh
        pill = dots & _POWER[tiles]
        merit = (dots + 2.0 * pill) @ _DISCOUNT
        if len(x):
            lit = pill.cumsum(1) > 0
            blue = abs(c - (66 if self.raw else 109)) < 0.5
            hue = np.array([84, 180, 198] if self.raw else [151, 132, 131])
            speed = np.where(
                blue,
                0.51,
                np.where(c == hue[0], 0.78, np.where(c == hue[1], 0.68, 0.9)),
            )
            moves = (t + self._now - seen[:, None, None]) * speed[:, None, None]
            fwd = edges[:-1, None, None]
            rev = maze.reverse[fwd]

            def overlaps(e: np.ndarray, first: np.ndarray) -> np.ndarray:
                k = (
                    ((moves + first[:, None, None]) / 6)
                    .round()
                    .astype(int)
                    .clip(0, 48)
                )
                return maze.contact[k, e, tiles].astype(np.float32) * (
                    1 / 255.0
                )

            direct = overlaps(fwd, used[:-1])
            reverse = overlaps(rev, maze.length[edges[:-1]] - used[:-1])
            unsure = np.where(h < 0, 0.5, 0.04)[:, None, None]
            encounter = direct * (1 - unsure) + reverse * unsure
            scared = lit | (
                blue[:, None, None]
                & (t < self.frightened + self._powered - self._now)
            )
            upside = self.hunt * scared
            danger = ~scared
            chance = encounter * _DISCOUNT
            merit += (upside * chance).max(2).sum(0)
            merit -= self.risk * (danger * chance).max(2).sum(0)

        if self._dots.any():
            remaining = np.tile(self._dots, (len(paths), 1))
            remaining[rows, tiles] = False
            closest = np.where(remaining, maze.dist[tiles[:, -1]], _INF).min(1)
            merit += np.where(closest == _INF, 100, -self.finish * closest)
        merit += self.inertia * (paths[:, 0] == edge)
        chosen = int(merit.argmax())
        d = paths[chosen, 0 if t[chosen, 0] > 6 else 1]
        return _DIRS[maze.heading[d]]

    def move(self, obs: np.ndarray, step: int) -> int:
        self._now = step * self.skip
        f = obs[0 if self.raw else -1, : round(170 * self._sy)]
        if self._maze is None and not self._decode(f):
            return LEFT
        self._track(f)
        assert self._maze is not None
        if np.mean(f[1::8, :2][self._checks] == self._wall) > 0.8:
            dots = self._probe(_CX, _CY, f) != self._bg
            if np.count_nonzero(self._maze.open & dots & ~self._dots) > 100:
                self._decode(f)
            else:
                self._dots &= dots | _POWER
                close = (
                    _POWER
                    & self._dots
                    & (abs(_CX - self._x) < 3)
                    & (abs(_CY - self._y) < 4)
                )
                if close.any():
                    self._powered = self._now
                    self._dots[close] = False

        elif self._dots.sum() < 20:
            if not self._decode(f):
                return LEFT
        if self._now % 4 == 0:
            self._cmd = self._plan()
        return self._cmd
