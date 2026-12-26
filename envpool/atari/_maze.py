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
from envpool.atari._paths import Aisles
from envpool.atari._vision import SpriteLocator, bitmap, groups, pooled_poses

# At the seam between the two halves of the screen, there is an extra
# four-pixel gap between dots.
_X = np.r_[2:80:8, 86:160:8]
_Y = np.arange(8, 170, 12)
_WIDTH = len(_X)
_CX, _CY = (a.ravel() for a in np.meshgrid(_X, _Y))
_INDEX = np.arange(len(_CX))
_MIRROR = _INDEX.reshape(-1, _WIDTH)[:, ::-1].ravel()
_LAYOUT = _INDEX.reshape(len(_Y), -1)
_DIRS = (UP, RIGHT, DOWN, LEFT)
_MAX_GAP = 12  # TV frames between sightings
_NEXT = np.stack(
    [
        np.roll(_LAYOUT, -d, axis).ravel()
        for axis, d in ((0, -1), (1, 1), (0, 1), (1, -1))
    ],
    1,
)
_DY = _CY[_NEXT] - _CY[:, None]
_POWER = np.isin(_CY, [20, 152]) & np.isin(_CX, [10, 150])
_INF = 10000
_DISCOUNT = 0.95 ** np.arange(14)


# Red, pink, cyan, orange, blue, flashing. Read the first channel
# in Raw. In the smaller image pink is one shade brighter than orange.
_TV = (200, 198, 84, 180, 66, 214)
_FRUIT = 256
_BANANA = _FRUIT + 1
_PLAYER = _BANANA + 1
_BANANA_RED = 195
_GRAY = (110, 132, 151, 131, 109, 214)


@lru_cache(maxsize=1)
def _faces(background: int) -> tuple[SpriteLocator, np.ndarray]:
    # A shrunken blue ghost needn't contain a single blue-gray pixel.
    # Print the two expressions we photographed on TV, including what
    # they'd look like pooled with a nearby pose in the previous frame.
    normal, scared = bitmap(
        "3c7e93db93ffffffff55 3c7edbc9ffffdba5ffaa", (2, 10, 8)
    )
    photos = []
    shades = []
    for ink in sorted(_GRAY):
        face = scared if ink in _GRAY[4:] else normal
        pair = np.stack([face, face[:, ::-1]])
        pooled = pooled_poses(np.where(pair, ink, background), background)
        inside = np.unique(pooled[:, 1:-1], axis=0)
        photos.append(inside)
        shades.extend([ink] * len(inside))
    # The bottom-right icon gave us a clean photograph of each fruit.
    masks = bitmap(
        "981412264f6ff6f0 3c765e7a6e3c3418 7e7effffbfbf5e7e "
        "bd9999a5a54242a5 1054fefefebebe5c 08183c3c3c5e5e6e 010103070f1e3e7c",
        (7, 8, 8),
    )
    grays = np.array([90, 90, 129, 148, 90, 132, 150])
    photos.append(np.where(masks, grays[:, None, None], background))
    shades.extend([_FRUIT] * (len(masks) - 1) + [_BANANA])

    # With her mouth open she can be too thin to leave even one
    # yellow pixel after resizing. Add her poses (closed to
    # open) to the same atlas as the ghosts.
    left, down = bitmap(
        "3a7df6fefefefefe7c38 3a7d761e06061e7e7c38 3a1d160e06060e1e1c38 "
        "3a7dfefafefefefe7c38 3a7deeeaeeeec6c64400 3a7deeeaeec6c6820000",
        (2, 3, 10, 8),
    )
    poses = np.concatenate([left, left[:, :, ::-1], down, down[:, ::-1, ::-1]])
    photos.append(np.where(poses[:, 1:-1], 167, background))
    shades.extend([_PLAYER] * len(poses))
    locator = SpriteLocator(np.concatenate(photos), tops=np.arange(2, 158))
    return locator, np.asarray(shades)


@lru_cache(maxsize=4)
def _graph(packed: bytes) -> Aisles:
    links = np.frombuffer(packed, bool).reshape(_NEXT.shape)
    return Aisles(
        np.where(links, _NEXT, -1),
        _CX,
        _CY,
        xscale=1.5,
        tick=6,
        lookahead=len(_DISCOUNT),
    )


_LAP = 228


def _circuit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # We saw fruit go clockwise around the pen. Measure distance along
    # that rectangle in TV lines from the top left. The diagonal
    # separates the outbound half from the return half.
    dx, dy = (x - 58) * 1.5, y - 56
    along = np.where(48 * dx >= 66 * dy, dx + dy, _LAP - dx - dy)
    radius = np.maximum(abs(x - 80) / 22, abs(y - 80) / 24)
    return along, radius


_ALONG, _RADIUS = _circuit(_CX, _CY)
_LAIR = _RADIUS < 1
_ON_CIRCUIT = _RADIUS == 1


_PILLS = np.flatnonzero(_POWER)
_BITS = 1 << np.arange(len(_PILLS))


@lru_cache(maxsize=4)
def _exposure(maze: Aisles) -> np.ndarray:
    """Rate each dot by how far it is from a remaining power pill."""
    left = (np.arange(1 << len(_PILLS))[:, None] & _BITS) != 0
    distance = np.where(left[:, :, None], maze.dist[_PILLS], np.inf).min(1)
    # Cap the penalty at about half a screen's width from safety
    # (120 TV lines after scaling horizontal distances by 1.5).
    return np.minimum(1.0, distance / 121).astype(np.float32)


class MsPacman(Atari):
    """Clear dots and line up power-pill runs before the ghosts close in."""

    task = "MsPacman-v5"
    actions = (NOOP, *EIGHT_WAY)
    supports_raw = True

    def _reset(self) -> None:
        self._maze: Aisles | None = None
        self._sx, self._sy = (1.0, 1.0) if self.raw else (0.525, 0.4)
        self._x, self._y = 80.0, 104.0
        self._heading = 3
        self._last_x, self._last_y = self._x, self._y
        self._cmd = LEFT
        self._movers = np.empty((0, 7))
        self._now = 0
        self._fruit = b""
        self.frightened = 540
        self._colors = _TV if self.raw else _GRAY
        self._pace_after_pill = 0.30 if self.raw else 0.42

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
        # The walls occupy whole tiles in all four mazes. Look off
        # center to miss the pellet and use the other side of the
        # maze to see past a character.
        floor = f == bg
        free = self._probe(_CX, _CY - 2, floor) | self._probe(
            _CX, _CY + 3, floor
        )
        free |= free[_MIRROR] | _POWER
        free[_LAIR] = False
        if self._maze is not None:
            # During a win animation we can see two mazes pooled
            # together. Different layouts share at most 130 floor
            # tiles. Fresh boards showed ≥148 occupied tile centers.
            occupied = self._probe(_CX, _CY, f) != bg
            if np.count_nonzero(free & occupied) < 140:
                return False
        links = free[:, None] & free[_NEXT] & (abs(_DY) <= 12)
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
        self._tags = np.full(256, -1, int)
        self._tags[list(self._colors)] = self._colors
        if self.raw and _BANANA_RED not in (wall, bg):
            self._tags[_BANANA_RED] = _BANANA
        self._backdrop = f.copy()
        self._xs = (np.arange(f.shape[1]) + 0.5) / self._sx
        self._ys = (np.arange(f.shape[0]) + 0.5) / self._sy
        self._powered = -10000
        self._approached: set[int] = set()
        return True

    def _sprites(self, f: np.ndarray) -> np.ndarray:
        # Look for horizontal bands of solid color, for instance the
        # stripe under a ghost's eyes.
        self._backdrop[f == self._bg] = self._bg
        center = f[:, 1:-1]
        valid = center != self._backdrop[:, 1:-1]
        stripe = valid & (center == f[:, 2:]) & (center == f[:, :-2])
        if self.raw:
            # Ghosts have a wide stripe. The tip of a banana is narrower.
            wide = stripe[:, :-4] & stripe[:, 4:]
            stripe = stripe[:, 2:-2] & (wide | (center[:, 2:-2] == _BANANA_RED))
        j, i = np.divmod(np.flatnonzero(stripe), stripe.shape[1])
        i += 3 if self.raw else 1
        # Group nearby bands of the same shade. Keep distinct shades
        # separate where two ghosts pass one another.
        shades = self._tags[f[j, i]]
        known = shades >= 0
        j, i, shades = j[known], i[known], shades[known]
        if not self.raw:
            locate, tint = _faces(self._bg)
            y, x, k = locate(f)
            if x.size:
                # Vote at the same height as the bands above.
                i = np.concatenate([i, ((x + 4) * self._sx).astype(int)])
                j = np.concatenate([j, ((y + 6) * self._sy).astype(int)])
                shades = np.concatenate([shades, tint[k]])
        c = j + len(f) * shades
        perm = np.argsort(c, kind="stable")
        # Keep votes above and below the same mouth together.
        ids = groups(c[perm], i[perm], dx=2, dy=3)
        n = np.bincount(ids)
        x = np.bincount(ids, self._xs[i[perm]]) / n
        y = np.bincount(ids, self._ys[j[perm]]) / n - 2
        tint = np.bincount(ids, shades[perm]) / n
        return np.column_stack([x, y, tint])

    def _track_yellow(self, f: np.ndarray) -> None:
        target = 210 if self.raw else 167
        yellow = f == target if self.raw else (f > 151) & (f <= 167)
        if not self.raw and self._wall > 151:
            # The edge of a bright wall can look yellow after resizing.
            yellow &= f != self._backdrop
        j, i = np.nonzero(yellow)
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

    def _approaching(self, f: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """Look for an oncoming ghost before dropping its track.

        A bright pellet in the other frame can hide part of its stripe.
        Look for its color within reach of its last sighting.
        """
        for x, y, color, then, h, *_ in self._movers:
            age = self._now - then
            if age < _MAX_GAP or h < 0 or color not in _GRAY[:4]:
                continue
            vx, vy = ((0, -1), (1, 0), (0, 1), (-1, 0))[int(h)]
            dx, dy = ((self._x - x + 80) % 160 - 80) * 1.5, self._y - y
            ahead = dx * vx + dy * vy
            # If we're running at one another, two more tiles can
            # disappear during the gap between clear sightings.
            look = 84 if (self._heading + 2) % 4 == h else 60
            if not (0 < ahead < look and abs(dx * vy - dy * vx) <= 7):
                continue
            if color in seen[:, 2]:
                continue
            j, i = np.nonzero((f == color) & (f != self._backdrop))
            u = ((self._xs[i] - x + 80) % 160 - 80) * 1.5
            v = self._ys[j] - y
            # The 8 by 10 sprite can move up to one TV line per frame.
            trail = np.maximum(abs(u) - 6, 0) + np.maximum(abs(v) - 5, 0) <= age
            if trail.any():
                cx = (x + u[trail].mean() / 1.5) % 160
                cy = y + v[trail].mean()
                seen = np.vstack([seen, [cx, cy, color]])
        # A pellet can show through the cyan ghost's eyes. On the
        # top street, check the stripe below them to distinguish a
        # glimpse of cyan from our own mouth or a flashing ghost.
        cyan = _GRAY[2]
        if (
            self._y < _Y[0] + 60
            and cyan not in seen[:, 2]
            and cyan not in self._movers[:, 2]
        ):
            cols = np.nonzero((f[:5] == cyan) & (self._backdrop[:5] != cyan))[1]
            if cols.size and np.ptp(cols) <= 5:
                stripe = f[4, max(0, int(cols.min()) - 3) : cols.max() + 4]
                # Two solid TV lines and half a line of alternating
                # feet. Pooling can fill in the gaps between feet.
                shade = 0.9 * cyan + 0.1 * self._bg
                fill = (stripe >= shade - 1) & (stripe <= cyan)
                if not (fill[:-2] & fill[1:-1] & fill[2:]).any():
                    return seen
                x = self._xs[cols].mean()
                if 11 < 1.5 * abs(self._x - x) + abs(self._y - _Y[0]) < 60:
                    seen = np.vstack([seen, [x, _Y[0], cyan]])
        return seen

    def _track(self, f: np.ndarray) -> None:
        objs = self._sprites(f)
        player = objs[:, 2] == _PLAYER
        portraits = objs[player, :2]
        if len(portraits) == 1:
            self._x, self._y = portraits[0]
        else:
            self._track_yellow(f)
        objs = objs[~player]
        xs, ys, tint = objs.T

        # Hold the last reliable heading through a few ambiguous pixels.
        dx = (self._x - self._last_x + 80) % 160 - 80
        dy = self._y - self._last_y
        if max(abs(dx), abs(dy)) >= 3:
            self._heading = self._direction(dx, dy)
            if not self._now:
                # Count the action that first gave us a clear heading.
                self._now = self.skip
            self._last_x, self._last_y = self._x, self._y

        in_house = (abs(xs - 80) < 13) & (ys > 64) & (ys < 96)
        seen = objs[~in_house | (tint >= _FRUIT)]
        if not self.raw:
            seen = self._approaching(f, seen)
        x, y, ink = seen.T
        memory = self._movers
        heading = np.full(len(seen), -1)
        history = seen[:, :2].copy()
        if memory.size and x.size:
            u, v, c, _, last, *_ = memory.T
            dist = abs((x - u[:, None] + 80) % 160 - 80) * 1.5 + abs(
                y - v[:, None]
            )
            dist[(c[:, None] >= _FRUIT) != (ink >= _FRUIT)] = np.inf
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
        alive = self._now - memory[:, 3] < _MAX_GAP
        new = np.column_stack([
            seen,
            np.full(len(x), self._now),
            heading,
            history,
        ])
        self._movers = np.vstack([memory[alive], new])

    @staticmethod
    def _direction(dx: float, dy: float) -> int:
        if abs(dx) * 1.5 > abs(dy):
            return 1 if dx > 0 else 3
        return 2 if dy > 0 else 0

    risk = 128.0
    finish = 0.02
    inertia = 2.0

    def _plan(self, spares: int) -> int:
        maze = self._maze
        assert maze is not None
        prize = self._movers[:, 2] >= _FRUIT
        x, y, c, seen, h, *_ = self._movers[~prize].T
        edges, used = maze.locate(
            np.append(x, self._x),
            np.append(y, self._y),
            np.append(h, self._heading),
        )
        edge = int(edges[-1])
        targets = self._dots
        count = targets.sum()
        finishing = not spares and count <= (4 if self.raw else 6)
        if finishing and not self.raw and used[-1] > 0:
            behind, ahead = maze.dest[maze.reverse[edge]], maze.dest[edge]
            if targets[behind] and targets[ahead] and not _POWER[behind]:
                # Her sprite can hide a dot she just ate. Don't count
                # its points again for turning around. Recheck next turn.
                targets = targets.copy()
                targets[behind] = False
                count -= 1
        paths, fresh, t = maze.routes(edge, used[-1])
        tiles = maze.dest[paths]
        rows = np.arange(len(tiles))[:, None]
        dots = targets[tiles] & fresh
        pill = dots & _POWER[tiles]
        # Each dot we stop to eat gives a chasing ghost time to close.
        encounter_time = t + dots.cumsum(1) - dots
        alive = np.ones_like(t)
        merit = np.zeros(len(tiles))
        approach = None
        if len(x):
            last = np.maximum.accumulate(
                np.where(pill, encounter_time, -np.inf), axis=1
            )
            expires = last + self.frightened
            lit = encounter_time < expires
            cyan, orange, powered = self._colors[2:5]
            blue = abs(c - powered) < 0.5
            speed = np.where(
                blue,
                0.48,
                np.where(c == cyan, 0.78, np.where(c == orange, 0.68, 0.9)),
            )
            speed = speed[:, None, None]
            moves = (encounter_time + self._now - seen[:, None, None]) * speed
            if lit.any():
                # On reaching a pill they reverse, then keep going
                # as they speed up again.
                leg = np.diff(encounter_time, axis=1)
                blue_time = (expires - encounter_time)[:, :-1].clip(0, leg)
                sign = 1 - 2 * (pill[:, :-1].cumsum(1) % 2)
                distance = (leg - blue_time) * speed
                distance += blue_time * self._pace_after_pill
                moves[..., 1:] = moves[..., :1] + (sign * distance).cumsum(2)
            reverse = np.where(h < 0, 0.5, 0.04)
            encounter = maze.encounters(
                tiles, moves, edges[:-1], used[:-1], reverse
            )
            blue_until = np.where(
                blue, self.frightened + self._powered - self._now, 0
            )
            if self.raw:
                # A ghost can beat us to a pill. Five frames before we
                # expect to eat it, we'd still be between the last dot
                # and the pill. Check both ends of that stretch. Count
                # only ghosts that could already hurt us at that point.
                route, leg = np.nonzero(pill & (encounter_time <= 46))
                if route.size:
                    aisle = paths[route, leg]
                    ends = maze.dest[
                        np.column_stack([maze.reverse[aisle], aisle])
                    ]
                    when = np.maximum(0, encounter_time[route, leg] - 5)
                    elapsed = when + self._now - seen[:, None]
                    before = elapsed[..., None] * speed
                    overlap = maze.encounters(
                        ends, before, edges[:-1], used[:-1], reverse
                    ).mean(2)
                    danger = (
                        overlap * (when >= blue_until[:, None]) * _DISCOUNT[leg]
                    )
                    np.subtract.at(merit, route, self.risk * danger.sum(0))

            scared = lit | (encounter_time < blue_until[:, None, None])
            risk = np.maximum.accumulate(encounter * ~scared, axis=2)
            alive = np.prod(1 - risk, axis=0)
            chance = encounter * _DISCOUNT
            # Consecutive ghosts are worth 1, 2, 4 and so on. If we
            # catch n, that's 2**n - 1. Approximate its expectation
            # by treating their meeting us as independent events.
            caught = (scared * chance * alive).max(2)
            if not self.raw and pill.any():
                # A ghost may still be close enough to hunt when the
                # planned route ends. Favor pills with several nearby.
                approach = maze.dist[maze.dest[edges[:-1]], tiles[..., None]]
                left = approach - moves.transpose(1, 2, 0)
                reach = (1 - left / (self.frightened * 0.5)).clip(0, 1)
                nearby = (1 + reach).prod(2) - 1
                merit += 2 * (nearby * pill * alive * _DISCOUNT).max(1)
            if self.raw and spares < 2:
                hunt, penalty = 1, 25.0 if spares else self.risk
            elif not spares:
                hunt, penalty = 2, 80.0
            else:
                hunt = 100 if self.raw or spares == 1 else 115
                penalty = self.risk
            merit += hunt * (np.prod(1 + caught, axis=0) - 1)
            merit -= penalty * (~scared * chance).max(2).sum(0)

        if prize.any():
            # Aim for an interception while the banana is on its
            # circuit. On the other streets it can still turn.
            x, y, tag, seen, h, *_ = self._movers[prize][-1:].T
            banana = tag[0] == _BANANA
            age = encounter_time + self._now - seen
            place, radius = _circuit(x, y)
            if self.raw and banana and abs(radius[0] - 1) < 0.2:
                ahead = (_ALONG[tiles] - place - 0.375 * age) % _LAP
                miss = np.minimum(ahead, _LAP - ahead)
                meet = (1 - miss / 18).clip(0, 1) * _ON_CIRCUIT[tiles]
            else:
                street, start = maze.locate(x, y, h)
                back = np.array([0.04])
                meet = maze.encounters(
                    tiles, 0.38 * age[None], street, start, back
                )[0]
            # Value the chance like a few pellets so we still make
            # progress when a chase would take us across the maze.
            pellets = (5 if self.raw else 8) if banana else 1
            merit += pellets * (meet * alive * _DISCOUNT).max(1)
        merit += ((dots + 2.0 * pill) * alive) @ _DISCOUNT
        if count:
            remaining = np.tile(targets, (len(paths), 1))
            remaining[rows, tiles] = False
            # Save a pill if the dots it protects are still uneaten.
            # A shortcut through a power pill can leave us stranded
            # later. Price where the remaining dots would be relative
            # to the pills we'd still have.
            cost = _exposure(maze)
            left = remaining[:, _PILLS] @ _BITS
            now = targets[_PILLS] @ _BITS
            before = cost[now] @ targets
            after = (cost[left] * remaining).sum(1)
            merit += 0.65 * (before - after) * alive[:, -1]
            closest = np.where(remaining, maze.dist[tiles[:, -1]], _INF).min(1)
            # With just one dot left there may be no pickup within
            # the planning horizon. Head for the closest approach.
            urgency = self.finish if self.raw or spares or count == 1 else 0.0
            bonus = 100 if self.raw else 105
            partial = -urgency * closest
            if finishing:
                # On our last life we can hesitate if the final dots
                # are too far apart to clear in one plan. Give each
                # dot we survive to eat a share of the clear bonus.
                partial += (bonus / count) * (dots * alive).sum(1)
            merit += np.where(closest == _INF, bonus * alive[:, -1], partial)
        if not self.raw:
            # After requesting a turn we may still be facing the
            # old way. Favor following through if the street is safe.
            direction = maze.heading[paths[:, 0]]
            merit += (direction == _DIRS.index(self._cmd)) * alive[:, 1]
            if not spares:
                merit += 25 * alive[:, -1]
        merit += self.inertia * (paths[:, 0] == edge)
        chosen = int(merit.argmax())
        if approach is not None and pill[chosen, :2].any():
            first = pill[chosen].argmax()
            tile = int(tiles[chosen, first])
            if tile not in self._approached:
                self._approached.add(tile)
                to_pill = maze.length[edges[:-1]] - used[:-1]
                to_pill += approach[chosen, first]
                if to_pill.min() > 40:
                    # One safe detour on first approach gives the distant
                    # ghosts time to close without repeatedly deferring it.
                    safe = alive[:, 3] >= max(0.97, alive[chosen, 3])
                    turn = paths[:, 0] != paths[chosen, 0]
                    detours = np.flatnonzero(safe & turn & ~pill[:, :2].any(1))
                    if detours.size:
                        chosen = int(detours[merit[detours].argmax()])
        d = paths[chosen, 0 if t[chosen, 0] > 6 else 1]
        return _DIRS[maze.heading[d]]

    def move(self, obs: np.ndarray, step: int) -> int:
        if self._now:
            self._now += self.skip
        f = obs[0 if self.raw else -1, : round(170 * self._sy)]
        if self._maze is None and not self._decode(f):
            return LEFT
        assert self._maze is not None
        if np.mean(f[1::8, :2][self._checks] == self._wall) > 0.8:
            self._track(f)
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
                    # Check for a new fruit when we reach a pill. The
                    # ghosts regain their color about one second
                    # sooner in each of the first eight mazes.
                    status = obs[0 if self.raw else -1]
                    icon = status[
                        round(172 * self._sy) : round(187 * self._sy),
                        round(124 * self._sx) : round(140 * self._sx),
                    ].tobytes()
                    if icon != self._fruit:
                        self._fruit = icon
                        self.frightened = max(60, self.frightened - 60)
                    self._powered = self._now
                    self._dots[close] = False

        # The new pellets can appear a frame before the old walls disappear.
        elif not self._decode(f):
            return LEFT
        # One decision per four TV frames from her first reliable
        # movement keeps turns independent of the wait at spawn.
        if self._now and self._now % 4 == 0:
            # Look for the first two spare lives below the maze.
            strip = obs[0 if self.raw else -1, round(180 * self._sy)]
            spares = sum(
                int(strip[round(x * self._sx)]) >= 40 for x in (16, 32)
            )
            self._cmd = self._plan(spares)
        return self._cmd
