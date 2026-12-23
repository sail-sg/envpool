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

"""Hunt for eggs and the two prizes that appear as we clear the maze.

Look for a walk that collects several eggs on the way to a prize.
See which monsters could reach us by the time we get to each turn.
If the power pill will still be in effect, chase them for points.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache, lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._alien_bonus import ALIEN, RUNNER, Sprint
from envpool.atari._controller import NOOP, Atari, direction, with_fire
from envpool.atari._paths import Aisles
from envpool.atari._vision import SpriteLocator, associate, bitmap, coverage

_Pose = tuple[int, int, int]
_Point = tuple[float, float]


class _Contact(NamedTuple):
    x: int
    y: int
    ink: int
    via: int
    since: int


_DIRS = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)])
_PACE = {178: 0.87, 212: 0.79, 233: 1.0}


def _heading(dx: float, dy: float) -> int:
    if not dx and not dy:
        return -1
    if 2 * abs(dx) > abs(dy):
        return 1 if dx > 0 else 3
    return 2 if dy > 0 else 0


# The eggs we saw in the first maze. V and v mark vertical paths
# leading down from, respectively, an egg (.) and an empty site (-).
_LEVEL = """
######V-.-.---V-.-.---.-.-V--.-.-.v#####
######V#######V###########V#######V#####
######V##V.---.-.-V###V-.-.--.-V##V#####
######V##V########V###V########V##V#####
######.-.v####V-.-.---.-.-V####V-.-#####
#########V####V###########V####V########
------.-.v.---.-.-V---V-.-.--.-V-.------
#########V########V###V########V########
######V-.-.---V-.-.###.-.-V--.-.-.v#####
######V#######V###########V#######V#####
######V-.-.v##.-.v.---.v.-.##V-.-.v#####
######V####V#####v#####v#####V####V#####
######.-.-.---.-.-##-##-.-.--.-.-.-#####
"""


def _circuit(dist: np.ndarray, island: np.ndarray) -> np.ndarray:
    """Order the eggs in a loop, then uncross any two legs."""
    waiting: list[int] = np.flatnonzero(island).tolist()
    order = [waiting.pop(0)]
    while waiting:
        b = min(waiting, key=lambda c: dist[order[-1], c])
        order.append(b)
        waiting.remove(b)
    a = np.array(order)
    p, q = np.triu_indices(len(a), 2)
    while True:
        b = np.roll(a, -1)
        change = (
            dist[a[p], a[q]]
            + dist[b[p], b[q]]
            - dist[a[p], b[p]]
            - dist[a[q], b[q]]
        )
        k = int(change.argmin())
        if change[k] >= 0:
            return a
        section = slice(p[k] + 1, q[k] + 1)
        a[section] = a[section][::-1]


class _Ship(Aisles):
    def __init__(self, horizon: int) -> None:
        plan = np.array(list(map(list, _LEVEL.split())))
        below = (plan == "v") | (plan == "V")
        eggs = (plan == ".") | (plan == "V")
        # Put sites at eggs, turns and junctions, plus every 16 pixels
        # along long empty halls. These suffice to sample both our
        # path and the path of someone coming the opposite way.
        steps = (plan != "#") & (
            eggs | below | np.roll(below, 1, 0) | (np.arange(40) % 2 == 0)
        )
        rows, cols = np.nonzero(steps)
        where = dict(
            zip(
                zip(rows.tolist(), cols.tolist(), strict=True),
                range(len(rows)),
                strict=True,
            )
        )
        exits = np.full((len(rows), 4), -1)
        for (i, j), site in where.items():
            if below[i, j]:
                next_ = where[i + 1, j]
                exits[site, 2] = next_
                exits[next_, 0] = site
            look = (j + 1) % 40
            while plan[i, look] != "#":
                if (i, look) in where:
                    next_ = where[i, look]
                    exits[site, 1] = next_
                    exits[next_, 3] = site
                    break
                look = (look + 1) % 40
        self.x, self.y = cols * 4, 21 + 12 * rows
        super().__init__(
            exits,
            self.x,
            self.y,
            xscale=2.0,
            tick=4,
            lookahead=horizon,
            reach=4,
        )
        self.pills = [where[y, x] for y, x in ((0, 20), (10, 8), (10, 32))]
        self.prize = where[4, 20]
        self.eggs = eggs[rows, cols]
        self.order = _circuit(self.dist, self.eggs)
        green = np.add.outer([26, 56, 89, 118], [0, 8, 16]).ravel()
        k = np.argmin(abs(self.x[:, None] - green), axis=1)
        level = 19 + 12 * rows + 2 * (k % 3)
        self.glints = (
            coverage(level, 2, 210).argmax(1),
            coverage(green[k], 1, 160).argmax(1),
        )

    def draft(self, edge: int, dots: bytes) -> tuple[np.ndarray, ...]:
        """Estimate how far we'll walk after each candidate route."""
        paths, first, length = self.routes(edge, 0.0)
        future = self.dest[paths]
        eggs = np.frombuffer(dots, bool)
        paid = first & eggs[future]
        count = paid.cumsum(1)
        queue = self.order[eggs[self.order]]
        if not len(queue):
            return future, paid, count, np.zeros(len(paths))
        players = len(paths)
        pending = np.ones((players, len(eggs)), bool)
        pending[np.arange(players)[:, None], future] = False
        left = pending[:, queue]
        # Join the remaining eggs in cyclic order.
        i = np.arange(len(queue))
        prev = np.where(left, i, -1)
        came = np.roll(np.maximum.accumulate(prev, 1), 1, axis=1)
        came = np.where(came == -1, came[:, :1], came)
        before = queue[came]
        segment = self.dist[before, queue]
        circuit = (left * segment).sum(1)
        end = future[:, -1:]
        to = np.minimum(self.dist[end, queue], self.dist[end, before])
        # Cut one link and walk to whichever end is nearer.
        detour = np.where(left, to - segment, np.inf).min(1)
        done = count >= len(queue)
        through = length[:, -1] - length[np.arange(players), done.argmax(1)]
        more = np.where(done[:, -1], -through, circuit + detour)
        return future, paid, count, more


@cache
def _map(depth: int) -> _Ship:
    return _Ship(depth)


def _motion(level: int) -> tuple[float, int]:
    # From timings over straight corridors on different decks and
    # how long monsters stayed pale. Both estimates are in DQN steps.
    # In one step we move twice this speed horizontally (four times
    # vertically) unless we eat something or hit a wall.
    tier = level // 2 if level < 8 else (1 if level < 10 else 2)
    return 1.2**tier, (124, 62, 94, 46, 62, 31, 46, 22, 30, 14, 0)[
        min(level, 10)
    ]


def _offset(a: _Point, b: _Point) -> _Point:
    return (a[0] - b[0] + 80) % 160 - 80, a[1] - b[1]


_PALETTE = np.array([121, 178, 233, 212, 236])


def _imprints(outfits: np.ndarray, x: int) -> Iterator[np.ndarray]:
    yield from outfits
    cloth = np.pad(outfits, ((0, 0), (2, 2), (1, 1)))
    # A step of the animation returns to the first pose or
    # swings out of it. Here x=-1 means they face left.
    for dy, dx in [(0, -x), (2, 0), (-2, 0), (0, 0)]:
        earlier = np.roll(cloth, (dy, dx), (1, 2))
        for doubled in (
            earlier | cloth,
            earlier[:1] | cloth,
            earlier | cloth[:1],
        ):
            yield from doubled[:, 2:-2, 1:-1]


def _poses(body: np.ndarray, heading: int) -> np.ndarray:
    h = np.array(list(_imprints(body, heading)))
    return np.unique(np.concatenate((h, h[:, :, ::-1]))[:, :8], axis=0)


@cache
def _camera() -> tuple[SpriteLocator, np.ndarray]:
    runners = _poses(RUNNER, 1)
    people = np.vstack([np.where(runners, c, 64) for c in (153, 176)])
    poses = _poses(ALIEN, -1)
    palette = np.r_[np.repeat(_PALETTE, len(poses)), np.full(len(people), 153)]
    stamps = np.where(poses, _PALETTE[:, None, None, None], 64).reshape(
        -1, 8, 8
    )
    return SpriteLocator(np.concatenate((stamps, people))), palette


def _study(f: np.ndarray) -> list[_Pose]:
    lens, palette = _camera()
    y, x, j = lens(f)
    # Occasionally several printed poses give the same patch of
    # eight-bit gray. Keep just one sighting there.
    return sorted(
        set(
            zip(
                (x + 3).tolist(),
                (y + 6).tolist(),
                palette[j].tolist(),
                strict=False,
            )
        )
    )


@cache
def _sockets() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Read the current pill directly. Walking near its marker
    # sometimes takes us past it without actually eating it.
    plain, star = bitmap("10107c1010 5438fe3854", (2, 5, 8))
    poses = np.stack([plain, star, np.roll(plain, 1, 1), np.roll(star, 1, 1)])
    outlines = np.unique([r | s for r in poses for s in poses], axis=0)
    stamps = []
    rows = []
    columns = []
    for y, x in [(19, 79), (139, 33), (139, 125)]:
        vertical = coverage(y + np.arange(-2, 3), 1, 210)
        horizontal = coverage(x + np.arange(-3, 5), 1, 160)
        level = vertical.T @ outlines @ horizontal
        # Take the pixels that best distinguish the star from the blue floor.
        r, c = np.unravel_index(
            level.mean(0).ravel().argsort()[-7:], level.shape[1:]
        )
        rows.append(r)
        columns.append(c)
        stamps.append((64 + (176 - 64) * level[:, r, c]).astype(np.float32))
    return np.array(stamps), np.array(rows), np.array(columns)


def _flashes(f: np.ndarray) -> np.ndarray:
    templates, r, c = _sockets()
    return np.square(f[r, c][:, None] - templates).mean(2).min(1)


@cache
def _prize(level: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outline = bitmap(
        "381c7f1c38 0f1c2d4c74 077b1a0c1e 214c7f4c21 125a5e1612 0c1f2a0a0a",
        (6, 5, 8),
    )[level]
    image = (
        coverage(np.arange(65, 70), 1, 210).T
        @ outline
        @ coverage(np.arange(76, 84), 1, 160)
    )
    rows, cols = np.nonzero(image > 0.2)
    gray = np.rint(64 + (233 - 64) * image[rows, cols]).astype(np.int16)
    return rows, cols, gray


def _visible(
    f: np.ndarray,
    card: tuple[np.ndarray, ...],
    might: bool,
    at: tuple[float, float],
) -> bool:
    """Keep the last reading while another sprite obscures the prize."""
    y, x, levels = card
    points = f[y, x]
    if np.max(abs(points - levels)) < 6:
        return True
    if np.all(points < 90) or (abs(at[0] - 80) <= 3 and abs(at[1] - 69) <= 6):
        return False
    return might


class _Hunt:
    def __init__(self, level: int) -> None:
        self.x, self.y = 80.0, 69.0
        self.wish = (0, 0)
        self.stuck = 0
        self.aliens: list[_Contact] = []
        self.fire = True
        self.t = 0
        self.board = _map(19)
        self.draft = lru_cache(maxsize=16)(self.board.draft)
        self.speed, self.charge = _motion(level)
        self.pill = 0
        self.powered_until = -1
        self.card = _prize(min(level // 2, 5))
        self.shown = False
        self.born = -500
        self.trail = np.zeros_like(self.board.length, dtype=np.float32)
        self.eggs = self.previous = self.board.eggs.copy()

    watch = 22

    def look(self, f: np.ndarray) -> None:
        board = self.board
        shot = _study(f)
        seen: list[_Pose] = []
        runners = []
        for x, y, c in shot:
            if c == 153:
                runners.append((x, y))
                continue
            if 73 <= x <= 87 and y > 149:
                continue
            if not any(
                d == c and abs(x - a) < 4 and abs(y - b) < 6 for a, b, d in seen
            ):
                seen.append((x, y, c))

        def bids() -> Iterator[tuple[float, int, int, int]]:
            for i, k in enumerate(self.aliens):
                for j, (x, y, color) in enumerate(seen):
                    dx, dy = _offset((x, y), (k.x, k.y))
                    dist = abs(dx) + abs(dy) * 0.5
                    if dist <= 4 + 3 * self.speed * (self.t - k.since):
                        value = dist + (k.ink != color) * 4
                        yield (
                            value,
                            i,
                            j,
                            _heading(dx, dy) if dx or dy else k.via,
                        )

        pairs, missing, fresh = associate(len(self.aliens), len(seen), bids())
        matched = [_Contact(*seen[j], via, self.t) for _, j, via in pairs]
        matched.extend(_Contact(*seen[j], -1, self.t) for j in fresh)
        matched.extend(
            self.aliens[k]
            for k in missing
            if self.t - self.aliens[k].since <= self.watch
        )
        self.aliens = matched[:3]
        if any(r[2] == 236 for r in seen):
            self.powered_until = min(self.powered_until, self.t + 30)

        a, b = self.wish
        x = (self.x + 2 * a * self.speed) % 160
        y = self.y + 4 * b * self.speed

        def favor(p: _Point) -> float:
            i, j = _offset(p, (x, y))
            return 2 * abs(i) + abs(j)

        if runners:
            u, v = min(runners, key=favor)
            self.stuck = (
                self.stuck + 1 if abs(u - self.x) + abs(v - self.y) < 0.5 else 0
            )
            self.x, self.y = u, v
        elif self.stuck < 2:
            self.x, self.y = x, y

        eggs = f[board.glints] > int(f[16, 6]) + 5
        self.eggs &= eggs | self.previous
        self.previous = eggs

    def collect(self, f: np.ndarray) -> None:
        error = _flashes(f)
        used = self.pill
        if error.min() < 25:
            # The flame and pill don't appear together. Check again
            # when we let go of FIRE or we're clear of the pill.
            self.pill = int(error.argmin())
        elif used < 3:
            u, v = [(80, 21), (32, 141), (128, 141)][used]
            if abs(self.x - u) <= 2 and abs(self.y - v) <= 4:
                self.pill += 1
        if self.pill > used:
            self.powered_until = self.t + self.charge
        if self.pill < used:
            self.powered_until = self.t
        there = _visible(f, self.card, self.shown, (self.x, self.y))
        if there and not self.shown:
            self.born = self.t
        self.shown = there

    def plan(self, edges: np.ndarray, used: np.ndarray) -> np.ndarray:
        board = self.board
        edge = int(edges[-1])
        left = int(self.eggs.sum())
        route, fresh, length = board.routes(edge, used[-1])
        future, paid, count, extra = self.draft(edge, self.eggs.tobytes())
        remaining = length[:, -1] + extra if left else np.zeros(len(route))

        # We lose one game frame of travel each time we eat an egg.
        t = length / (4 * self.speed) + 0.25 * count
        discount = 0.98**t
        # Avoid retracing an empty corridor we just walked.
        self.trail *= 0.99
        self.trail[board.reverse[edges[-1]]] += 1
        merit = -(self.trail[route] * discount).sum(1)
        merit += (paid * discount).sum(1) * 3
        finished = count >= left
        merit += (finished * discount).max(1) * 100.0
        merit -= 0.07 * remaining
        eaten = 106 - left
        if self.shown or eaten < 82:
            till = t + board.dist[board.prize, future] / (4 * self.speed)
            if self.shown:
                open_ = till <= max(3, self.born + 104 - self.t)
            else:
                needed = 41 - eaten % 41
                open_ = count >= needed
                born = np.where(open_, t, np.inf).min(1, keepdims=True)
                open_ &= till < born + 104
            pocket = future == board.prize
            worth = 60 if self.shown else 30
            price = np.where(
                open_ & ~finished, 0.994**till * np.where(pocket, 1.0, 0.2), 0.0
            )
            merit += worth * price.max(1)

        lit = np.zeros_like(t, bool)
        got = np.zeros_like(t, bool)
        after = -1.0
        for pill in board.pills[self.pill :]:
            after = np.where((future == pill) & (t > after), t, np.inf).min(
                1, keepdims=True
            )
            got |= t == after
            lit |= (t >= after) & (t + 0.5 < after + self.charge)
        merit += 6.0 * (got * discount).sum(1)
        # Spread the three pills out. If we use them all too soon,
        # it's easy to get cornered while tracking down the last egg.
        cleared = 106 - left + count
        opened = self.pill + np.cumsum(got, axis=1)
        rush = np.maximum((opened - 1) * 32 + 18 - cleared, 0)
        merit -= (rush * got * discount).sum(1)
        wants = np.zeros(len(merit))
        if self.aliens:
            obs = np.array(self.aliens)
            x, y, color, h, seen = obs.T
            weak = np.isin(color, [121, 236])[:, None, None]
            speed = np.array([_PACE.get(c, 0.63) for c in color])
            covered = (
                t * (4 * self.speed)
                + (4 * self.speed * (self.t - seen))[:, None, None]
            )
            moves = covered * speed[:, None, None]
            hit = board.encounters(
                future, moves, edges[:-1], used[:-1], np.where(h < 0, 0.5, 0.04)
            )
            safe = lit | (weak & (t < self.powered_until - self.t - 3))
            chance = hit * discount
            # Risk applies on the way to the final egg, too.
            finished &= ~paid
            soon = np.where((t < 20) & ~safe & ~finished, chance, 0.0)
            wants = soon.max(axis=(0, 2))
            merit -= 120.0 * np.where(safe | finished, 0.0, chance).max(2).sum(
                0
            )
            merit += 28.0 * np.where(safe, chance, 0.0).max(2).sum(0)
        merit += 0.25 * (board.heading[route[:, 0]] == _heading(*self.wish))
        k = merit.argmax()
        self.fire = wants[k] > 0.1
        return route[k]

    def move(self, f: np.ndarray) -> int:
        self.t += 1
        self.look(f)
        self.collect(f)
        board = self.board
        x, y, _, h, _ = np.array([
            *self.aliens,
            (self.x, self.y, 0, _heading(*self.wish), 0),
        ]).T
        edges, used = board.locate(x, y, h)
        path = self.plan(edges, used)
        helm = self.sail(path)
        if self.t % 2 == 0 and self.fire:
            return with_fire(helm)
        return helm

    def sail(self, path: np.ndarray) -> int:
        board = self.board
        step = path[0]
        d = board.dest[step]
        a, b = _offset((board.x[d], board.y[d]), (self.x, self.y))
        u, v = tuple(_DIRS[board.heading[step]].tolist())
        i, j = self.wish
        if (
            u * i + v * j < 0
            and self.eggs[d]
            and abs(a) <= 3
            and abs(b) <= 6
            and self.stuck < 2
        ):
            # We can reach an egg's map node and turn back
            # before we've touched the egg. Finish crossing its cell.
            return direction(i, j)
        self.wish = u, v
        cross = a * v - b * u
        if abs(cross) > 2 or (self.stuck >= 2 and abs(cross) > 0.5):
            return direction(np.sign(a) if v else u, np.sign(b) if u else v)
        while a * u + b * v < (3.75 if u else 6.5):
            path = path[1:]
            if not len(path):
                break
            i, j = _DIRS[board.heading[path[0]]]
            if i * u + j * v < 0:
                return (
                    direction(i, j) if a * u + b * v <= 0 else direction(u, v)
                )
            if i * v != j * u:
                return direction(u + i, v + j)
            d = board.dest[path[0]]
            a, b = _offset((board.x[d], board.y[d]), (self.x, self.y))
        return direction(u, v)


class Alien(Atari):
    """Clear a deck, race the clock in the bonus room and take the lift."""

    task = "Alien-v5"

    def _reset(self) -> None:
        self._deck: _Hunt | None = None
        self._race: Sprint | None = None
        self._level = -1

    def move(self, obs: np.ndarray, step: int) -> int:
        """Gather eggs and prizes, then sprint for the bonus lift."""
        del step
        f = obs[-1]
        if not f[16, 6]:
            if self._race is None:
                self._race = Sprint(max(0, self._level))
            self._deck = None
            return self._race.move(f)
        if not f[66, 4]:
            # Sometimes the first frame after the bonus shows only the
            # top of the maze, with the last runners still on screen.
            return NOOP
        self._race = None
        if self._deck is None:
            self._level += 1
            self._deck = _Hunt(self._level)
        return self._deck.move(f)
