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

from collections.abc import Iterator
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

# Given two neighboring tiles, which way must we press?
_DIRECTION = np.argmax(
    _ADJACENT[:, None] == np.arange(len(_TILES))[:, None], axis=2
)
_ODD = np.array([r % 2 != 0 for r, c in _TILES])
_EDGE = np.array([j for j, (r, c) in enumerate(_TILES) if c in (0, r)])
_PADS = _XY[_EDGE] + np.column_stack((
    np.where(_XY[_EDGE, 0] < _XY[0, 0], -14, 14),
    np.full(len(_EDGE), -11),
))
_DISTANCE = abs(
    np.subtract.outer([c for r, c in _TILES], [c for r, c in _TILES])
) + abs(
    np.subtract.outer([r - c for r, c in _TILES], [r - c for r, c in _TILES])
)

_PAINTED = -1


@lru_cache(maxsize=128)
def _routes(tile: int, depth: int) -> tuple[np.ndarray, np.ndarray]:
    paths = walks(_ADJACENT, [tile], depth + 1)[:, 1:]
    return paths, earlier_visits(paths).sum(2)


@lru_cache(maxsize=32)
def _escapes(pads: tuple[int, ...], depth: int) -> np.ndarray:
    """For each first hop, how much time can it buy us?"""
    size = len(_TILES)
    phase, at, move, snake, step = np.ogrid[:3, :size, :4, :size, :4]
    landing = _ADJACENT[at, move]
    # At this speed he lands twice for every three hops we make.
    reply = np.where(phase < 2, _ADJACENT[snake, step], snake)
    caught = (landing == reply) | ((reply == at) & (landing == snake))

    def follows(tile: np.ndarray) -> np.ndarray:
        d = np.where(reply >= 0, _DISTANCE[tile, reply], size)
        return d == d.min(-1, keepdims=True)

    # He might commit before or after we do.
    chase = follows(at) | follows(landing)
    worst = np.zeros((3, size, 4, size), dtype=int)
    for _ in range(depth):
        safe = worst.max(axis=2)
        safe[:, pads] = depth  # Can escape on a disc.
        after = safe[(phase + 1) % 3, landing, reply] + 1
        turns = np.where(caught | (landing < 0), 0, after)
        # Prepare for his worst move. We see that move before
        # choosing our next hop.
        worst = np.where(chase, turns, depth).min(-1).clip(max=depth)
    return worst


@lru_cache
def _branches() -> np.ndarray:
    """For each start and tree edge, mark the tiles across that edge.

    Use +1 on the same row parity as the first tile we land on
    across that edge, -1 on the opposite parity, and 0 outside.
    """
    # Pick one parent in the row above. Try both sides of the pyramid.
    trees = []
    up = _ADJACENT[:, ::2]
    for side in up.T:
        parent = np.where(side >= 0, side, up.max(1))
        below = np.eye(len(_TILES), dtype=bool)
        for j in range(len(_TILES) - 1, 0, -1):
            below[parent[j]] |= below[j]
        trees.append(below[1:])
    branches = np.array(trees)
    # Each branch usually gets entered from above. If we start
    # inside it, look uphill toward its parent instead.
    reverse = branches.transpose(2, 0, 1)
    inside = branches ^ reverse[..., None]
    enter_odd = _ODD[1:] ^ reverse
    return inside * np.where(_ODD == enter_odd[..., None], 1, -1)


def _finish(
    at: int, work: np.ndarray, paths: np.ndarray, balance: int, pads: np.ndarray
) -> np.ndarray:
    """Estimate hops to finish. The first two can use any edge."""
    first, last = _routes(at, 2)[0].T
    visits = np.eye(len(work), dtype=int)
    need = (work - visits[first] - visits[last]) % 3

    # Each landing needs a hop in and a hop out. A hop within a branch
    # touches an even and an odd row, so cancels out of the signed
    # sum. That leaves the hops across the edge into the branch.
    branches = _branches()[last]
    degree = 2 * need[:, None, :, None]
    # The final tile needs one less hop out. A disc ride
    # supplies one hop out at the disc and one hop in at the apex.
    after = visits[_ODD == ((balance + 1) % 3)]
    flights = [after + visits[0] + visits[i] for i in pads]
    end = np.vstack((visits[_ODD == balance], *flights)).T
    crossings = (branches @ (degree - end)) % 6
    # Three trips in and out leave both colors unchanged.
    # Take them if we'd otherwise miss tiles that need painting.
    active = abs(branches) @ (degree + end) > 0
    hops = np.where(active & (crossings == 0), 6, crossings).sum(2)
    # Allow six hops' worth of time for the ride.
    hops += 6 * (end.sum(0) > 1)
    cost = np.zeros_like(_DISTANCE)
    cost[first, last] = hops.min((1, 2))
    return 2 + cost[paths[:, 0], paths[:, 1]]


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


@lru_cache
def _toward(tile: int) -> np.ndarray:
    """For each starting cube, which hops get closer to this tile?"""
    distance = _DISTANCE[tile]
    return (_DISTANCE == 1) & (distance[:, None] > distance)


@lru_cache
def _bounces() -> np.ndarray:
    # A green visitor can bounce down to either of the two cubes below.
    downhill = _toward(0).T / 2
    rows = _TILES[-1][0] + 1
    return np.stack([
        np.linalg.matrix_power(downhill, k) for k in range(rows + 1)
    ])


# Pack the remaining visits to each cube (0, 1 or 2).
# With seven places per row and two bits per cube, the two
# downward hops correspond to shifts of 14 and 16 bits.
_UNIT = tuple(4 ** (7 * r + c) for r, c in _TILES)
_DARK = sum(_UNIT[i] for i in np.flatnonzero(_ODD))
_LIGHT = sum(_UNIT) ^ _DARK
_WAYS = tuple(tuple(map(int, row[row >= 0])) for row in _ADJACENT)
_PARITY = tuple(map(int, _ODD))


def _remaining(work: np.ndarray) -> int:
    return sum(b * int(n) for b, n in zip(_UNIT, work, strict=True))


def _around(mask: int) -> int:
    return mask << 14 | mask << 16 | mask >> 14 | mask >> 16


@lru_cache(16384)
def _connected(mask: int, even: int, odd: int) -> bool:
    usable = mask | (_LIGHT if even else 0) | (_DARK if odd else 0)
    region = mask & -mask
    while more := _around(region) & (usable ^ region):
        region |= more
    return region & mask == mask


@lru_cache
def _follows(tile: int) -> np.ndarray:
    nearer = _toward(tile)
    return (nearer / nearer.sum(1, keepdims=True).clip(min=1)).astype(
        np.float32
    )


# Current cube, visits still owed, spare trips to cubes of each row parity.
_Position = tuple[int, int, int, int]


@lru_cache
def _on_foot(
    hop: int, beat: int, at: int, due: int, extra: int, until: int, snake: int
) -> int | None:
    """Find a short walk that paints the board and lets us dodge the snake.

    We get to see his next move before choosing ours. For each reply,
    use the chance of finishing from there if we make the best choice.
    """
    if not due:
        return at
    too_far = set[_Position]()
    routes: dict[tuple[_Position, int], np.ndarray] = {}

    def choices(p: _Position, until: int) -> Iterator[tuple[int, np.ndarray]]:
        here, due, even, odd = p
        todo = (due | due >> 1) & (_DARK | _LIGHT)
        if not _connected(todo | _UNIT[here], even, odd):
            return
        jumps = []
        reply = until <= hop
        after = until - hop + reply * beat
        for dst in _WAYS[here]:
            bit = _UNIT[dst]
            if todo & bit:
                child = dst, due - bit, even, odd
            elif (even, odd)[_PARITY[dst]]:
                child = (
                    dst,
                    due + 2 * bit,
                    even - _PARITY[here],
                    odd - _PARITY[dst],
                )
            else:
                continue
            odds = chance_of(child, after)
            if odds is None:
                continue
            safe = odds.copy()
            safe[dst] = 0
            if reply:
                aim = here if until < 5 else dst
                safe[aim] = 0
                safe = _follows(aim) @ safe
            safe[here] = safe[dst] = 0
            jumps.append(safe)
            yield dst, safe
        if jumps:
            # We can let him move first and see which way he goes.
            then = (
                np.maximum.reduce(jumps)
                if until == beat
                else chance_of(p, beat)
            )
            if then is not None:
                wait = then.copy()
                wait[here] = 0
                yield here, 0.995 * (_follows(here) @ wait)

    def chance_of(p: _Position, until: int) -> np.ndarray | None:
        if not p[1]:
            return np.ones(len(_TILES), dtype=np.float32)
        if (p, until) in routes:
            return routes[p, until]
        if p in too_far or len(too_far) + len(routes) >= 160_000:
            return None
        odds = [chance for _, chance in choices(p, until)]
        if not odds:
            too_far.add(p)
            return None
        best = np.maximum.reduce(odds)
        routes[p, until] = best
        return best

    try:
        for k in range(4):
            # To keep the colors we want, add detours in groups of
            # three landings. Try shorter walks first.
            p = at, due, k + max(0, extra), k + max(0, -extra)
            best = max(
                choices(p, until), key=lambda item: item[1][snake], default=None
            )
            if best is not None and best[1][snake]:
                return best[0]
        return None
    finally:
        # Only cache the next hop. Release the tables even before
        # Python collects these two mutually recursive functions.
        routes.clear()
        too_far.clear()


class _OnFoot:
    """Track when we expect the snake to move again."""

    def __init__(self, thaw: int, hop: int, beat: int) -> None:
        self.thaw, self.hop, self.beat = thaw, hop, beat
        self.foe = self.wait = -1

    def choose(
        self, t: int, at: int, work: np.ndarray, snake: int
    ) -> int | None:
        if self.foe == snake and t <= self.wait:
            return at
        balance = int(work[_ODD].sum() - work[~_ODD].sum()) + _PARITY[at]
        extra, end = divmod(balance, 3)
        if end == 2:
            return None
        until = self.thaw - t
        if until < 1:
            until = (until - 1) % self.beat + 1
        dst = _on_foot(
            self.hop, self.beat, at, _remaining(work), extra, until, snake
        )
        if dst == at:
            self.foe, self.wait = snake, t + until + 1
        return dst


class Qbert(Atari):
    """Paint the pyramid, planning one hop per landing."""

    task = "Qbert-v5"
    actions = (NOOP, FIRE, *FOUR_WAY)
    supports_raw = True

    def _reset(self) -> None:
        """Learn the static background from the opening board."""
        self._ids, self._alpha, self._probes = _tops(self.raw)
        self._sx, self._sy = (1.0, 1.0) if self.raw else (84 / 160, 0.4)
        self._disks = np.zeros(len(_TILES), bool)
        col, row = _PADS.T
        x = col[:, None, None] + np.arange(-3, 3)
        y = row[:, None, None] + np.arange(-3, 1)[:, None]
        self._pad_x = (x * self._sx).astype(int)
        gap = 2 if self.raw else 1
        self._pad_y = (y * self._sy).astype(int) + (np.arange(-1, 2) * gap)[
            :, None, None, None
        ]
        self._walls: np.ndarray | None = None
        self._tinted = 0
        self._endgame: _OnFoot | None = None
        self._goal = 0
        self._tile = -1
        self._landing: tuple[int, int, np.ndarray, int] | None = None
        self._undo = 0
        self._repaint = 1
        self._spare = True
        self._two_hits: float | None = None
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
        fitted = np.median(tops, axis=1)
        # The score is printed in the target color. It disappears near
        # the apex, and the whole screen flashes at the end of a board.
        # Check for both ink and black background before updating.
        tv = obs if self.raw else obs[-1:]
        if self.raw:
            digits, paper, ink = (
                tv[:, 6:13, 32:48],
                tv[:, 12, -1],
                tv[:, 11, 70],
            )
        else:
            digits, paper, ink = tv[:, 2:5, 18:26], tv[:, 4, 16], tv[:, 4, 36]
        if ink.any() and not paper.any() and digits.any():
            self._goal = int(ink[0])
            if self.raw:
                self._spare = bool(f[16:29, 33:41].any())
        board = surface + fitted[self._ids] * self._alpha
        if self.raw:
            tint = fitted
            painted = tint == self._goal
        else:
            # Two unfinished tints can be just one gray level apart.
            # Use the whole pixel inside a cube if it agrees with
            # its neighbors. Someone crossing the cube can hide it.
            pixel = f.ravel()[self._probes[:, -1]]
            clear = abs(pixel - fitted) <= 1
            tint = np.where(clear, pixel, fitted)
            # The last digit's ink fills 7/20 of the score pixel.
            # Allow half a unit of rounding there. Keep the wider
            # fit tolerance of seven levels for partly hidden faces.
            painted = abs(7 * tint - 20 * self._goal) <= np.where(clear, 10, 49)
            tint = np.rint(tint.clip(0, 255))
        self._colors = np.where(painted, _PAINTED, tint)
        moving = abs(f - board) > (2 if self.raw else 4)
        if self.raw and paper.any():
            if not self._tinted:
                # The old frame may be our last good look at the discs.
                if (
                    self._spare
                    or self._disks.any()
                    or not (self._undo and self._repaint == 2)
                ):
                    self._tinted = -1
                self._endgame = None
            if self._tinted >= 0:
                self._tinted += 1
                moving &= np.any(tv != paper[:, None, None], axis=0)
        else:
            self._tinted = 0
        moving[: round(14 * self._sy)] = False
        moving[: round(31 * self._sy), : round(66 * self._sx)] = False
        # Discs flash in several colors, including green on black.
        above, stripe, below = tv[:, self._pad_y, self._pad_x].max(0)
        narrow = (stripe > 12) & (np.maximum(above, below) < 4)
        active = narrow.sum(2).max(1) >= 5
        active[0] &= self.raw
        self._apex_disc = active[0]
        self._disks[_EDGE[1:]] = active[1:]
        moving[self._pad_y[1, active], self._pad_x[active]] = False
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

    def _identify(self, t: int) -> bool:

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
        self._painter = False
        if bonuses.size:
            pick = bonuses[err[bonuses].argmin()]
            self._bonus = int(tile[pick])
            self._painter = bool(h[pick] >= (14 if self.raw else 9))
            self._bonus_seen = t
        possible = np.flatnonzero(plausible & ~green)
        if not possible.size:
            return False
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
        return not recent

    depth = 6
    hunt = 4.0
    lure = 7.0
    early = 8.0
    guard = 1.0
    hop = 30.0

    def _work(self, t: int, at: int) -> np.ndarray:
        """Count the visits each cube still needs."""
        colors = self._colors.copy()
        score_change = 7 if self.raw else 2
        here = np.inf  # We may never have seen the apex uncovered.
        if self._landing is not None:
            then, prev, old, goal = self._landing
            altered = colors != old
            if abs(goal - self._goal) > score_change or altered.sum() > 6:
                self._two_hits = None
                self._undo = 0
            elif prev == at:
                here = old[at]
            elif t - then < 128 and _DISTANCE[prev, at] == 1:
                # Compare the same cube before we covered it and just
                # after we hopped off it. Check that the new tint really
                # occurs on the pyramid.
                here = old[at]
                before, after = old[prev], colors[prev]
                finished = before == _PAINTED
                next_color = after != _PAINTED
                if finished and not next_color:
                    self._undo = max(0, self._undo - 1)
                elif next_color and (colors == after).sum() >= 2:
                    if finished:
                        self._undo = min(3, self._undo + 1)
                        # How much did that hop undo? In grayscale
                        # we've seen the goal and the intermediate
                        # color look alike. Count just one visit there.
                        twice = self.raw and after == self._two_hits
                        self._repaint = 2 if twice else 1
                    elif before != after and (colors == before).sum() >= 2:
                        self._two_hits = float(before)

        colors[at] = here
        self._landing = t, at, colors, self._goal
        work = (colors != _PAINTED).astype(np.int8)
        if self._two_hits is not None:
            work += colors == self._two_hits
        undone = self._repaint if self._undo else 0
        work[at] = work[at] - 1 if work[at] else undone
        return work

    def _plan(self, t: int, at: int) -> int | None:
        """Return the next tile, this one to wait, or None for a disc ride."""
        paths, earlier = _routes(at, self.depth)
        work = self._work(t, at)
        last_life = self.raw and not self._spare
        if (
            self._endgame is not None
            and self._tinted <= 0
            and self._disks.any()
        ):
            # The discs are back. The next snake has its own hop timing.
            self._endgame = None
        if last_life and self._snake:
            if (
                self._tinted > 0
                and self._endgame is None
                and self.hop <= self._tempo
            ):
                # The background changes color for 200 frames.
                # We saw him land about 12 frames after that.
                thaw = t + 213 - self._tinted
                self._endgame = _OnFoot(thaw, round(self.hop), self._tempo)
            if self._endgame is not None:
                landing = self._endgame.choose(t, at, work, self._foe)
                if landing is not None:
                    return landing
        can_ride = self._disks[at]
        save_last_disc = False
        due = work[paths] - earlier
        if self._undo:
            undo = (due <= 0) & (due % (1 + self._repaint) == 0)
            paint = np.where(undo, -self._repaint, 1)
        else:
            paint = due > 0
        k = np.arange(1, self.depth + 1)
        weights = 0.96 ** (k - 1)
        merit = (paint * weights).sum(1)
        remaining = _DISTANCE @ work
        left = remaining[paths[:, -1]] - (
            paint * _DISTANCE[paths[:, -1:], paths]
        ).sum(1)
        merit -= 0.09 * left
        todo = work.sum() - paint.cumsum(1)
        if self._undo:
            # Estimate the hops left to finish. On these boards, even a
            # route to the last unfinished cube can undo previous work.
            hops = todo[:, -1]
            if self._repaint == 2:
                # All routes end on the same row parity. Three more
                # visits to that parity need at least six hops.
                # Three to the other parity need at least five.
                other = _DISTANCE[at] % 2 != self.depth % 2
                across = work[other].sum() - paint[:, -2::-2].sum(1)
                hops = np.maximum(2 * (hops - across), 2 * across - 1)
            elif not self.raw and self._two_hits is not None:
                # Reaching the last cube costs extra visits to each
                # finished cube on the way.
                hops = hops + 2 * np.maximum(left - 1, 0) * (hops == 1)
            finish = np.where(todo == 0, k, self.depth + hops[:, None]).min(1)
            estimate = finish
            if self.raw and self._repaint == 2:
                # An ordinary hop keeps this balance, mod 3. It must
                # equal our row parity when we finish. Flying off an
                # even row paints the apex and adds one. We'd be stuck
                # at 2 if we took the last such disc.
                balance = work[_ODD].sum() - work[~_ODD].sum() + _ODD[at]
                balance %= 3
                pads = np.flatnonzero(self._disks & ~_ODD)
                save_last_disc = balance == 1 and pads.size == 1
                # The disc at the summit brings us back to the same
                # cube. That's useful if it shakes off the snake and
                # doesn't leave the rows with the wrong parity.
                if at == 0 and self._apex_disc:
                    can_ride = balance != 1 and _DISTANCE[at, self._foe] == 1
                # On the last life, plan how to finish with the remaining
                # discs.
                if save_last_disc or (last_life and 1 <= pads.size <= 2):
                    along_trees = _finish(at, work, paths, int(balance), pads)
                    estimate = np.where(
                        finish <= self.depth, finish, along_trees
                    )
            merit = 0.12 * merit - 1.4 * estimate
        if self._bonus_seen >= max(0, t - 16):
            soon = 0.6 ** (k - 1)
            merit += self.hunt * ((paths == self._bonus) * soon).max(1)
            if (
                last_life
                and self._bonus_seen == t
                and self._snake
                and t - self._enemy_seen <= 16
            ):
                # Try to intercept a green visitor after he bounces.
                until = 5 + (self._change - t - 5) % self._tempo
                drops = 1 + (k * self.hop - until) // self._tempo
                fall = _bounces()
                chance = fall[
                    np.minimum(len(fall) - 1, drops.astype(int)),
                    self._bonus,
                    paths,
                ]
                merit += 32 * (chance * soon).max(1)
            elif last_life and self._painter:
                # He undoes our work as he comes down the pyramid.
                # Try to meet him on this hop.
                below = _ADJACENT[self._bonus, 1::2]
                merit += 32 * np.isin(paths[:, 0], (self._bonus, *below))
        if self._enemy_seen >= max(0, t - 128):
            d = _DISTANCE[self._foe]
            # If it's still here for longer than expected, it could leave
            # at any moment. If it's out of sight, it may already have left.
            until = max(self._enemy_seen, self._change + self._tempo) - t
            # A cube remains dangerous until we have jumped clear of it.
            clear = self.hop * k + 28 + self.early
            reach = np.maximum(0, 1 + np.floor((clear - until) / self._tempo))
            if last_life and self._snake:
                # On the last life, try to slip past him. A cube he
                # can reach on our next hop may be safe on this one.
                hops = np.ceil((self.hop * k + self.early) / self._tempo)
                reach = np.minimum(reach, hops)
            possible = d <= reach[:, None]
            if not self._snake:
                if self.raw:
                    # Each bounce takes the ball one row lower.
                    drop = _DISTANCE[0] - _DISTANCE[0, self._foe]
                    possible &= d == drop
                    if (
                        d[at] >= 2
                        and t - self._enemy_seen <= 8
                        and possible[0, paths[:, 0]].all()
                    ):
                        return at  # Look again in one game frame.
                else:
                    possible &= _XY[:, 1] >= _XY[self._foe, 1]
            unsafe = possible[k - 1, paths]
            penalty = self.guard * (0.56 ** (k - 2))
            if self._snake:
                safe = ~np.maximum.accumulate(unsafe, 1)
                clears = (safe & (todo == 0)).any(1)
                if (
                    last_life
                    and self._undo
                    and d[at] > 1
                    and 0 <= until <= self.hop / 2
                    and not self._disks.any()
                    and not (clears | safe[:, 2]).any()
                ):
                    # We have no disc or safe three-hop path. If we're
                    # out of his reach, see which way he goes first.
                    return at
                if can_ride and t - self._enemy_seen <= 24:
                    # Walk away if we can safely paint two faces in
                    # three hops. To save a disc, even walking over
                    # finished tiles is fine.
                    progress = safe[:, 2] & (
                        save_last_disc | (paint[:, :3].sum(1) >= 2)
                    )
                    if not (clears | progress).any():
                        # A high disc can take us straight back to
                        # the snake. Wait for him to leave the apex.
                        wait = d[at] > 1 or (
                            not self.raw
                            and _TILES[self._foe][0] == 1
                            and _XY[self._foe, 1] < self._y
                            and self._tempo >= 55
                            and t - self._change < 8
                        )
                        return at if wait else None
                merit += 18 * clears
                disks = self._disks & _ODD if save_last_disc else self._disks
                escape = disks[paths] & ~unsafe
                merit += self.lure * (escape * weights).max(1)
                unsafe &= escape.cumsum(1) == 0
                if (
                    save_last_disc
                    and self._spare
                    and (unsafe[:, :3].any(1) & ~clears).all()
                ):
                    # Trapped, but still have a spare life. Can we
                    # paint three cubes before he arrives? Allow half
                    # a hop to get off each of them.
                    arrival = until + (d[paths[:, :3]] - 1) * self._tempo
                    ahead = self.hop * (k[:3] + 0.5) <= arrival
                    progress = (ahead & (paint[:, :3] > 0)).all(1)
                    if progress.any():
                        merit[~progress] = -np.inf
                # On our last life, look for a way out even when
                # no fixed path through the next three hops is safe.
                if (
                    last_life
                    and t - self._enemy_seen <= 8
                    and round(2 * self._tempo / self.hop) == 3
                    and not escape.any()
                ):
                    phase = min(3, max(1, round(2 * until / self.hop))) - 1
                    count = 2 * self.depth
                    exits = tuple(np.flatnonzero(disks).tolist())
                    ahead = _escapes(exits, count)[phase, at, :, self._foe]
                    risk = count - ahead[_DIRECTION[at, paths[:, 0]]]
                    merit -= 128 * risk * ~clears
            if self._undo:
                unsafe &= k <= finish[:, None]
            # A safe first hop can lead into a corner. When a snake
            # is chasing us, rank routes by their first unsafe landing.
            look = 3 if self._snake else 1
            merit -= 100 * (unsafe[:, :look] * k[look - 1 :: -1]).max(1)
            merit -= (unsafe * penalty).sum(1)
        return int(paths[np.argmax(merit), 0])

    def move(self, obs: np.ndarray, step: int) -> int:
        """Choose the next cube just as Q*bert lands."""
        t = step * self.skip
        # Release after launching. Held through a disc ride or board
        # change, an upward command makes us jump right off the apex.
        if t - self._last >= 16:
            self._cmd = NOOP
        if not self._read(obs) or not self._track(t):
            return self._cmd
        appeared = self._identify(t)
        dt = t - self._last
        cx, cy = _XY.T
        distance = np.maximum(1.5 * abs(cx - self._x), abs(cy - self._y))
        at = int(distance.argmin())
        if distance[at] >= 7:
            return self._cmd
        if t - self._riding < 360:
            # When we take the one at the apex, we're already here.
            # Wait until we've released the launch button.
            if at == 0 and self._cmd == NOOP:
                self._riding = -512
            else:
                return self._cmd
        # If a ball appears on our next cube, we may still
        # have time to change direction before we take off.
        blocked = self.raw and appeared and self._foe == self._queued
        if at == self._tile and dt < 42 and not (self._pausing or blocked):
            return self._cmd
        landing = self._plan(t, at)
        if landing is None:
            self._riding = self._last = t
            self._cmd = LEFT if _XY[at, 0] < _XY[0, 0] else UP
            return self._cmd
        self._pausing = landing == at
        if self._pausing:
            self._cmd = NOOP
        else:
            direction = int(_DIRECTION[at, landing])
            self._cmd = FOUR_WAY[direction]
            self._queued, self._tile, self._last = landing, at, t
        return self._cmd
