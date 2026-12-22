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


"""Climb past the bombs in King Kong.

The discrete stick can only jump vertically. A blue bomb is often the
only way past a hole. From a grayscale frame, find candidate bomb positions
on the platforms and ladders. Keep multiple headings until they diverge.

Estimate time to the roof on an eight-pixel grid for several plausible
futures. Then search the next 32 decisions at full resolution, accounting
for the chance to dodge, the points for jumping, and the time saved by
riding a bomb to the next platform.
"""

from array import array
from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Iterator
from functools import cache, lru_cache
from heapq import heappop, heappush
from itertools import groupby, pairwise
from random import Random
from types import SimpleNamespace

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UP,
    Atari,
)
from envpool.atari._vision import _ROUNDING, _print_axis, print_tiles

type _Point = tuple[int, int]
type _Pose = tuple[int, int, int]
type _Traffic = list[tuple[int, set[int], int]]
type _Pair = tuple[np.ndarray, np.ndarray]
type _Graph = dict[_Pose, tuple[_Pose, ...]]
type _Window = tuple[int, int, tuple[int, int, int, int, int, int]]

ladders: dict[int, list[int]] = {
    53: [],
    77: [24, 136],
    101: [80],
    125: [16, 144],
    149: [80],
    173: [16, 144],
    197: [80],
    221: [16, 144],
}
HOLES = {77: [54, 106], 125: [42, 118], 173: [58, 102]}
TOP = 29
WIN = 80, TOP
cuts = {
    y: ladders.get(y + 24, []) + HOLES.get(y, []) for y in range(53, 222, 24)
}
HEIGHTS = tuple(range(221, 52, -24))
LAD = {**ladders, 53: [80]}
Xrange = range(12, 149)
walkable = {
    (x, y)
    for x in Xrange
    for y in HEIGHTS
    if all(abs(x - w) > 1 for w in HOLES.get(y, ()))
}
half = {
    (x + j, y - 12)
    for y in HEIGHTS
    if y != 53
    for x in LAD[y]
    for j in (-1, 0, 1)
}
places = walkable | half


def _at_ladder(x: int, y: int, step: int) -> bool:
    return any(
        abs(x - a) <= 1 for a in LAD.get(y if step == -1 else y + 24, ())
    )


def _maneuvers(y: int, analog: bool) -> list[int]:
    return [UP, DOWN] + (
        [FIRE] + ([RF, LF] if analog else []) if y > 53 else []
    )


def _direction(b: int) -> int:
    return 1 if b == RF else -1 if b == LF else 0


@lru_cache
def _edge(x: int, y: int, b: int, boost: int = 0) -> tuple[int, _Point] | None:
    if (x, y) not in walkable:
        return None
    if b in (UP, DOWN):
        d = 1 if b == DOWN else -1
        if not _at_ladder(x, y, d):
            return None
        return (16, WIN) if y == 53 and b == UP else (24, (x, y + d * 24))
    if b in (LEFT, RIGHT):
        end = x + (-1 if b == LEFT else 1), y
        return (1, end) if end in walkable else None
    if not b:
        return 1, (x, y)
    if y == 53:
        return None
    h = 12 * boost
    end = x + _direction(b) * (13 + h), y - 2 * h
    return (16 + h, end) if end in walkable else None


@lru_cache
def _time_to_roof(analog: bool, wait: int) -> dict[_Point, int]:
    """Time to the next rescue, including expected wait for a boost."""
    graph: dict[_Point, list[tuple[int, _Point]]] = defaultdict(list)
    for p in walkable:
        for b in [RIGHT, LEFT, *_maneuvers(p[1], analog)]:
            for boost in range(2 if b in (FIRE, LF, RF) else 1):
                if e := _edge(*p, b, boost):
                    dt, q = e
                    graph[q].append((
                        dt + boost * (wait + (160 if p[1] == 221 else 0)),
                        p,
                    ))
    cost = {WIN: 0}
    queue = [(0, WIN)]
    while queue:
        d, q = heappop(queue)
        if cost[q] < d:
            continue
        for dt, p in graph[q]:
            if p not in cost or d + dt < cost[p]:
                cost[p] = d + dt
                heappush(queue, (d + dt, p))
    return cost


class _Tracks:
    """The same index numbers for all three graphs of bomb movement.

    A bomb moving along a platform can also turn up a ladder or fall
    through a gap. At a wall it turns around. The active exits change
    when the gorilla moves from the roof to the bottom of the screen.
    """

    def __init__(self, graph: _Graph) -> None:
        self.graph = graph
        self.index = {p: i for i, p in enumerate(graph)}
        self.next = [
            tuple(self.index[q] for q in row) for row in graph.values()
        ]
        self.point = tuple(graph)
        self.x, self.y, _ = np.array(self.point).T


@cache
def _after(up: bool, n: int) -> list[tuple[int, ...]]:
    graph = _tracks(up)
    row = graph.next
    for _i in range(1, n):
        row = [
            tuple(sorted({child for j in peers for child in graph.next[j]}))
            if len(peers) != 1
            else graph.next[peers[0]]
            for peers in row
        ]
    return row


@lru_cache
def _network() -> _Tracks:
    root = (12, 53, 1)
    todo = [root, *[(x, y + 22, -2) for y, hole in HOLES.items() for x in hole]]
    graph: _Graph = {p: () for p in todo}

    def advance(x: int, y: int, d: int) -> _Pose:
        return (x + d, y, d) if 12 <= x + d <= 148 else (x, y, -d)

    queue = deque(todo)
    while queue:
        p = queue.popleft()
        x, y, h = p
        if abs(h) != 1:
            seq = (
                [advance(x, y, d) for d in (-1, 1)]
                if y in cuts
                else [(x, y + h, h)]
            )
        else:
            seq = [advance(x, y, h)]
            if x in cuts[y]:
                seq.append((x, y + 2, 2))
            if x in ladders[y]:
                seq.append((x, y - 2, -2))
        for k in seq:
            if k not in graph:
                graph[k] = ()
                queue.append(k)
        graph[p] = tuple(seq)
    return _Tracks(graph)


@cache
def _tracks(up: bool, *, exits: bool = True) -> _Tracks:
    # For the longer forecast let each bomb disappear at the end of its
    # run. In the local safety check assume even the last wall can bounce it.
    level = 53 if up else 221
    ends = {(12, level, -1), (148, level, 1)} if exits else set()
    blocked = 2 if up else -2
    graph = {
        p: ()
        if p in ends
        else tuple(q for q in row if abs(p[2]) != 1 or q[2] != blocked)
        for p, row in _network().graph.items()
    }
    return _Tracks(graph)


@cache
def _background() -> np.ndarray:
    # Each rail is a pair of scanlines. Floor extends through both wall tiles.
    arena = np.zeros((125, 160), np.uint8)
    for y, margin in [(y, 12 if y == 53 else 8) for y in range(53, 222, 24)]:
        level = (y + 7) // 2
        arena[level, margin:-margin] = 129
        for hole in HOLES.get(y, ()):
            arena[level, hole - 2 : hole + 2] = 0
        if y != 221:
            arena[level + 1 : level + 12, margin : margin + 4] = 129
            arena[level + 1 : level + 12, -margin - 4 : -margin] = 129
        for x in ladders.get(y) or [80]:
            arena[level - 10 : level : 2, x - 4 : x + 4] = 129
    arena[20, 24:136] = 129
    roof = [(24, 28)] * 2 + [(20, 28), (20, 24), (16, 24)] + [(16, 20)] * 4
    for j, (a, b) in enumerate(roof, 21):
        arena[j, a:b] = arena[j, -b:-a] = 129
    return np.roll(arena.repeat(2, 0), -1, axis=0)


def _bombs() -> np.ndarray:
    # y−7,…,y+5
    pic = np.zeros((2, 7, 8), np.uint8)
    pic[0, 0, 3] = 192
    pic[1, 0, 2:4] = 192
    pic[:, 1, 4] = 175
    for h, (colors, widths) in enumerate((
        ((151, 114, 68, 116, 157), (4, 6, 8, 6, 4)),
        ((156, 77, 89, 101, 105), (6, 4, 6, 4, 6)),
    )):
        for i, (color, width) in enumerate(
            zip(colors, widths, strict=False), 2
        ):
            pic[h, i, (8 - width) // 2 : (8 + width) // 2] = color
    return np.stack((pic, pic[:, :, ::-1]))


def _place(
    sprite: np.ndarray, dx: int | np.ndarray, dz: int | np.ndarray
) -> np.ndarray:
    border = 2
    n, h, w = sprite.shape
    a = np.zeros((n, h + 2 * border, w + 2 * border), np.uint8)
    i = np.arange(n)[:, None, None]
    y = (
        np.arange(h)[:, None]
        + border
        + np.broadcast_to(dz, (n,))[:, None, None]
    )
    x = np.arange(w) + border + np.broadcast_to(dx, (n,))[:, None, None]
    a[i, y, x] = sprite
    return a


class _Prints:
    def __init__(self, pool: _Pair, left: np.ndarray, top: np.ndarray) -> None:
        # E.g. a ball on a platform before and after it moved one pixel.
        a, b = pool
        n, h, w = a.shape
        blank = _background()[
            top[:, None, None] + np.arange(h)[:, None],
            left[:, None, None] + np.arange(w),
        ]
        ink = np.maximum(np.where(a, a, blank), np.where(b, b, blank))
        y, x, stamps = print_tiles(ink[:, None], left, top, screen_height=250)
        self.stamps = stamps.reshape(n, -1)
        self.pixel = (x + y * 84).reshape(n, -1).astype(np.uint16)
        at = np.array([0])
        _, _, still = print_tiles(
            _background()[None], at, at, screen_height=250
        )
        diff = np.abs(self.stamps - still.ravel()[self.pixel])
        # Take a distinctive pixel near either end.
        # Either may still be visible when two sprites cross.
        side = y.shape[1] // 2 * x.shape[2]
        idx = np.column_stack((
            diff[:, :side].argmax(1),
            diff[:, side:].argmax(1) + side,
        ))
        rows = np.arange(n)[:, None]
        value = self.stamps[rows, idx]
        pixel = self.pixel[rows, idx]
        base, inverse = np.unique(pixel, return_inverse=True)
        self.probes = base
        num = inverse.reshape(n, -1) * 256
        codes = np.hstack((
            num + np.ceil(value - _ROUNDING),
            num + np.floor(value + _ROUNDING),
        )).astype(np.int64)
        keys, self.ids = divmod(np.unique(codes * n + rows), n)
        self.keys = keys
        self.maybe = np.zeros(256 * len(base), bool)
        self.maybe[keys] = True
        self.offset = (np.arange(len(base)) * 256).astype(np.int32)
        self.fg = diff > 0.6
        self.length = self.fg.sum(axis=1)

    def candidates(self, img: np.ndarray) -> np.ndarray:
        pic = img.ravel()
        tests = self.offset + pic[self.probes]
        found = tests[self.maybe[tests]]
        end = self.keys.searchsorted(found, "right")
        n = end - self.keys.searchsorted(found)
        q = np.repeat(end - n.cumsum(), n) + np.arange(n.sum())
        return np.unique(self.ids[q])

    def score(self, pic: np.ndarray) -> _Pair:
        s = self.candidates(pic)
        match = np.abs(self.stamps[s] - pic.ravel()[self.pixel[s]]) <= _ROUNDING
        painted = (match & self.fg[s]).sum(axis=1)
        missed = self.length[s] - painted
        score = 3 * painted - 2 * missed + match.sum(axis=1)
        use = (painted >= 7) & (score >= 28)
        return s[use], score[use]


class _Detector:
    def __init__(self) -> None:
        m = _network()
        ways: dict[tuple[_Pose, _Pose], set[int]] = {}
        for p, v in m.graph.items():
            for q in (p, *v):
                for r in (0, 1):
                    for s in (0, 1):
                        if p == q and r != s:
                            continue
                        a, b = sorted([(*p[:2], r), (*q[:2], s)])
                        ways.setdefault((a, b), set()).add(m.index[q])
        self.ways = tuple(tuple(row) for row in ways.values())
        (x, y, w), (X, Y, k) = np.array(list(ways)).transpose(1, 2, 0)
        photo = _bombs()
        h = np.tile([0, 1], len(x))
        x, y, X, Y, w, k = (v.repeat(2) for v in (x, y, X, Y, w, k))
        self.x = x + X
        self.y = y + Y  # doubled center
        a = _place(photo[w, h], 0, 0)
        b = _place(photo[k, h], X - x, (Y - y) // 2)

        self.seer = _Prints((a.repeat(2, 1), b.repeat(2, 1)), x - 6, y - 11)

    def visible(self, pic: np.ndarray) -> _Pair:
        ids, score = self.seer.score(pic)
        if not len(ids):
            return ids, score
        x, y = self.x[ids], self.y[ids]
        # Keep only the best explanation(s) of each sighting.
        near = (np.abs(x[:, None] - x) <= 9) & (np.abs(y[:, None] - y) <= 17)
        keep = score >= np.where(near, score, -1).max(axis=1)
        return ids[keep], score[keep]


@lru_cache(1)
def _camera() -> _Detector:
    return _Detector()


def _sightings(pic: np.ndarray) -> _Traffic:
    eye = _camera()
    poses, rating = eye.visible(pic)
    bunch: dict[_Pose, tuple[int, set[int]]] = {}
    for j, s in zip(poses, rating, strict=False):
        hot = j % 2
        x, y = eye.x[j], eye.y[j]
        index = next(
            (
                p
                for p in bunch
                if p[0] == hot and abs(x - p[1]) <= 9 and abs(y - p[2]) <= 17
            ),
            (hot, x, y),
        )
        if index in bunch:
            bunch[index][1].update(eye.ways[j // 2])
        else:
            bunch[index] = (s, set(eye.ways[j // 2]))
    return [(hot, places, int(e)) for (hot, _, _), (e, places) in bunch.items()]


def _advance(old: _Traffic, q: list[tuple[int, ...]]) -> _Traffic:
    return [(h, {k for i in xs for k in q[i]}, age + 1) for h, xs, age in old]


def _overlap(
    pred: _Traffic, sight: _Traffic
) -> list[tuple[int, int, set[int]]]:
    return [
        (j, i, p)
        for i, (color, places, _) in enumerate(pred)
        for j, (new, seen, score) in enumerate(sight)
        if new == color and (p := places & seen)
    ]


def _occluded(p: int, person: _Point, top: bool) -> bool:
    x, y, h = _network().point[p]
    return (x < 55 and (y < 93 if top else y > 173)) or (
        abs(x - person[0]) <= 12 and abs(y - person[1]) <= 22
    )


def _update(
    old: _Traffic, sight: _Traffic, person: _Point, speed: int, switch: int
) -> tuple[_Traffic, bool]:
    up = switch <= 0

    def try_(units: int) -> tuple[_Traffic, list[tuple[int, int, set[int]]]]:
        pred = _advance(old, _after(up, units))
        return pred, _overlap(pred, sight)

    pred, match = try_(speed)
    late = False
    if len(match) < min(len(old), len(sight)):
        if speed == 4:
            aux, b = try_(3)
            if len(b) > len(match):
                pred, match, late = aux, b, True
    result = []
    read: dict[int, set[int]] = defaultdict(set)
    renewed = set()
    for j, i, p in match:
        read[j].update(p)
        renewed.add(i)
    for j, (metal, possible, _evidence) in enumerate(sight):
        result.append((metal, read.get(j, possible), 0))
    for i, (color, remain, age) in enumerate(pred):
        if i not in renewed and remain and age <= 16:
            pending = (
                remain
                if age == 1
                else {k for k in remain if _occluded(k, person, switch > 18)}
            )
            if pending:
                result.append((color, pending, age))
    return result, late


# Seven bright strokes, in reading order. Here '1' is drawn down the middle.
segments = (
    0b1110111,
    0b1001001,
    0b1011101,
    0b1011011,
    0b0111010,
    0b1101011,
    0b1101111,
    0b1010010,
    0b1111111,
    0b1111011,
)
y = np.tile([7, 8, 8, 9, 10, 10, 11], 4)
x = (
    (np.arange(16, 65, 16)[:, None] + np.array([6, 2, 10, 6, 2, 10, 6])).ravel()
    * 84
    // 160
)
weights = 1 << np.arange(27, -1, -1)


def _lights(pic: np.ndarray) -> int:
    return int((pic[y, x] > 108) @ weights)


def _digits(value: int) -> int:
    code = 0
    for d in f"{value % 10000:04}":
        code = (code << 7) | segments[int(d)]
    return code


def _score(code: int) -> int:
    number = 0
    for shift in range(21, -1, -7):
        number = number * 10 + segments.index((code >> shift) & 127)
    return number


def _interval(
    first: int, last: int, old: int, new: int, reading: int, frame: int
) -> _Point:
    """A point shows up one frame after it's earned.

    For exactly one of the possible camera phases we see both the old and new digit.
    """
    if reading != new:
        first = max(first, frame - (reading == (old | new)))
    if reading != old:
        last = min(last, frame - 2 + (reading == (old | new)))
    return first, last


def _position(origin: _Point, d: int, n: int, paid: int) -> tuple[_Point, int]:
    # n=1 is the first movement tick of the jump.
    delay = max(0, 2 * (paid - 7) - 1)
    raised = bool(paid) and n > paid
    higher = 12 * int(raised)
    q = n - (delay if raised else 0)
    h = max(0, min(q - 1, 6 + higher, higher + max(0, 14 + higher - q)))
    steps = 16 + (12 + delay if paid else 0)
    x, y = origin
    return (x + d * min(n - 1, steps - 3), y - 2 * h), steps


@cache
def _poses() -> np.ndarray:
    # Paired left/right silhouettes observed jumping, walking and climbing.
    ink = bytes.fromhex(
        "38994a3c083c42 1c99523c103c42 38180c0a0c0808 1c183050301010"
        "38180c5a2e0814 1c18305a741028 38184e7a0a382e 1c18725e501c74"
        "1c98927e183c00 1c19517e183c00 3819497e183c00 38988a7e183c00"
    )
    paint = np.array([175, 161, 159, 159, 159, 64, 64], np.uint8)
    silhouettes = np.unpackbits(np.frombuffer(ink, np.uint8)).reshape(-1, 7, 8)
    return (silhouettes * paint[:, None]).repeat(2, 1)


@cache
def _jump_axes() -> tuple[_Pair, _Pair]:
    return _print_axis(np.arange(228), 22, 1, 250), _print_axis(
        np.arange(146), 14, 1, 160
    )


@lru_cache(1600)
def _prints(
    x: int, y: int, u: int, v: int, pose: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Compare the two possible takeoff times by projecting the climber
    # before and after the move into one pooled frame.
    top, left = y - 13, x - 7
    (rows, dy), (cols, dx) = _jump_axes()
    blank = _background()[top : top + 22, left : left + 14]
    n = (
        12
        if any(
            abs(u - z) <= 1 and r - 24 <= v <= r
            for r, sites in LAD.items()
            for z in sites
        )
        else 8
    )
    film = np.zeros((n + 1, 22, 14), np.uint8)
    i, j = 4 + v - y, 3 + u - x
    film[1:, i : i + 14, j : j + 8] = _poses()[:n]
    film = np.where(film, film, blank)
    if pose >= 0:
        old = _poses()[pose]
        np.maximum(
            film[1:, 4:18, 3:11],
            np.where(old, old, blank[4:18, 3:11]),
            out=film[1:, 4:18, 3:11],
        )
    if top < 40:
        film[:, : 40 - top] = blank[: 40 - top]
    f = (dy[top].T @ film @ dx[left]).reshape(n + 1, -1)
    pixels = (rows[top, :, None] * 84 + cols[left]).ravel()
    return np.ceil(f - _ROUNDING), np.floor(f + _ROUNDING), pixels


def _match(
    pic: np.ndarray, start: _Point, d: int, n: int, pay: int, twin: bool
) -> float:
    pos, _ = _position(start, d, n, pay)
    x, y = pos
    if not (10 <= x <= 148 and 37 <= y <= 223):
        return 0
    px, py = _position(start, d, max(1, n - 1), pay)[0] if twin else pos
    best = -1e9
    for pose in (0, 1) if twin else (-1,):
        lo, hi, pixels = _prints(px, py, x, y, pose)
        ink = pic.ravel()[pixels]
        err = np.maximum(lo - ink, ink - hi)
        score = ((err <= 0) * 16 - np.clip(err, 0, 48)).sum(axis=1)
        best = max(best, np.max(score[1:]) - score[0])
    return float(best)


class _Jump:
    def __init__(
        self, point: _Point, key: int, reading: int, offset: int
    ) -> None:
        self.origin = point
        self.dir = _direction(key)
        value = _score(reading)
        self.signs = [_digits(value + r) for r in (25, 125)]
        self.possible = [(0, 67), (0, 67)]
        self.votes = [0.0] * 20
        self.old = reading
        self.offset = offset
        self.pay = self.n = 0

    def move(self, pic: np.ndarray, reading: int) -> tuple[_Point, bool]:
        self.n += 1
        elapsed = 4 * (self.n - 1) + (-self.offset) % 4
        self.possible = [
            _interval(a, b, self.old, new, reading, elapsed)
            for (a, b), new in zip(self.possible, self.signs, strict=False)
        ]
        (first, last), (lo, hi) = self.possible
        if reading != self.old and first > last and lo <= hi:
            first_post = lo + 1 + (1 - lo) % 4
            last_post = hi + 1 - (hi - 1) % 4
            low = max(7, 1 + (first_post - 4) // 4)
            high = max(low, 7, 1 + (last_post - 2) // 4)
            if low == high:
                self.pay = low
            else:
                for j in range(low, high + 1):
                    self.votes[j] += _match(
                        pic, self.origin, self.dir, self.n, j, self.offset == 4
                    )
                self.pay = max(
                    range(low, high + 1), key=lambda p: self.votes[p]
                )
        here, duration = _position(self.origin, self.dir, self.n, self.pay)
        return here, self.n < duration


class _Climber:
    """Estimate the climber's position from the controls and the score.

    A jump can collect an ordinary 25 points or 125 for a blue bomb.
    A blue bomb changes both height and landing time. Resolve ambiguous
    scores from the pooled frames by looking for the jumper mid-flight.
    """

    live = False
    lag: int | None = None
    previous = 0
    offset = 4
    flight: _Jump | None = None
    pose = (-1, -1)

    def read(self, pic: np.ndarray, pressed: int) -> _Point:
        if self.live and (pic[38, 0] > 12 or self.pose[1] <= 39):
            self.live = False
        shown = _lights(pic)
        if not self.live:
            # Bright cap and shirt at the spawn point.
            if (
                abs(int(pic[71, 42]) - 126) > 2
                or abs(int(pic[73, 41]) - 102) > 2
            ):
                return (-1, -1)
            if self.lag is None:
                newborn = _sightings(pic)
                moved = any(
                    _network().point[i][0] == 25
                    for _, ids, _ in newborn
                    for i in ids
                )
                self.offset = (
                    5 + int(not newborn) if pic[6, 41] > 10 else 4 - int(moved)
                )
                self.lag = int(self.offset > 4)
            self.live = True
            self.age = 0
            self.previous = 0
            self.flight = None
            self.reading = shown
            self.pose = 80, 221
            return self.pose
        applied = self.previous if self.lag else pressed
        self.previous = pressed
        if (
            self.flight is None
            and applied in (FIRE, RF, LF)
            and self.pose[1] in HEIGHTS[:-1]
        ):
            self.flight = _Jump(self.pose, applied, self.reading, self.offset)
        if self.flight:
            self.pose, again = self.flight.move(pic, shown)
            if not again:
                self.flight = None
        else:
            x, y = self.pose
            if applied in (LEFT, RIGHT) and y in HEIGHTS:
                x = max(12, min(148, x + (1 if applied == RIGHT else -1)))
            elif applied in (UP, DOWN) and (self.age - (self.lag or 0)) % 2:
                d = 1 if applied == DOWN else -1
                if y not in HEIGHTS or _at_ladder(x, y, d):
                    y += d * 2
            self.pose = x, y
        x, y = self.pose
        if self.flight is None and any(
            abs(x - p) <= 1 for p in HOLES.get(y, ())
        ):
            self.live = False
        self.age += 1
        self.reading = shown
        return self.pose


@lru_cache(2)
def _segments(rising: bool) -> list[tuple[bytes, tuple[int, ...], int, int]]:
    """Skip the (deterministic) travel between decisions on the track."""
    graph = _tracks(rising)
    lines = []
    for i, _row in enumerate(graph.next):
        run = [i]
        j = i
        while len(graph.next[j]) == 1:
            (j,) = graph.next[j]
            run.append(j)
        x, y, h = graph.point[j]
        children = graph.next[j]
        turning = int(bool(children and abs(h) == 1))
        lines.append((
            array("H", run).tobytes(),
            children,
            y if turning else 0,
            j,
        ))
    return lines


@lru_cache
def _source(rising: bool) -> _Pose:
    start = 221 if rising else 53
    return _network().index[24, start, 1], start, (-24 if rising else 24)


class _Paths:
    """time -> positions sampled on the bombs' movement clock."""

    def __init__(self) -> None:
        self.paths: list[tuple[int, int, memoryview]] = []
        self.forks: list[_Pose] = []

    def positions(self, t: int) -> list[_Point]:
        return [(h, r[t - u]) for u, h, r in self.paths if 0 <= t - u < len(r)]


def _roll(
    reading: list[_Point], seed: Random, horizon: int, rising: bool = False
) -> _Paths:
    lines = _segments(rising)
    model = _network().point
    start, source, stride = _source(rising)
    free = [0] * 256
    seq = _Paths()

    def roll_one(hot: int, i: int, time: int, stream: int) -> int:
        began = time
        path = []
        roll = stream
        # If we start on a ladder don't reserve the floor behind us.
        _, y, _ = model[i]
        first = (
            source
            + ((y - source + stride - (1 if stride > 0 else -1)) // stride)
            * stride
        )
        final = horizon + 1
        while True:
            run, branch, level, last = lines[i]
            path.append(run)
            time += len(run) // 2
            if time > horizon:
                break
            if not branch:
                final = time
                break
            if level and free[level + stride] >= time:
                k = 0  # occupied at time−1
            else:
                k = int((roll & 3) >= (1 if level else 2))
                roll >>= 2
                seq.forks.append((time, last, k))
            if level and k:
                free[level] = time
                first = level + stride
            i = branch[k]
        # If we didn't see further departures, mark the remaining floors as blocked.
        for y in range(first, source + 8 * stride, stride):
            free[y] = final
        seq.paths.append((
            began,
            hot,
            memoryview(b"".join(path)).cast("H")[: horizon + 1 - began],
        ))
        # First time there's a full floor of clearance at the spawn.
        return free[source] + 11 if first != source else horizon + 1

    enter = 1
    for h, i in sorted(
        reading, key=lambda r: model[r[1]][1], reverse=not rising
    ):
        res = roll_one(h, i, 0, seed.getrandbits(512))
        y = model[i][1]
        room = abs(y - source) // 2
        if not room:
            enter = max(enter, res)
        elif room < 12:
            enter = max(enter, 12 - room)
    while enter <= horizon:
        blue = int((seed.getrandbits(2) & 3) == 0)
        seq.forks.append((enter, -1, blue))
        enter = roll_one(blue, start, enter, seed.getrandbits(512))
    return seq


def _reverse(traffic: list[_Point]) -> list[_Point]:
    m = _network()
    return [
        (color, m.index[x, y, -2] if h == 2 and (y - 53) % 24 else i)
        for color, i in traffic
        for x, y, h in (m.point[i],)
    ]


def _trajectory(
    reading: list[_Point], seed: Random, horizon: int, shift: int
) -> _Paths:
    if 0 < shift <= horizon:
        first = _roll(reading, seed, shift, False)
        second = _roll(
            _reverse(first.positions(shift)), seed, horizon - shift, True
        )
        first.paths = [
            (t, h, p[: max(0, shift - t)]) for t, h, p in first.paths
        ]
        first.paths.extend((u + shift, h, r) for u, h, r in second.paths)
        first.forks.extend((t + shift, k, b) for t, k, b in second.forks)
        return first
    return _roll(reading, seed, horizon, shift <= 0)


def _sample(traffic: _Traffic, seed: Random) -> list[_Point]:
    # Keep the order. An uncertain sighting can't explain a second
    # bomb on an already occupied floor.
    out = []
    levels: list[int] = []
    m = _network().point
    for h, poss, age in traffic:
        if age > 4 and seed.random() < 0.5:
            continue
        can = [i for i in poss if all(abs(m[i][1] - y) >= 24 for y in levels)]
        if can:
            i = can[0] if len(poss) == 1 else seed.choice(can)
            levels.append(m[i][1])
            out.append((h, i))
    return out


class _Schedules:
    """Sample bomb movements, respecting the spacing between them.

    Use the same samples for equal pictures so planning is repeatable.
    The samples cover turns we can't see yet and the arrival of new bombs.
    """

    def __init__(
        self,
        traffic: _Traffic,
        speed: int,
        shift: int,
        slip: int,
        until: int,
        copies: int,
    ) -> None:
        self.until = until
        pace = self.tick = np.arange(until + 2) * speed
        if speed == 4:
            pace -= (np.arange(until + 2) + slip) // 64
        duration = pace[until + 1] - 1
        seed = Random(8311)
        steps = shift * speed if shift > until else pace[shift]
        self.lines: list[tuple[list[_Pose], int, _Paths]] = []
        for j in range(copies):
            base = _sample(traffic, seed)
            v = _trajectory(
                _reverse(base) if steps <= 0 else base,
                seed,
                int(duration),
                int(steps),
            )
            key = [(1, int(x), int(h)) for h, x in base]
            self.lines.append((key + sorted(v.forks), j, v))
        self.lines.sort()
        self.copies = copies

    def split(self) -> np.ndarray:
        # Adjacent schedules with a common observed prefix share a decision.
        visible = []
        for (a, _, _), (b, _, _) in zip(
            self.lines, self.lines[1:], strict=False
        ):
            t = self.tick[-1] + 1
            for p, q in zip(a + [(t,)], b + [(t,)], strict=False):
                if p != q:
                    t = min(p[0], q[0])
                    break
            visible.append(t)
        return np.array(visible)

    def lanes(self) -> np.ndarray:
        """Minimum and maximum x swept per eight ticks, in each height band."""
        paths = [
            (w, t, hot, road)
            for w, (_, _, scene) in enumerate(self.lines)
            for t, hot, road in scene.paths
            if len(road)
        ]
        w, t, hot, road = zip(*paths, strict=True)
        lengths = np.array([len(p) for p in road], np.int32)
        i = np.frombuffer(b"".join(road), np.uint16)
        times = np.arange(len(i)) + np.repeat(
            t - np.cumsum(lengths) + lengths, lengths
        )
        x, y = _network().x[i], _network().y[i]
        slots = np.repeat(
            np.arange(len(self.tick) - 1) // 8, np.diff(self.tick)
        )[times]
        band = (y - 53 + 4) // 8
        cell = (slots * self.copies + np.repeat(w, lengths)) * 48 + band
        # Only the ends of a straight segment and the two walls can be extrema.
        change = (cell[1:] != cell[:-1]) | (times[1:] != times[:-1] + 1)
        ends = (x == 12) | (x == 148)
        ends[1:] |= change
        ends[:-1] |= change
        ends[[0, -1]] = True
        cell, x, blue = cell[ends], x[ends], np.repeat(hot, lengths)[ends] == 1
        ranges = np.empty((2, 2 + self.until // 8, self.copies, 48), np.int32)
        ranges[0].fill(200)
        ranges[1].fill(-1)
        for key, loc in ((cell, x), (cell[blue] + 24, x[blue])):
            np.minimum.at(ranges[0].ravel(), key, loc)
            np.maximum.at(ranges[1].ravel(), key, loc)
        return ranges.transpose(0, 1, 3, 2).reshape(2, -1, self.copies)


def _groups(split: np.ndarray, moment: int) -> _Pair:
    """Group starts and sizes for the currently distinguishable worlds."""
    cuts = np.flatnonzero(split <= moment) + 1
    left = np.r_[0, cuts]
    return left, np.diff(np.r_[left, len(split) + 1])


class _Platforms:
    """One coarse tick to the next station. Longer moves via intermediate nodes."""

    def __init__(self, analog: bool) -> None:
        self.sites = ground = [
            (x, y)
            for y in HEIGHTS
            for x in range(16, 145, 8)
            if (x, y) in walkable
        ]
        name = {p: i for i, p in enumerate(ground)}
        win = len(ground)
        points = [*ground, WIN]
        links = []

        def ride(src: int, dst: int, steps: int) -> None:
            x, y = points[src]
            u, v = points[dst]
            for t in range(1, steps):
                pos = len(points)
                points.append((
                    x + (u - x) * t // steps,
                    y + (v - y) * t // steps,
                ))
                links.append((src, pos))
                src = pos
            links.append((src, dst))

        links.append((win, win))
        for i, (x, y) in enumerate(ground):
            links.append((i, i))
            for d in [-1, 1]:
                if (x + 8 * d, y) in name and all(
                    (x + d * k, y) in walkable for k in range(1, 8)
                ):
                    links.append((i, name[x + 8 * d, y]))
                elif analog and (x + 16 * d, y) in name:
                    ride(i, name[x + 16 * d, y], 2)
                if x in LAD.get(y if d == -1 else y + 24, ()):
                    if y == 53 and d == -1:
                        ride(i, win, 2)
                    else:
                        ride(i, name[x, y + 24 * d], 3)
        self.count = len(points)
        self.win = win
        self.x, self.y = np.asarray(points).T
        self.index = name
        self.src, self.dst = np.asarray(sorted(links)).T

    def interpolate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Interpolate along each walkable segment, not across holes.
        under = np.zeros((len(HEIGHTS), 137), int)
        above = under.copy()
        frac = np.zeros_like(under, np.float32)
        for j, y in enumerate(HEIGHTS):

            def segments(x: int, level: int = y) -> bool:
                return (x, level) in walkable

            for valid, run in groupby(Xrange, segments):
                if not valid:
                    continue
                cells = list(run)
                anchors = [x for x in cells if (x, y) in self.index]
                for x in cells:
                    k = bisect_left(anchors, x)
                    l, r = (
                        anchors[max(0, k - 1)],
                        anchors[min(k, len(anchors) - 1)],
                    )
                    under[j, x - 12] = self.index[l, y]
                    above[j, x - 12] = self.index[r, y]
                    if r > l:
                        frac[j, x - 12] = (x - l) / (r - l)
        return under, above, frac


@lru_cache(4)
def _links(analog: bool) -> SimpleNamespace:
    p = _Platforms(analog)
    # Round each boosted landing to the nearest station.
    src = list(p.src)
    dst = list(p.dst)
    dt = [1] * len(src)
    target = (p.x[p.src] + p.x[p.dst]) // 2
    targets = list(target)
    mid = (p.y[p.src] + p.y[p.dst]) // 2
    heights = list(mid)
    left, right, w = p.interpolate()
    for i, (x, y) in enumerate(p.sites):
        for b in (1, 11, 12) if analog else (1,):
            if ride := _edge(x, y, b, 1):
                _, (u, v) = ride
                s = HEIGHTS.index(v)
                j = u - 12
                src.append(i)
                dt.append(4)
                dst.append(right[s, j] if w[s, j] > 0.5 else left[s, j])
                targets.append(x + _direction(b) * 5)
                heights.append(y)
    # Groups by source, min reduce.
    order = np.argsort(src, kind="stable")
    src, dst, dt, x, y = np.asarray([src, dst, dt, targets, heights], np.int32)[
        :, order
    ]
    toll = _time_to_roof(analog, 220)
    price = np.array(
        [toll.get((u, v), 0) for u, v in zip(p.x, p.y, strict=False)],
        np.float32,
    )
    for i in reversed(range(p.win + 1, len(price))):
        price[i] = 8 + price[dst[np.flatnonzero(src == i)[0]]]
    # Swept lane; stamp in the following slot when we might take off.
    boost = dt == 4
    slot = boost.astype(np.int32) * 24 + np.clip((y - 53 + 4) // 8, 0, 23)
    return SimpleNamespace(
        grid=p,
        src=src,
        x=x,
        slot=slot,
        boost=boost,
        dt=dt * p.count + dst,
        cuts=np.searchsorted(src, np.arange(p.count)),
        estimate=price,
        roof=(y == 53) & (p.x[src] != p.x[dst]),
    )


def _estimate(
    calendar: _Schedules, analog: bool, slots: int, penalty: int
) -> np.ndarray:
    """Seconds left to the next rescue in each plausible world."""
    copies = calendar.copies
    model = _links(analog)
    p = model.grid
    out = np.empty((slots + 4, p.count, copies), np.float32)
    # Charge for overshooting the horizon too.
    out[slots:] = model.estimate[:, None]
    length = calendar.split()
    detail = out.reshape(-1, copies)
    tick = np.where(model.boost, 32 - 25, 8).astype(np.float32)
    # Approximate delay of walking through a stream by the time to jump over it.
    passing = (
        np.where(model.boost, 0, penalty * np.where(model.roof, 5, 1)).astype(
            np.float32
        )
        + tick
    )
    empty = np.where(model.boost, 100000, 0).astype(np.float32) + tick
    cost = np.empty((len(tick), copies), np.float32)
    car = calendar.lanes()
    ix = model.slot + 48 * model.boost
    sites = model.x[:, None]
    for t in reversed(range(slots)):
        low, high = car[:, t * 48 + ix]
        in_lane = (low <= sites + 3) & (sites - 3 <= high)
        cost[:] = np.where(in_lane, passing[:, None], empty[:, None])
        cost += detail[t * p.count + model.dt]
        # A jump might miss in some futures. It can still be worth trying.
        # Approximate a missed jump by waiting two ticks at the takeoff site.
        np.copyto(
            cost,
            out[t + 2, model.src] + 16,
            where=(~in_lane) & model.boost[:, None],
        )
        seen = calendar.tick[t * 8]
        if np.any(length > seen):
            a, n = _groups(length, seen)
            bills = np.add.reduceat(cost, a, axis=1) / n.astype(np.float32)
            routes = np.minimum.reduceat(bills, model.cuts, axis=0)
            out[t] = routes.repeat(n, axis=1)
        else:
            out[t] = np.minimum.reduceat(cost, model.cuts, axis=0)
        out[t, p.win] = 0
    return out[: slots + 1]


class _Risk:
    """Back up contact probabilities along each bomb's possible paths.

    The player can step, jump or take a ladder. Evaluate the whole arc of
    each maneuver against a single bomb, combining simultaneous hazards
    only at search time. Use 0..255 to keep the tables small.
    """

    def __init__(self, tracks: _Tracks) -> None:
        self.next = np.array([children[0] for children in tracks.next])
        self.fork = np.array([
            i for i, kids in enumerate(tracks.next) if len(kids) == 2
        ])
        self.alt = np.array([tracks.next[i][1] for i in self.fork])

    def earlier(self, a: np.ndarray) -> np.ndarray:
        b = a[self.next]
        b[self.fork] = (b[self.fork].astype(np.uint16) + a[self.alt] + 1) >> 1
        return b

    @staticmethod
    @lru_cache(3000)
    def stencil(
        y: int, dx: int, left: int, right: int, top: int, bottom: int
    ) -> np.ndarray:
        """Find pairs (bomb position, starting x) making contact."""
        i = np.flatnonzero(
            (y + top <= _network().y) & (_network().y <= y + bottom)
        )
        x = _network().x[i, None] - dx - np.arange(left, right + 1)
        return (np.broadcast_to(i[:, None], x.shape) * 180 + x + 10).ravel()[
            ((x >= -10) & (x < 170)).ravel()
        ]

    def profile(
        self, path: list[list[_Window]], terminal: np.ndarray | None = None
    ) -> np.ndarray:
        """Back up through the move, recording risks and jump contacts separately.

        Each column is a possible starting x, each row a single rolling hazard.
        """
        a = np.zeros((len(self.next), 180, 2), np.uint8)
        if terminal is not None:
            a[..., 0] = terminal
        for switches in reversed(path):
            flat = a.reshape(-1)
            for col, value, rect in switches:
                cells = self.stencil(*rect) * 2 + col
                if value == 255:
                    flat[cells] = value
                else:
                    flat[cells] = np.maximum(flat[cells], value)
            a = self.earlier(a)
        return a

    def delay(self, a: np.ndarray, until: int, stride: int) -> _Pair:
        """Also price the maneuver if we start it t decisions from now."""
        columns = a.shape[1:]
        table: dict[bytes, int] = {}

        def intern(rows: np.ndarray) -> np.ndarray:
            return np.fromiter(
                (table.setdefault(row.tobytes(), len(table)) for row in rows),
                np.int32,
                len(rows),
            )

        data = np.empty(
            (len(a) + until * stride * len(self.fork), *columns), np.uint8
        )
        current = intern(a)
        data[current] = a
        index = [current]
        for t in range(until * stride):
            b = current[self.next]
            cost = (
                (
                    data[b[self.fork]].astype(np.uint16)
                    + data[current[self.alt]]
                    + 1
                )
                >> 1
            ).astype(np.uint8)
            ids = intern(cost)
            data[ids] = cost
            b[self.fork] = ids
            current = b
            if (t + 1) % stride == 0:
                index.append(b)
        n = len(table)
        return np.asarray(
            index, dtype=np.uint16 if n <= 65536 else np.int32
        ), data[:n].copy()


@cache
def _risk(rising: bool) -> _Risk:
    return _Risk(_tracks(rising, exits=False))


H = 32


def _arc(y: int, b: int, boost: int = 0) -> list[_Point]:
    """Measured walk, climb and jump arcs. Continue briefly to check landings."""
    if b in (UP, DOWN):
        up = b == UP
        top = y == 53 and up
        return [
            (0, y + (-1 if up else 1) * 2 * (min(k, 24) // 2))
            for k in range((16 if top else 24) + 1)
        ]
    if b in (NOOP, RIGHT, LEFT):
        return [(0, y), ((b == RIGHT) - (b == LEFT), y)]
    # A blue bomb caught on the way up extends the same jump.
    return [
        (0, y),
        *(
            _position((0, y), _direction(b), k, 7 * boost)[0]
            for k in range(1, 17 + 12 * boost)
        ),
    ]


def _profile(
    y: int, b: int, speed: int, boost: int = 0
) -> Iterator[list[_Window]]:
    p = _arc(y, b, boost)
    for n, (prev, end) in enumerate(pairwise(p), 1):
        for i in range(1, speed + 1):
            dx, z = end if 2 * i >= speed else prev
            switches = [
                (0, 5, (z, dx, -3, 3, -8, 4)),
                (0, 255, (z, dx, -1, 1, -6, 2)),
            ]
            if not boost and b in (FIRE, LF, RF):
                # Prefer to catch it on the upward part, when the arc is predictable.
                if 1 < n <= 13:
                    switches.append((
                        1,
                        255 if n <= 8 else 140,
                        (z, dx, -1, 1, 4, 12),
                    ))
            yield switches


def _offset(a: np.ndarray, n: int) -> np.ndarray:
    return np.roll(a, -n, axis=1) if n else a


@lru_cache(18)
def _escape(y: int, speed: int, analog: bool, rising: bool) -> np.ndarray:
    fields = _risk(rising)
    # After this action, can we still get out of the way of each bomb?
    immediate = []
    for b in _maneuvers(y, analog):
        profit = fields.profile(list(_profile(y, b, speed)))[..., 0].copy()
        for x in range(-10, 170):
            if not _edge(x, y, b):
                profit[:, x + 10] = 255
        immediate.append(profit)
    leap = np.minimum.reduce(immediate)
    hazards = []
    valid = []
    for b in (NOOP, RIGHT, LEFT):
        # Precompute overwrites on each substep of walking.
        marks = np.zeros((speed, *leap.shape), np.uint8)
        for step, switches in enumerate(_profile(y, b, speed)):
            for _, value, rect in switches:
                marks[step].ravel()[fields.stencil(*rect)] = value
        hazards.append(marks)
        valid.append(np.array([not _edge(x, y, b) for x in range(-10, 170)]))
    cost = np.zeros_like(leap)
    for _k in range(30 if y == 53 else 12):
        best = leap.copy()
        for dx, stencil, no in zip((0, 1, -1), hazards, valid, strict=False):
            a = _offset(cost, dx)
            for stamp in reversed(stencil):
                a = fields.earlier(np.maximum(a, stamp))
            a[:, no] = 255
            np.minimum(best, a, out=best)
        cost = best
    return cost


@lru_cache(16)
def _maneuver_costs(y: int, speed: int, analog: bool, rising: bool) -> _Pair:
    fields = _risk(rising)
    a = []
    buttons = [NOOP, RIGHT, LEFT, *_maneuvers(y, analog)]
    for hot in (0, 1):
        for b in buttons:
            if hot and b not in (FIRE, RF, LF):
                continue
            dx, land = _arc(y, b, hot)[-1]
            terminal = (
                _offset(_escape(land, speed, analog, rising), dx)
                if land in HEIGHTS
                else None
            )
            r = fields.profile(list(_profile(y, b, speed, hot)), terminal)
            a.append(r[:, 22:-21, : 1 if hot or b not in (1, 11, 12) else 2])
    match, values = fields.delay(np.concatenate(a, axis=2), H, speed)
    if y == 53:
        values = np.pad(
            values,
            ((0, 0), (0, 0), (0, (14 if analog else 8) - values.shape[-1])),
        )
    return match, values


S = 137
coords = [(x, y) for y in HEIGHTS for x in Xrange] + [WIN]
M = len(coords)
number = {p: i for i, p in enumerate(coords)}


@cache
def _moves(analog: bool) -> SimpleNamespace:
    acts = [NOOP, RIGHT, LEFT, *_maneuvers(197, analog)]
    costs = _time_to_roof(analog, 150 if analog else 105)
    distance = np.array([costs.get(p, 5000) for p in coords], np.float32)
    n = len(acts)
    dst = np.empty((M, n * 2), np.int32)
    gain = np.empty_like(dst, np.float32)
    for i, p in enumerate(coords):
        for j, b in enumerate(acts * 2):
            boost = j >= n
            if e := _edge(*p, b, boost):
                dt, q = e
                k = number[q]
                dst[i, j] = dt * M + k
                gain[i, j] = (
                    distance[i] - distance[k] - 0.3 * (b in (1, 11, 12))
                )
            else:
                dst[i, j] = M + i
                gain[i, j] = -5e6
    dst[-1, :] = M * 2 - 1
    gain[-1, :] = 1
    return SimpleNamespace(
        gain=gain[:, :n],
        delta=gain[:, n + 5 :] - gain[:, 5:n],
        dst=dst[:, :n],
        jump=dst[:, n + 5 :],
        acts=acts,
        distance=distance,
    )


@lru_cache(2)
def _interpolation(analog: bool) -> list[np.ndarray]:
    p = _links(analog).grid
    coords = p.interpolate()
    return [
        np.r_[v.ravel(), p.win if j < 2 else 0] for j, v in enumerate(coords)
    ]


class _Search:
    """Score routes in a beam, then commit to at most three moves."""

    forecast: np.ndarray | None = None
    stamp = 0

    def prospects(self, troops: _Traffic, speed: int) -> np.ndarray:
        t = self.elapsed
        if self.forecast is None or not 0 <= t - self.stamp < self.refresh:
            days = 20
            v = _Schedules(
                troops,
                speed,
                self.phase,
                self.slip,
                8 * (days + 1),
                self.worlds,
            )
            coarse = _estimate(
                v, self.analog, slots=days, penalty=self.penalty
            ).mean(2)
            lo, hi, w = _interpolation(self.analog)
            g = (1 - w) * coarse[:, lo] + w * coarse[:, hi]
            a = np.arange(8 * days)
            i = a // 8
            frac = (a % 8).astype(np.float32)[:, None] * 0.125
            self.forecast = g[i] + frac * (g[i + 1] - g[i])
            self.stamp = t
        return self.forecast[t - self.stamp : t - self.stamp + 80]

    def __init__(self, analog: bool) -> None:
        self.analog = analog
        self.refresh, self.worlds, self.penalty, self.weight, self.danger = (
            (12, 8, 0, 1.0, 2800) if analog else (16, 10, 18, 0.65, 1800)
        )
        self.map = _moves(analog)
        self.value = np.empty(M * (H + 32), np.float32)
        self.prev = np.empty_like(self.value, np.int32)
        self.button = np.empty_like(self.prev)
        self.follow: list[_Point] = []
        self.weights = self.danger / (1 + 0.15 * np.arange(H, dtype=np.float32))
        self.phase = self.elapsed = self.slip = 0

    def choose(self, x: int, y: int, speed: int, tracks: _Traffic) -> int:
        """Keep six routes at each arrival time for the next 32 decisions.

        Index a node by (arrival time, floor, horizontal position). For each
        site the first five choices are wait, right, left, up, down. A jump
        has two possible destinations depending on the color of the bomb.
        """
        here = number[x, y]
        if self.follow:
            p, b = self.follow.pop(0)
            if p == here:
                return b
        best = self.value
        best.fill(-np.inf)
        best[here] = 0
        parent = self.prev
        move = self.button
        current = HEIGHTS.index(y)
        ind, tab = _maneuver_costs(y, speed, self.analog, self.phase < 12)
        sectors = [
            (i, min(1, 3 / (age + 0.5)) / 255 / len(ks), h)
            for h, ks, age in tracks
            for i in ks
        ]
        idx, wt, blue = zip(*(sectors or [(0, 0.0, 0)]), strict=False)
        w = np.asarray(wt, np.float32)
        blue = w * np.asarray(blue, np.float32)
        index = ind[:, idx]
        span, end = H, H * M
        risk_count = 11 if self.analog else 7
        model = self.map
        V = self.prospects(tracks, speed)
        extra = ((V - model.distance) * self.weight).ravel()
        for t in range(span):
            row = best[t * M : t * M + M]
            sites = np.flatnonzero(np.isfinite(row))
            if not len(sites):
                continue
            if len(sites) > 6:
                sites = sites[row[sites].argpartition(-6)[-6:]]
            platform, x0 = divmod(sites, S)
            sub = tab[index[t], x0[:, None]]
            # Only a completed climb or boost can put the player elsewhere.
            if t >= (16 if y == 53 else 24):
                for j in np.flatnonzero(platform != current):
                    if platform[j] == len(HEIGHTS):
                        sub[j] = 0
                    else:
                        ix, data = _maneuver_costs(
                            HEIGHTS[platform[j]],
                            speed,
                            self.analog,
                            self.phase < 12,
                        )
                        sub[j] = data[ix[t, idx], x0[j]]
            field = w @ sub
            boost = np.minimum(1, blue @ sub[..., 6:risk_count:2])
            bonus = 4 * boost + field[:, 6:risk_count:2]
            risk = np.empty_like(model.gain[sites])
            risk[:, :5] = field[:, :5]
            low = field[:, 5:risk_count:2]
            risk[:, 5:] = low + boost * (field[:, risk_count:] - low)
            q = model.gain[sites]
            G = model.dst[sites] + M * t
            R = model.jump[sites] + M * t
            q += extra[sites + M * t, None] - extra[G]
            q[:, 5:] += (
                boost * (model.delta[sites] + extra[G[:, 5:]] - extra[R])
                + (25 * 0.46) * bonus
            )
            score = row[sites, None] + (0.98**t) * q - self.weights[t] * risk
            dest = model.dst[sites]
            np.copyto(dest[:, 5:], model.jump[sites], where=boost >= 0.5)
            dest += t * M
            if dest.max() >= end:
                score -= np.maximum(0, dest // M - span) * 0.98**span
            np.maximum.at(best, dest, score)
            i, j = np.nonzero(best[dest] == score)
            parent[dest[i, j]] = sites[i] + t * M
            move[dest[i, j]] = j
        pick = end + best[end:].argmax()
        tail = []
        while pick >= M:
            z = move[pick]
            pick = parent[pick]
            if pick < 3 * M:
                tail.append((pick % M, model.acts[z]))
        self.follow = tail[-2::-1]
        return tail[-1][1]


class KingKong(Atari):
    """Ride blue bombs to get past the gaps on the way to the captive."""

    task = "KingKong-v5"
    actions = (NOOP, FIRE, UP, RIGHT, LEFT, DOWN)

    def _reset(self) -> None:
        self.actor = _Climber()
        self.plan = _Search(self.continuous)
        self.wave = 0

        self.pose = (-1, -1)
        self._restart()

    def _restart(self) -> None:
        self.phase = 1000
        self.hazards: _Traffic = []
        self.air = self.live = self.docked = self.won = False
        self.button = NOOP
        self.time = 0
        self.ride: tuple[int, int, int] | None = None
        self.slip = 0
        self.climb: int | None = None
        self.plan.follow = []
        self.plan.forecast = None

    def move(self, obs: np.ndarray, step: int) -> int:
        """Track this level and take the first move of a safe route."""
        self.button = self._pick(obs[-1])
        return int(self.button)

    def _pick(self, pic: np.ndarray) -> int:
        where = self.actor.read(pic, self.button)
        before, self.pose = self.pose, where
        x, y = where
        if y < 0:
            if self.won:
                self.wave += 1
            if self.live:
                self._restart()
            return UP
        if not self.live:
            if (x, y) != (80, 221):
                return UP
            self.live = True
        lag = bool(self.actor.lag)
        if self.phase == 1:
            self.hazards = [
                (m, {i for _, i in _reverse([(m, j) for j in ids])}, age)
                for m, ids, age in self.hazards
            ]
        if 0 < self.phase < 1000:
            self.phase -= 1
        if y < 125 and self.phase == 1000:
            self.phase = 39
        speed = min(4, 2 + self.wave)
        self.hazards, late = _update(
            self.hazards, _sightings(pic), where, speed, self.phase
        )
        self.time += 1
        self.slip = (0 if late else self.slip + 1) % 64
        if self.air:
            if y > before[1] and (221 - y) % 24 == 0:
                self.air = False
                self.docked = not lag
            return NOOP
        if self.docked:
            self.docked = False
            return NOOP
        if self.ride:
            b, dest, until = self.ride
            if dest == 29 and y <= 49 and abs(x - 80) <= 1:
                self.won = True
            if self.time < until or dest == 29:
                return b
            # Use the position when the new command will take effect.
            if abs(y - dest) <= 2:
                y = dest
            self.ride = None
        if lag:
            if self.button == RIGHT and x < 148:
                x += 1
            elif self.button == LEFT and x > 12:
                x -= 1
        if (x, y) not in places:
            return UP
        scene = self.hazards
        if lag:
            scene = [
                (m, k, a - 1)
                for m, k, a in _advance(scene, _after(self.phase <= 1, speed))
                if k
            ]
        self.plan.elapsed = self.time
        self.plan.phase = max(0, self.phase - lag)
        self.plan.slip = self.slip
        if (x, y) in half:
            b = self.climb or UP
        else:
            b = self.plan.choose(x, y, speed, scene)
            self.climb = b if b in (UP, DOWN) else None
        if b in (UP, DOWN):
            dy = 12 if b == DOWN else -24 if y == 53 else -12
            self.ride = b, y + dy, self.time + abs(dy)
        if b in (FIRE, RF, LF):
            self.air = True
        return b
