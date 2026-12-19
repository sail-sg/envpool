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

"""Navigate Montezuma's Revenge in native screen coordinates (160 × 210).

Number the rooms from the top down, left to right::

             0  1  2           Room 1 is the entrance.
          3  4  5  6  7
       8  9 10 11 12 13 14
   15 16 17 18 19 20 21 22 23  Room 15 holds the treasure.

Spend the first key on the right door. Collect two more for the treasure
doors in room 17. On the first pyramid they're in rooms 7 and 14. On the
second they're in 14 and 21. From the third pyramid on, get one in
room 7, take a sword from room 10, then go for the key in room 20.
"""

from collections import deque
from collections.abc import Callable, Iterator
from functools import cache
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    DOWN,
    DR,
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UP,
    Atari,
)
from envpool.atari._paths import Jump, crossing, reflect
from envpool.atari._vision import window_reduce

# Coordinates where each beam can hit the player (inclusive).
_BEAMS = {
    7: ((14, 21), (34, 49), (110, 125), (138, 145)),
    12: ((34, 49), (58, 73), (86, 101), (110, 125)),
}
_BRIDGES = {10, 18, 20, 22}
_PATROLS = {1: range(58, 109), 18: range(37, 126)}
_RISE = (0, 0, 3, 6, 9, 11, 13, 15, 16, 17, 17)
_JUMP = _RISE + (17,) + _RISE[:1:-1]


def _span(a: int, b: int, left: bool = False) -> int:
    if left:
        a, b = 160 - b, 160 - a
    return (1 << (b + 1)) - (1 << max(0, a))


@cache
def _patrol(bounds: range, speed: float) -> tuple[int, ...]:
    # The guard stays an extra tick at each end while it turns.
    length = len(bounds)
    age = np.arange(2 * length / speed) * speed
    x = bounds.start + reflect(np.floor(age) + 0.5, 0, length) - 0.5
    return tuple(map(int, x))


@cache
def _expected(path: tuple[int, ...], pooled: bool) -> np.ndarray:
    x = np.asarray(path)
    return (x + np.roll(x, 1)) * 0.5 if pooled else x


def _phase(
    path: tuple[int, ...], samples: dict[int, float], now: int, pooled: bool
) -> int:
    """Locate the guard along its patrol using its recent positions."""
    trail = _expected(path, pooled)
    phases = np.arange(len(path))
    error = np.zeros(len(path))
    for t, x in samples.items():
        error += np.minimum(5, abs(trail[(phases + t - now) % len(path)] - x))
    best = phases[error == error.min()]
    return int(best[len(best) // 2])


def _leap(
    clear: Callable[[int, int], int],
    skip: int,
    left: bool,
    snakes: tuple[int, ...],
) -> Jump:
    # A jump advances a pixel every frame except at takeoff and landing.
    padding = -len(_JUMP) % skip
    arc = _JUMP + (0,) * padding
    distance = [max(0, i - 1) - (i >= len(_JUMP)) for i in range(len(arc))]

    starts = -1
    for snake in snakes:
        # Jump 10–13 pixels before a snake from the right, 8–11 from the left.
        x = 160 - snake if left else snake
        first = x - (13 if left else 11)
        starts &= ~_span(x - 19, x - 1) | _span(first, first + 3)

    def takeoffs(t: int) -> int:
        ok = starts
        for i, h in enumerate(arc):
            ok &= clear(t + i, h) >> distance[i]
        return ok

    return Jump(takeoffs, len(arc) // skip, len(arc) - 2, LF if left else RF)


def _floor_path(
    room: int,
    skip: int,
    start: int,
    goal: int,
    age: int,
    guard: tuple[int, ...],
    snakes: tuple[int, ...],
) -> list[int] | None:
    """Stay clear of every hazard, including while waiting for a jump."""
    left = goal < start
    if left:
        start, goal = 160 - start, 160 - goal
    bridge = _span(33, 127) if room in _BRIDGES else 0
    ground = sum(_span(x - 6, x + 6, left) for x in snakes)
    gap = int(skip > 1)
    beams = sum(_span(a - gap, b + gap, left) for a, b in _BEAMS.get(room, ()))

    @cache
    def clear(t: int, height: int = 0) -> int:
        phase = age + t
        # All beams are dark for 36 of every 128 frames. The bridges
        # vanish a frame later. Account for uncertainty between observations.
        bad = 0 if skip // 2 <= (phase + 1) % 128 < 36 - skip // 2 else beams
        if not height:
            bad |= ground
            if bridge and (phase + skip) % 128 < 36 + 2 * skip:
                bad |= bridge
        if guard and height < 13:
            radius = (7 if height <= 6 else 6 if height <= 9 else 5) + 1
            x = guard[t % len(guard)]
            bad |= _span(x - radius, x + radius, left)
        return ~bad

    jump = (
        _leap(clear, skip, left, snakes) if bridge or guard or snakes else None
    )
    return crossing(
        clear,
        start,
        goal,
        LEFT if left else RIGHT,
        range(0, 6 * 128, skip),
        jump,
    )


class MontezumaRevenge(Atari):
    """Follow landmarks from room to room, timing jumps from the screen."""

    task = "MontezumaRevenge-v5"
    supports_raw = True

    def _reset(self) -> None:
        """Start on the landing above the conveyor."""
        self._x, self._feet = 80.0, 93.0
        self._run: list[float] = []
        self._direction = 0
        self._takeoff_x = self._x
        self._level = 1
        self._vanish: int | None = None
        self._path: deque[int] = deque()
        self._enter(1)
        self._prev = NOOP
        self._stuck = False

    def _locate(self, obs: np.ndarray) -> tuple[float, float] | None:
        if self.raw:
            j, i = np.nonzero((obs[0, 39:] == 228) & (obs[1, 39:] == 111))
            if not j.size:
                return None
            return float(i.mean() + 0.5), float(j.min() + 54)

        # The tunic is almost as dark as a ladder in gray. A sprite
        # breaks up the tile pattern with colors rare in the background.
        field = obs[-1, 17:]
        h, w = field.shape
        padded = np.pad(field, ((8, 8), (3, 3)))
        f = padded.astype(np.float32)
        edges = window_reduce(f, 2, 4, np.maximum)
        hat = edges[:h, 1 : w + 1]
        boots = edges[6 : h + 6, 1 : w + 1]
        tunic = (
            window_reduce(abs(f - 108), 4, 2, np.add)[3 : h + 3, 2 : w + 2]
            * 0.125
        )
        face = window_reduce(f, 2, 2, np.maximum)[2 : h + 2, 2 : w + 2]
        counts = np.bincount(field.ravel(), minlength=256)
        weights = (12 / np.sqrt(np.maximum(1, counts))).astype(np.float32)
        rare = window_reduce(weights[padded], 8, 4, np.add)[:h, 1 : w + 1]
        cost = (
            abs(hat - 158)
            + tunic
            + abs(boots - 171)
            + 0.4 * abs(face - 132)
            - rare
        )
        xx = np.arange(w) / 0.525
        yy = (np.arange(h) + 17) / 0.4
        cost += np.minimum(
            22, abs(xx - self._x) + abs(yy[:, None] - self._feet)
        )
        y, x = divmod(int(cost.argmin()), w)
        if cost[y, x] > -70:
            return None
        return float(xx[x]), float(yy[y])

    def _mark(self, column: int, rows: slice, default: float) -> float:
        """Center a hat or skull by its contrast with the tiles above it."""
        u = min(80, max(3, column))
        field = self._obs[-1, :, u - 3 : u + 4]
        bg = field[rows.start - 2].astype(float)
        ink = (np.maximum(field[rows] - bg, 0) / np.maximum(24, 236 - bg)).sum(
            0
        )
        if not ink.any():
            return default
        # Favor the wide brim over the off-center crown.
        ink = np.minimum(ink, 0.4 * ink.max())
        offset = float(ink @ np.arange(-3, 4) / ink.sum())
        return (u + 0.5 + offset) / 0.525

    def _hat(self, floor: int) -> int:
        if self.raw:
            row = self._obs[:, floor - 15]
            x = np.flatnonzero((row[0] == 200) & (row[1] == 72))
            return round(float(x.mean()) + 0.5 if x.size else self._x)
        y = int(0.4 * (floor - 16))
        return round(self._mark(int(self._x * 0.525), slice(y, y + 2), self._x))

    def _skull(self, floor: int) -> float:
        if self.raw:
            i = np.nonzero(self._obs[1, floor - 15 : floor] > 233)[1]
            return float(i.mean()) + 0.5 if i.size else -1
        y = round(0.4 * floor)
        band = slice(y - 6, y)
        i = np.nonzero(self._obs[-1, band] > 190)[1]
        return self._mark(round(float(i.mean())), band, -1) if i.size else -1

    def _watch(self) -> None:
        if self._patrol and len(self._sightings) < 8:
            elapsed = self._time - max(self._sightings, default=-128)
            if (
                elapsed * self._enemy_speed >= 2
                and (x := self._skull(self._floor)) >= 0
            ):
                self._sightings[self._time] = x

    def _lit(self, x: int, y: int) -> bool:
        w, h = (x, y) if self.raw else (int(x * 0.525), int(y * 0.4))
        return bool(
            self._obs[:, h : h + 6, w].any()
            if self.raw
            else self._obs[-1, h : h + 3, w].any()
        )

    def _item(self, slot: int) -> bool:
        x = 56 + 8 * slot
        strip = (
            self._obs[0, 28:44, x : x + 7]
            if self.raw
            else self._obs[-1, 11:17, round(0.525 * x) : round(0.525 * (x + 7))]
        )
        return bool(np.any(strip > 40))

    def _collect(self, slot: int) -> Iterator[int]:
        """Jump for the item until its icon appears above the playfield."""
        while not self._item(slot):
            yield FIRE
        # Picking up the key briefly stops the skull. Time it again
        # while we descend the ladder on the way back.
        self._sightings.clear()

    def _walk(self, x: float, tol: float = 2.0) -> Iterator[int]:
        direction = 1 if x > self._x else -1
        while (x - self._x) * direction > max(tol, self.skip * 0.5):
            yield RIGHT if direction > 0 else LEFT

    def _dismount(self, side: int) -> Iterator[int]:
        vertical = DOWN if self._feet < 93 else UP
        while abs(self._x - 80) < 9:
            if self._feet < 86:
                vertical = DOWN
            elif self._feet > 101:
                vertical = UP
            else:
                # A sideways step first aligns the feet to the platform.
                # Only try another rung if the player didn't move.
                before = self._feet
                yield from repeat(side, max(1, 8 // self.skip))
                if abs(self._x - 80) > 2.7 or abs(self._feet - before) > 1:
                    continue
            yield vertical

    def _climb(self, x: float, floor: float, to: float) -> Iterator[int]:
        """Approach the foot of the ladder, climb and step onto the landing."""
        ascending = to < floor
        on_ladder = False
        cmd = UP if ascending else DOWN
        stalls = 0
        while self._feet > to + 3 if ascending else self._feet < to - 2:
            if abs(self._feet - floor) > 6 and abs(self._x - x) < 9:
                on_ladder = True
            if (
                on_ladder
                or abs(self._x - x) <= 2.6
                or (abs(self._x - x) < 7 and self._stuck and self._prev != cmd)
            ):
                old = self._feet
                yield cmd
                if self._feet != old:
                    stalls = 0
                else:
                    stalls += self.skip
                    if stalls >= 8:
                        on_ladder = False
                        yield RIGHT if self._x < x else LEFT
                        stalls = 0
            else:
                yield RIGHT if self._x < x else LEFT
        yield from repeat(cmd, max(1, 3 // self.skip))

    def _spider(self) -> float:
        if self.raw:
            j, i = np.nonzero(self._obs[1, 80:94] == 186)
            return float(i.mean() + 0.5) if j.size else -1.0
        strip = self._obs[-1, 33:37]
        j, i = np.nonzero(strip > 30)
        xs = (i + 0.5) / 0.525
        use = abs(xs - self._x) > 7.5
        return (
            float(np.average(xs[use], weights=strip[j[use], i[use]]))
            if use.any()
            else -1.0
        )

    @property
    def _enemy_speed(self) -> float:
        return (0.25, 0.5, 1.0)[min(self._level, 3) - 1]

    def _cross_guard(
        self, x: int, floor: int = 180, *, spider: bool = False
    ) -> Iterator[int]:
        direction = 1 if x > self._x else -1
        walk, jump = (RIGHT, RF) if direction > 0 else (LEFT, LF)
        speed = self._enemy_speed
        history: deque[float] = deque(maxlen=round(4 / (speed * self.skip)))
        while direction * (x - self._x) > 2:
            enemy = self._spider() if spider else self._skull(floor)
            away = bool(history) and (enemy - history[0]) * direction > 0.7
            history.append(enemy)
            gap = (enemy - self._takeoff_x) * direction - 1.25
            # Aim to meet the guard at the apex, eleven frames into a jump.
            ideal = 11 * (1 + speed)
            now = ideal + 0.5 * speed * self.skip
            if (
                enemy < 0
                or gap <= 0
                or self._feet < floor - 4
                or gap > now + self.skip
            ):
                yield walk
            elif away or gap > now:
                yield NOOP
            else:
                yield jump

    def _bouncing_skulls(self) -> float:
        if self.raw:
            i = np.nonzero(self._obs[1, 53:93] > 233)[1]
            scale = 1.0
        else:
            i = np.nonzero(self._obs[-1, 21:37] > 197)[1]
            scale = 0.525
        return (float(i.mean()) + 0.5) / scale if i.size else -1.0

    def _lights_off(self, x: int, y: int) -> Iterator[int]:
        while not self._lit(x, y):
            yield NOOP
        while self._lit(x, y):
            yield NOOP

    def _jump_from(self, side: int, x: float) -> Iterator[int]:
        direction = 1 if side == RIGHT else -1
        while (x - self._takeoff_x) * direction > 0:
            yield side
        yield RF if side == RIGHT else LF

    def _cross(self, x: int, snakes: tuple[int, ...] = ()) -> Iterator[int]:
        # Get a stationary view of the brim through the two-frame pool.
        if self._prev != NOOP:
            yield NOOP
        while True:
            guard: tuple[int, ...] = ()
            if self._patrol:
                while len(self._sightings) < 3:
                    yield NOOP
                i = _phase(
                    self._patrol, self._sightings, self._time, not self.raw
                )
                guard = self._patrol[i:] + self._patrol[:i]
            age = (self._time - (self._vanish or 0)) % 128
            steps = _floor_path(
                self._room,
                self.skip,
                self._hat(self._floor),
                x,
                age,
                guard,
                snakes,
            )
            if steps is not None:
                if steps:
                    self._path.extend(steps[1:])
                    yield steps[0]
                return
            yield NOOP

    def _bridge(self, side: int) -> Iterator[int]:
        """Cross from one bank to the other."""
        while self._feet < 92:
            yield NOOP
        snakes = (33,) if self._room == 22 and self._level == 1 else ()
        yield from self._cross(25 if side == LEFT else 135, snakes)

    def _treasure(self) -> Iterator[int]:
        target = 80.0
        while True:
            if self._feet > 99:
                yield NOOP
                continue
            row = self._obs[2, 54, 8:] if self.raw else self._obs[-1, 21, 5:]
            contrast = abs(row.astype(np.int16) - int(row[0]))
            if contrast.any():
                u = np.average(np.arange(len(row)) + 0.5, weights=contrast)
                target = 8 + u if self.raw else (5 + u) / 0.525
            dx = target - self._takeoff_x
            if (
                abs(dx) < 20
                and self._feet >= 90
                and self._prev not in (FIRE, RF, LF)
            ):
                yield FIRE if abs(dx) <= 6 else RF if dx > 0 else LF
            else:
                yield RIGHT if dx > 0 else LEFT

    def _running_x(self) -> float:
        # On this stretch of black sky the brim is alone at its height.
        # Its brightness centroid preserves fractional pixels through the
        # resize. Allow for movement since the two pooled scanlines.
        if self.raw:
            return self._x + 1.2
        brim = self._obs[-1, 30, :34]
        if not brim.any():
            return self._takeoff_x + 1.5
        return (
            float(np.average(np.arange(34) + 0.5, weights=brim)) / 0.525 + 1.7
        )

    def _entrance(self) -> Iterator[int]:
        # Short drop from the middle platform to catch the rope below.
        yield from repeat(NOOP, max(1, 4 // self.skip))
        while self._feet < 92:
            yield NOOP
        yield from repeat(NOOP, max(1, 3 // self.skip))
        if not self._item(0):
            yield RF
            while self._x < 109 or self._feet < 128:
                yield DR
            yield RF
            while self._x < 131:
                yield RIGHT
            yield from self._climb(136, 136, 180)
            yield from self._walk(124)
            yield from self._cross(29)
            yield from self._climb(24, 180, 136)
            yield from self._walk(16)
            yield from self._collect(0)
            while self._feet < 135:
                yield RIGHT
            yield from self._climb(24, 136, 180)
            yield from self._walk(36)
            yield from self._cross(128)
            yield from self._climb(136, 180, 136)
            yield from self._walk(128)
            yield LF
            while self._x > 114:
                yield LEFT
            while self._feet > 122:
                yield UP
            yield LF
            while self._x > 92:
                yield LEFT
            # The conveyor aligns the player with the center ladder.
            while self._feet > 94:
                yield RIGHT if self._x < 78 and self._feet >= 132 else UP
            yield UP
        yield from self._walk(86, tol=1)
        yield RF
        yield from repeat(RIGHT)

    def _route(self) -> Iterator[int]:
        room = self._room
        if room == 1:
            yield from self._entrance()
        elif room == 2:
            if self._level >= 3:
                for x in (21, 53):
                    while self._feet < 90 or self._running_x() < x - 11.5:
                        yield RIGHT
                    yield RF
            yield from self._climb(80, 93, 210)
        elif room == 6:
            while self._feet < 92:
                yield DOWN
            if self._level > 1:
                yield from self._cross_guard(164, 93, spider=self._level >= 3)
            elif not self._item(0):
                yield from self._walk(16)
                yield from self._collect(0)
            yield from repeat(RIGHT)
        elif room == 7:
            if self._vanish is None:
                yield from self._lights_off(16, 60)
                self._vanish = self._time + (1 if self.raw else -1)
            yield from self._cross(131)
            if self._level != 2:
                yield from self._collect(1 if self._level == 1 else 0)
            else:
                yield from repeat(FIRE, 12 // self.skip)
            while self._feet < 92:
                yield NOOP
            yield from self._cross(86)
            yield from self._climb(80, 93, 210)
        elif room == 13:
            side = LEFT if self._feet > 168 or self._level >= 3 else RIGHT
            if self._level >= 3:
                while self._feet < 90:
                    yield DOWN
            yield from self._dismount(side)
            if self._level == 2:
                yield from self._jump_from(side, 62 if side == LEFT else 98)
            yield from repeat(side)
        elif room in (10, 20):
            # Fetch the sword, then the last key.
            there, back, x, slot = (
                (LEFT, RIGHT, 18, 1) if room == 10 else (RIGHT, LEFT, 140, 2)
            )
            yield from self._bridge(there)
            yield from self._walk(x)
            yield from self._collect(slot)
            yield from self._bridge(back)
            yield from repeat(back)
        elif room == 11:
            if self._level >= 3:
                seeking = self._x > 100
                while self._bouncing_skulls() > 113:
                    yield NOOP
                if seeking:
                    yield from repeat(LEFT)
            elif self._level == 2:
                # This amulet clears both bouncing skulls and the rolling
                # skull in the next two rooms.
                yield from self._walk(20)
                yield from self._collect(2)
            else:
                yield from self._jump_from(LEFT, 126)
            yield from self._climb(80, 93, 210)
        elif room == 14:
            yield from self._walk(36, tol=1)
            yield RF
            while self._x < 68 and self._feet < 163:
                yield DR
            while (
                self._feet > (135 if self._level != 2 else 126)
                and self._feet < 165
            ):
                yield UP
            yield RF
            while self._x < 86:
                yield UP
            yield LF
            while self._x > 73 and self._feet < 164:
                yield LEFT
            while self._feet < 164:
                yield DOWN
            yield from self._climb(80, 168, 212)
        elif room == 22:
            if self._x > 136:
                yield from self._bridge(LEFT)
                yield from repeat(LEFT)
            while self._lit(48, 94):
                yield NOOP
            while not self._lit(48, 94):
                yield NOOP
            if self._level == 2:
                while self._spider() < 88:
                    while self._lit(48, 94):
                        yield NOOP
                    while not self._lit(48, 94):
                        yield NOOP
                yield from self._dismount(LEFT)
                yield from self._jump_from(LEFT, 50)
                yield from repeat(LEFT)
            yield from self._dismount(RIGHT)
            yield from repeat(RIGHT)
        elif room == 23:
            yield from self._walk(96)
            yield RF
            while self._feet < 92 or self._x < 118:
                yield RIGHT
            yield RF
            yield from repeat(LEFT)
        elif room == 21:
            if self._level == 2:
                yield from self._walk(20)
                yield from self._collect(1)
            else:
                yield from self._cross_guard(64, 93, spider=True)
            yield from self._climb(80, 93, 25)
        elif room == 19:
            side = RIGHT if self._level >= 3 and self._x < 136 else LEFT
            yield from self._dismount(side)
            # With a sword, we can walk through the spider in either direction.
            yield from repeat(side)
        elif room == 15:
            yield from self._treasure()
        elif room in (12, 16, 17, 18):
            if room in (12, 18):
                yield from self._cross(20)
            yield from repeat(LEFT)
        yield from repeat(NOOP)

    def move(self, obs: np.ndarray, step: int) -> int:
        """Resume navigation in the room where the player actually appeared."""
        self._obs = obs
        self._time = step * self.skip
        # While running a crossing, check often enough to see when we
        # leave the room, even if the last jump takes us past our goal.
        if not self._path or self._time % 32 == 0:
            if (pos := self._locate(obs)) is not None:
                self._track(*pos)
                self._watch()
            elif not self._path:
                return self._prev
        self._prev = self._path.popleft() if self._path else next(self._plan)
        return self._prev

    def _track(self, x: float, y: float) -> None:
        dx, dy = x - self._x, y - self._feet
        width = 3 + 2 * sum(self._room >= start for start in (3, 8, 15))
        if self._room == 15:
            if abs(x - 80) < 8 and abs(y - 93) < 16 and dy < -58:
                self._level += 1
                self._enter(1)
        elif dx > 107 and self._x < 23:
            self._enter(self._room - 1)
        elif dx < -107 and self._x > 137:
            self._enter(self._room + 1)
        elif dy < -84 and self._feet > 173:
            self._enter(self._room + width + 1)
        elif dy > 84 and self._feet < 92:
            self._enter(self._room - width + 1)
        # Each step on a level floor advances a pixel per frame. For
        # takeoff, refine the coarse x reading with recent steps.
        direction = {LEFT: -1, RIGHT: 1}.get(self._prev, 0)
        if (
            not direction
            or direction != self._direction
            or abs(dx - direction * self.skip) > 2.5
            or abs(dy) > 2.5
        ):
            self._run.clear()
        self._direction = direction
        self._run = [p + direction * self.skip for p in self._run[-11:]]
        self._run.append(x)
        self._takeoff_x = sum(self._run) / len(self._run) + (
            0.6 * direction if not self.raw else 0
        )
        self._stuck = abs(dx) < 0.65 and abs(dy) < 1.1
        self._x, self._feet = x, y

    def _enter(self, room: int) -> None:
        self._room = room
        self._plan = self._route()
        self._path.clear()
        bounds = _PATROLS.get(room)
        guarded = not (room == 18 and self._level == 2)
        self._patrol = (
            _patrol(bounds, self._enemy_speed) if bounds and guarded else ()
        )
        self._sightings: dict[int, float] = {}
        self._floor = 180 if room == 1 else 93
