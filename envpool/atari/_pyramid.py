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

from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import cache
from itertools import chain, repeat
from math import ceil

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
    JoystickSequence,
)
from envpool.atari._paths import Jump, crossing
from envpool.atari._vision import window_reduce

# Coordinates where each beam can hit the player (inclusive).
_BEAMS = {
    7: ((14, 21), (34, 49), (110, 125), (138, 145)),
    12: ((34, 49), (58, 73), (86, 101), (110, 125)),
}
_BRIDGES = {10, 18, 20, 22}
_SKULL, _ROLLING, _SPIDER = range(58, 109), range(37, 126), range(9, 152)
_PATROLS = (
    {1: _SKULL, 21: _SPIDER},
    {1: _SKULL, 22: _SPIDER},
    {1: _SKULL, 18: _ROLLING, 6: _SPIDER},
)
_RISE = (0, 0, 3, 6, 9, 11, 13, 15, 16, 17, 17)
_JUMP = _RISE + (17,) + _RISE[:1:-1]


def _span(a: int, b: int, left: bool = False) -> int:
    if left:
        a, b = 160 - b, 160 - a
    return (1 << (b + 1)) - (1 << max(0, a))


@cache
def _patrol(bounds: range, frames_per_pixel: int) -> tuple[int, ...]:
    # Repeat the end positions as the guard turns.
    return tuple(
        x
        for x in chain(bounds, reversed(bounds))
        for _ in range(frames_per_pixel)
    )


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
) -> Jump:
    # A jump advances a pixel every frame except at takeoff and landing.
    # Release FIRE on foot for at least one frame before the next jump.
    padding = skip - len(_JUMP) % skip
    arc = _JUMP + (0,) * padding
    distance = [max(0, i - 1) - (i >= len(_JUMP)) for i in range(len(arc))]

    def takeoffs(t: int) -> int:
        ok = -1
        for i, h in enumerate(arc):
            ok &= clear(t + i, h) >> distance[i]
        return ok

    return Jump(takeoffs, len(arc) // skip, len(arc) - 2, LF if left else RF)


type _Move = int | Sequence[int]
type _Band = tuple[int, int]


def _snakes(*positions: int, left: bool = False) -> tuple[_Band, ...]:
    # Clearance is asymmetric. Jump 8–11 pixels before the snake
    # going right, 10–13 going left.
    return tuple((x - 3 + left, x + 4 + left) for x in positions)


@cache
def _walk_after_landing() -> list[float]:
    """Expected walk to within jumping distance of the next jewel."""
    # Where 581 jewels appeared in our games, in 15-pixel bins.
    # Treat each spot within a bin as equally likely.
    spots = np.arange(18.5, 138)
    counts = np.repeat([37, 31, 48, 54, 84, 118, 102, 107], 15)
    # Jump 10 pixels either way by the apex and reach another 11.5.
    walk = np.maximum(0, abs(np.arange(160)[:, None] - spots) - 21.5)
    expected: list[float] = np.average(walk, axis=1, weights=counts).tolist()
    return expected


class MontezumaRevenge(JoystickSequence):
    """Follow landmarks from room to room, timing jumps from the screen."""

    task = "MontezumaRevenge-v5"
    supports_raw = True

    def play(self) -> Iterator[int]:
        """Open the right door, fetch both treasury keys, and reach room 15."""
        self._x, self._feet = 80.0, 93.0
        self._vanish: int | None = None
        self._prev = NOOP
        if (pos := self._locate(self.obs)) is not None:
            self._x, self._feet = pos

        through = self._through

        def down() -> Iterator[int]:
            return self._climb(80, 93, 210)

        for self._level in chain((1, 2), repeat(3)):
            self._frames_per_pixel = (4, 2, 1)[self._level - 1]
            first, second = self._level == 1, self._level == 2
            later = self._level >= 3
            yield from through(1, RIGHT, self._entrance())
            yield from through(
                2,
                DOWN,
                self._cross(77, _snakes(21, 53)) if later else (),
                down(),
            )
            landing = (
                self._cross(144, ladder=80) if later else self._step_down(92)
            )
            yield from through(
                6, RIGHT, landing, self._collect(0) if first else ()
            )
            yield from through(7, DOWN, self._lasers(), down())
            if not later:
                yield from self._east()
            yield from through(
                13,
                LEFT,
                self._step_down(90) if later else (),
                self._dismount(LEFT),
                self._jump_from(LEFT, 62) if second else (),
            )
            yield from through(12, LEFT, self._cross(20))

            if later:
                yield from through(11, LEFT, self._wait_for_skulls())
                yield from through(10, RIGHT, self._fetch(24, 25))  # Sword.
                approach = self._wait_for_skulls()
            elif second:
                approach = self._collect(2)  # Amulet.
            else:
                approach = self._jump_from(LEFT, 126)
            yield from through(11, DOWN, approach, down())
            if later:
                yield from through(19, RIGHT, self._dismount(RIGHT))
                yield from through(20, LEFT, self._fetch(136, 135))  # Key.
            yield from through(
                19,
                LEFT,
                self._dismount(LEFT),
                self._jump_from(LEFT, 32) if first else (),
            )
            yield from through(18, LEFT, self._cross(20))
            yield from through(17, LEFT)  # Spend both keys.
            yield from through(16, LEFT)
            yield from through(15, NOOP, self._treasure())

    def _through(
        self, room: int, way: int, *legs: Iterable[_Move]
    ) -> Iterator[int]:
        """Follow the landmarks until we see the exit."""
        self._room = room
        bounds = _PATROLS[self._level - 1].get(room)
        self._patrol = _patrol(bounds, self._frames_per_pixel) if bounds else ()
        self._spider = bounds == _SPIDER
        self._sightings: dict[int, float] = {}
        self._floor = 180 if room == 1 else 93
        self._watch()
        for move in chain(*legs, repeat(way)):
            # Reobserve after each decision or planned crossing. The
            # planner stops inside the room, short of any doorway.
            steps = [move] if isinstance(move, int) else move
            yield from steps
            self._prev = steps[-1]
            while (pos := self._locate(self.obs)) is None:
                yield self._prev
            exited = isinstance(move, int) and self._exited(way, *pos)
            self._x, self._feet = pos
            if exited:
                return
            self._watch()

    @property
    def _time(self) -> int:
        return self.step * self.skip

    def _locate(self, obs: np.ndarray) -> tuple[float, float] | None:
        if self.raw:
            j, i = np.nonzero((obs[0, 39:] == 228) & (obs[1, 39:] == 111))
            if not j.size:
                return None
            return float(i.mean() + 0.5), float(j.min() + 54)

        # Find the hat above the yellow boots. Favor patches that break up
        # the background pattern, especially when climbing a tiled wall.
        field = obs[-1, 17:]
        h, w = field.shape
        padded = np.pad(field, ((8, 8), (3, 3)))
        f = padded.astype(np.float32)
        edges = window_reduce(f, 2, 4, np.maximum)
        hat = edges[:h, 1 : w + 1]
        boots = edges[6 : h + 6, 1 : w + 1]
        counts = np.bincount(field.ravel(), minlength=256)
        weights = (12 / np.sqrt(np.maximum(1, counts))).astype(np.float32)
        rare = window_reduce(weights[padded], 8, 4, np.add)[:h, 1 : w + 1]
        cost = abs(hat - 158) + abs(boots - 171) - rare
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
        field = self.obs[-1, :, u - 3 : u + 4]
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
        """Estimate the current x from the brim on a level floor."""
        # The screen lags movement by a frame. In gray, we see the brim
        # from the preceding frame too.
        dx = int(self._prev == RIGHT) - int(self._prev == LEFT)
        motion = dx * (1 if self.raw else 1.5)
        if self.raw:
            row = self.obs[:, floor - 15]
            x = np.flatnonzero((row[0] == 200) & (row[1] == 72))
            center = float(x.mean()) + 0.5 if x.size else self._x
            return round(center + motion)
        y = int(0.4 * (floor - 16))
        return round(
            self._mark(int(self._x * 0.525), slice(y, y + 2), self._x) + motion
        )

    def _guard(self) -> float:
        """Locate the white skull or green spider guarding this floor."""
        floor = self._floor
        if self.raw:
            strip = self.obs[1, floor - 15 : floor + self._spider]
            i = np.nonzero(strip == 186 if self._spider else strip > 233)[1]
            return float(i.mean() + 0.5) if i.size else -1

        y = round(0.4 * floor)
        band = slice(y - 6, y)
        strip = self.obs[-1, band]
        if self._spider:
            j, i = np.nonzero(strip > 30)
            xs = (i + 0.5) / 0.525
            use = (
                (abs(xs - self._x) > 7.5)
                & (abs(xs - 80) > 9)
                & (xs > 3)
                & (xs < 157)
            )
            return (
                float(np.average(xs[use], weights=strip[j[use], i[use]]))
                if use.any()
                else -1
            )
        i = np.nonzero(strip > 190)[1]
        return self._mark(round(float(i.mean())), band, -1) if i.size else -1

    def _watch(self) -> None:
        if self._patrol and len(self._sightings) < 8:
            elapsed = self._time - max(self._sightings, default=-128)
            if (
                elapsed >= 2 * self._frames_per_pixel
                and (x := self._guard()) >= 0
            ):
                self._sightings[self._time] = x

    def _lit(self, x: int, y: int) -> bool:
        w, h = (x, y) if self.raw else (int(x * 0.525), int(y * 0.4))
        return bool(
            self.obs[:, h : h + 6, w].any()
            if self.raw
            else self.obs[-1, h : h + 3, w].any()
        )

    def _item(self, slot: int) -> bool:
        x = 56 + 8 * slot
        strip = (
            self.obs[0, 28:44, x : x + 7]
            if self.raw
            else self.obs[-1, 11:17, round(0.525 * x) : round(0.525 * (x + 7))]
        )
        return bool(np.any(strip > 40))

    def _collect(self, slot: int) -> Iterator[int]:
        """Jump through a left-bank item toward the route back."""
        yield from self._walk(11)
        while not self._item(slot):
            yield RF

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

    def _climb(self, x: int, floor: int, to: float) -> Iterator[int]:
        """Approach the foot of the ladder, climb and step onto the landing."""
        ascending = to < floor
        cmd = UP if ascending else DOWN
        while self._feet > to + 3 if ascending else self._feet < to - 2:
            if abs(self._feet - floor) > 6 and abs(self._x - x) < 8:
                yield cmd
                continue
            # Pressing up or down snaps us to the ladder from four
            # pixels to its left or five to its right.
            offset = self._hat(floor) - x
            if -3 <= offset <= 4:
                yield cmd
            else:
                yield RIGHT if offset < 0 else LEFT
        yield from repeat(cmd, max(1, 3 // self.skip))

    def _bouncing_skulls(self) -> float:
        if self.raw:
            i = np.nonzero(self.obs[1, 53:93] > 233)[1]
            scale = 1.0
        else:
            i = np.nonzero(self.obs[-1, 21:37] > 197)[1]
            scale = 0.525
        return (float(i.mean()) + 0.5) / scale if i.size else -1.0

    def _lights_off(self, x: int, y: int) -> Iterator[int]:
        while not self._lit(x, y):
            yield NOOP
        while self._lit(x, y):
            yield NOOP

    def _jump_from(self, side: int, x: float) -> Iterator[int]:
        direction = 1 if side == RIGHT else -1
        while (x - self._x) * direction > 0:
            yield side
        yield RF if side == RIGHT else LF

    def _floor_path(
        self, goal: int, airborne: tuple[_Band, ...], ladder: int | None
    ) -> list[int] | None:
        """Plan from a ladder or a safe place to wait on the floor."""
        start = ladder if ladder is not None else self._hat(self._floor)
        room, skip, pooled = self._room, self.skip, not self.raw
        age = (self._time - (self._vanish or 0)) % 128
        if room in _BEAMS and (age < 36 or age + skip > 128):
            # Rooms load with their lasers on, even midway through a
            # dark interval. Look before committing to the crossing.
            lo, hi = _BEAMS[room][0]
            if self._lit((lo + hi) // 2, 60):
                return None
        guard = self._patrol
        offset = (
            _phase(guard, self._sightings, self._time, pooled) if guard else 0
        )
        left = goal < start
        if left:
            start, goal = 160 - start, 160 - goal
        gap = int(pooled)  # A gray column spans nearly two native pixels.
        bridge = _span(37 - gap, 123 + gap) if room in _BRIDGES else 0
        high = sum(_span(a, b, left) for a, b in airborne)
        beams = sum(
            _span(a - gap, b + gap, left) for a, b in _BEAMS.get(room, ())
        )

        @cache
        def clear(t: int, height: int = 0) -> int:
            # The lasers are safe for 36 of every 128 frames. At those
            # times a player on a bridge will fall on the next frame.
            # Allow for the fade starting anywhere between observations.
            phase = (age + t) % 128
            bad = beams if phase + skip > 36 else 0
            if not height and (phase < 36 or phase + skip > 128):
                bad |= bridge
            if height < 13:
                bad |= high
            if guard and height < 13:
                # The guard is narrower near the top. Leave a pixel of clearance.
                radius = (7 if height <= 6 else 6 if height <= 9 else 5) + 1
                x = guard[(offset + t) % len(guard)]
                bad |= _span(x - radius, x + radius, left)
            # Stop on the bank, inside this room.
            return _span(1, 150) & ~bad

        rungs = self._floor - self._feet if ladder is not None else 0
        lead = ceil((rungs + 3) / skip) * skip if rungs > 6 else 0
        # When the ladder ends at a bridge, choose when to descend the
        # last few rungs as part of the crossing. Allow three pixels of
        # uncertainty in the estimated distance to the deck.
        for t in range(lead):
            if not (clear(t, max(0, int(rungs) - 3 - t)) & (1 << start)):
                return None
        jump = _leap(clear, skip, left) if bridge or guard or high else None
        walk = crossing(
            clear,
            start,
            goal,
            LEFT if left else RIGHT,
            range(lead, 6 * 128, skip),
            jump,
        )
        return None if walk is None else [DOWN] * (lead // skip) + walk

    def _cross(
        self,
        x: int,
        airborne: tuple[_Band, ...] = (),
        *,
        ladder: int | None = None,
    ) -> Iterator[_Move]:
        if ladder is None:
            # Center the brim in a stationary, grounded view.
            while self._feet < self._floor - 2 or self._prev != NOOP:
                yield NOOP
        while self._patrol and len(self._sightings) < 3:
            yield NOOP
        while (steps := self._floor_path(x, airborne, ladder)) is None:
            yield NOOP
        if steps:
            yield steps

    def _bridge(self, side: int) -> Iterator[_Move]:
        """Cross from one bank to the other."""
        snakes = (
            _snakes(33, left=True)
            if self._room == 22 and self._level == 1
            else ()
        )
        yield from self._cross(25 if side == LEFT else 135, snakes)

    def _treasure(self) -> Iterator[int]:
        """Keep collecting jewels until the clock sends us to the next pyramid."""
        after = _walk_after_landing() if self.raw else None
        vertical_reach, lateral_jump = (5.5, 20) if self.raw else (6.5, 19)
        while True:
            if self._feet > 99:  # The game is moving us to the next pyramid.
                yield NOOP
                continue
            row = self.obs[2, 54, 8:] if self.raw else self.obs[-1, 21, 5:]
            ink = abs(row.astype(np.int16) - int(row[0]))
            grounded = self._feet >= 92
            ready = grounded and self._prev not in (FIRE, RF, LF)
            x = self._hat(93) if grounded else self._x
            if not ink.any():
                yield RIGHT if x < 78 else LEFT
                continue
            u = float(np.average(np.arange(len(row)) + 0.5, weights=ink))
            jewel = 8 + u if self.raw else (5 + u) / 0.525
            jewel = round(jewel - 0.5) + 0.5
            options = []
            for d, jump in ((-1, LF), (0, FIRE), (1, RF)):
                # How far to walk so the jewel is within reach at the apex?
                gap = jewel - (x + 10 * d)
                reach = 11.5 if d else vertical_reach
                walk = ceil(max(0.0, abs(gap) - reach) / self.skip) * self.skip
                action = jump if ready else NOOP
                if walk:
                    action = RIGHT if gap > 0 else LEFT
                landing = x + (walk if gap > 0 else -walk) + lateral_jump * d
                landing = min(154, max(5, landing))
                # With action repeat we collected more by favoring the
                # center of the row. Keep that estimate for pooled frames.
                extra = (
                    after[round(landing)]
                    if after is not None
                    else (landing - 78) ** 2 / 120
                )
                cost = walk + extra
                options.append((cost, action))
            yield min(options)[1]

    def _entrance(self) -> Iterator[_Move]:
        # Short drop from the middle platform to catch the rope below.
        yield from repeat(NOOP, max(1, 4 // self.skip))
        while self._feet < 92:
            yield NOOP
        yield from repeat(NOOP, max(1, 3 // self.skip))
        yield RF
        while self._x < 109 or self._feet < 128:
            yield DR
        yield RF
        while self._x < 131:
            yield RIGHT
        yield from self._climb(136, 136, 180)
        yield from self._cross(24, ladder=136)
        yield from self._climb(24, 180, 136)
        # Jump through the key and off the shelf. The fall returns
        # us to the upper landing with the key. We earn lives back at
        # 10,000-point intervals.
        yield from self._collect(0)
        while self._feet > 98:
            yield RIGHT
        yield from self._walk(86, tol=1)
        yield RF

    def _exited(self, way: int, x: float, y: float) -> bool:
        """Watch for the player reappearing across a doorway or ladder."""
        if way == RIGHT:
            return self._x > 137 and self._x - x > 107
        if way == LEFT:
            return self._x < 23 and x - self._x > 107
        if way == DOWN:
            return self._feet > 183 and y < 86
        if way == UP:
            return self._feet < 92 and y - self._feet > 84
        # From the treasury, look for the spawn on the entrance platform.
        return abs(x - 80) < 8 and abs(y - 93) < 16 and self._feet - y > 58

    def _step_down(self, y: int) -> Iterator[int]:
        while self._feet < y:
            yield DOWN

    def _lasers(self) -> Iterator[_Move]:
        if self._vanish is None:
            yield from self._lights_off(16, 60)
            # A pooled frame shows the beams lit for one extra tick.
            self._vanish = self._time - int(not self.raw)
        # Collect the key (a jewel on level two) during the crossing.
        yield from self._cross(127, ((126, 127),))
        yield from self._cross(86)

    def _rope(self) -> Iterator[int]:
        """Catch the rope over the pit, spring up for the key, then descend."""
        yield from self._walk(36, tol=1)
        yield RF
        while self._x < 68 and self._feet < 163:
            yield DR
        height = 135 if self._level == 1 else 126
        while height < self._feet < 165:
            yield UP
        yield RF
        while self._x < 86:
            yield UP
        yield LF
        while self._x > 73 and self._feet < 164:
            yield LEFT
        yield from self._step_down(164)

    def _east(self) -> Iterator[int]:
        """Loop through the east rooms on the first two pyramids."""
        second = self._level == 2
        through = self._through
        yield from through(
            13,
            RIGHT,
            self._dismount(RIGHT),
            self._jump_from(RIGHT, 98) if second else (),
        )
        yield from through(14, DOWN, self._rope(), self._climb(80, 168, 212))
        side = LEFT if second else RIGHT
        yield from through(
            22, side, self._cross(20 if second else 140, ladder=80)
        )
        if not second:
            # Unlit room with three jewels at x = 102, 118 and 134.
            # Jump through the far two, then the near one on the way out.
            yield from through(
                23,
                LEFT,
                self._cross(130, ((123, 128),)),
                self._cross(90, ((103, 103),)),
            )
            yield from through(22, LEFT, self._bridge(LEFT))
        trip = self._collect(1) if second else self._cross(64)
        yield from through(21, UP, trip, self._climb(80, 93, 25))

    def _wait_for_skulls(self) -> Iterator[int]:
        while self._bouncing_skulls() > 113:
            yield NOOP

    def _fetch(self, edge: int, at: int) -> Iterator[_Move]:
        # Be high enough to catch the item as we pass it.
        yield from self._cross(edge, ((at, at),))
        yield from self._bridge(RIGHT if edge < 80 else LEFT)
