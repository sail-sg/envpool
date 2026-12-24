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

"""Frogger. Plan a sequence of crossings to fill all five homes."""

from collections import deque
from collections.abc import Iterator
from functools import lru_cache
from itertools import islice, tee
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import DOWN, LEFT, NOOP, RIGHT, UP, Atari
from envpool.atari._paths import bit_range, shift_bits
from envpool.atari._vision import bitmap, coverage, fixed_display

# One bit for each possible x at each height. Padding keeps a jump from
# spilling into the next lane. A jump moves eight screen pixels, even
# though pooling makes it look like four or five.
_W = 192
_LANES = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11)
_ROWS = (65, 60, 54, 49, 44, 34, 28, 23, 18, 13)
_BUTTONS = (NOOP, UP, LEFT, RIGHT, DOWN)
_JUMPS = (0, _W, -8, 8, -_W)
_GOALS = tuple(127 << (12 * _W + 11 + 32 * i) for i in range(5))
_HOMES = sum(_GOALS)

# Velocities measured in pixels per eight frames. From bottom to top,
# first the five traffic lanes, then five currents and the snake on shore.
_SPEED = (
    (-2, 1, -1, 2, -1, -2, 4, 2, -4, 4, 4),
    (-4, 2, -2, 4, -2, -4, 2, 4, -2, 2, 8),
    (-2, 4, -2, 4, -2, -4, 4, 8, -2, 4, 8),
    (-8, 4, -2, 4, -8, -1, 2, 4, -4, 2, 2),
    (-8, 2, -8, 2, -4, -8, 4, 2, -4, 4, 4),
    (-4, 8, -8, 1, -8, -4, 2, 4, -2, 1, 1),
    (-8, 4, -2, 4, -8, -1, 2, 4, -4, 2, 2),
    (-4, 2, -2, 4, -2, -4, 2, 4, -2, 2, 8),
    (-4, 8, -8, 1, -8, -4, 2, 4, -2, 1, 1),
    (-2, 8, -4, 2, -8, -2, 1, 2, -4, 4, 2),
)


def _motion(t: int, v: int) -> int:
    pixels = -(-t // (8 // abs(v)))
    return pixels if v > 0 else -pixels


def _first_drift(t: int, v: int) -> bool:
    return _motion(t + 3, v) != _motion(t + 2, v)


def _repeat(width: int, *starts: int) -> int:
    strip = sum(bit_range(x, x + width) for x in starts)
    strip = (strip | strip >> 160) & bit_range(0, 160)
    return strip | strip << 160 | strip << 320


# The same caravans recur at different speeds. The starts of the
# first four lanes repeat after half a screen.
_CARS = (
    ((0,), (0,), (0, 32), (0,)),
    ((0, 32), (0, 16), (0, 16), (0, 16)),
    ((0, 16), (0, 16, 48), (0,), (0, 16, 32)),
    ((0, 16, 32), (0, 16, 48), (0, 16, 32), (0, 16, 48)),
)


_LAYOUTS = (0, 1, 2, 1, 0, 1, 0, 3, 2, 3)


@lru_cache(None)
def _lanes(pattern: int) -> tuple[tuple[int, ...], np.ndarray]:
    cars = tuple(
        _repeat(8, *(start + d + h for d in offsets for h in (0, 80)))
        for start, offsets in zip((63, 18, 5, 38), _CARS[pattern], strict=True)
    )
    logs = ((124, 156, 28), (124, 156, 28), (124, 156), (124, 28))[pattern]
    fields = (
        *cars,
        _repeat(16, 7, 87),
        _repeat(8, 147, 3, 19),
        _repeat(16, *logs),
        _repeat(64, 27),
        _repeat(8, 34, 50),
        _repeat(32, 37, 117),
    )
    # Project every circular shift onto the interior of the DQN picture.
    x = np.arange(160)
    masks = np.array(
        [[(bits >> i) & 1 for i in range(160)] for bits in fields], np.float32
    )
    projected = (
        masks[:, (x[None, :] - x[:, None]) % 160] @ coverage(x, 1, 160)[:, 6:78]
    )
    # For collision checks, exclude every left edge of a jumping
    # frog that would overlap a car. Leave a pixel on either side.
    road = tuple((m >> 8) | m | (m << 1) for m in fields[:5])
    return (*road, *fields[5:]), projected


def _scan(obs: np.ndarray) -> np.ndarray:
    f = obs[:, _ROWS, 6:78].astype(float)
    f[:, 5:] -= 32
    return np.clip(f / np.maximum(f.max(axis=2, keepdims=True), 1), 0, 1)


def _phase(obs: np.ndarray) -> int:
    # Estimate the initial animation phase from three full exposures.
    # Include zero opening waits (first exposure ends one beat early).
    # Each exposure combines the last two frames of a four-frame turn.
    _, tiles = _lanes(0)
    t = np.arange(32)
    shifts = np.array([
        [_motion(i, v) % 160 for v in _SPEED[0][:-1]] for i in range(-1, 43)
    ])
    scene = tiles[np.arange(10), shifts]
    pair = np.maximum(scene[:-1], scene[1:])
    templates = pair[t[:, None] + np.array([3, 7, 11])]
    return int(((templates - _scan(obs)[1:]) ** 2).sum((1, 2, 3)).argmin()) - 1


def _traffic(obs: np.ndarray, t: int, level: int, turtles: int) -> list[int]:
    """Locate the five lanes of cars and the first row of turtles."""
    current = _scan(obs)
    _, tiles = _lanes(_LAYOUTS[level])
    phase = []
    for j, v in enumerate(_SPEED[level][:6]):
        if j == 5:
            # The turtles dive. When the lane is empty, favor a
            # position close to where the current should have carried them.
            drift = np.arange(-4, 5)
            offset = turtles + drift
            error = 0.1 * abs(drift)
        else:
            # Cars can change phase when the frog gets home.
            offset = np.arange(160) - _motion(t, v)
            error = np.zeros(160)
        for k in range(4):
            moment = t + 4 * k - 12
            shift = offset + _motion(moment, v)
            before = offset + _motion(moment - 1, v)
            pair = np.maximum(tiles[j, shift % 160], tiles[j, before % 160])
            error += ((pair - current[k, j]) ** 2).sum(axis=1)
        phase.append(int(offset[error.argmin()]))
    return phase


_INK = bytes.fromhex(
    "0042a5e73cbdffdb663cc3c300"  # Frog
    "00040e1c5cfaf7fa5c1c0e0400"  # Fly
    "0060c0800000000000a0e00000"  # Tips of the jaws
    "00065cb8f0e0c080d5fff80000"  # Open jaws
)
_TILES = bitmap(bytes(13) + _INK, (5, 13, 8))
_TILES = 32 + _TILES * np.array([0, 72, 100, 100, 100])[:, None, None]
_READ = fixed_display((x, 13, ".f*<>", _TILES) for x in range(12, 160, 32))


def _residents(f: np.ndarray) -> tuple[int, int, int, int]:
    homes = dict.fromkeys(".f*<>", 0)
    for who, bit in zip(_READ(f), _GOALS, strict=True):
        homes[who] |= bit
    return homes["f"], homes["<"], homes[">"], homes["*"]


def _snake(f: np.ndarray) -> int:
    x = np.where(f[38:41, 6:78] < 190)[1]
    if not x.size:
        return 0
    center = (x.min() + x.max() + 13) * 80 / 84
    if center > 145:
        return 151
    return 9 if center < 14 else round(float(center))


# Safe to ride on the tail. Leave the front of the crocodile clear.
_CROC_AND_LOG = _repeat(20, 37) | _repeat(32, 117)
_BANK = bit_range(11, 143)
_INNER = bit_range(8, 144)
_Front = tuple[int, ...]


def _choices(positions: _Front) -> _Front:
    # A jump needs a release or a change of direction first.
    # The same restriction applies when tracing paths backwards.
    idle, up, left, right, down = positions
    north_south = idle | up | down
    east_west = idle | left | right
    return (
        north_south | east_west,
        east_west | down,
        north_south | right,
        north_south | left,
        east_west | up,
    )


class _Hop(NamedTuple):
    # Group destinations that drift the same distance after landing.
    drifts: tuple[tuple[int, int], ...]
    boarding: bool
    leaving: bool
    guest: int

    def _boarding(self, bits: int, button: int, direction: int) -> int:
        # On the first beat after a hop, the new lane sets the speed.
        # Whether we're riding still depends on the lane we left.
        if button == 1 and self.boarding:
            row = 7
        elif button == 4 and self.leaving:
            row = 6
        else:
            return bits
        affected = bits & bit_range(row * _W, (row + 1) * _W)
        return (bits ^ affected) | shift_bits(affected, direction)

    def land(self, bits: int, button: int) -> int:
        if not bits:
            return 0
        target = self._boarding(shift_bits(bits, _JUMPS[button]), button, 1)
        after = 0
        for safe, drift in self.drifts:
            after |= shift_bits(target & safe, drift)
        return after

    def forward(self, positions: _Front) -> _Front:
        return tuple(self.land(p, i) for i, p in enumerate(_choices(positions)))

    def origins(self, wins: _Front) -> _Front:
        # For each button, where can we press it and still get home?
        good = []
        for i, dx in enumerate(_JUMPS):
            origin = 0
            if wins[i]:
                for safe, drift in self.drifts:
                    origin |= shift_bits(wins[i], -drift) & safe
                origin = shift_bits(self._boarding(origin, i, -1), -dx)
            good.append(origin)
        return tuple(good)


_Place = tuple[int, int]  # One position bit and the last direction.
_GUEST_LANE = 9 * _W
_CURB: _Place = (1 << 79, 0)


def _front(place: _Place) -> _Front:
    bit, i = place
    return (0,) * i + (bit,) + (0,) * (4 - i)


def _route(
    start: _Place, history: list[tuple[_Front, _Hop]], home: int
) -> deque[_Place]:
    # Of the shortest paths, try to take one that picks up
    # the white frog on her log.
    win = _front((home, 1))
    taking = False
    origins = []
    for front, hop in reversed(history):
        origins.append(hop.origins(win))
        links = _choices(origins[-1])
        win = tuple(w & u for w, u in zip(links, front, strict=True))
        if not taking and hop.guest:
            meeting = tuple(w & hop.guest for w in win)
            if any(meeting):
                win, taking = meeting, True

    route: deque[_Place] = deque()
    bit, last = start
    for _, hop in history:
        via = origins.pop()
        last = next(
            i for i in (1, 4, 2, 0, 3) if (i == 0 or i != last) and bit & via[i]
        )
        bit = hop.land(bit, last)
        route.append((bit, last))
    return route


def _crossings(
    start: _Place,
    river: Iterator[_Hop],
    vacant: int,
    history: list[tuple[_Front, _Hop]] | None = None,
) -> Iterator[tuple[int, int, int]]:
    """Yield each reachable slot, how soon we get there and where to land."""
    front = _front(start)
    for t, hop in enumerate(river, 1):
        if history is not None:
            history.append((front, hop))
        front = hop.forward(front)
        arrived = front[1] & _HOMES
        if arrived & vacant:
            for goal in _GOALS:
                slot = vacant & goal
                landing = arrived & slot
                if landing:
                    middle = slot & (slot << 1) & (slot >> 1)
                    yield slot, t, landing & middle or landing
                    vacant ^= slot
            if not vacant:
                return
        # A frog that reaches any slot can't hop out to another one.
        if arrived:
            front = (front[0], front[1] ^ arrived, *front[2:])
        if not any(front):
            return


class Frogger(Atari):
    """Read traffic, follow the currents and fill all five home slots."""

    task = "Frogger-v5"
    actions = NOOP, UP, RIGHT, LEFT, DOWN

    def _reset(self) -> None:
        self._fly = 0
        self._phase = 0
        self._stage = 0
        self._aboard: tuple[int, int] | None = None
        self._end = 0
        self._last_seen = -100
        self._river = [0] * 5
        self._occupied = 0
        self._retry = 0
        self._deadline = 0
        self._route: deque[_Place] = deque()
        self._here = _CURB
        self._blocked = self._opens = self._spares = self._snake = 0
        self._offsets: list[int] = []

    def _steps(self, start: int, free: int) -> Iterator[_Hop]:
        level = self._stage % 10
        speed = _SPEED[level]
        fields, _ = _lanes(_LAYOUTS[level])
        offsets, snake = self._offsets, self._snake
        open_now = free & ~self._blocked
        for frame in range(start, start + 4 * 760, 4):
            # Alternating groups of turtles dive for a quarter
            # of a cycle. Stay clear of both transitions.
            phase = (frame // 4 - 47) % 256
            t = (frame + 1) & ~1
            homes = free if frame >= self._opens else open_now
            safe = {0: _BANK | (_BANK << (6 * _W)) | homes}
            for j, row in enumerate(_LANES):
                field = fields[j]
                if row == 7 and 70 <= phase < 249:
                    field |= field << 65
                if row == 10 and 6 <= phase < 185:
                    field |= field >> 60
                if row == 11 and self._stage:
                    field = _CROC_AND_LOG
                v = speed[j]
                first = _motion(t, v)
                positions = field >> (160 - (first + offsets[j]) % 160)
                if row <= 5:
                    # Cover both landing and the next chance to jump.
                    positions |= shift_bits(
                        positions, _motion(t + 5, v) - first
                    )
                    allowed = _INNER & ~positions
                    dx = 0
                else:
                    # Land with the center of our foot on the log.
                    allowed = _INNER & (positions >> 3)
                    dx = _motion(t + 5, v) - _motion(t + 1, v)
                safe[dx] = safe.get(dx, 0) | (allowed << (row * _W))
            avoid = 0
            if self._stage >= 3:
                x = (snake + _motion(frame, speed[-1])) % 160
                avoid = bit_range(max(0, x - 19), min(160, x + 16)) << (6 * _W)
            if self._stage >= 4:
                # The snake on the long log slithers from end to end.
                center = (59 + _motion(frame, speed[7]) + offsets[7]) % 160
                if center > 30:
                    x = (
                        2 * center - 57
                        if center < 86
                        else max(114, 2 * center - 160)
                    )
                    gap = 13 if self._stage >= 9 else 12
                    avoid |= (
                        bit_range(max(0, x - gap - 5), min(160, x + gap))
                        << _GUEST_LANE
                    )
            yield _Hop(
                tuple((mask & ~avoid, dx) for dx, mask in safe.items()),
                _first_drift(t, speed[5]),
                _first_drift(t, speed[-1]),
                self._meeting(frame, speed[6]),
            )

    def _guest(self, f: np.ndarray, frame: int) -> bool:
        # A white frog hops between the two ends of the short log.
        xs = np.flatnonzero(np.maximum(f[27], f[28]) > 150)
        self._aboard = None
        if not xs.size:
            return False
        v = _SPEED[self._stage % 10][6]
        left = (_motion(frame, v) + self._river[1] + 124 + 10) % 160 - 10
        delta = (int(xs[0] + xs[-1]) + 1) * 80 / 84 - left
        place = round((delta + 2) / 8)
        if not 0 <= place <= 2:
            return False
        appeared = frame - self._last_seen > 100
        if appeared:
            self._end = 0
        self._last_seen = frame
        if place != 1:
            self._end = place
        swing = 3 if place == 1 and self._end == 2 else place
        # Record the log offset and hop phase on the same river clock.
        self._aboard = left - _motion(frame, v), swing - (frame + 4) // 64
        return appeared

    def _meeting(self, frame: int, v: int) -> int:
        if self._aboard is None:
            return 0
        left, swing = self._aboard
        hops = (frame + 4) // 64
        slot = (0, 1, 2, 1)[(swing + hops) % 4]
        x = left + _motion(frame, v) + 8 * slot - 5
        return 31 << (8 * _W + x - 2) if 4 <= x < 150 else 0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Pick a route at the curb. Watch for crocodiles and bonuses on the way."""
        if step < 3:
            return NOOP
        if step == 3:
            self._phase = _phase(obs)
        frame = step * 4 + self._phase
        # The starting countdown holds the first frog at the curb.
        if frame < 437:
            return NOOP
        f = obs[-1]
        new_guest = self._guest(f, frame)
        flags, tips, jaws, fly = _residents(f)
        new_fly = fly != 0 and fly != self._fly
        self._fly = fly
        spares = int((f[74, 10:17:2] > 140).sum())
        if spares < self._spares:
            self._route.clear()
            self._retry = step
        self._spares = spares
        guard = tips | jaws
        if guard != self._blocked:
            self._blocked = guard
            # The tips and the open jaws each last about 156 frames.
            self._opens = frame + (320 if tips else 160)
        elif guard:
            # A home that's still guarded can't be safe to jump into now.
            self._opens = max(self._opens, frame + 4)
        if not self._route:
            self._leave_curb(obs, frame, step, flags)
        else:
            home, _ = self._route[-1]
            landing = frame + 4 * (len(self._route) - 1)
            if (
                (home & guard and landing < self._opens)
                or (new_fly and not home & fly)
                or (new_guest and self._here[0] < 1 << _GUEST_LANE)
            ):
                self._reroute(frame, step, flags)

        if self._route:
            self._here = self._route.popleft()
            return _BUTTONS[self._here[1]]
        return NOOP

    def _leave_curb(
        self, obs: np.ndarray, frame: int, step: int, flags: int
    ) -> None:
        f = obs[-1]
        if step < self._retry or f[69:71, 42:45].min() >= 195:
            return
        if not flags and self._occupied >= 4 and step > self._deadline:
            # Long intermission followed by five empty homes. Keep the
            # current positions continuous as the next level speeds up.
            old = _SPEED[self._stage % 10]
            self._stage += 1
            self._occupied = 0
            new = _SPEED[self._stage % 10]
            boundary = frame - (2 if 4 <= self._stage < 7 else 4)
            for i in range(5):
                self._river[i] += _motion(boundary, old[i + 5]) - _motion(
                    boundary, new[i + 5]
                )
            self._retry = step + (7 if self._stage >= 9 else 6)
            return
        self._occupied = max(
            self._occupied, sum(bool(flags & g) for g in _GOALS)
        )
        self._here = _CURB
        self._offsets = (
            _traffic(obs, frame, self._stage % 10, self._river[0])
            + self._river[1:]
        )
        self._snake = _snake(f) - _motion(frame, _SPEED[self._stage % 10][-1])
        self._reroute(frame, step, flags)
        if not self._route:
            self._retry = step + 55

    @property
    def _turnaround(self) -> int:
        return 4 if self._stage >= 9 else 5

    def _next_trip(self, frame: int, free: int) -> deque[_Place]:
        # Rank orders that fill the same homes by when we get back
        # to the curb. A fly is worth a few extra steps.
        def cost(trip: tuple[int, int, int]) -> int:
            ready, _, target = trip
            return ready - (4 if target & self._fly else 0)

        river, first = tee(self._steps(frame, free))
        history: list[tuple[_Front, _Hop]] = []
        plans = {
            slot: (t + self._turnaround, t, landing)
            for slot, t, landing in _crossings(self._here, first, free, history)
        }
        if not plans:
            return deque()
        while free not in plans:
            trips: dict[int, tuple[int, int, int]] = {}
            for filled, (ready, length, target) in plans.items():
                # Avoid leaving the rightmost home for last. A crocodile
                # can take it while the current carries us toward it.
                if self._stage % 2 and free ^ filled == _GOALS[-1]:
                    continue
                _, later = tee(river)
                current = islice(later, ready, None)
                for slot, t, _ in _crossings(_CURB, current, free ^ filled):
                    homes = filled | slot
                    trip = ready + t + self._turnaround, length, target
                    if homes not in trips or cost(trip) < cost(trips[homes]):
                        trips[homes] = trip
            if not trips:
                break
            plans = trips
        _, length, target = min(plans.values(), key=cost)
        return _route(self._here, history[:length], target)

    def _reroute(self, frame: int, step: int, flags: int) -> None:
        free = _HOMES & ~flags
        if not free:
            return
        route = self._next_trip(frame, free)
        if route:
            self._route = route
            self._retry = step + len(route) + self._turnaround
            self._deadline = self._retry + 75
