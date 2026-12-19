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

"""Drive Enduro with a clear center lane.

Steering also affects which lane the next car appears in. Watch cars
crossing a line on the road to learn their sequence, then steer so they
appear on either side. Allow room for either. We don't need to predict
colors, individual lanes or skids.

The last day lasts about 25 seconds. The last pass counts if it's made
even on the very last frame. Line it up during the unscored part of the
preceding day by briefly easing off to change the spacing between cars.
"""

from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple, TypeVar

import numpy as np

from envpool.atari._controller import (
    DL,
    DOWN,
    DR,
    FIRE,
    HORIZONTAL,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    JoystickSequence,
)

_GAS, _BRAKE, _COAST = range(3)
_BUTTONS = ((FIRE, LF, RF), (DOWN, DL, DR), (NOOP, LEFT, RIGHT))
_DAY = 52 * 256
_TRAFFIC = (24, 31, 38, 41, 44, 45, 46, 47, 48)
_DITHER = tuple(int(f"{n:04b}"[::-1], 2) for n in range(16))
_T = TypeVar("_T", int, np.ndarray)


def _shuffle(g: _T, add: bool) -> _T:
    # Enduro's shift register. The wheel controls the last addition.
    a, b = divmod(g, 256)
    return b * 256 + (((2 * b + a // 128) ^ a) + add) % 256


def _travel(
    d: _T, p: _T, speed: int | _T, traffic: int, frames: int | _T = 1
) -> tuple[_T, _T]:
    # Traffic stands still on frames that scroll the scenery.
    ahead = d + speed * frames
    ticks = frames - (ahead // 256 - d // 256)
    return ahead, p + ticks * (speed - traffic)


class _Trip(NamedTuple):
    speed: int = 0
    distance: int = 255
    passing: int = 231


@lru_cache(512)
def _drive(trip: _Trip, tick: int, pedal: int) -> _Trip:
    """Travel on one physical frame. Pass, or be passed by, traffic."""
    v, d, p = trip
    if pedal == _BRAKE:
        v -= 1
    elif pedal == _GAS and v < 120 and tick % 8 == 7:
        v += 1 + (v < 46)
    v = max(v, 6)
    return _Trip(v, *_travel(d, p, v, _TRAFFIC[tick // _DAY]))


class _Bend(NamedTuple):
    before: int = 0
    after: int = 0
    start: int = 0
    end: int = 1

    def drift(self, distance: int) -> int:
        """Which way does this bend pull us?"""
        return self.before if distance // 256 < self.start else self.after


class _Line(NamedTuple):
    g: int
    trip: _Trip = _Trip()
    x: int = 0
    bend: _Bend = _Bend()
    cars: int = 0
    quota: int = 200
    resume: int = 0

    def steer(
        self, t: int, hold: int, pedal: int, turn: int, *, survey: bool = False
    ) -> "_Line | None":
        """Stay inside the road and admit traffic in the outer lanes."""
        g, trip, x, bend, cars, quota, resume = self
        for tick in range(t + 1, t + hold + 1):
            day, time = divmod(tick, _DAY)
            if not time:
                quota = 300
            g = _shuffle(g, tick >= resume and turn >= 0)
            if tick < resume:
                continue
            prev = trip
            trip = _drive(trip, tick, pedal)
            v, distance, passing = trip

            # Traction halves on ice. Fractional movements accumulate
            # via a fixed 16-frame dither.
            icy = 12 * 256 < time <= 20 * 256
            grip = max(8, min(v, 88) // (4 if icy else 2))
            phase = _DITHER[~tick % 16]
            x += turn * ((grip // 2 + phase) // 16)
            x += bend.drift(prev.distance) * ((grip // 8 + phase) // 16)
            deal = g // 256
            if distance // 256 == bend.end:
                drift = (0, -1, 0, 1)[g // 16 % 4]
                length = deal >> ((day >= 2) + (drift == 0))
                start = bend.end + 7 * (drift != bend.after)
                bend = _Bend(bend.after, drift, start, start + length + 1)

            if prev.passing // 256 != passing // 256:
                light = tick < 28 * 256
                enters = (
                    cars.bit_count() < 4 and (64 if light else 0) <= deal < 128
                )
                if prev.passing > passing:
                    # Still slower than the field at the start of day one.
                    cars = (cars * 2 + (enters and not cars & 1)) % 128
                else:
                    if enters and deal % (4 if day < 3 else 2) == 0:
                        return None  # Could deal a car into the center lane.
                    if quota and cars & 1:
                        quota -= 1
                        if quota == 0:
                            resume = tick + 103 + tick % 2
                    cars = cars // 2 + 64 * enters

            if not survey:
                if abs(x + 2) > 12:
                    return None
                # An adjacent car overlaps ours longitudinally within
                # [144, 352) subpixels of being counted at racing speed.
                gap = 255 - passing % 256
                if v >= 72:
                    if (cars & 1 and gap >= 144) or (cars & 2 and gap < 96):
                        center = (-1, -3, 0)[bend.drift(distance)]
                        if abs(x - center) > 4:
                            return None
                elif (cars & 1 or (cars & 2 and gap < 128)) and abs(x + 2) > 2:
                    return None
        return _Line(g, trip, x, bend, cars, quota, resume)


class _Finish:
    """Budget the remaining passes, treating the track as seven car slots."""

    def __init__(self, trip: _Trip, tick: int, end: int, hold: int) -> None:
        # We've met the quota for day eight. Try a single press of DOWN
        # and two coasting speeds before day nine starts.
        fast = 8 * np.arange(32)
        d = np.full((2, 32), trip.distance)
        p = np.full_like(d, trip.passing)
        d, p = _travel(d, p, 120, 47, 64)
        shift = tick + 64
        v = 120
        for i in range(36):
            if i == 28:
                d, p = _travel(d, p, 119, 47, fast)
            v += -1 if i < 4 else (shift + i + 1) % 8 == 7
            d, p = _travel(d, p, v, 47)
        midnight = 8 * _DAY
        d, p = _travel(d, p, 120, 47, midnight - 1 - shift - 36 - fast)
        line = p

        # At full speed, a single tick on the brake can unwrap the road
        # one frame later, letting traffic move once more. On either
        # stick try one final press too, half a second from the finish.
        presses = {}
        speed = np.full_like(d, 120)
        late = np.zeros_like(d, dtype=bool)
        late[1] = True
        for t in range(midnight, end + 1):
            if hold == 1 and t % 8 == 6 and t + 1 <= (end - 32):
                brake = d % 256 >= 136
            elif 28 <= end - t < 32:
                brake = late
            else:
                brake = None
            if brake is None:
                if t % 8 == 7:
                    speed = np.minimum(speed + 1, 120)
            else:
                presses[t] = brake
                speed = np.minimum(speed + np.where(brake, -1, t % 8 == 7), 120)
            d, p = _travel(d, p, speed, 48)

        # Each extra 8 frames at 119 shifts the road by 8/256.
        # Each 64 frames at 116 costs exactly one road scroll, leaving
        # that phase alone but putting us 67/256 of a car farther back.
        setback = 67 * np.arange(19)[:, None, None]
        first = (line - setback) // 256 + 1
        last = (p - setback) // 256
        slots = last - first + 1
        # At most four cars can count in each eight successive shifts.
        points = slots // 8 * 4 + np.minimum(slots % 8, 4)
        best = int(points.argmax())
        a, k, b = np.unravel_index(best, points.shape)
        self.pedals = {t - 1: _BRAKE for t in presses if presses[t][k, b]}
        self.pedals.update(dict.fromkeys(range(shift, shift + 4), _BRAKE))
        low = shift + 4
        self.pedals.update(dict.fromkeys(range(low, low + 64 * a), _COAST))
        high = low + 64 * a + 24
        self.pedals.update(dict.fromkeys(range(high, high + 8 * b), _COAST))

        # Walk backwards through those slots. For each possible set of
        # cars already in view, how many must we have passed by now?
        cars = np.arange(128)
        leave = cars // 2
        deal = leave + 64 * np.array([n.bit_count() < 4 for n in range(128)])
        need = np.full(128, points.item(best))
        self.due = {}
        for j in range(last.item(best), trip.passing // 256, -1):
            if np.all(need <= 0):
                break
            self.due[j] = need.tolist()
            credit = cars % 2 if j >= first.item(best) else 0
            need = np.minimum(need[leave], need[deal]) - credit

    def reachable(self, tick: int, line: _Line) -> bool:
        """Can enough cars still reach the rear before time runs out?"""
        due = self.due.get(line.trip.passing // 256)
        return due is None or due[line.cars] <= (
            300 - line.quota if tick >= 8 * _DAY else 0
        )


def _passes(
    origin: _Line,
    tick: int,
    stop: int,
    hold: int,
    finish: _Finish | None,
) -> list[tuple[int, _Line]]:
    """Find a clear racing line for the next stretch. Try centering first."""

    def options(t: int, line: _Line) -> Iterator[tuple[int, _Line]]:
        pedal = _GAS if finish is None else finish.pedals.get(t, _GAS)
        dx = line.x + 2
        steer = -1 if dx > 0 else 1
        order = (steer, 0, -steer) if abs(dx) >= hold else (0, steer, -steer)
        for turn in order:
            move = line.steer(t, hold, pedal, turn)
            if move is not None and (
                finish is None or finish.reachable(t + hold, move)
            ):
                yield _BUTTONS[pedal][turn], move

    seen: set[tuple[int, _Line]] = set()
    path: list[tuple[int, _Line]] = []
    stack = [options(tick, origin)]
    while tick < stop:
        press = next(stack[-1], None)
        if press is None:
            stack.pop()
            if not path:
                raise RuntimeError(f"No clear lane at frame {tick}")
            path.pop()
            tick -= hold
        elif (tick, press[1]) not in seen:
            seen.add((tick, press[1]))
            path.append(press)
            tick += hold
            stack.append(options(tick, press[1]))
    return path


class _Clock:
    """Possible traffic sequences given one hypothesized start time.

    Each bit represents a different sequence. Track the two cars near
    the scanline while they overtake us in the first few seconds.
    """

    def __init__(self, start: int) -> None:
        self.start = start
        self.trip = _Trip()
        self.rear = self.front = self.exposure = 0
        self.possible = (1 << 65536) - 1

    def advance(
        self, frame: int, pedal: int, deals: int, expose: bool, gray: bool
    ) -> None:
        """Add the cars intersecting row 135, then move."""
        tick = self.start + frame
        if tick > 0:
            # Row 54 in gray also covers part of rows 136 and 137.
            p = self.trip.passing
            if expose:
                depth = 15 - p // 16 % 16
                if depth < 6:
                    self.exposure |= self.front
                elif gray and depth >= 14:
                    self.exposure |= self.rear
            self.trip = _drive(self.trip, tick, pedal)
            if self.trip.passing // 256 < p // 256:
                # Cars don't enter at the rear in consecutive slots.
                self.front, self.rear = self.rear, deals & ~self.rear

    def read(self, lit: bool) -> int:
        """Keep predictions consistent with the observation."""
        self.possible &= self.exposure if lit else ~self.exposure
        self.exposure = 0
        return self.possible


class Enduro(JoystickSequence):
    """Learn the traffic from one scanline and plan where to pass."""

    task = "Enduro-v5"
    actions = HORIZONTAL + (DOWN, DR, DL, RF, LF)
    supports_raw = True

    def _scan(self) -> tuple[bool, int]:
        if self.raw:
            stripe = (self.obs[0, 135] | self.obs[1, 135]) != 68
            pad = 12
        else:
            stripe = self.obs[-1, 54] != 40
            pad = 8
        # Skip the black bars on the left.
        l = 8 + int(stripe[8:].argmax())
        r = len(stripe) - int(stripe[:7:-1].argmax())
        turn = -1 if (l + r) * 80 > 86 * stripe.size else 1
        return bool(stripe[l + pad : r - pad].any()), turn

    def play(self) -> Iterator[int]:
        """Survey the road, then accelerate."""
        # The shuffle is invertible. Align every hypothesis with the
        # same 65,536 possibilities, 30 ticks before our first press.
        # Each button permutes them independently of the start time.
        clocks = [_Clock(n) for n in range(31)]
        bank = np.arange(65536, dtype=np.uint16)
        right, other = _shuffle(bank, False), _shuffle(bank, True)
        record: list[tuple[int, int]] = []
        frame = -30
        _, wheel = self._scan()
        while True:
            if frame >= 0:
                turn = -1 if frame < 8 else wheel
                pedal = _GAS if frame % 12 < 8 else _BRAKE
                yield _BUTTONS[pedal][turn]
                hold = self.skip
            else:
                turn, pedal, hold = 0, _GAS if frame == -1 else _COAST, 1
            for i in range(hold):
                row = np.packbits(bank & 192 == 64, bitorder="little")
                deals = int.from_bytes(row.tobytes(), "little")
                bank = (right if turn < 0 else other)[bank]
                record.append((pedal, turn))
                frame += 1
                for clock in clocks:
                    clock.advance(
                        frame,
                        pedal,
                        deals,
                        frame > 0 and i >= hold - 2,
                        not self.raw,
                    )
            if frame > 0:
                lit, wheel = self._scan()
                clocks = [c for c in clocks if c.read(lit)]
                if not clocks:
                    raise RuntimeError("Unrecognized car crossing")
                if len(clocks) == 1 and clocks[0].possible.bit_count() == 1:
                    break

        # Recover the current bend and lateral position from the inputs
        # and the traffic sequence we just measured.
        g = clocks[0].possible.bit_length() - 1
        n = clocks[0].start
        for _ in range(30 - n):
            g = _shuffle(g, True)
        line = _Line(g)
        for t, (pedal, turn) in enumerate(record[30 - n :]):
            nxt = line.steer(t, 1, pedal, turn, survey=True)
            assert nxt is not None
            line = nxt

        tick, end = n + frame, n + 108000
        sprint = end - 4160
        while tick < sprint:
            # Look beyond each stretch so there's room to steer when
            # we commit to it, even at the join.
            commit = min(480, sprint - tick)
            path = _passes(line, tick, tick + commit + 120, self.skip, None)
            leg = path[: commit // self.skip]
            line = leg[-1][1]
            for key, _ in leg:
                yield key
            tick += commit

        finish = _Finish(line.trip, tick, end, self.skip)
        for key, _ in _passes(line, tick, end, self.skip, finish):
            yield key
