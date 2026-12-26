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

"""Time the last two shots to hit both the last invader and the saucer."""

from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    FIRE,
    HORIZONTAL_FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    Atari,
)

# One tick consists of two frames. First the bombs appear and we steer;
# then the rocket appears and can score a hit. Bit x represents a lane
# for the cannon (indexed by its left edge in the original 160px image).
_LOW = 35
_HIGH = 117
_LANES = (1 << (_HIGH + 1)) - (1 << _LOW)
_GAPS = _LANES & ~sum(255 << x for x in (39, 71, 103))

# March cadence in *frames*, by number of living invaders.
_PACE = np.repeat(
    [(4, 5), (7, 4), (7, 3), (11, 3), (16, 3), (21, 2), (32, 1)],
    [2, 1, 1, 1, 3, 14, 15],
    axis=0,
).tolist()
_SPAWN = 417  # saucer checks for at least 7 invaders

# Six rows, bottom to top. Use one byte per row (bit 0 on the left).
_COLUMN = 0x010101010101
_FULL = 63 * _COLUMN

# Overlap of the vertical rocket with each pose of each invader.
# Slide an 8px streak down the 10×8 silhouette seen in RGB. One byte
# gives the columns it touches (bit 0 on the left). Advance 2px per byte.
_OVERLAP = (
    "7effffffffdedc98",
    "5affffffff7b3b19",
    "7effffffffff7777",
    "7effffffffffeeee",
    "7effffffff7e7e24",
    "7effffffffffe7c3",
    "18ffffffffffe766",
    "81bdffffffffffe7",
    "7effffffffff5a5a",
    "7effffffffbdbda5",
    "43ffffffff7f7f63",
    "c2ffffffffffffe7",
)


def _first(bits: int) -> int:
    return (bits & -bits).bit_length() - 1


# A bitmap of rockets in flight. Row 0 is newly fired. Row 1
# is four scanlines higher, and so on. Keep three copies side by
# side for the possible first steering inputs (see _safe_lanes).
_WIDTH = 160
_RISE = 3 * _WIDTH
_STARTS = (1, 1 << _WIDTH, 1 << (2 * _WIDTH))
_REPEAT = sum(_STARTS)
_ROAD = _LANES * _REPEAT
_SKY = (1 << (42 * _RISE)) - 1


@lru_cache(maxsize=768)
def _band(sprite: int, parity: int, cells: int) -> int:
    # The rocket crosses four of the eight possible heights.
    overlap = bytes.fromhex(_OVERLAP[sprite])[parity::2]
    ink = sum(v << ((3 - i) * _RISE) for i, v in enumerate(overlap))
    return ink * sum(1 << (16 * c) for c in range(6) if cells >> c & 1)


class _Fleet(NamedTuple):
    live: int
    x: int
    y: int  # descent, in pairs of scanlines
    wall: int
    dx: int
    pose: int
    shields: bool

    def march(self, tick: int) -> "_Fleet | None":
        live, x, y, wall, dx, pose, shields = self
        period, stride = _PACE[live.bit_count()]
        half = live | live >> 24
        cols = (half | half >> 8 | half >> 16) & 63
        for clock in ((66 - 2 * tick) % 64, (65 - 2 * tick) % 64):
            if clock + period <= 64 and clock % period == 0:
                x += stride * dx
                pose ^= 1
                if (x < wall) == (dx < 0):
                    x, dx, y = wall, -dx, y + 5
                    gap = 23 - y + 9 * (_first(live) // 8)
                    if gap < 0:
                        return None  # invasion
                    shields &= gap >= 12
            wall = (
                23 - 16 * _first(cols)
                if dx < 0
                else 130 - 16 * (cols.bit_length() - 1)
            )
        return _Fleet(live, x, y, wall, dx, pose, shields)


@lru_cache(maxsize=512)
def _targets(f: _Fleet) -> int:
    # Draw at the rightmost possible formation origin, then translate
    # once. Its leftmost columns may be empty and off the screen.
    bitmap = 0
    for r in range(6):
        cells = (f.live >> (8 * r)) & 63
        if cells:
            age, parity = divmod(30 + 9 * r - f.y, 2)
            strip = _band(2 * r + f.pose, parity, cells)
            bitmap |= strip << ((age - 3) * _RISE + 126)
    return (bitmap >> (130 - f.x)) * _REPEAT


def _safe_lanes(
    x: int, hold: int, move_first: int, blocked: list[int]
) -> Iterator[int]:
    """Yield possible firing lanes, tagged with how to steer *now*.

    Keep three copies of the road 160 bits apart. When we find a lane
    that hits the target, its copy tells us our first move. The gaps
    between copies let us shift all three by one pixel at a time.
    """
    # First work backwards from the last falling bomb. Mark starting
    # positions viable even if we must hold the stick through the next tick.
    stay = right = left = _LANES
    legal = []
    for i in reversed(range(len(blocked))):
        free = _LANES & ~blocked[i]
        right = free & (right >> 1 | right & (1 << _HIGH))
        left = free & (left << 1 | left & (1 << _LOW))
        stay &= free
        if i % hold == 0:
            legal.append((stay, right, left))
            stay = right = left = stay | right | left

    # Start with all first moves and walk forward through viable positions.
    stay, right, left = (tag << x for tag in _STARTS)
    while True:
        if legal:
            idle_ok, right_ok, left_ok = legal.pop()
            stay &= idle_ok * _REPEAT
            right &= right_ok * _REPEAT
            left &= left_ok * _REPEAT
        for _ in range(hold):
            before = stay | right | left
            right = (right << 1 & _ROAD) | (right & _REPEAT << _HIGH)
            left = (left >> 1 & _ROAD) | (left & _REPEAT << _LOW)
            after = stay | right | left
            yield after if move_first else before
        stay = right = left = after


def _shooters(f: _Fleet) -> Iterator[tuple[int, int]]:
    for c in range(6):
        v = f.live & (_COLUMN << c)
        if v:
            yield f.x + 16 * c, 59 + f.y - 9 * (_first(v) // 8)


class SpaceInvaders(Atari):
    """Leave seven invaders to draw out the 200-point saucer."""

    task = "SpaceInvaders-v5"
    actions = HORIZONTAL_FIRE
    supports_raw = True

    def _reset(self) -> None:
        self._held = RIGHT
        self._hold = 1 if self.raw else 2  # ticks per decision
        self._rest: np.ndarray | None = None
        self._after: list[_Fleet | None] = []

    def _begin(self, f: np.ndarray, step: int) -> bool:
        """Read the resting formation and time it from the first march."""
        field = f[56:128, 42:100] if self.raw else f[22:52, 20:58]
        if self._rest is None:
            if step:
                self._rest = field.copy()
                # Topmost alien in the first column. New waves start
                # ten scanlines lower until they reach the shields.
                if self.raw:
                    height = round(f[31:80, 22:30].any(1).argmax().item() / 10)
                    leg = f[128 + 10 * height, 22]
                else:
                    height = round(f[12:32, 12:15].any(1).argmax().item() / 4)
                    leg = f[51 + 4 * height, 11]
                self._fleet = _Fleet(
                    _FULL, 23, 5 * height, 50, 1, int(leg != 0), height < 3
                )
            return False
        if np.array_equal(field, self._rest):
            return False
        elapsed = 0
        if not self.raw:
            # We're holding RIGHT. The centroid of the pooled cannon
            # advances 0.5px per frame, starting at x=37.5.
            ink = f[74:78, 17:25].sum(0)
            if not ink.any():
                return False
            cx = ink @ np.arange(17.5, 25.5) / (ink.sum() * (84 / 160))
            elapsed = min(3, max(0, round(2 * (cx - 37.5))))

        self._start = step * self.skip - elapsed
        self._after = [self._fleet]
        self._ready = 1
        self._bombs: list[tuple[int, int, int]] = []
        self._read = 1
        self._x = _LOW + (elapsed + 2) // 2
        self._last = 1
        self._fly = 0
        return True

    def _observe(self, f: np.ndarray, t: int) -> list[int]:
        # Even the pooled frame has one bomb exposure. Each column
        # could drop a bomb from its lowest surviving alien. Rule one
        # out as soon as it lacks a bright pixel at its falling tip.
        for k in range(self._read, t):
            formation = self._at(k)
            if formation is None:
                break
            for x, y in _shooters(formation):
                self._bombs.append((x, 86 - y + k + 1, k + 1))
        keep = []
        last = t
        for x, touch, born in self._bombs:
            if touch + 8 <= t:
                continue
            i, j = x + 2, 179 + 2 * (t - touch)
            tip = j + 3
            if not self.raw:
                i, j = (2 * i + 1) * 21 // 80, (2 * j + 1) // 5
                tip = (2 * tip + 1) // 5
            # The gray resize covers several pixels at once. Check
            # both the body and the dimmer end of the streak.
            if f[j, i] >= 19 and f[tip, i] >= 5:
                keep.append((x, touch, born))
                last = max(last, touch + 8)
        self._bombs = keep

        if (
            self._read < _SPAWN + 2 <= t
            and (flying := self._at(_SPAWN - 1)) is not None
            and flying.live.bit_count() >= 7
        ):
            west = f[15, :6] if self.raw else f[6, :3]
            self._fly = 1 if west.any() else -1
        self._read = t

        bad = [0] * (last - t)
        for x, touch, born in keep:
            # Until a streak has fallen clear of its shooter, we may
            # be tracking the shooter itself. In open space we allow
            # one more joystick input to dodge such a streak. Near a
            # wall plan further ahead, before we can get cornered.
            uncertain = t - born < 14 and _LOW + 4 <= x <= _HIGH - 4
            # At first contact only the barrel can get hit. The danger
            # zone widens as the bomb falls through the cannon.
            for age in range(max(0, t + 1 - touch), 9):
                if uncertain and touch + age - t > self._hold + 1:
                    break
                r = min(age, 3)
                bad[touch + age - t - 1] |= ((1 << (2 * r + 1)) - 1) << (x - r)
        return bad

    def _saucer(self, t: int) -> int:
        across = 1 + (t - _SPAWN) // 2
        return across if self._fly > 0 else 152 - across

    def _at(self, t: int) -> _Fleet | None:
        """Predict the march. Include the hit from our rocket in flight."""
        while t >= len(self._after):
            prev = self._after[-1]
            if prev is None or not prev.live:
                return prev
            self._after.append(prev.march(len(self._after)))
        return self._after[t]

    def _aim(
        self, blocked: list[int], t: int, move_first: int
    ) -> tuple[int, int, int, int]:
        """Find lanes for the next shot, its launch and hit ticks, and row."""
        path = _safe_lanes(self._x, self._hold, move_first, blocked)
        now = sites = next(path)
        goal, fire, hit, row = now, t + self._hold, 0, 0
        free = max(t, self._ready)
        for _ in range(t, free):
            sites = next(path)
        # Start a rocket in every safe lane on every tick we can press
        # FIRE. Shift all the rockets up the screen together until we
        # find the best first hit.
        sky = 0
        best = float("inf")
        for k in range(free, free + 140):
            f = self._at(k)
            if k >= best or f is None:
                break

            first = (k - t) % self._hold == 0
            sky = sky << _RISE & _SKY
            if first or k == free:
                sky |= sites if not f.shields else sites & (_REPEAT * _GAPS)
            sites = next(path)

            if f.live:
                hits = sky & _targets(f)
            else:
                # We can still shoot the saucer during the victory
                # animation. Aim for when the rocket is 39 ticks old.
                if not self._fly or k >= self._ready + 48:
                    break
                u = self._saucer(k)
                hits = (
                    sky & ((31 << (u - 3 + 39 * _RISE)) * _REPEAT)
                    if 32 <= u <= 121
                    else 0
                )

            sky ^= hits
            if first and self._hold == 2:
                hits &= ~_ROAD  # an instant hit here would fire twice

            n = f.live.bit_count()
            while hits:
                age = _first(hits) // _RISE
                lanes = (hits >> (age * _RISE)) & _ROAD
                r = (2 * age + f.y - 23) // 9  # row being hit, from the bottom
                # Prefer lower rows. With four frames per move, finish
                # the last seven invaders in whichever order is fastest.
                cost = float(k)
                if n and (self.raw or n > 7):
                    weight = 2.5 if self.raw else 3.5
                    cost += weight * (r - _first(f.live) // 8)
                # Leave seven alive until the saucer appears.
                if n == 7 and k < _SPAWN:
                    cost += 120
                aims = lanes
                if n == 1 and self._fly:
                    # Finish the wave where we can also line up the
                    # bonus shot, steering during the last rocket's flight.
                    x = self._saucer(k + 44)
                    trip = age + 3
                    zone = (
                        ((1 << (2 * trip + 1)) - 1) << max(0, x - 1 - trip)
                    ) & _LANES
                    both = lanes & (zone * _REPEAT) if 32 <= x <= 121 else 0
                    if both:
                        aims = both
                    else:
                        cost += 40

                if cost < best:
                    best = cost
                    goal, fire, hit, row = aims, k - age, k, r
                if n != 1:
                    break  # higher rows have lower priority
                hits ^= lanes << (age * _RISE)

        return goal, fire, hit, row

    def _act(self, blocked: list[int], t: int, move_first: int) -> int:
        goal, fire, hit, row = self._aim(blocked, t, move_first)
        # A four-frame hold is harder to reverse. If several moves can
        # make the same shot, leave room to dodge on either side.
        center = 1 if self._x < (_LOW + _HIGH) // 2 else -1
        order = (self._last, 1, -1, 0) if self.raw else (center, 0, -center)
        d = next(
            (d for d in order if goal & (_STARTS[d] * _LANES)),
            0,
        )
        shoot = fire < t + self._hold
        if shoot:
            target = self._at(hit)
            assert target is not None
            if target.live:
                x = min(_HIGH, max(_LOW, self._x + d * (fire - t + move_first)))
                col = (x + 4 - target.x) // 16
                cells = target.live ^ (1 << (8 * row + col))
                self._after[hit:] = [target._replace(live=cells)]
                self._ready = hit + 1
            else:
                self._fly = 0

        self._last = d
        self._x = min(_HIGH, max(_LOW, self._x + d * self._hold))
        return ((FIRE, RF, LF) if shoot else (NOOP, RIGHT, LEFT))[d]

    def move(self, obs: np.ndarray, step: int) -> int:
        """Steer toward the next hit while the current rocket is flying."""
        f = obs[1 if self.raw else -1]
        if self._after:
            last = self._after[-1]
            if (
                last is not None
                and not last.live
                and step * self.skip - self._start
                >= 2 * (self._ready - 1) + 108
            ):
                self._rest = None
                self._after.clear()  # next fleet is at rest
        if not self._after and not self._begin(f, step):
            return RIGHT
        elapsed = step * self.skip - self._start
        if self.raw and elapsed % 2:
            return self._held
        bad = self._observe(f, (elapsed + 2) // 2)
        self._held = self._act(bad, (elapsed + 3) // 2, elapsed % 2)
        return self._held
