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

"""Frostbite. Choose crossings that leave a clear route home."""

from collections import Counter, deque
from functools import cache
from math import ceil

import numpy as np

from envpool.atari._controller import NOOP, Atari, direction, with_fire
from envpool.atari._paths import bit_range, shift_bits
from envpool.atari._vision import SpriteLocator, bitmap, coverage, spans

# The odd and even rows start out drifting in opposite directions. Each has three
# identical floes. On even levels the two halves of a floe move apart.
_Floes = tuple[tuple[int, int], ...]
_Tracks = tuple[list[int], ...]
_ICE = np.array([39, 50, 60, 70])
_LEFT = np.arange(160)
_SECOND = (_LEFT + np.arange(8, 17)[:, None]) % 160
_ANIMALS = np.array([32, 43, 53, 63])[:, None] + np.arange(4)


@cache
def _patterns() -> tuple[np.ndarray, np.ndarray]:
    slant = np.array([4, 2, 1, -1, 0, -2, -4])
    x = (_LEFT[:, None, None] + 32 * np.arange(3)[:, None] + slant) % 160
    ink = coverage(x, 8, 160) + coverage(x - 160, 8, 160)
    rows = coverage(96 + 26 * np.arange(4)[:, None] + np.arange(7), 1, 210)
    strip = rows[np.arange(4), :, _ICE] @ ink.sum(1)[:, :, 5:]
    first = strip.transpose(1, 2, 0)
    both = first + first[:, :, _SECOND].transpose(2, 0, 1, 3)
    sizes = (both**2).sum(2).transpose(1, 0, 2)
    return first.astype("f").copy(), sizes


def _floes(f: np.ndarray) -> tuple[int, _Floes]:
    shapes, sizes = _patterns()
    scan = f[_ICE, 5:]
    white = scan.max(1) > 178
    ink = (scan - 32.0) / np.where(white, 182, 98)[:, None]
    gain = np.einsum("ij,ijk->ik", ink.astype("f"), shapes)
    cost = sizes - 2 * (gain[:, None, :] + gain[:, _SECOND])
    gap, x = np.divmod(cost.reshape(4, -1).argmin(1), 160)
    return sum(2 << j for j in white.nonzero()[0].tolist()), tuple(
        zip(x.tolist(), (gap + 8).tolist(), strict=True)
    )


def _tracks(f: np.ndarray) -> _Tracks:
    occupied = np.zeros((4, 80), bool)
    occupied[:, :79] = f[_ANIMALS, 5:].max(1) > 42
    result: _Tracks = ([], [], [], [])
    for start, end in spans(occupied.ravel()).tolist():
        j, left = divmod(start, 80)
        if end - start >= 2:
            result[j].append(round((2 * (left + 5) + end - start) * 80 / 84))
    return result


# Head height relative to the destination during an eight-step leap.
_UP = (26, 16, 6, 0, -4, -6, -6, -4)
_DOWN = (-26, -29, -30, -30, -29, -25, -16, -5)


def _locate(frame: np.ndarray, x: float, y: float, bear: bool) -> float:
    """Find the hat near its predicted position and check the clothes below it."""
    image = frame.astype(np.int16)
    # On the bank the polar bear's coat (111) can be closer than
    # Bailey's hat (110). Reserve the exact shade for the jump home.
    tolerance = 0 if bear and y < 69 else 4
    rows, cols = np.nonzero(abs(image[16:68, 5:80] - 110) <= tolerance)
    if not cols.size:
        return x
    rows += 16
    cols += 5
    strip = cols[:, None] + np.arange(-1, 2)
    hat = image[rows[:, None], strip]
    coat = image[rows[:, None] + 1, strip]
    boots = image[rows[:, None] + 3, strip]
    # Bound the cost of a missed pixel. The hat can overlap a bird
    # and the feet are often hidden by the edge of a floe.
    cost = (
        np.minimum(47, abs(hat - 110)).sum(1)
        + np.minimum(45, abs(boots - 135)).sum(1) * 0.3
        + np.minimum(42, abs(coat - 118)).sum(1) * 0.6
    )
    px = (cols + 0.5) * 160 / 84
    py = (rows + 0.5) * 2.5 - 2.5
    i = np.argmin(
        cost + np.minimum(55, 0.55 * (px - x) ** 2) + 0.16 * (py - y) ** 2
    )
    dx = float(px[i]) - x
    if abs(dx) <= 6:
        return x + max(-1.5, min(1.5, dx))
    return float(px[i]) if cost[i] < 19 and abs(py[i] - y) < 5 else x


def _travel(dx: int) -> int:
    """Unwrap displacement at the edges of the TV."""
    return (dx + 80) % 160 - 80


class _Tide:
    """Follow the trailing half of a floe on each row."""

    def __init__(self, previous: float) -> None:
        self.previous = previous
        self.flow = previous or 0.5
        self.course = [0, -1, 1, -1, 1]
        self.turned, self._switch = -8, 0
        self.trail: deque[tuple[int, tuple[int, ...]]] = deque(maxlen=8)
        self.speeds: Counter[int] = Counter()

    @property
    def speed(self) -> float:
        return 2 * self.flow + 0.25 * (self.flow == self.previous)

    def reverse(self, row: int, step: int) -> None:
        self.turned, self._switch = step, row
        self.course[row] *= -1

    def measure(self, floes: _Floes, step: int) -> None:
        pos = tuple(x + gap for x, gap in floes)
        if self.trail:
            before = self.trail[-1][1]
            pos = tuple(
                a + _travel(b - a) for a, b in zip(before, pos, strict=True)
            )
        n = len(self.trail)
        if n >= 3:
            # The two bottom rows keep going in opposite directions.
            _, start = self.trail[0]
            west, east = start[2] - pos[2], pos[3] - start[3]
            if min(west, east) >= 1 and abs(west - east) <= 2:
                rate = round(2 * (west + east) / n)
                self.speeds[rate] += n
                if self.speeds[rate] > self.speeds[round(self.flow * 4)]:
                    self.flow = rate * 0.25

            # For a reversed row use only pictures after the turn.
            then, last = self.trail[-3]
            for j, (a, b) in enumerate(zip(last, pos, strict=True), 1):
                if j == self._switch and then <= self.turned:
                    continue
                if 1 < abs(b - a) <= 3 * self.flow + 2:
                    self.course[j] = 1 if b > a else -1
        self.trail.append((step, pos))


class _Bear:
    """Read which way the bear faces and learn when it can turn."""

    def __init__(self) -> None:
        self.x: float | None = None
        self._turns = [0] * 16
        self.heading = self.remaining = 0
        self.timed = False

    def see(self, f: np.ndarray, step: int, pace: float) -> None:
        bank = f[23:28]
        fur = (bank == 111) | (bank == 214)
        # On a restart the pooled picture can contain two bears.
        # The new one always enters from the right.
        for left, right in reversed(spans(fur.any(0))):
            y, cols = np.nonzero(fur[:, left:right])
            if cols.size >= 5:
                cols += left
                break
        else:
            self.x = None
            self.heading = 0
            return
        before = self.x
        self.x = (float(cols.min() + cols.max() + 1)) * 80 / 84 - 0.5
        head, body = cols[y <= 1], cols[y >= 3]
        dx = (
            float(head.mean() - body.mean()) if head.size and body.size else 0.0
        )
        heading = (dx > 0.3) - (dx < -0.3)
        if before is not None:
            moved = self.x - before
            if heading * moved >= 0 and 0.9 < abs(moved) < max(6, pace + 2):
                heading = 1 if moved > 0 else -1
                if heading * self.heading < 0 and 15 < self.x < 145:
                    self._turns[(step - 1) % 16] += 1
        self.heading = heading or self.heading
        votes = max(self._turns)
        self.timed = bool(votes)
        self.remaining = (
            (self._turns.index(votes) - step) % 16
            if votes and self.heading
            else 0
        )


# Species use the same color and move in formation along a row.
_GOOSE, _CLAM, _CRAB, _FISH = range(1, 5)


@cache
def _pictures(stride: int) -> tuple[SpriteLocator, np.ndarray]:
    # Two poses each. The others are their reflections.
    sprite = bitmap(
        "0207fc783060c000 e436fc7830400000 "
        "3c7effabd5ff7e3c 3c7eab8080d57e3c "
        "42e7c381bd6aebff 81a5c381bd6aebff "
        "0cdefd3fffde0c00 9cce7d3f7ecf9c00",
        (4, 2, 8, 8),
    )
    art = np.pad(sprite, ((0, 0), (0, 0), (4, 0), (0, stride)))
    pages, keys = [], []
    for j, color in enumerate((153, 193, 148, 169)):
        # In the last two TV frames the swimmers can dip
        # farther into the water, surface or change pose.
        poses = [art[j, :, k : k + 8] for k in (range(5) if j else (4,))]
        found = {
            bytes((a[:, :8] | b[:, v : v + 8]).ravel())
            for i, pair in enumerate(poses)
            for a in pair
            for near in poses[max(0, i - 1) : i + 2]
            for b in near
            for v in {0, stride - 1, stride}
        }
        films = np.frombuffer(b"".join(sorted(found)), "B").reshape(-1, 8, 8)
        pages.append(np.where(films, np.float32(color), 32))
        keys.extend([j + 1] * len(films))
    cards = np.vstack(pages)
    course = np.array(keys)
    return (
        SpriteLocator(
            np.concatenate([cards, cards[:, :, ::-1]]),
            tops=82 + 26 * np.arange(4),
        ),
        np.concatenate([course, -course]),
    )


# Cumulative travel time. In a 32-step cycle move for the second half.
def _gait(t: int) -> int:
    laps, phase = divmod(t, 32)
    return 16 * laps + max(0, phase - 16)


class _Lane:
    def __init__(self) -> None:
        self.centers: list[int] = []
        self.kind = self.sign = 0
        self.at = -1
        self.stride = 1.0
        self.pause: int | None = None
        self.still = 0

    def ahead(self, t: int) -> int:
        phase = self.at - self.pause if self.pause is not None else None
        travel = t if phase is None else _gait(phase + t) - _gait(phase)
        return round(travel * self.stride)

    def see(
        self,
        step: int,
        cards: set[tuple[int, int]],
        coarse: list[int],
        speed: float,
        covered: float,
        clock: int | None,
    ) -> None:
        # Use clear sightings to read the species and which way
        # they're facing. Keep a swimmer hidden behind Bailey's hat.
        def evidence(x: int) -> tuple[int, int]:
            return min((abs(x - pos) for pos in coarse), default=0), x

        # Two neighboring claws can also resemble a crab. Prefer the
        # picture centered on each patch of ink, then fill in any
        # patches too incomplete for a match.
        sightings = sorted({x for x, _ in cards}, key=evidence)
        spots: list[int] = []
        for x in (*sightings, *sorted(coarse)):
            if all(abs(x - pos) >= 12 for pos in spots):
                spots.append(x)
        dt = self.ahead(1)
        pairs = []
        for u in self.centers:
            put = u + dt
            v = min(spots, key=lambda x: abs(x - put), default=200)
            if abs(put - v) < 8:
                pairs.append((u, v))
            elif abs(put - covered) < 10 and 8 <= put < 160:
                spots.append(put)
        if not pairs:
            self.kind = 0
            if spots:
                self.sign = 1 if sum(spots) / len(spots) < 84 else -1
        if cards:
            labels = {abs(course) for _, course in cards}
            if len(labels) == 1:
                self.kind = labels.pop()
        headings = {1 if course > 0 else -1 for _, course in cards}
        moved = [
            v - u for u, v in pairs if 16 < v < 151 and abs(v - covered) >= 10
        ]
        # A crab or clam can look the same going either way.
        if len(headings) == 1 and self.kind in (_GOOSE, _FISH):
            self.sign = headings.pop()
        elif moved:
            displacement = sum(moved) / len(moved)
            if 1 <= abs(displacement) <= speed + 1:
                self.sign = 1 if displacement > 0 else -1
        self.still = (
            self.still + 1
            if moved and not any(moved) and step == self.at + 1
            else 0
        )
        self.pause = (
            (clock + 16 * (self.kind == _CRAB))
            if self.kind in (_CLAM, _CRAB) and clock is not None
            else None
        )
        self.stride = self.sign * speed
        self.centers = sorted(spots)
        self.at = step


class _Wildlife:
    def __init__(self) -> None:
        self.lanes = [_Lane() for _ in range(4)]
        self._votes = [0] * 32
        self.clock: int | None = None

    def see(
        self,
        f: np.ndarray,
        step: int,
        x: float,
        y: int,
        bear: _Bear,
        pace: float,
    ) -> None:
        bands: list[set[tuple[int, int]]] = [set() for _ in self.lanes]
        read, kind = _pictures(ceil(pace * 0.25))
        yy, xx, k = read(f)
        for row, spot, face in zip(
            ((yy - 82) // 26).tolist(),
            (xx + 4).tolist(),
            kind[k].tolist(),
            strict=True,
        ):
            bands[row].add((spot, face))
        trails = _tracks(f)
        for j, lane in enumerate(self.lanes):
            overlap = -20 <= y - (82 + 26 * j) <= 15
            dots = [
                pos for pos in trails[j] if not overlap or abs(x - pos) > 11
            ]
            # If it's right under Bailey, wait for a clear sighting.
            art = {v for v in bands[j] if not overlap or abs(x - v[0]) > 7}
            lane.see(step, art, dots, pace, x if overlap else -100, self.clock)
            # On later levels the clams and crabs take turns moving.
            # Their stops coincide with the bear's turns.
            if (
                lane.still >= 2
                and lane.kind in (_CLAM, _CRAB)
                and bear.timed
                and 2 <= bear.remaining <= 12
                and pace >= 1.75
            ):
                start = step + bear.remaining - 16
                self._votes[(start + 16 * (lane.kind == _CRAB)) % 32] += 1
        votes = max(self._votes)
        self.clock = self._votes.index(votes) if votes >= 3 else None


# Each bit denotes one horizontal position, in native screen pixels.
_SCREEN = bit_range(13, 150)
_WALK = 2
_TOUCHDOWN = 1.5
_DOOR = bit_range(124, 132)
_Plan = tuple[int, int, int]  # Next x, row and decisions until arrival.


def _expand(pixels: int, dx: int, radius: int) -> int:
    """Move with the current and walk up to radius pixels either way."""
    remaining, width = 2 * radius, 1
    while width < remaining:
        pixels |= pixels << width
        remaining -= width
        width *= 2
    return shift_bits(pixels | pixels << remaining, dx - radius)


def _nearest(pixels: int, x: int) -> int:
    # When several positions let us continue on the same schedule,
    # don't aim for the edge of the floe or the edge of a swimmer.
    inside = pixels & pixels << 1 & pixels >> 1
    pixels = inside & pixels << 2 & pixels >> 2 or inside or pixels
    left = (pixels & ((2 << x) - 1)).bit_length() - 1
    higher = pixels >> x
    if not higher:
        return left
    dx = (higher & -higher).bit_length() - 1
    return x + dx if left < 0 or dx < x - left else left


@cache
def _support(left: int, gap: int) -> int:
    # Boots can bridge the gap. Leave four pixels of margin.
    safe = (1 << (gap + 9)) - 1
    group = (safe | safe << 32 | safe << 64) << left
    return (group | group >> 160) & _SCREEN


@cache
def _route(row: int, todo: int) -> tuple[int, ...]:
    """Shortest sequence visiting the remaining white rows or the igloo."""
    queue: deque[tuple[tuple[int, ...], int]] = deque([((row,), todo)])
    while queue:
        path, mask = queue.popleft()
        for i in (path[-1] - 1, path[-1] + 1):
            if not (0 <= i <= 4) or (not i and todo != 1):
                continue
            rest = mask & ~(1 << i)
            if not rest:
                return (*path, i)
            queue.append(((*path, i), rest))
    raise ValueError("Unreachable row")


class _River:
    """For each time and row, mark solid footing and gaps between animals."""

    def __init__(
        self,
        tide: _Tide,
        floes: _Floes,
        animals: _Wildlife,
        x: float,
        bear: _Bear,
        row: int,
        home: bool,
    ) -> None:
        speed = tide.speed
        self.pace = speed - 0.25
        self.current = [i * tide.flow for i in tide.course]
        self.bear = bear.x
        self.ticks = bear.remaining
        self.stride = bear.heading * self.pace
        self.pivot = (
            min(154, max(6, bear.x + self.stride * self.ticks))
            if bear.x is not None
            else 0.0
        )
        self.floes, self.animals = floes, animals
        self.home, self.row, self.x = home, row, x
        self.fire, self.chase = False, 0
        self._bait = -1
        self.favor = 76
        self.air = speed
        self._read: dict[tuple[int, int], int] = {}

    def at(self, row: int, t: int) -> int:
        if (known := self._read.get((row, t))) is not None:
            return known
        room = 9 if row else 11
        wake = 0
        if row:
            x, gap = self.floes[row - 1]
            floor = _support((x + self.offset(row, t)) % 160, gap)
            lane = self.animals.lanes[row - 1]
            dx = lane.ahead(t)
            wake = (
                round(0.5 * (dx - lane.ahead(t - 1) - self.current[row]))
                if t
                else 0
            )
            centers = (
                [] if lane.kind == _FISH else [x + dx for x in lane.centers]
            )
        else:
            floor = _SCREEN
            centers = []
            if self.bear is not None:
                # The bear runs one way until the next turn. If we're
                # choosing which way it turns, we get another known stride.
                later = max(0, t - self.ticks)
                known = min(later, 16) if self.chase else 0
                coast = (
                    self.pivot + self.pace * self.chase * known
                    if later
                    else self.bear + self.stride * t
                )
                reach = self.pace * (later - known)
                if self.home:
                    room += round(reach)  # Allow for either direction.
                else:
                    coast += max(-reach, min(reach, self.x - coast))
                centers.append(round(max(6, min(154, coast))))
        clear = _SCREEN & self.side(t, t)
        bite = (1 << (2 * room + 1 + abs(wake))) - 1
        for x in centers:
            clear &= ~shift_bits(bite, x - room - max(0, wake))
        result = clear & floor
        self._read[row, t] = result
        return result

    def side(self, start: int, end: int) -> int:
        """Where should Bailey be for the planned turn to happen?"""
        return self._bait if start - 1 <= self.ticks <= end + 1 else -1

    def offset(self, row: int, t: int) -> int:
        # A row changing course hardly moves during the first step.
        time = t - int(t > 0 and self.fire and row == self.row)
        return round(self.current[row] * time)

    def drift(self, row: int, t: int) -> int:
        return self.offset(row, t + 1) - self.offset(row, t)

    def landing(self, a: int, b: int, left: int) -> tuple[float, float, int]:
        # Allow for the current at both ends. Bailey spends
        # most of the final decision walking on the destination.
        depart = 0.25 * self.current[a] if left == 8 else 0.0
        arrive = 0.5 * self.current[b]
        return (
            depart + arrive,
            arrive if left == 1 else depart,
            int((left - 1) * self.air + _TOUCHDOWN),
        )

    def jump(
        self, pixels: int, t: int, a: int, b: int, back: bool = False
    ) -> int:
        # Check footing and hazards at landing. Bailey can sail right
        # over a crab in mid-air. Stay on the bear's chosen side if
        # it's due to turn during this leap.
        if not t and self.fire:
            return 0
        bait = self.side(t, t + 8)
        dx, _, reach = self.landing(a, b, 8)
        return _expand(pixels & bait, round(-dx if back else dx), reach) & bait

    def consider(self, fire: bool, chase: int = 0) -> None:
        if (fire, chase) == (self.fire, self.chase):
            return
        if self.fire != fire:
            self.current[self.row] *= -1
        self.fire, self.chase = fire, chase
        west = (1 << max(0, round(self.pivot + 5 * chase))) - 1
        self._bait = (_SCREEN & (~west if chase > 0 else west)) if chase else -1
        self._read.clear()

    def quickest(
        self, x: int, path: tuple[int, ...], can_turn: bool, *chases: int
    ) -> _Plan | None:
        options = []
        for chase in chases or (0,):
            for fire in (False, True) if can_turn else (False,):
                self.consider(fire, chase)
                if plan := self.cross(x, path):
                    # Favor riding on when the two arrival times are close.
                    options.append((plan[2] + 2 * fire, fire, plan, chase))
        if options:
            _, fire, best, chase = min(options)
            self.consider(fire, chase)
            return best
        self.consider(False)
        return None

    def cross(
        self, x: int, path: tuple[int, ...], wait: int = 0
    ) -> _Plan | None:
        """Find the earliest arrival with at least wait steps on foot."""
        hops = len(path) - 1
        door = not path[-1] and self.home
        reach: list[list[int]] = []
        layer = [(1 << x) & self.side(0, 0)] + [0] * hops
        # Every route takes eight decisions per jump. Try no walking,
        # then one step on foot and so on until we have a safe crossing.
        for walked in range(66 if door else 19):
            reach.append(layer)
            later = [0] * len(path)
            for j, pixels in enumerate(layer):
                if not pixels:
                    continue
                t, row = walked + 8 * j, path[j]
                if t:
                    pixels &= self.at(row, t)
                    layer[j] = pixels
                    if not pixels:
                        continue
                if j < hops:
                    layer[j + 1] |= self.jump(pixels, t, row, path[j + 1])
                elif walked >= wait:
                    goals = pixels & _DOOR if door else pixels
                    if goals:
                        aim = _nearest(goals, self.favor if row else 125)
                        return (*self._trace(path, reach, t, aim), t)
                later[j] = _expand(pixels, self.drift(row, t), _WALK)
            if not any(later):
                break
            layer = later
        return None

    def _trace(
        self, path: tuple[int, ...], reach: list[list[int]], t: int, x: int
    ) -> tuple[int, int]:
        j = len(path) - 1
        while True:
            row = path[j]
            if j and t >= 8:
                start = (
                    self.jump(1 << x, t - 8, path[j - 1], row, back=True)
                    & reach[t - 8 * j][j - 1]
                )
                if start:
                    if t == 8:
                        return x, row
                    # Prefer a vertical jump over a diagonal one.
                    x = _nearest(start, x)
                    t -= 8
                    j -= 1
                    continue
            t -= 1
            x -= self.drift(row, t)
            if not t:
                return x, row
            x = _nearest(reach[t - 8 * j][j] & _expand(1 << x, 0, _WALK), x)


class Frostbite(Atari):
    """Light the white rows, avoid the animals and enter the finished igloo."""

    task = "Frostbite-v5"

    def _reset(self) -> None:
        self._bonus = self._built = False
        self._tide = _Tide(0.0)
        self._bear = _Bear()
        self._dash = False
        self._row = self._rest = 0
        self._x = self._target = 67.0
        self._dx = 0.0
        self._age = 8
        self._rise = 1
        self._life = _Wildlife()
        self._button = NOOP

    def _steer(
        self,
        dy: int,
        speed: float = _WALK,
        carry: float = 0.0,
        drift: float = 0.0,
    ) -> int:
        delta = self._target - self._x - 0.5 - carry
        sign = (delta > speed / 2) - (delta < -speed / 2)
        self._dx = sign * speed + drift
        self._button = direction(sign, dy)
        return self._button

    def _lure(self, river: _River, x: int, can_turn: bool) -> _Plan | None:
        # Pull the bear away from the door before doubling back.
        assert river.bear is not None
        if river.bear < 86:
            self._dash = True
        elif river.bear > 104:
            self._dash = False
        row = self._row
        river.favor = 126 if self._dash else 68
        change = can_turn and (river.current[row] > 0) != self._dash
        if not change:
            return self._ride(river, x, row)
        # Ride the current west to draw the bear out. On the run home
        # take a clear leap without waiting to change direction first.
        for fire in (not self._dash, self._dash):
            river.consider(fire)
            if plan := self._ride(river, x, row):
                return plan
        river.consider(True)
        return None

    def _ride(self, river: _River, x: int, row: int) -> _Plan | None:
        if row > 1 and (plan := river.cross(x, (row, row - 1))):
            return plan
        if row and (plan := river.cross(x, (row,), wait=12)):
            return plan
        return river.cross(x, (row, row + 1, row)) if row <= 1 else None

    def _heading(
        self, river: _River, white: int, can_turn: bool
    ) -> tuple[float, int]:
        # After the last landing it can take a frame for the ice
        # to turn white again. Keep skating until the door opens.
        row = self._row
        path = _route(row, 1 if self._built else white or 30)
        if not self._built:
            # Look one jump beyond the last white row before committing.
            path += _route(path[-1], 30)[1:2]
        x = round(self._x)
        plan = river.quickest(x, path, can_turn)
        if plan is None and self._built and river.bear is not None:
            if self._bear.timed:
                plan = river.quickest(x, path, can_turn, -1, 1)
            if plan is None:
                plan = self._lure(river, x, can_turn)
        if plan is None and len(path) > 2:
            plan = river.cross(x, path[:2])
        away = 2 * row - path[1]
        if plan is None and 0 <= away <= 4:
            plan = river.cross(x, (row, away, row))
        if plan:
            return plan[:2]
        feet = river.at(row, 1)
        return (_nearest(feet, x) if feet else self._x), row

    def move(self, obs: np.ndarray, step: int) -> int:
        """Replan at each landing and steer throughout the leap."""
        f = obs[-1]
        base = bool(f[21, 60] != f[21, 10])
        if self._built and not base:
            # The entry bonus dismantles the completed igloo.
            self._tide = _Tide(self._tide.flow)
            self._dash = False
            self._bonus = True
            self._built = False
        # The door flashes after a lost life.
        self._built |= bool(base and not f[20, 66:68].any())
        if not step:
            self._outfit = f[23:26, 35].copy()
        start = np.array_equal(f[23:26, 35], self._outfit)
        if start and (self._bonus or self._rest >= 4):
            self._bonus = False
            self._tide.trail.clear()
            self._x, self._dx, self._row, self._age = 67.0, 0.0, 0, 8
        self._bear.see(f, step, self._tide.speed - 0.25)
        if self._bonus or np.count_nonzero(f[23:73] != obs[-2, 23:73]) < 7:
            # Don't advance a leap during a pause (e.g. catching a fish).
            self._rest += 1
            return self._button if not self._bonus and self._age < 8 else NOOP
        self._rest = 0
        self._age += 1
        y = 56 + 26 * self._row
        if self._age < 8:
            y += (_UP if self._rise < 0 else _DOWN)[self._age]
        x = min(153.0, max(10.0, self._x + self._dx))
        self._x = _locate(f, x, y, self._bear.x is not None or self._bear.timed)
        white, floes = _floes(f)
        self._tide.measure(floes, step)
        self._life.see(f, step, self._x, y, self._bear, self._tide.speed - 0.25)

        river = _River(
            self._tide,
            floes,
            self._life,
            self._x,
            self._bear,
            self._row,
            self._built,
        )
        if self._age >= 8:
            if self._built and not self._row:
                x = round(self._x)
                if (1 << x) & _DOOR:
                    self._target = 126.0
                    return self._steer(-1)
                walk = river.cross(x, (0,))
                if walk is None and self._bear.timed:
                    walk = river.quickest(x, (0,), False, -1, 1)
                if walk:
                    self._target = walk[0]
                    return self._steer(-1)
            # Once the igloo is complete, fire reverses a row for free.
            can_turn = (
                self._built
                and self._row in (1, 2)
                and step - self._tide.turned > 5
            )
            self._target, destination = self._heading(river, white, can_turn)
            if destination == self._row:
                if river.fire:
                    self._tide.reverse(self._row, step)
                    return with_fire(self._steer(0))
                return self._steer(0, drift=river.current[self._row])
            self._rise = destination - self._row
            self._age, self._row = 0, destination

        left = 8 - self._age
        carry, drift, reach = river.landing(
            self._row - self._rise, self._row, left
        )
        if self._age:
            safe = river.at(self._row, left) & _expand(
                1 << round(self._x), round(carry), reach
            )
            if safe:
                self._target = _nearest(safe, round(self._target))
        v = river.air if left > 1 else _TOUCHDOWN
        return self._steer(self._rise if self._age <= 1 else 0, v, carry, drift)
