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

"""Race to 99 in Fishing Derby.

Read both lines. When we've both hooked a fish and we hooked ours
first, the other angler has to wait. How fast we reel affects where
the shark will be when *their* fish crosses in front of it.
"""

from collections import deque
from collections.abc import Iterator
from functools import cache

import numpy as np

from envpool.atari._controller import (
    DL,
    DOWN,
    DR,
    FIRE,
    UF,
    UL,
    UP,
    UR,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._paths import reflect
from envpool.atari._vision import bitmap, coverage, window_reduce

_WATER = 41
_DEPTH = np.arange(82, 191)
_SCHOOLS = np.arange(6) * 16 + 101
_ROWS = np.arange(31, 78)
_SLOPES = np.arange(-0.44, 0.441, 0.016, dtype=np.float32)
_END, _FRACTION = divmod((_DEPTH + 0.5) * 0.4 - 31, 1)
_Y = _END.astype(int)
_BETWEEN = _FRACTION.astype(np.float32)
_NO_PIER = abs((np.arange(84) + 0.5) * 160 / 84 - 79.5) < 50.5


@cache
def _outlines() -> tuple[np.ndarray, np.ndarray]:
    """Print the shark at each position, including pooled images in motion."""
    photo = bitmap(
        "0000000000 0000000000 00000001e0 0007800780 001f001f00 "
        "003e003e00 7ffff87800 fffffff000 fffffff000 7ffffff800 "
        "3ffffffc00 03fffffc00 01fffe1e00 0f0f000f00 0007000700 "
        "0000000000 "
        "0000000000",
        (17, 40),
    )[:, :35]
    # The shark is black. Only the overlap with its previous position
    # (one pixel to the right) stays black in the pooled picture.
    moving = photo & np.pad(photo[:, :-1], ((0, 0), (1, 0)))
    poses = np.array(
        [photo, moving, photo[:, ::-1], moving[:, ::-1]], np.float32
    )
    centers = np.arange(32, 125)
    cols = coverage(centers[:, None] + np.arange(-17, 18), 1, 160)[:, :, 16:69]
    rows = coverage(np.arange(78, 95), 1, 210)[:, 32:38]
    pictures = (rows.T @ poses @ cols[:, None]).reshape(93 * 4, -1)
    return pictures, (pictures**2).sum(1)


def _shark(frame: np.ndarray) -> tuple[int, int]:
    dark = (
        1 - np.minimum(_WATER, frame[32:38, 16:69]).astype(np.float32) / _WATER
    )
    outlines, norm = _outlines()
    match = 2 * np.einsum("ij,j->i", outlines, dark.ravel()) - norm
    x, pose = divmod(int(match.argmax()), 4)
    return 32 + x, 1 if pose >= 2 else -1


@cache
def _rays(tip: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    water = _SLOPES[:, None] * ((_ROWS + 0.5) * 2.5 - 39.5)
    x = (tip + 0.5 + water) * 84 / 160 - 0.5
    a = np.floor(x).astype(int)
    return a.clip(0, 83), (a + 1).clip(0, 83), (x - a).astype(np.float32)


def _cord(
    tip: int, contrast: np.ndarray, glow: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score the visible strand and light around the hook at each depth."""
    a, b, p = _rays(tip)
    contrast[:7] *= 0.16  # the shark's shadow
    rows = np.arange(len(_ROWS))
    stroke = ((1 - p) * contrast[rows, a] + p * contrast[rows, b]).cumsum(1)
    slope = stroke.argmax(0)
    light = stroke[slope, rows]
    strand = light[_Y - 1] * (1 - _BETWEEN) + light[_Y] * _BETWEEN
    x = tip + _SLOPES[slope[_Y]] * (_DEPTH - 39)
    col = np.rint(x * 84 / 160).astype(int).clip(0, 83)
    return strand.max() - strand, glow[_FISH_ROWS, col], x


# When both have hooked a fish, the first angler reels. Keep estimates of
# both line lengths for each possible turn, since the far cord can disappear
# behind the pier. Both lines are independent until one hooks or loses a fish.
_CAST, _REEL, _WAIT = range(3)
_TURNS = np.array([
    (_CAST, _CAST),
    (_REEL, _CAST),
    (_CAST, _REEL),
    (_REEL, _WAIT),
    (_WAIT, _REEL),
])
_LOADED = (_TURNS != _CAST)[:, :, None]
_SURFACE = (_DEPTH - 82) * 0.8
_FISH_ROWS = np.rint((_DEPTH + 1) * 0.4 - 31.5).astype(int).clip(0, 46)
_PARENTS = [[0, 1, 2], [1, 0, 4], [2, 0, 3], [3, 1], [4, 2]]
_COUNTS = list(map(len, _PARENTS))
_STARTS = np.cumsum([0, *_COUNTS[:-1]], dtype=np.intp)
_FROM, _TO = np.concatenate(_PARENTS), np.repeat(np.arange(5), _COUNTS)
_TRANSFER = _LOADED[_FROM] & ~_LOADED[_TO]
_DISTANCE = (_DEPTH[:, None] - _SCHOOLS).astype(np.float32)
_HOOK = (~_LOADED[_FROM] & _LOADED[_TO]) * (1 + 0.1 * (_DISTANCE**2).min(1))
_RELEASE = (_DEPTH - 98).clip(0) * 0.85
_SCATTER = np.array([2, 0.55, 0, 0.55, 2], np.float32)[:, None, None, None]
_TURN, _SIDE = np.ogrid[:5, :2, :1][:2]


@cache
def _before(button: int, theirs: int) -> np.ndarray:
    """Which depths could lead here under the previous action?"""
    bare = button - 8 if button >= UF else button
    cast = (bare in (DOWN, DR, DL)) - (bare in (UP, UR, UL))
    shorten = np.array([4 if button >= UF or button == FIRE else 1, theirs])
    shift = np.where(
        _TURNS == _REEL, -shorten, 2 * (_TURNS == _CAST) * [cast, 1]
    )
    origins = np.arange(len(_DEPTH)) - shift[:, :, None]
    return (origins + np.arange(-2, 3)[:, None, None, None]).clip(
        0, len(_DEPTH) - 1
    )


def _sensor(frame: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    # The rod retracts into the pier. Measure its length from the sky
    # it obscures. Our cord is white; the other angler's is black.
    sky = 137.0 - frame[15]
    ours = min(75, max(31, round(31.4 + sky[17:40].sum() / 28.77)))
    theirs = min(127, max(83, round(127.6 - sky[43:67].sum() / 28.77)))
    scene = frame[31:78].astype(np.float32) - _WATER
    ink = np.pad(scene.clip(0), ((1, 0), (5, 4)))
    light = window_reduce(ink, 2, 4, np.add) / 800
    glow = window_reduce(light, 1, 7, np.maximum).clip(0, 1)
    white = (scene / 89).clip(0, 1)
    broad = np.zeros_like(white)
    np.minimum(white[:, :-2], white[:, 2:], out=broad[:, 1:-1])
    far = _NO_PIER * ((-scene / 20).clip(0, 1) - 0.3)
    free, fish, ends = map(
        np.stack,
        zip(
            _cord(ours, (white - 0.38) * (1 - 0.6 * broad), glow),
            _cord(theirs, far, glow),
            strict=True,
        ),
    )
    bare = 0.95 - 1.7 * fish
    if theirs >= 123:
        bare[1] -= 0.65
    return theirs, 0.6 * free + _LOADED * bare, ends[0]


def _school(frame: np.ndarray) -> Iterator[tuple[int, float, float]]:
    """Locate each unhooked fish at its normal swimming depth."""
    # Look past the fishing lanes when measuring how far a bright
    # mark extends vertically. That distinguishes the cord from a fish.
    water = (frame[27:80].astype(np.float32) - _WATER).clip(0) * (1 / 173)
    light = water[4:-4]
    broad = np.pad(water.astype(float), ((0, 0), (2, 2)), mode="reflect")
    merit = window_reduce(broad[3:-3], 3, 5, np.add).astype(np.float32)
    cord = window_reduce(broad[:, 1:-1], 3, 3, np.add).astype(np.float32)
    merit -= 0.34 * (cord[:-6] + cord[6:])
    peak = window_reduce(np.pad(merit, ((2, 2), (3, 3))), 5, 7, np.maximum)
    lanes: dict[int, tuple[float, float, float]] = {}
    for j, k in np.argwhere((merit >= peak) & (merit > 3.75)):
        if not (1 <= j < 44 and 2 <= k < 82):
            continue
        knot = light[j - 1 : j + 2, k - 2 : k + 3]
        y = (j + 31.5 + knot.sum(1) @ np.arange(-1, 2) / knot.sum()) * 2.5 - 0.5
        lane = round((y - 102) / 16)
        if 0 <= lane < 6 and abs(y - 1 - _SCHOOLS[lane]) < 1.7:
            if lane not in lanes or merit[j, k] > lanes[lane][0]:
                x = k + 0.5 + knot.sum(0) @ np.arange(-2, 3) / knot.sum()
                lanes[lane] = merit[j, k], x * 160 / 84, y
    for lane, (_, u, v) in lanes.items():
        yield lane, u, v


# Measured from the shark crossing the TV. It can reverse at a pier,
# after a bite, and at changes of pace every 256 game frames. Speeds
# are in eighths of a TV pixel per frame.
# A negative sign means the shark changed direction here.
_SPEEDS = np.fromstring(
    "1 -8 -1 8 -1 -4 1 4 2 -2 -4 4 2 -4 -8 2 2 2 "
    "1 2 4 1 -2 4 4 2 4 -8 -4 -1 -2 4 -2 2 -4",
    sep=" ",
    dtype=int,
)
_AGE = np.arange(256 * len(_SPEEDS) - 66)
_LEG = (_AGE + 66) // 256
_DIRECTION = np.cumprod(np.sign(_SPEEDS))[_LEG]
_COURSE = np.cumsum(_DIRECTION * ((_AGE + 1) * _SPEEDS[_LEG] % 8 == 0))
_LOOKAHEAD = np.arange(641)


def _project(
    x: int, facing: int, now: np.ndarray | int, frames: np.ndarray | int
) -> tuple[np.ndarray, np.ndarray]:
    later = now + frames
    along = facing * (x - 1.5 * facing - 35.5)
    moved = (_COURSE[later] - _COURSE[now]) * _DIRECTION[now]
    leg = (along + moved) % 172
    heading = (leg < 86) == (_DIRECTION[later] == _DIRECTION[now])
    sign = np.where(heading, 1, -1)
    return 121.5 - abs(86 - leg) + 1.5 * sign, sign


class _Patrol:
    """Estimate time from the rod and shark, independent of the opening."""

    def __init__(self) -> None:
        self.ages = np.arange(32)
        self.cost = np.zeros(32)
        self.history: deque[tuple[int, int]] = deque(maxlen=5)
        self.speed = 0.0
        self.now = 0

    def observe(self, rod: int, x: int, facing: int) -> None:
        if self.ages[0] <= 36:
            arm = np.maximum(83, 115 - 4 * ((self.ages - 2) // 4).clip(0))
            self.cost += np.minimum(4, abs(arm - rod))
        if self.history:
            if self.ages[-1] < len(_COURSE):
                point, d = _project(*self.history[-1], self.ages - 4, 4)
                self.cost += np.minimum(3, abs(x - point)) + 0.8 * (d != facing)
            if self.history[-1][1] != facing:
                self.history.clear()
            else:
                u = (x - self.history[0][0]) * facing / (4 * len(self.history))
                self.speed = min(
                    (0.125, 0.25, 0.5, 1.0), key=lambda v: abs(v - u)
                )
        self.history.append((x, facing))
        self.now = int(self.ages[self.cost.argmin()])
        self.ages += 4
        self.cost *= 0.99

    def forecast(self) -> np.ndarray:
        x, d = self.history[-1]
        if self.now + _LOOKAHEAD[-1] < len(_COURSE):
            return _project(x, d, self.now, _LOOKAHEAD)[0]
        # Beyond the section we've seen, extrapolate the current pace.
        course = x + d * self.speed * _LOOKAHEAD
        return reflect(course, 34, 123)


@cache
def _rise(depth: int, target: int) -> np.ndarray:
    distance = max(0, depth - target)
    # Reel slowly for k decisions, then press FIRE. Each slow decision
    # raises the fish one pixel in four frames instead of one.
    slow = np.arange(max(1, depth - 84))
    return distance + 3 * np.minimum(distance, slow)


class FishingDerby(Atari):
    """Lead the deeper fish, then choose a shore and when to reel fast."""

    task = "FishingDerby-v5"

    def _reset(self) -> None:
        self.turn = 0.5 * (_LOADED * 24 + _SURFACE)
        self.their_speed = 4
        self.key = self.shore = 0
        self.patrol = _Patrol()
        self.target = -1
        self.lanes: dict[int, tuple[float, int, float]] = {}

    def _hooks(self, seeing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Estimate who can reel and how far they have to go."""
        prior = self.turn[_TURN, _SIDE, _before(self.key, self.their_speed)]
        arrival = (prior + _SCATTER).min(0)
        new_cast = (arrival + _RELEASE).min(2, keepdims=True) + _SURFACE
        switches = np.where(_TRANSFER, new_cast[_FROM], arrival[_FROM] + _HOOK)
        cost = switches + seeing[_TO]
        best = cost.min(2, keepdims=True)
        pair = cost + best[:, ::-1, :]
        turn = np.minimum.reduceat(pair, _STARTS)
        both = turn[:, :1].min(2, keepdims=True)
        self.turn = 0.97 * (turn - 0.5 * both - 0.5 * both.min())
        # Limit how much an old sighting can outweigh the next one.
        np.minimum(self.turn, 24, out=self.turn)
        winner = int(both.argmin())
        return _TURNS[winner], _DEPTH[turn[winner].argmin(1)]

    def _cast(
        self,
        frame: np.ndarray,
        step: int,
        hook: int,
        depth: int,
        both_free: bool,
    ) -> int:
        best, key, target = -np.inf, DOWN, self.target
        for lane, x, y in _school(frame):
            prev, time, v = self.lanes.get(lane, (x, step - 1, 0.0))
            age = step - time
            if age > 0 and abs(x - prev) < 2.5 * age:
                v = 0.45 * v + 0.55 * (x - prev) / age
            self.lanes[lane] = x, step, v
            water = abs(y - depth) * 7 / 16
            time_to_fish = water
            for _ in range(3):
                ahead = x + v * time_to_fish
                time_to_fish = max(
                    water, abs(hook - min(75, max(31, ahead))) * 0.25
                )
            miss = max(0.0, ahead - 79, 27 - ahead)
            trip = 12 + time_to_fish + 0.25 * (y - 82)
            merit = (1 + lane // 2) ** 1.8 / trip - 0.005 * miss
            merit += (
                0.01 * (lane == self.target) + 0.001 * time_to_fish * both_free
            )
            if merit > best:
                key = with_fire(
                    direction(round((ahead - hook) / 3), round((y - depth) / 2))
                )
                best, target = merit, lane
        self.target = target
        return key

    def _reel(self, hook: int, depth: int, theirs: int, waiting: bool) -> int:
        path = self.patrol.forecast()
        near, end = _rise(depth, 96), _rise(depth, 83)
        mouth = path[np.stack((near, (near + end) // 2, end))]
        # The rod moves right away, but our catch can keep swimming in
        # the opposite direction. Allow half-speed steering at about half
        # a second of notice, less if we're already close to the shark.
        travel = near**2 / (near + 32)
        left = np.clip(31, hook - travel, hook + travel)
        right = np.clip(75, hook - travel, hook + travel)
        margins = np.stack((mouth.min(0) - left, right - mouth.max(0)))
        shore = margins.argmax(0)
        room = margins.max(0)
        # After our fish lands, the other angler gets to reel. Forecast
        # where the shark will be as *their* fish crosses its path.
        ascent = np.cumsum(np.where(path < 80, 1.0, 0.25))
        cast = 0 if waiting else round(1.75 * (182 - theirs))
        ready = np.maximum(end + 3, cast)
        hauled = ascent[ready] + max(0, (theirs if waiting else 182) - 84)
        last = np.searchsorted(
            ascent, hauled - np.array([11, 7, 3, 1])[:, None]
        )
        chance = (
            ((path[last.clip(0, len(path) - 1)] - 96) / 22).clip(0, 1).mean(0)
        )
        value = (
            chance * (1.9 if waiting else 1.3)
            - 0.01 * end
            + 0.05 * (shore == self.shore)
        )
        choice = int((value + 0.65 * (room - 25).clip(-25, 0)).argmax())
        self.shore = int(shore[choice])
        key = UR if self.shore else UL
        return key if choice else with_fire(key)

    def move(self, obs: np.ndarray, step: int) -> int:
        """Steer the hook to a fish or time its ascent."""
        frame = obs[-1]
        their_rod, contrast, our_line = _sensor(frame)
        modes, depth = self._hooks(contrast)
        x, facing = _shark(frame)
        self.patrol.observe(their_rod, x, facing)
        self.their_speed = 4 if x < 80 else 1
        # On a diagonal line, the fish can be thirty pixels away
        # from the spot below the tip of our rod.
        ours, theirs = map(int, depth)
        hook = round(our_line[ours - _DEPTH[0]])
        if modes[0] == _CAST:
            self.key = self._cast(frame, step, hook, ours, modes[1] == _CAST)
        else:
            self.key = self._reel(hook, ours, theirs, modes[1] == _WAIT)
        return self.key
