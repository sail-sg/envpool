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

"""Time Carnival shots for the color the wheel will be at impact."""

from functools import cache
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

_BARREL = (np.arange(84) + 0.5) * (160 / 84) - 0.35
_GREEN, _GRAY, _ORANGE = 71, 85, 110
_EMPTY = -1


def _gun(obs: np.ndarray) -> int:
    # There's a little of the previous barrel left in the picture
    # when the gun moves, because the observation pools two frames.
    heads = obs[-2:, 73, :]
    prev, x = (heads @ _BARREL) / np.maximum(heads.sum(axis=1), 1)
    return round(float(x) + 0.5 * (int(x - prev > 1) - int(x - prev < -1)))


# Use the shelf itself as a clock. One lap takes 480 frames.
# At 16 pixels per color this is *ten* color changes. Purple
# appears for an instant at the end, then the next lap starts blue.
_LAP = np.arange(480)
_COLOR = (((_LAP // 3 - 1) % 160 + 1) // 16) % 4
_INK = np.array([_GRAY, _GREEN, _GRAY, _ORANGE])[_COLOR]
_OPEN = (_LAP + 12) % 48 < 24
_BLUR = np.maximum(_INK, np.roll(_INK, 1))
_SPREAD = _OPEN | np.roll(_OPEN, 1)


@cache
def _visible(ink: int, wide: bool, blink: bool) -> np.ndarray:
    both = (_BLUR == ink) & (_SPREAD == wide)
    if blink:
        # While it flashes, either half of the exposure may be black.
        one = (_INK == ink) & (_OPEN == wide)
        return both | one | np.roll(one, 1)
    return both


# At each end of the wheel, look down the bullet's path.
# Age of shot   Scanline    Which of the four poses is lit?
#          31         23    Left 3, right 0
#          33         19    Both 0 or 3
#          34         15    Left 0 or 1, right 2 or 3
# The first light wins. Points arrive one frame later, using the
# color *then on screen*, which needn't be the one you touched.
def _contact(right: bool) -> np.ndarray:
    low = (_LAP + 31) // 12 % 4 == (0 if right else 3)
    middle = _OPEN[(_LAP + 33) % 480]
    high = ((_LAP + 34) // 24 % 2) == int(right)
    delay = np.select((low, middle, high), (32, 34, 35), default=0)
    return np.where(delay, _COLOR[(_LAP + delay) % 480], _EMPTY)


_AWARD = (_contact(False), _contact(True))


def _tick(obs: np.ndarray) -> int | None:
    """Which of the three exposures caught the shelf moving?"""
    strip = obs[-3:, 18:25, 5:80]
    gaps = np.flatnonzero(~strip.any(axis=(0, 1)))
    if gaps.size < 2:
        return None
    mass = strip[:, :, gaps[0] : gaps[-1]].sum(axis=(1, 2))
    low, mid, high = sorted(mass.tolist())
    if low > 900 and mid <= 1.01 * low and high > 1.10 * mid:
        # Once per three frames, a target moves by one pixel.
        # Max pooling shows *both* copies; area resampling
        # preserves that extra ink. The next exposure is four
        # frames later, i.e. one tick later modulo three.
        return (2 - int(mass.argmax())) % 3
    return None


class _Wheel:
    def __init__(self) -> None:
        # First blue sector at the serve.
        self.lap = _LAP[:48]
        self.seen = 0
        self.want = np.full_like(self.lap, 3)  # orange is our first choice
        self.bill = b""
        self.fired = self.paid = -100
        self.aim = -1
        self.hits = 0

    def read(self, obs: np.ndarray, now: int) -> None:
        f = obs[-1]
        lap = (self.lap + 4) % 480 if now else self.lap
        pivot = int(f[6, 44])
        if pivot in (_GREEN, _ORANGE, _GRAY):
            wide = max(f[6, 39], f[6, 48]) > 40
            visible = (
                _visible(pivot, bool(wide), now - self.paid <= 16)
                if now
                else ((_INK == pivot) & (_OPEN == wide))
            )
            keep = visible[lap]
            if not keep.any():
                # The rack can stop if we let a duck reach the gun.
                lap = self.lap
                keep = visible[lap]
            if keep.any():
                lap, self.want = lap[keep], self.want[keep]
            elif visible.any():
                times = _LAP[visible]
                colors = np.unique(self.want)
                lap = np.tile(times, len(colors))
                self.want = np.repeat(colors, len(times))
            self.seen = now
        if lap.size > 1 and now >= 12 and (tick := _tick(obs)) is not None:
            at = lap % 3 == tick
            if at.any():
                lap, self.want = lap[at], self.want[at]
        self.lap = lap

        # Watch the bullet itself. Its trail is ten native pixels
        # tall over the empty part of the gallery.
        air = f[44:72]
        total = int(air.sum())
        if 351 <= total <= 416:
            self.aim = round(air.sum(axis=0) @ _BARREL / total - 0.15)
            middle = air.sum(axis=1) @ _HEIGHT / total
            self.fired = now - round((180 - middle) / 5) - 1

        bill = f[:4].tobytes()
        if self.bill and bill != self.bill and now - self.paid >= 8:
            self.paid = now
            if 30 <= now - self.fired <= 39 and self.aim in _TIPS:
                right = int(self.aim > 90)
                shot = (self.lap + self.fired - now) % 480
                colors = _AWARD[right][shot]
                keep = colors != _EMPTY
                if keep.any():
                    self.lap = self.lap[keep]
                    self.want = colors[keep]
                    self.hits += 1
        self.bill = bill


_HEIGHT = (np.arange(44, 72) + 0.5) * (214 / 84)
_TIPS = (70, 71, 96, 97)  # only these columns clear the cover to hit a pipe


class _Shelf(NamedTuple):
    row: int
    x: float
    refill: bool
    duck: bool


_SHELVES = np.array([18, 26, 35])[:, None] + np.arange(6)


def _gallery(f: np.ndarray) -> list[_Shelf]:
    rows = f[_SHELVES]
    # The shadow of each animal on the horizontal axis. A bullet
    # alone (one native pixel wide) is too faint to register here.
    strip = rows[:, 2:5].max(axis=1) > 105
    runs = np.diff(strip.astype(np.int8), axis=1, prepend=0, append=0)
    shelf, lo = np.nonzero(runs == 1)
    _, hi = np.nonzero(runs == -1)
    packed = []
    for j, a, b in zip(shelf.tolist(), lo.tolist(), hi.tolist(), strict=True):
        if b - a < 2:
            continue
        region = slice(max(0, a - 1), min(84, b + 1))
        animal = rows[j, :, region]
        weight = animal.sum(axis=0)
        x = float(weight @ _BARREL[region] / weight.sum())
        head = animal[:2].sum()
        feet = animal[-2:].sum()
        refill = bool(head * 5 < feet)
        duck = bool(j == 2 and head > feet)
        packed.append(_Shelf(j, x, refill, duck))
    return packed


# Travel of targets on the three belts. Each belt wraps every 160 pixels.
# Flight times include the rest of the step in which we pulled the trigger.
_FLIGHT = (24, 20, 16)
_BELT = (1 / 3, -1 / 3, 1 / 3)
_NOW = 4 * np.arange(45)[:, None]
_RANGE = 3 * 160
_SHIFT = 16
_WINDOWS = np.stack(_AWARD, axis=1)[(_LAP[:, None] + _NOW.T) % 480]


@cache
def _launch(
    stance: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    bore = np.repeat(np.arange(12 + stance, 146, 4), 3)
    turn = np.tile((-1, 0, 1), len(bore) // 3)
    shot = bore + turn  # first frame of the tap
    # Look up the column that will pass through this shot.
    lanes = tuple(
        np.rint(3 * (shot - v * (_NOW + t))).astype(np.intp) % _RANGE
        for v, t in zip(_BELT, _FLIGHT, strict=True)
    )
    return bore, turn, shot, lanes


def _stock(shelves: list[_Shelf], ammo: int, out: int) -> np.ndarray:
    pay = np.full((3, _RANGE + 2 * _SHIFT), -1)
    boxes = sum(target.refill for target in shelves)
    refill = 25 if ammo <= 33 else 0
    if boxes == 1 and ammo > 8 and (out or len(shelves) > 1):
        refill = 0
    for row, x, extra, flying in shelves:
        value = refill if extra else 4800 if flying else (100, 254, 350)[row]
        mid = round(3 * (x - 0.15)) + _SHIFT
        pay[row, mid - 12 : mid + 13] = 0  # glancing shot or obstruction
        pay[row, mid - 8 : mid + 9] = value
    return pay[:, _SHIFT:-_SHIFT]


def _flyer(f: np.ndarray) -> tuple[float, float] | None:
    # A duck may leave the bottom row. Don't mistake a thin streak
    # from our own bullet for one.
    patch = f[44:72] * (f[44:72] > 105)
    mass = int(patch.sum())
    if mass < 600:
        return None
    return (
        float(patch.sum(axis=0) @ _BARREL) / mass,
        float(patch.sum(axis=1) @ _HEIGHT) / mass,
    )


class Carnival(Atari):
    """Chain the same color of pipe while defending the bullet supply."""

    task = "Carnival-v5"
    actions = HORIZONTAL_FIRE

    def _reset(self) -> None:
        self._wheel = _Wheel()
        self._duck: tuple[float, float] | None = None
        self._last_shot = 0  # The reset fires a bullet.
        self._plus: int | None = None
        self._bought = False

    def _appointments(self, shot: np.ndarray, now: int) -> np.ndarray:
        w = self._wheel
        value = np.zeros((len(_NOW), shot.size), int)
        if now <= w.seen + 12 and w.hits < 8:
            # Keep the color and timing together. We might not
            # know which color would pay, yet know a shot that
            # will match our last hit in either case.
            sure = (_WINDOWS[w.lap] == w.want[:, None, None]).all(axis=0)
            at = np.isin(shot, _TIPS)
            right = (shot[at] > 90).astype(int)
            value[:, at] = 50 * sure[:, right]
        if self._plus is None and np.ptp(w.lap) <= 4 and now < 180:
            self._plus = now - int(w.lap[w.lap.size // 2]) + 351
        if self._plus is not None and not self._bought:
            offer = now + _NOW + 27 - self._plus
            bonus = (offer > 4) & (offer < 43) & (shot >= 26) & (shot < 43)
            value[bonus] = 1408
        return value

    def move(self, obs: np.ndarray, step: int) -> int:
        """Select a shot we can reach and will be reloaded for."""
        f = obs[-1]
        now = 4 * step
        w = self._wheel
        w.read(obs, now)
        gun = _gun(obs)
        ammo = round(float(f[80].sum()) / 126)
        bore, turn, shots, lanes = _launch(gun % 4)
        left = max(0, 8 - w.hits) if now <= w.seen + 12 else 0
        shelf = _stock(_gallery(f), ammo, left)
        value = self._appointments(shots, now)
        for r, line in enumerate(lanes):
            prize = shelf[r][line]
            np.copyto(value, prize, where=prize >= 0)

        prev, self._duck = self._duck, _flyer(f)
        if self._duck is not None:
            x, y = self._duck
            v = (
                0.0
                if prev is None
                else float(np.clip((x - prev[0]) / 4, -0.5, 0.5))
            )
            dt = (_NOW + (175 - y) / 5) * (15 / 16)
            dx = abs(shots - x - dt * v)
            close = dt / 3 + y <= 178
            value[(dx < 11) & close] = 0
            value[(dx < 5) & close] = 1050

        # A change on the scoreboard or a refill means the last shot
        # has already landed. Otherwise, allow a full pipe shot.
        loaded = w.fired + 8 <= w.paid
        ready = max(
            w.paid + 4, self._last_shot + 8, w.fired + (8 if loaded else 36)
        )
        delay = np.maximum(abs(bore - gun), ready - now)
        value[_NOW < delay] = 0
        t, j = np.unravel_index((value / (_NOW + 135)).argmax(), value.shape)

        if not value[t, j]:
            return RIGHT if gun < 67 else LEFT if gun > 100 else NOOP
        if t:
            return RIGHT if gun < bore[j] else LEFT if gun > bore[j] else NOOP
        if value[t, j] == 1408:
            self._bought = True
        self._last_shot = now
        return (FIRE, RF, LF)[turn[j]]
