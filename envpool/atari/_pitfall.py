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

"""Hunt for treasure in the jungle and the Lost Caverns."""

from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    DL,
    DR,
    LEFT,
    NOOP,
    RIGHT,
    UL,
    UR,
    JoystickSequence,
    direction,
    with_fire,
)
from envpool.atari._vision import phase_detector

_X = (np.arange(84) + 0.5) * (160 / 84) - 0.5


def _hat(
    image: np.ndarray, x: int, floor_y: float, forest: bool
) -> float | None:
    """Sight Harry on a platform. His head is two pixels wide in every stride."""
    if 45 < floor_y < 187:
        row = round((floor_y - 13.5) / 2.5)
        j = round((x + 0.5) * 84 / 160)
        cols = slice(j - 3, j + 3)
        bg = image[row - 3, cols] if forest else 0
        ink = np.maximum(image[row, cols].astype(float) - bg, 0)
        ink /= np.maximum(146.0 - bg, 9)
        if 0.45 <= (area := ink.sum()) <= 1.7:
            head = float(ink @ _X[cols]) / area
            col = int((head + 0.5) * 84 / 160)
            # Make sure the shirt extends all the way to the ground.
            # A passing bird can look just like a moving hat.
            if image[row + 1 : row + 6, col - 1 : col + 2].any(1).all():
                return head - 0.5
    return None


def _gleam(floor: np.ndarray, x: float, side: int) -> bool:
    # Jump a scorpion or leap onto gold. Both outshine any ladder.
    light = np.maximum(floor.max(0).astype(float) - 176, 0)
    return bool(
        light.sum() >= 20
        and 4 <= (light @ _X / light.sum() - x) * side <= 12.25
    )


class _Harry(JoystickSequence):
    """Keep sight of the treasure score."""

    _score: np.ndarray

    @property
    def _display(self) -> np.ndarray:
        return self.obs[-2:, 3:7, 8:37]

    def _paid(self) -> bool:
        """Wait for both exposures to agree after a pickup."""
        old, new = self._display
        if np.array_equal(self._score, new) or not np.array_equal(old, new):
            return False
        self._score = new.copy()
        return True


# Take off from the lips of each shaft. At a breathing pit, jump onto
# land as it appears on the east bank and off it as the west bank floods.
_SHAFTS = {"ladder": (88,), "three holes": (116, 88, 64)}
_BANKS = (113, 64)
_SWINGS = ("lake", "pit with vine", "crocs with vine")


def _next_room(image: np.ndarray, scene: str, rolling: bool) -> str:
    """Read the forest to time a crossing before we step into view.

    Walking west, we found these pairs throughout the jungle. For
    instance, after a lake (water or tar that never recedes), there
    are two possibilities. If the leftmost trunk begins at x=24 or 36
    in TV pixels, we'll find treasure. At x=16 or 32, it's three holes.
    """
    tree = min(image[32, 13], image[32, 19]) < 96
    if scene in _SHAFTS:
        if tree:
            return "crocs" if rolling else "crocs with vine"
        return "ladder"
    if scene == "lake":
        return "treasure" if tree else "three holes"
    if not tree:
        return "lake"
    if scene in ("treasure", "crocs", "crocs with vine"):
        return "pit with vine"
    return "pit"


def _swing_phase(t: int) -> float:
    # Seven swings in 1,998 game frames. At zero we're swinging
    # west, passing the middle of the screen.
    return (7 * t % 1998) / 7


def _can_enter(scene: str, t: int) -> bool:
    """Time our arrival at the vine or the receding edge of a pit."""
    if scene in _SWINGS:
        return 136 <= _swing_phase(t) < 158
    if scene == "pit":
        return t % 256 >= 166
    return True


class Pitfall(_Harry):
    """Collect all 32 treasures within 20 minutes.

    Heading west lets us run between rolling logs at their own speed.
    After treasures 2, 7, 18 and 31, take the next westbound tunnel
    with rolling logs. Only the third of these skips any loot. Turn
    east as we come up that ladder and go back for it.
    """

    task = "Pitfall-v5"

    _scene: str
    _rolling: bool

    def play(self) -> Iterator[int]:
        """Start at the ladder in the first room."""
        # The first second on the clock gives our timing to within
        # two frames. Mid-stride, the width of Harry's face tells us
        # whether he moved between the two exposures.
        timer = self.obs[-1, 8:12, 16:36].copy()
        while np.array_equal(timer, self.obs[-1, 8:12, 16:36]):
            yield DR
        self._offset = 60 - 4 * self.step
        while self.step < 16:  # in the clear at x=51
            yield DR
        self._trail = int(self.obs[-1, 42, 26] > 138)
        yield from repeat(DR, 13)
        self._x = self._found = 0
        shortcuts = {2, 7, 18, 31}
        yield from self._tunnel()

        while True:
            yield from self._reach(12, LEFT)
            scene = _next_room(self.obs[-1], self._scene, self._rolling)
            # Wait here if it's safe. The next room may have a log
            # right at our heels, leaving us no time to stop.
            while not self._rolling and not _can_enter(scene, self._now + 4):
                yield NOOP
            yield LEFT
            yield LEFT  # let the old room clear the max pool
            self._x += 141 - 4
            self._scene = scene
            if scene == "treasure":
                yield from self._collect(-1)
                continue

            self._rolling = self._rolling_logs()
            close_pair = self.obs[-1, 49, 73] < 150
            west_log = self.obs[-1, 48, 17] < 140  # stationary

            while not _can_enter(scene, self._now - 4):
                yield NOOP
            if (
                self._found in shortcuts
                and scene in _SHAFTS
                and self._rolling
                and self.obs[-1, 64, 73] > 0  # brick wall on the right
            ):
                shortcuts.remove(self._found)
                if scene == "three holes":
                    yield from self._jump(116)
                yield from self._run(87, -1)
                if self._blocked():
                    yield RIGHT
                yield from self._tunnel()
                continue

            if scene == "crocs":
                yield from self._crowns()
                continue

            if not self._rolling and scene != "crocs with vine":
                yield from self._jump(137)  # log, fire or cobra
            if scene in _SWINGS:
                # Let a close pair roll past as the vine reaches
                # the top. Otherwise drop as soon as we'll land dry.
                yield from self._swing(66 if close_pair else 39)
            else:
                yield from self._jump(*_SHAFTS.get(scene, _BANKS))
            if west_log:
                yield from self._reach(40, LEFT)
                yield from self._jump()

    @property
    def _now(self) -> int:
        return self._offset + 4 * self.step

    def _rolling_logs(self) -> bool:
        """One stride in, look for a log just west of its starting mark."""
        return bool(self.obs[-1, 49, 64] < 155)

    def _reach(self, mark: int, stick: int = RIGHT) -> Iterator[int]:
        """See Harry take a stride at this landmark before counting steps."""
        side = -1 if stick == LEFT else 1
        while True:
            yield stick
            x = _hat(self.obs[-1], mark, 118, True)
            if x is not None:
                self._x = round(x + side * 0.5 * self._trail)
                if 0 <= side * (self._x - mark) <= 2:
                    return

    def _run(self, x: int, side: int) -> Iterator[int]:
        while (x - self._x) * side > 0:
            yield LEFT if side < 0 else RIGHT
            self._x += 2 * side

    def _jump(
        self, *marks: int, side: int = -1, coast: bool = False
    ) -> Iterator[int]:
        stick = direction(side, 0)
        for mark in marks or (self._x,):
            yield from self._run(mark, side)
            yield with_fire(stick)
            yield from repeat(NOOP if coast else stick, 8)
            self._x += side * (17 - self._trail if coast else 18)

    def _crowns(self) -> Iterator[int]:
        # Hop to line up with the three-pixel-wide crowns.
        yield from self._jump(137, coast=bool(self._x % 2))
        yield from self._run(116 - self._trail, -1)
        for _ in range(3):
            yield from self._jump(coast=True)
        # Step along the last snout to get within reach of the bank.
        while not 128 <= self._now % 256 < 232:
            yield NOOP  # wait for closed jaws
        yield from self._jump(63)

    def _swing(self, drop: int, side: int = -1) -> Iterator[int]:
        yield from self._jump(116 if side < 0 else 43, side=side)
        while not drop <= _swing_phase(self._now) < drop + 16:
            yield NOOP
        yield from repeat(direction(side, 1), 5)

    def _blocked(self) -> bool:
        """A passing log darkens the grass just over the top rung."""
        return bool(self.obs[-1, 52, 41] < 160)

    def _tunnel(self) -> Iterator[int]:
        while _hat(self.obs[-1], 40, 173, False) is None:
            yield DL
        while self.obs[-1, 62:71, 11].min() == 0:
            floor = self.obs[-1, 68:72]
            harry = _X[self.obs[-1, 64] > 0]
            if harry.size and _gleam(floor, float(harry.mean()), -1):
                yield from self._jump()  # scorpion
            yield LEFT

        # Brick wall on the left. Climb until our hat is just
        # below ground, then emerge into a gap between logs.
        yield UL
        self._rolling = self._rolling_logs()
        yield from repeat(UL, 46)
        while self._blocked():
            yield NOOP
        if self._found == 18:
            yield from self._spur()
        else:
            self._scene = "ladder"
            yield from repeat(UL, 24)

    def _spur(self) -> Iterator[int]:
        """Spring off the top rung to the right. The loot is two vines east."""
        yield from self._reach(97, UR)
        yield from self._jump(97, 118, side=1)
        yield from self._run(149, 1)
        # Time our entrance so the rolling logs pass underneath
        # while we ride. Jump across the border over the first one.
        while not 264 <= _swing_phase(self._now + 2 * (152 - self._x)) < 274:
            yield NOOP
        yield from self._jump(side=1)
        for mark in (138, 118):  # vault a rolling, then a fixed hazard
            yield from self._reach(33)
            while 27 < _swing_phase(self._now - 2 * (self._x - 11)) < 260:
                yield NOOP
            yield from self._swing(185, 1)
            yield from self._reach(118)
            yield from self._jump(mark, side=1)

        yield from self._reach(33)
        while not _can_enter("pit", self._now - 2 * (self._x - 11)):
            yield NOOP
        yield from self._jump(45, 95, side=1)
        yield from self._collect(1)

    def _collect(self, side: int) -> Iterator[int]:
        self._scene, self._rolling = "treasure", False
        self._score = self._display[-1].copy()
        while not self._paid():
            yield direction(side, 0)
            self._x += 2 * side
        self._found += 1
        if self._found == 32:
            yield from repeat(NOOP)

        while not _can_enter("pit", self._now - 2 * (151 - self._x)):
            yield NOOP
        yield from self._jump(*_BANKS)


# Decisions between high points of each bird's flight.
_PERIODS = {"b": 16, "c": 32}
_OPENINGS = ((52, 64), (76, 84), (96, 108))
_Y = np.arange(84) * 2.5 + 0.75

# Our trail, one floor per row from the surface to bedrock. See
# examples/heuristic/atari.md for the route guides we consulted.
# ─ links parts of our route on the same floor. Follow ↓ ladders down
# the east and ↑ back up the west. From balloon landings take ↕ up and back.
#
# L/R is a bar on that side of the room, $ one in the water.
# N is our niece Rhonda, * the diamond, & where we corner the
# rat and Q the cat Quickclaw. F is a frog, s a scorpion, b a
# bat and c a condor.
_CAVERNS = """
.──b──c──s──.──F──.──R
Q──&  .  .  .  .  .  .
F↑ .  .  $  .  .  s──.↓
b↑─s  .  .  .  .  .  L↓
R──s↑ .  .  $  .  L↓─.
L──s↑ .  N  .  L──.──F↓
c──c↑ .  s──.  L  L──b↓
b↑─b  .  .  b  s↕ .  .↓
c──c↑ .  F  .──s↕ .  .↓
b↑─b  .  .  b  .  b  .↓
c──c↑ .──s  .  L  L──b↓
b↑─b  .  b  b  c↕ .  R↓
c──c↑ .  .  .──s↕ .  b↓
.↑─R  .  .  b  .  b  .↓
.↑ *──.  R──.  L  L──b↓
.↑─R  .  .  b  c↕ .  .↓
c──c↑ .  b  .──c↕ .  R↓
b↑─b  .  b  b  .  b  .↓
c  c↑ .  b  .  L──R──b↓
b──b↑ .  c  b  c  .  .↓
c↑ c  .  b  .  .  .  .↓
.↑─R  .  c  b  .  .  L↓
b↑─b  .  L  .  L  .  .↓
c──c↑ .  b  b  R↕ .  F↓
b↑─b  .  b  .──.↕ .  b↓
c──c↑ .  b  b  .  b  R↓
L↑─s──.──b  .──.──s──F
""".strip().splitlines()
_SURVEY = tuple(floor[::3] for floor in _CAVERNS)

_SHAFT = (_X >= 19) & (_X < 141)
_AIR = (_X >= 18) & (_X < 141) & (np.abs(_X - 79) >= 4)

# A yellow floor occupies scanlines 122 to 130 at reset. Even when we
# can only see the lip of a platform, it tells us how far we've climbed.
_height = phase_detector(126 - (_Y[14:73] + 1.25), 45)


def _rock_phase(frame: np.ndarray) -> float | None:
    # In the balloon shaft there may be no floor. The dark rock at
    # the extreme edge extends to scanline 40 (42 on the right).
    for column, bottom in ((5, 41), (82, 43)):
        v = frame[14:74, column]
        rock = v == 95
        edge = np.flatnonzero(rock[5:-1] & (v[6:] < 95))
        for i in edge:
            if rock[i : i + 5].all():
                end = (i + 20 + v[i + 6] / 95) * 2.5
                return 122 + bottom - end
    return None


class Pitfall2(_Harry):
    """Find the lost expedition, using the ladders as shelter."""

    task = "Pitfall2-v5"

    def play(self) -> Iterator[int]:
        """Find the first gold in the forest and follow the river east."""
        self._crossing = (-1, -1, 0)
        self._entered = self.step
        self._x = 42
        self._room = 0
        self._underground = False
        self._scroll = 0.0
        self._score = self._display[-1].copy()

        yield from self._forest()
        yield from self._swim()
        yield from self._trail(2, 26, "↓", exit_room=4)
        here = 26
        for tower in (24, 16, 12, 8):
            yield from self._float(here, tower, 1)
            yield from self._trail(tower, tower - 2, "↕", exit_room=5)
            yield from self._climb(5, tower - 2, tower, -1)
            here = tower
            if tower == 16:
                yield from self._float(tower, 14, -1)
                yield from self._collect(14, -1)
                here = 14
        yield from self._float(here, 6, -1)
        yield from self._diamond()
        yield from self._west()
        while True:
            yield NOOP

    def _trail(
        self, start: int, end: int, mark: str, exit_room: int
    ) -> Iterator[int]:
        """On each floor, follow the passages to gold or our next ladder."""
        room = _CAVERNS[start].index(mark) // 3
        dy = 1 if end > start else -1
        for z in range(start + dy, end + dy, dy):
            next_room = exit_room if z == end else _CAVERNS[z].index(mark) // 3
            links = _CAVERNS[z][2::3]
            bars = [
                2 * (x - room) + (1 if prize == "R" else -1)
                for x, prize in enumerate(_SURVEY[z])
                if prize in "LR"
                and " " not in links[min(room, x) : max(room, x)]
            ]
            if toward := bars[0] if bars else next_room - room:
                side = 1 if toward > 0 else -1
                yield from self._climb(room, start, z, side)
                for _ in bars:
                    yield from self._collect(z, side)
                room, start = next_room, z

    def _diamond(self) -> Iterator[int]:
        yield from self._lure(6, 3)
        yield from self._climb(3, 6, 5, -1)
        yield from self._collect(5, -1)  # Rhonda

        # Get off on the balcony to cross the next scorpion's path.
        yield from self._climb(3, 5, 7, 1)
        yield from self._climb(3, 7, 9, 1)
        yield from self._walk(9, 3, 125)
        yield from self._climb(3, 9, 10, -1)
        yield from self._gorge(10, -1)
        yield from self._collect(14, -1)
        yield from self._gorge(14, 1)
        yield from self._climb(3, 18, 22, -1)
        yield from self._collect(22, -1)
        yield from self._climb(3, 22, 26, -1)

    def _west(self) -> Iterator[int]:
        yield from self._lure(26, 1)
        yield from self._collect(26, -1)
        yield from self._trail(26, 1, "↑", exit_room=1)

        # Step off to the right. Corner the rat before circling
        # back for Quickclaw, in plain sight just left of our ladder.
        while not self._paid():
            yield RIGHT
        self._room = 1
        yield from self._dismount(1, LEFT, -1, 137)
        yield from self._collect(1, -1)

    def _collect(self, level: int, side: int) -> Iterator[int]:
        while not self._paid():
            yield from self._advance(level, side)

    def _push(self, button: int) -> Iterator[int]:
        yield button
        if self._underground:
            lit = (self.obs[-1, 14:74] == 172).sum(axis=1) >= 6
            slabs = lit[1:] & lit[:-1]
            phase = _height(slabs) if slabs.any() else _rock_phase(self.obs[-1])
            if phase is not None:
                self._scroll += (phase - self._scroll + 22) % 45 - 22

    def _floor(self, level: int) -> float:
        return 122 + 45 * level - self._scroll

    def _stride(self, dx: int, jump: bool = False) -> Iterator[int]:
        stick = direction(dx, 0)
        for i in range(8 if jump else 1):
            yield from self._push(
                with_fire(stick) if jump and i == 0 else stick
            )
            self._x += 2 * dx
            if self._x > 149 or self._x < 17:
                if 0 <= self._room + dx < len(_SURVEY[0]):
                    self._entered = self.step
                    self._room += dx
                    self._x -= 131 * dx
                else:
                    self._x = 149 if dx > 0 else 17

    def _distance(self, room: int, x: int) -> int:
        return 131 * (room - self._room) + x - self._x

    def _walk(
        self, level: int, room: int, x: int, ladder: bool = False
    ) -> Iterator[int]:
        dx = 1 if self._distance(room, x) > 0 else -1
        while dx * self._distance(room, x) > 0:
            yield from self._advance(level, dx, ladder and self._room == room)

    def _gap(self, level: int, left: int, right: int) -> bool:
        j = round((left + right - 1) * 84 / 320 - 0.5)
        i = round((self._floor(level) + 4) / 2.5)
        return self.obs[-1, i - 1 : i + 1, j].min() < 32

    def _vault(self, level: int, dx: int) -> bool:
        row = round((self._floor(level) + 1) / 2.5)
        return _gleam(self.obs[-1, row : row + 2], self._x, dx)

    def _advance(
        self, level: int, dx: int, ladder: bool = False
    ) -> Iterator[int]:
        room = self._room
        if (room, level, dx) != self._crossing:
            animal = _SURVEY[level][room]
            if level and animal in _PERIODS:
                yield from self._flight(level, dx)
            else:
                self._crossing = (room, level, dx)

        jump = _SURVEY[level][self._room] in "sLR" and self._vault(level, dx)

        # Check the turf. Some ladders stand on a little island with
        # a slit on each side of it.
        for left, right in _OPENINGS:
            if ladder and left == 76:
                continue
            lip = left if dx > 0 else right
            # Launch on the last stride, measuring from Harry's
            # center to the edge of the tile.
            reach = 4 if right - left == 8 else 2
            if 0 < (lip - self._x) * dx - dx <= reach:
                jump |= self._gap(level, left, right)
        yield from self._stride(dx, jump=bool(jump))

    def _lure(self, floor: int, room: int) -> Iterator[int]:
        # Get the scorpion away from the ladder before we leapfrog it.
        yield from self._walk(floor, room, 117)
        while not self._vault(floor, -1):
            yield NOOP
        yield from self._stride(-1, jump=True)

    def _dismount(
        self, level: int, button: int, side: int, exit_x: int
    ) -> Iterator[int]:
        """Steer until we see Harry take a stride on the landing."""
        previous = _hat(self.obs[-2], exit_x, self._floor(level), level == 0)
        while True:
            x = _hat(self.obs[-1], exit_x, self._floor(level), level == 0)
            if x is not None and abs(x - exit_x) <= 4:
                if previous is not None and abs(x - previous - 2 * side) < 0.6:
                    self._x = round((x + previous) / 2 + 1.25 * side)
                    return
                previous = x
            else:
                previous = None
            yield from self._push(button)

    def _forest(self) -> Iterator[int]:
        # Get a clear background against which to see the condor.
        clear = self.obs[-1].copy()
        yield from self._walk(0, 0, 80)
        clear[:, 17:27] = self.obs[-1, :, 17:27]
        yield from self._walk(0, 2, 19)

        # Condors bob every 32 decisions, bats every 16. Watch the first
        # condor over the opposite bank. Its vertical rhythm persists as
        # we climb from floor to floor and one animal replaces another.
        angle = np.pi / 16
        phase = 0j
        for age in range(1, 33):
            yield from self._stride(int(self._x < 55))
            sky = self.obs[-1, 35:48].astype(float) - clear[35:48]
            band = np.abs(_X - (141 - 2 * age)) < 6
            ink = np.maximum(sky[:, band], 0).sum(axis=1)
            height = ink @ (122 - _Y[35:48]) / max(1, ink.sum())
            phase += height * np.exp(1j * angle * self.step)
        self._peak = round(float(np.angle(phase) / angle))
        yield from self._pass(0, 77, 18, 69)
        yield from self._duck(1)
        yield from self._collect(0, 1)
        yield from self._duck(-1)
        yield from self._walk(
            0, 3, 79, ladder=True
        )  # Fall into the upper lake.

    def _bird(
        self, level: int, *, climbing: bool = True, frame: int = -1
    ) -> float | None:
        # The caves are black. Mask the ladders and, if we're walking or
        # floating, the space Harry and his balloon occupy.
        shaft = self._room == 4
        sky = _SHAFT if shaft else _AIR
        if not climbing:
            sky = sky & (np.abs(_X - self._x) > 5)

        y = self._floor(level)
        # In the open shaft, the bat can appear right under the score.
        start = max(13 if shaft else 15, round((y - 26) / 2.5))
        stop = min(74, round((y - 5) / 2.5))
        if start < stop:
            light = self.obs[frame, start:stop].sum(0) * sky
            if (n := light.sum()) > 160:
                x = float(light @ _X / n)
                if light @ np.abs(_X - x) < 4 * n:
                    return x
        return None

    def _flight(self, level: int, dx: int) -> Iterator[int]:
        # Let both pooled images come from the new room.
        if self.step - self._entered < 2:
            return
        bird = self._bird(level, climbing=False)
        last = self._bird(level, climbing=False, frame=-2)
        if bird is None or last is None or not 1 <= abs(last - bird) <= 3:
            return
        lo, hi = 18, 149
        for left, right in _OPENINGS:
            if self._gap(level, left, right):
                if self._x < left:
                    hi = min(hi, left - 6)
                elif self._x >= right:
                    lo = max(lo, right + 6)

        enter = self._x < 32 if dx > 0 else self._x > 133
        solid = hi == 149 if dx > 0 else lo == 18
        if enter or solid:
            self._crossing = (self._room, level, dx)
            vx = 2 if bird > last else -2
            ahead = (bird - self._x) * vx < 0
            if not ahead:
                strides = (149 - self._x if dx > 0 else self._x - 17) / 2
                meeting = ((bird - self._x) * dx % 160) / 4
                if vx * dx > 0 or not solid or meeting > strides + 3:
                    return
                bird += 160 * dx
            yield from self._pass(level, round(bird), lo, hi, vx)

    def _pass(
        self,
        level: int,
        bird: int,
        lo: int,
        hi: int,
        velocity: int = -2,
    ) -> Iterator[int]:
        """Run under a bird at a high point of its flight."""
        period = _PERIODS[_SURVEY[level][self._room]]
        peak = self._peak - 1
        dx = -velocity // 2
        chances = []
        for t in range(3, 62):
            meet = bird + velocity * t
            mark = meet - 6 * dx  # Start the last three strides here.
            if lo <= meet <= hi and lo <= mark <= hi:
                if abs(self._x - mark) <= 2 * (t - 3) + 1:
                    early = (peak - self.step - t) % period
                    error = min(early, period - early)
                    chances.append((
                        2 * t + abs(meet - 79) + 60 * error,
                        t,
                        mark,
                    ))

        if chances:
            _, t, mark = min(chances)
            for _ in range(t - 3):
                yield from self._stride(
                    int(self._x < mark - 1) - int(self._x > mark + 1)
                )
            for _ in range(5):
                yield from self._stride(dx)

    def _flight_height(self, animal: str) -> int:
        period = _PERIODS[animal]
        phase = (self.step + 1 - self._peak) % period
        return -22 + min(phase, period - 1 - phase)

    def _frog_on(self, level: int, side: int) -> bool:
        if self._floor(level) > 180:
            # Below the TV frame. A hop takes 32 steps on every floor.
            return (self.step - self._peak - (48 if side < 0 else 16)) % 64 < 17
        j = 37 if side < 0 else 46
        y = round((self._floor(level) + 1) / 2.5)
        if self.obs[-1, y, 32] < 166:
            y += 1
        return bool(self.obs[-1, y, j : j + 2].min() < 162)

    def _touchdown(self, level: int, side: int) -> Iterator[int]:
        """Watch for the frog's feet to cover the yellow lip."""
        while self._frog_on(level, side):
            yield NOOP
        while not self._frog_on(level, side):
            yield NOOP

        if level == 0 and side < 0:
            # Time the birds underground from this landing, 16
            # steps after their crest (48 to keep track of which
            # side the frog is on). The yellow lip gives us a
            # sharper timing cue than flapping wings.
            self._peak = self.step - 48

    def _duck(self, side: int) -> Iterator[int]:
        yield from self._walk(0, 5, 79 - 20 * side)
        yield from self._touchdown(0, side)
        for _ in range(18):
            yield direction(side, 1)
        yield from self._touchdown(0, -side)
        yield from self._dismount(0, direction(side, -1), side, 79 + 12 * side)

    def _rung(self, dy: int, dx: int = 0) -> Iterator[int]:
        yield from self._push(direction(dx, dy))
        self._depth += 2 * dy

        # On a ladder Harry's face and shirt form a bright stripe.
        # Count rungs when a shelf or an animal hides him. On the
        # next clear stretch we can sight him again.
        band = int(self._depth // 45)
        if 24 <= self._depth - 45 * band <= 44:
            ladder = self.obs[-1, :, 38:46]
            y = _Y - self._floor(band)
            clear = (
                (ladder[:, 0] == 0) & (ladder[:, 7] == 0) & (y > 17) & (y < 38)
            )
            light = np.maximum(ladder[:, 3:5].mean(1) - 90, 0) * clear
            if (mass := light.sum()) >= 20:
                height = float(light @ y / mass) + 8
                error = 45 * band + height - self._depth
                if 30 <= height <= 40 and abs(error) < 7:
                    self._depth += error / 2

    def _travel(self, dy: int, depth: float) -> Iterator[int]:
        while dy * (depth - self._depth) > 1:
            yield from self._rung(dy)

    def _shelter(self, level: int, dy: int) -> Iterator[int]:
        """Perch on the ladder between two birds until our exit is clear."""
        tracks: dict[int, tuple[float, int, int]] = {}

        def flight(z: int) -> tuple[float, int, int]:
            # Position relative to the ladder. Keep following the
            # bird under a platform or behind Harry's shirt.
            species = _SURVEY[z][self._room]
            if species not in _PERIODS:
                return 150, 0, -17
            height = self._flight_height(species)
            sighted = tracks.get(z)
            vx = sighted[2] if sighted else (2 if species == "b" else -2)
            x = self._bird(z)
            if x is not None:
                if sighted and 1 <= abs(x - sighted[0]) < 80:
                    vx = 2 if x > sighted[0] else -2
                tracks[z] = x, self.step, vx
            elif sighted:
                x = (sighted[0] + vx * (self.step - sighted[1])) % 160
            else:
                return 150, vx, height
            return x - 79, vx, height

        def clearance(bird: tuple[float, int, int]) -> float:
            x, vx, _ = bird
            return min(32, abs(x + 3 * vx))

        while True:
            above, below = flight(level), flight(level + 1)
            x, vx, _ = above if dy < 0 else below
            here = self._depth - 45 * level
            if 4 <= x * vx / 2 <= 30 and -1 <= here <= 22:
                return

            # Aim between the birds, edging away from whichever
            # bird is about to cross the ladder.
            target = 4 + (above[2] + 45 + below[2]) / 2
            target += 0.75 * (clearance(below) - clearance(above))
            target = min(22, max(2, target))
            move = int(here < target - 1.5) - int(here > target + 1.5)
            for _ in range(2):
                yield from self._rung(move)

    def _climb(
        self, room: int, start: int, goal: int, side: int
    ) -> Iterator[int]:
        distance = self._distance(room, 79)
        dx = 1 if distance > 0 else -1
        dy = 1 if goal > start else -1
        frog = _SURVEY[start][room] == "F"
        approach = 20 if frog else 12
        if abs(distance) > approach:
            yield from self._walk(start, room, 79 - approach * dx, ladder=True)
        if frog:
            yield from self._touchdown(start, dx)
        if dy > 0 and _SURVEY[start + 1][room] == "F":
            yield from self._touchdown(start + 1, -1)
            while self._frog_on(start + 1, -1):
                yield NOOP

        # We can stand safely over the next room. Let its bird
        # cross before dropping into the ladder.
        wait = (
            dy > 0
            and _SURVEY[start][room] not in "bcFs"
            and _SURVEY[start + 1][room] in "bc"
        )
        if wait:
            prev = self._bird(start + 1)
            while True:
                yield NOOP
                x = self._bird(start + 1)
                if x is not None and prev is not None:
                    if 5 <= (x - 79) * (1 if x > prev else -1) <= 36:
                        break
                prev = x

        # Harry grabs a ladder about eight pixels before its center.
        dx = 1 if self._x < 79 else -1
        for _ in range(max(0, (abs(79 - self._x) - 7) // 2)):
            yield from self._push(direction(dx, dy))
        self._depth = float(45 * start + dy)
        for _ in range(4):
            yield from self._rung(dy, dx)

        for z in range(start + dy, goal + dy, dy):
            if dy > 0 and z == start + 1 and (wait or frog):
                continue
            animal = _SURVEY[z][room]
            # We can slide straight down the open eastern stairwell.
            # Beside the gorge, take the shaft one bird at a time.
            if animal in _PERIODS and (dy < 0 or z == goal or room == 3):
                yield from self._shelter(z - (dy > 0), dy)
            elif animal == "F" and z != start + 1:
                yield from self._travel(dy, 45 * z - 29 * dy)
                # Eight steps into its rest, between hops.
                rest = self._peak + 24
                while True:
                    arrival = self.step + dy * (45 * z - self._depth) / 2
                    if (arrival - rest) % 32 <= 1:
                        break
                    yield NOOP

        # On a through ladder we can come up behind a bat. This
        # gives us time to leap the chasm before it comes back.
        if not frog and dy > 0 and goal < 26 and _SURVEY[goal][room] == "b":
            yield from self._travel(dy, 45 * goal + 13)
            dy = -1
            yield from self._shelter(goal, dy)
        else:
            yield from self._travel(dy, 45 * goal - 15 * dy)

        yield from self._dismount(
            goal, direction(side, dy), side, 79 + 8 * side
        )

    def _swim(self) -> Iterator[int]:
        while not self._paid():
            yield DL

        # Collect both submerged bars on the way to the big ladder.
        # Once over the falls we can't go back upstream.
        while True:
            frame = self.obs[-1, 25:72]
            water = frame[:, 7:12]
            spray = (water >= 40) & (water < 85) & (frame[:, [24]] == 0)
            if spray.sum(axis=0).max() >= 6:
                break
            yield UR

        while not self._paid():
            # Dive until the gold on the bottom comes into view. If
            # Harry's shirt is to either side of it, swim toward it.
            lake = self.obs[-1, 16:74]
            gold = np.flatnonzero((lake[:, 18:21] > 196).sum(axis=1) >= 2)
            dx = 0
            if gold.size:
                tip = gold[-1]
                above = lake[max(0, tip - 18) : max(0, tip - 2)]
                if np.any(above[:, 21:33] > 85):
                    dx = -1
                elif np.any(above[:, 13:16] > 85):
                    dx = 1
            yield direction(dx, 1)

        while True:
            bank = self.obs[-1, 19:74, 9:]
            shore = (bank[:-5] == 172) & (bank[5:] == 95)
            rows = np.flatnonzero(shore.sum(axis=1) > 48)
            if rows.size:
                self._room = 6
                self._scroll = 216 - float(_Y[19 + rows].mean())
                self._underground = True
                break
            yield UR
        yield from self._dismount(2, RIGHT, 1, 31)

    def _gorge(self, floor: int, direction_x: int) -> Iterator[int]:
        # Jump to glide across the gorge. An ordinary fall costs points.
        east = direction_x > 0
        yield from self._walk(floor, 2, 29 if east else 130)
        self._room += direction_x
        stick = with_fire(direction(direction_x, 0))
        yield from self._dismount(
            floor + 4, stick, direction_x, 30 if east else 136
        )

    def _board(self, level: int) -> Iterator[int]:
        # See the string cross the open sky in the middle of the shaft.
        # Its balloon travels to the right at Harry's walking speed.
        floor = self._floor(level)
        while self._floor(level) - floor < 4:
            i = max(14, round((floor - 66) / 2.5))
            sky = self.obs[-1, i : i + 18, 30:54]
            thread = np.maximum((sky > 0).sum(axis=0) - 6, 0)
            if thread.any():
                x = thread @ _X[30:54] / thread.sum()
                steps = round((self._x - 10 - x) % 160 / 2)
                for _ in range(steps):
                    yield NOOP
                for _ in range(11):
                    yield from self._push(with_fire(NOOP))
            else:
                yield NOOP

    def _float(self, start: int, stop: int, bank: int) -> Iterator[int]:
        """Ride up until a bat pops the balloon over the desired landing."""
        yield from self._walk(start, 4, 135 if self._room >= 5 else 30)
        shirt = self._floor(start) - 27
        yield from self._board(start)

        still = self.step
        highest = self._scroll
        bat = None
        while self.step - still < 4:
            h = shirt + 5 - self._floor(stop)
            seen = self._bird(stop - 1, climbing=False)
            if seen is not None and (bat is None or abs(seen - bat) < 5):
                bat = seen
            if bat is None:
                slow = h <= 50
            else:
                edge = 147 if bank > 0 else 18
                until_pop = (edge - bat) % 160 / 2
                slow = h + 24 <= until_pop + 1
                bat = (bat + 2) % 160

            if stop == 6:  # The ceiling bursts the balloon.
                slow = True
            yield from self._push(direction(bank, 1 if slow else -1))
            self._x = min(150, max(17, self._x + 2 * bank))
            if self._scroll < highest - 1:
                still = self.step
                highest = self._scroll

        self._room = 4 + bank
        yield from self._dismount(
            stop, direction(bank, 0), bank, 25 if bank > 0 else 141
        )
