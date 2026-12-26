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

"""Elevator Action. Change lifts and collect the papers on the way down."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import Atari, direction, with_fire
from envpool.atari._vision import (
    ACTIVISION_DIGITS,
    SpriteLocator,
    glyph_reader,
    playfield_residual,
    window_reduce,
)

# The floor indicator below the score. Some doorways are directly
# above one another; read the number to avoid getting off early.
# These digits sit one pixel to the left. Only the 7 is different.
_FONT = bytes(
    row << 1
    for row in (
        ACTIVISION_DIGITS[:56]
        + bytes.fromhex("7e62020408181800")
        + ACTIVISION_DIGITS[64:80]
    )
)
_TENS, _ONES = [glyph_reader(_FONT, x, 186, 183, 107) for x in (72, 80)]
_X = (np.arange(84) + 0.5) * 160 / 84
_Y = (np.arange(63) + 0.5) * 2.5


def floor_number(frame: np.ndarray) -> int:
    """Read the two digits below the score."""
    return 10 * _TENS(frame) + _ONES(frame)


def _agent(
    f: np.ndarray, detail: np.ndarray, x: float, y: float
) -> tuple[float, float, float]:
    # Hat, bright face, dark coat. The blue walls are close
    # to the hat in shade, so look below it too.
    band = f[22:43].astype(np.int16)
    face = np.maximum(band[1:-3], band[2:-2])
    cost = (
        2 * abs(face - 183)
        + abs(band[:-4] - 90)
        + abs(band[3:-1] - 95)
        + abs(band[4:] - 74)
    )
    cost = cost.astype("f")
    cost[:, 1:-2] -= 0.5 * window_reduce(detail[23:43], 4, 4, np.add)
    recent = 0.035 * ((_X - x) ** 2 + 0.1 * (_Y[22:39, None] - y) ** 2)
    j, i = divmod(int((cost + np.minimum(102, recent)).argmin()), cost.shape[1])
    err = float(cost[j, i])
    if err < 160:
        x, y = float(_X[i]), float(_Y[j + 22])
    return x, y, err


def _guards(ink: np.ndarray, x: float, y: float) -> np.ndarray:
    # Guards remain visible as their door opens and the lights change.
    # Expect motion/shade in both halves. Reject short streaks of bullets.
    free = ink.copy()
    i, j = round(x * 0.525), round(y * 0.4)
    free[j - 1 : j + 10, max(0, i - 4) : i + 5] = 0
    marks = window_reduce(free.clip(0, 10), 4, 4, np.add)
    return np.minimum(marks[:-3], marks[3:])


def _aim(pairs: np.ndarray, x: float, y: float, aim: int) -> int:
    best = (np.inf, 0.0)
    for _ in range(7):
        r, c = divmod(int(pairs.argmax()), pairs.shape[1])
        if pairs[r, c] < 12:
            break
        dx = (c + 2) * 160 / 84 - x
        dy = (r + 3) * 2.5 - (y + 7)
        if abs(dy - 3) < 12 and abs(dx) >= 10:
            # The observed coordinates and half-pixel steps put these
            # distances on a 1/210-pixel grid. Keep ties symmetric.
            cost = (round(abs(dx) + 0.8 * abs(dy), 3), dx)
            if cost < best:
                best = cost
                aim = 1 if dx > 0 else -1
        pairs[max(0, r - 8) : r + 9, max(0, c - 5) : c + 6] = 0
    return aim


def _face_below(pairs: np.ndarray, x: float, y: float, facing: int) -> int:
    # We can see into an office before we're level with it.
    # Don't wait for a shot from that floor to reach the car.
    r, c = np.nonzero(pairs >= 17)
    dx = (c + 2) * (160 / 84) - x
    dy = (r + 3) * 2.5 - (y + 10)
    in_reach = (abs(dx) >= 10) & (dy >= -9) & (dy <= 20)
    if not in_reach.any():
        return facing
    cost = abs(dx) + 0.6 * np.abs(dy) - 0.12 * pairs[r, c]
    nearest = np.argmin(np.where(in_reach, cost, np.inf))
    return 1 if dx[nearest] > 0 else -1


# Look along the offices on either side of the central shaft. The
# slabs underfoot have almost no horizontal contrast. Their vertical
# spacing and thickness are 42 and 6 pixels in our TV recordings.
# Zero samples a photo taken level with the hall. Try vertical
# offsets too, since the whole building scrolls as we move.
_PERIOD = 42
_OFFSETS = np.arange(-21, 21)
# In half TV pixels. Five of these contribute to each observation row.
_ROWS = np.arange(2 * 5, 61 * 5).reshape(-1, 1, 5)
_SLAB = (_ROWS - 2 * _OFFSETS[:, None]) % (2 * _PERIOD) < 12
_STRIPS = _SLAB.mean(axis=2, dtype=np.float32)
_STRIPS /= _STRIPS.sum(axis=0)


def _landing(f: np.ndarray) -> int:
    halls = f[2:61, 9:75].astype(np.int16)
    change = abs(halls[:, 4:] - halls[:, :-4])
    texture = (change[:, :23] + change[:, -23:]).sum(axis=1, dtype=np.float32)
    return int(_OFFSETS[(texture @ _STRIPS).argmin()])


@lru_cache(maxsize=8)
def _glints(wall: int) -> tuple[SpriteLocator, np.ndarray]:
    # A shot flickers on alternate TV frames. In the observation we
    # only see the part brighter than its background. Allow it to
    # straddle the edge of a shaft, lit hall, or office door.
    columns = np.arange(8)
    stripes = np.unique(
        [
            np.where(columns < edge, a, b)
            for light in (0, 173, 107)
            for a, b in ((wall, light), (light, wall))
            for edge in range(9)
        ],
        axis=0,
    )
    visible = np.maximum(0, 111 - stripes[:, 2:6]).sum(axis=1) >= 22
    stripes = stripes[visible]
    images = np.repeat(stripes[:, None], 9, axis=1)
    images[:, 3:5, 2:6] = np.maximum(111, stripes[:, None, 2:6])
    # Accept a vertical edge only on the four-pixel playfield grid.
    changes = stripes[:, 1:] != stripes[:, :-1]
    phase = np.where(changes.any(axis=1), (-1 - changes.argmax(axis=1)) % 4, -1)
    return SpriteLocator(images.astype("f"), tops=np.arange(34, 106)), phase


# Traced across several hallways, including shots we didn't dodge.
_SPEED = 3.5  # TV pixels per four-frame decision


class _Shot(NamedTuple):
    x: int
    y: int
    t: int
    side: int


def _covers(s: _Shot, x: int, y: int, t: int) -> bool:
    dx = x - s.x
    return (
        s.side * dx >= 0
        and abs(abs(dx) - _SPEED * (t - s.t)) <= 2
        and abs(s.y - y) <= 4
    )


class _Gunfire:
    def __init__(self) -> None:
        self._wall = 96
        self._scroll = 0
        self._lights: list[tuple[int, int]] = []
        self._shots: list[_Shot] = []

    def displacement(self, landing: int) -> int:
        """How far did the floor move since our last step?"""
        return (landing - self._scroll + 21) % _PERIOD - 21

    def _read(self, f: np.ndarray, step: int, landing: int) -> None:
        # The wall changes colour as we reach new buildings.
        votes = np.bincount(f[3:61:3, 2::3].ravel(), minlength=256)
        votes[0] = votes[173] = 0
        colour = int(votes.argmax())
        if votes[colour] >= 49:
            self._wall = colour
        locate, phase = _glints(self._wall)
        rows, cols, ids = locate(f)
        keep = (phase[ids] < 0) | (cols % 4 == phase[ids])

        # Follow the streaks in building coordinates. A shot can go
        # out of sight for several steps on a brightly lit floor.
        self._scroll += self.displacement(landing)
        before, self._lights = self._lights, []
        seen: list[_Shot] = []
        updated: set[_Shot] = set()
        for x, y in zip(
            (cols[keep] + 4).tolist(),
            (rows[keep] + 4 - self._scroll).tolist(),
            strict=True,
        ):
            # Ignore the floor and spots fixed to it. One streak can
            # match several prints when only part of it is visible.
            if not 4 <= -y % _PERIOD <= 38:
                continue
            self._lights.append((x, y))
            if any(abs(x - a) <= 2 and abs(y - b) <= 4 for a, b in before):
                continue
            if any(abs(x - s.x) <= 2 and abs(y - s.y) <= 2 for s in seen):
                continue
            matches = [s for s in self._shots if _covers(s, x, y, step)]
            updated.update(matches)
            # Prefer a confirmed direction, then the latest sighting.
            choices = [
                (bool(s.side), s.t, 1 if x > s.x else -1) for s in matches
            ]
            side = max(choices)[2] if choices else 0
            seen.append(_Shot(x, y, step, side))
        seen.extend(
            s for s in self._shots if s not in updated and step - s.t < 22
        )
        self._shots = seen

    def evade(
        self,
        f: np.ndarray,
        step: int,
        landing: int,
        x: float,
        in_shaft: bool,
        dy: int,
    ) -> int:
        self._read(f, step, landing)
        crossing = []
        for shot in self._shots:
            # On first sight, allow for it to be coming our way.
            side = shot.side or (1 if shot.x < x else -1)
            age = step - shot.t
            current = shot.x + side * _SPEED * age
            gap = side * (x - current)
            y = shot.y + self._scroll
            if -6 <= gap <= (24 if in_shaft else 16) and 52 <= y <= 87:
                if y < 60 and dy >= 0:
                    continue
                crossing.append((max(0, age - 6), abs(gap), y, gap))
        if not crossing:
            return dy
        _, _, y, gap = min(crossing)
        if in_shaft and gap > 6:
            # We can drive past a bullet before it reaches the car.
            y_at_contact = y - 2 * dy * (gap - 6) / _SPEED
            if (dy > 0 and y_at_contact < 61) or (dy < 0 and y_at_contact > 86):
                return dy
        # Crouch in the hall (or take the car down) to let a high
        # shot pass overhead. Tuck our feet up for a low one.
        return 1 if y <= 72 else -1


class ElevatorAction(Atari):
    """Read the floor indicator and look for lit doors."""

    task = "ElevatorAction-v5"

    def _reset(self) -> None:
        self._x, self._y = 80.0, 70.0
        self._floor = self._seen = 30
        self._door: float | None = None
        self._through, self._face = 0, 1
        self._enter = 0.0
        self._walking_from = -1.0
        self._blocked = 0
        self._ride = 0
        self._gunfire = _Gunfire()

    def move(self, obs: np.ndarray, step: int) -> int:
        """Go to a door, the stairs or the next lift."""
        f = obs[-1]
        n = floor_number(f)
        # Leave the building through the left end of the basement.
        if n == 0 and self._floor <= 2:
            return direction(-1, 0)
        if n == self._seen and n != self._floor and 1 <= n <= 30:
            # The door below us can appear before the floor number
            # changes. Look for the lit door again on the new floor.
            self._door = None
            self._floor = n
        self._seen = n
        n = self._floor
        ink = np.maximum(abs(playfield_residual(f[:67])) - 1.5, 0)
        x, y, err = _agent(f, ink, self._x, self._y)

        # Count a lit door only when it's level with us. When
        # the indicator first changes we're still above it.
        # At a landing the door is lit through row 32. Keep the
        # whole strip inside it even if the agent's hat drops as he ducks.
        base = min(29, round((y + 7) * 0.4))
        lit = np.flatnonzero((f[base - 3 : base + 4, 6:79] == 107).all(0))
        lift = False
        if step < self._through:
            target = self._enter
        else:
            if 2 <= lit.size <= 6 and lit[-1] - lit[0] < 6:
                self._door = float(lit[0] + lit[-1] + 13) * 80 / 84
            if self._door is not None:
                target = self._door
                if abs(x - target) < 2 and err < 100:
                    self._door = None
                    self._enter = target - 4 * self._face
                    self._through = step + 10
            elif 16 <= n <= 19:
                target = 6.0  # take the stairs on the left
            else:
                if n == 9:
                    # Wait just outside the shaft. A car arriving there
                    # crosses the strip of background beside the hall.
                    shaft = f[base - 7 : base + 2]
                    car = (shaft[:, :5] != shaft[:, 11, None]).sum() >= 30
                    target = 9.0 if car else 25.0
                elif 1 < n < 9 or 12 <= n <= 14:
                    target = 9.0
                else:
                    target = 80.0
                lift = True

        dx = int(x < target - 2) - int(x > target + 2)
        if lift and target < 10:
            # Board the lift at the left wall. Don't try to
            # walk back out if we're already past its center.
            dx = min(dx, 0)
        dy = int(not dx)
        waiting = lift and n == 9 and target == 25
        landing = _landing(f)
        off_centre = min(abs(x - shaft) for shaft in (8, 80, 152))
        if waiting:
            # Wait for the side lift facing the guards. Pressing
            # crouch and right together won't turn us around.
            if x > 31:
                dx, dy = -1, 0
            elif self._face < 0:
                dx, dy = 1, 0
            else:
                dx, dy = 0, 1
        elif lift and n < 30:
            moving = abs(self._gunfire.displacement(landing)) >= 2
            aboard = target == 80 or abs(landing) > 3 or moving
            if abs(x - target) < 5 and aboard:
                # Turn while riding. Turning on the lip of the
                # side shaft can let the car go down without us.
                if target == 9:
                    face = 1  # look into the hall
                else:
                    face = _face_below(_guards(ink, x, y), x, y, self._face)
                dx, dy = (face, 0) if face != self._face else (0, 1)
            elif step % 2 == 0:
                aim = 1 if x < 18 and n <= 2 else -self._face
                if _aim(_guards(ink, x, y), x, y, aim) != self._face:
                    dx, dy = -self._face, 1

        blocked = abs(x - self._walking_from) < 1
        self._blocked = self._blocked + 1 if blocked else 0
        # Seven steps would take us across the car. If we still
        # haven't moved, try levelling it even at the edge.
        if blocked and off_centre <= (8 if self._blocked >= 7 else 3):
            if n == 30:
                # We're in the car. The hat can still appear a
                # few pixels off-centre against the lift wall.
                dx, dy = 0, 1
            elif abs(x - target) > 8 and not (waiting and x <= 31):
                # Still in the car after trying to step out. The
                # floor number changes before we reach the hall.
                offset = landing - 2 * self._ride
                dx = int(target > x) - int(target < x)
                dy = int(offset > 1) - int(offset < -1)
        self._walking_from = x if dx else -1.0
        if n < 30:
            dy = self._gunfire.evade(f, step, landing, x, off_centre < 9, dy)
        self._x, self._y = min(156, max(4, x + 2.5 * dx)), y
        self._ride = dy
        if dx and not dy:
            self._face = dx
        key = direction(dx, dy)
        # Release between shots so the gun can fire again.
        return key if step % 2 else with_fire(key)
