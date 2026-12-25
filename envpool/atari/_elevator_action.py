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

from collections.abc import Iterator

import numpy as np

from envpool.atari._controller import Atari, direction, with_fire
from envpool.atari._vision import (
    ACTIVISION_DIGITS,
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


def _aim(ink: np.ndarray, x: float, y: float, aim: int) -> int:
    # Guards remain visible as their door opens and the lights change.
    # Expect motion/shade in both halves. Reject short streaks of bullets.
    free = ink.copy()
    i, j = round(x * 0.525), round(y * 0.4)
    free[j - 1 : j + 10, max(0, i - 4) : i + 5] = 0
    marks = window_reduce(free.clip(0, 10), 4, 4, np.add)
    pairs = np.minimum(marks[:-3], marks[3:])
    best = (np.inf, 0.0)
    for _ in range(7):
        r, c = divmod(int(pairs.argmax()), pairs.shape[1])
        if pairs[r, c] < 12:
            break
        dx = (c + 2) * 160 / 84 - x
        dy = (r + 3) * 2.5 - (y + 7)
        if abs(dy - 3) < 12 and abs(dx) >= 10:
            cost = (abs(dx) + 0.8 * abs(dy), dx)
            if cost < best:
                best = cost
                aim = 1 if dx > 0 else -1
        pairs[max(0, r - 8) : r + 9, max(0, c - 5) : c + 6] = 0
    return aim


def _shots(
    obs: np.ndarray, x: float, y: float
) -> Iterator[tuple[float, float]]:
    """Look for a thin horizontal streak. Measure from our hat."""
    tiles = obs[:, 16:51].astype(np.int16)
    above, band, below = tiles[:, :-2], tiles[:, 1:-1], tiles[:, 2:]
    pale = (above == below) & (band >= above + 6) & (band < 143)
    shots = pale[:, :, 1:] & pale[:, :, :-1]
    for _, row, col in np.argwhere(shots):
        yield abs((col + 1) * 160 / 84 - x), _Y[row + 17] - y


class ElevatorAction(Atari):
    """Read the floor indicator and look for lit doors."""

    task = "ElevatorAction-v5"

    def _reset(self) -> None:
        self._x, self._y = 80.0, 70.0
        self._floor = self._seen = 30
        self._door: float | None = None
        self._through, self._face = 0, 1
        self._enter = 0.0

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
                    # Step clear of the guard outside the sixth-floor office.
                    side = _aim(ink, x, y, self._face) if n == 6 else self._face
                    self._enter = target - 4 * side
                    self._through = step + 10
            elif 16 <= n <= 18:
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
        leaving = 5 <= n <= 7 and step < self._through
        if leaving or (lift and n < 30):
            aim = self._face if leaving else -self._face
            if x < 18 and n <= 2:
                # Fire into the hall as the lift approaches street level.
                aim = 1
            # Near our destination we can clear a low shot by
            # jumping, or raising the car if we're on the lift.
            if abs(x - target) <= 7 and any(
                12 <= gap <= 32 and 10 <= height - 0.38 * gap <= 17
                for gap, height in _shots(obs, x, y)
            ):
                dx, dy = 0, -1
            elif step % 2 == 0 and _aim(ink, x, y, aim) != self._face:
                # Jump and shoot back as we come out of an office.
                dx, dy = -self._face, -1 if leaving else 1
        elif n == 9 and any(
            gap <= 12 and 6 <= height <= 15
            for gap, height in _shots(obs[-1:], x, y)
        ):
            # Jump back toward the side lift to clear a low shot.
            dx, dy = -1, -1
        self._face = dx or self._face
        self._x, self._y = min(156, max(4, x + 2.5 * dx)), y
        key = direction(dx, dy)
        return with_fire(key) if dx or step % 2 == 0 else key
