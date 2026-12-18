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

"""Read the seven-segment numerals used on Atari scoreboards."""

import math

import numpy as np

from envpool.atari._controller import (
    DL,
    DOWN,
    FIRE,
    FOUR_WAY,
    LEFT,
    NOOP,
    RIGHT,
    UL,
    UP,
    Atari,
)


class _Numerals:
    """Read 12-pixel-wide seven-segment digits at known screen positions."""

    def __init__(
        self, origins: list[tuple[int, int]], height: int, threshold: int
    ) -> None:
        """Find the center of each stroke in the resized observation."""
        # Top to bottom, left stroke first at each height.
        strokes = np.array([
            (1, 0),
            (0, 1),
            (2, 1),
            (1, 2),
            (0, 3),
            (2, 3),
            (1, 4),
        ])
        xy = np.array(origins)[:, None] + (strokes + 0.5) * (4, height / 5)
        self._x, self._y = np.moveaxis(
            (xy * (84 / 160, 84 / 210)).astype(int), -1, 0
        )
        self._threshold = threshold
        self._bits = 1 << np.arange(6, -1, -1)
        self._digit = np.full(128, -1)
        glyphs = [
            0b1_11_0_11_1,
            0b0_01_0_01_0,
            0b1_01_1_10_1,
            0b1_01_1_01_1,
            0b0_11_1_01_0,
            0b1_10_1_01_1,
            0b1_10_1_11_1,
            0b1_01_0_01_0,
            0b1_11_1_11_1,
            0b1_11_1_01_0,
        ]
        self._digit[glyphs] = np.arange(10)
        self._digit[0b0_10_1_11_1] = 6  # open top
        self._digit[0b1_11_1_01_1] = 9  # closed bottom

    def read(self, frame: np.ndarray) -> list[int]:
        """Return -1 for blank or partially drawn symbols."""
        lit = frame[self._y, self._x] > self._threshold
        return self._digit[lit @ self._bits].tolist()


class BasicMath(Atari):
    """Add the two visible digits and enter the sum, units first."""

    task = "BasicMath-v5"
    actions = (NOOP, FIRE, *FOUR_WAY)
    _digits = _Numerals(
        [(68, 56), (68, 95), (68, 134), (52, 134)], height=20, threshold=90
    )

    def move(self, obs: np.ndarray, step: int) -> int:
        """Submit only when the answer line is active and the sum is correct."""
        f = obs[-1]
        cursor = np.flatnonzero(f[63] > 76)
        if not cursor.size:
            return NOOP
        a, b, units, tens = self._digits.read(f)
        if a < 0 or b < 0:
            return NOOP
        hi, lo = divmod(a + b, 10)
        if units != lo:
            left = 64
        elif tens != hi and (hi or tens > 0):
            left = 48
        else:
            return FIRE
        wanted = round(left * 0.525)
        if abs(cursor[0] - wanted) < 3:
            return UP
        return LEFT if cursor[0] > wanted else RIGHT


class HumanCannonball(Atari):
    """Choose a launch angle for the displayed muzzle speed."""

    task = "HumanCannonball-v5"
    _digits = _Numerals(
        [(96, 21), (112, 21), (96, 36), (112, 36), (32, 6), (112, 6)],
        height=11,
        threshold=117,
    )

    @staticmethod
    def _angle(mph: int) -> int:
        # Take the high of the two arcs that cover the distance to
        # the tank. sin(2θ) ≈ g · range / speed², with g · range
        # estimated from successful shots in the game's mph units.
        return round(90 - math.degrees(math.asin(min(1, 810 / mph**2))) / 2)

    def _reset(self) -> None:
        """Remember which round received our last FIRE."""
        self._fired = -1

    def move(self, obs: np.ndarray, step: int) -> int:
        """Use the cannon's one- and ten-degree adjustments."""
        a, b, c, d, hits, misses = self._digits.read(obs[-1])
        if (
            a < 2
            or min(b, c, d, hits, misses) < 0
            or hits + misses == self._fired
        ):
            return NOOP
        angle = 10 * c + d
        error = self._angle(10 * a + b) - angle
        if error == 0:
            if np.array_equal(obs[-1, :19], obs[-3, :19]):
                self._fired = hits + misses
                return FIRE
            return NOOP
        if error > 5 and angle <= 70:
            return UL
        if error < -5 and angle >= 30:
            return DL
        return UP if error > 0 else DOWN

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # The last hit ends the game before the display updates from 6 to 7.
        if terminated and reward > 0:
            *_, misses = self._digits.read(obs[-1])
            return f"hit_7_of_{7 + misses}" if misses >= 0 else "seven_hits"
        return super()._outcome(obs, reward, terminated)
