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

"""Solve the Safecracker Suite in Private Eye."""

from typing import NamedTuple

import numpy as np

from envpool.atari._controller import FIRE, NOOP, Atari, direction, with_fire


class _Window(NamedTuple):
    block: int
    x: int
    coast: bool = False


# See the Case 1 booklet map linked in examples/heuristic/atari.md.
# Number the blocks eastward from the precinct. Run out to the park
# barricade and get the gun on the way back, while that street is
# still safe. Thugs come out as soon as we verify it.
_ALLEYS = {1: 19, 25: 29, 19: 1}
_PATROL = (
    (
        1,
        15,
        (
            _Window(2, 136, coast=True),
            _Window(4, 24, coast=True),
            _Window(6, 24),
            _Window(8, 72),
        ),
    ),
    (-1, 1, (_Window(14, 136), _Window(12, 88), _Window(10, 24))),
    (1, 28, (_Window(24, 24, coast=True),)),  # Via gun store.
    (-1, 25, (_Window(28, 40, coast=True),)),  # Cash, then brick alley.
    (1, 7, (_Window(30, 72),)),  # Bank.
    (-1, 1, ()),
    (1, 19, ()),
    (-1, None, ()),  # Back to the precinct.
)
_X = (np.arange(5, 84) + 0.5) * 160 / 84


class PrivateEye(Atari):
    """Catch the whole gang and book Le Fiend with both pieces of evidence."""

    task = "PrivateEye-v5"

    def _reset(self) -> None:
        self._car = 36.0
        self._block = 0
        self._leg = 0
        self._middle = 0
        self._land_at = 0
        self._coast_until = 0

    def _launch(
        self, frames: np.ndarray, dx: int, calls: tuple[_Window, ...]
    ) -> int | None:
        """If we need to jump, return how long to ease off the gas."""
        x, n = self._car, self._block
        for block, window, coast in calls:
            # Can we reach into that window at the apex? Use a short
            # leap when we need two takeoffs on one stretch of road.
            ahead = dx * ((block - n) * 128 + window - x)
            if ahead % (32 * 128) <= (12 if coast else 36):
                return 10 if coast else 0

        # Thread the two volleys of flowerpots.
        if n == 3 and dx > 0 and 74 <= x < 89:
            return 5
        if n in (15, 28):  # Ignore barricades.
            return None

        gap = dx * (_X - x)
        road = frames[-1, 70]
        rat = road > 159
        pothole = road < 45
        # If we're chasing a rat, jump as it's about to turn back.
        corner = (_X >= 140) if dx > 0 else (_X <= 28)
        if np.any(
            (gap > 13)
            & (((rat | pothole) & (gap <= 39)) | (rat & corner & (gap <= 58)))
        ):
            return 0

        # On blocks with thugs, watch the curb just ahead of us.
        # The blade makes a new dark spot as it's thrown.
        if n in (6, 17, 27, 31):
            curb = frames[:, 64:68]
            flash = (curb[-1] < 118) & (curb[-1].astype(int) + 63 < curb[-3])
            if np.any(flash & (gap > 15) & (gap < 64)):
                return 0
        return None

    def move(self, obs: np.ndarray, step: int) -> int:
        """Count blocks as the roadster crosses the edge of the screen."""
        view = obs[:, :, 5:]
        car = np.count_nonzero(view[-1, 57:70] < 19, axis=0)
        if car.any():
            x = float(car @ _X / car.sum())
            self._block = (self._block + round((self._car - x) / 128)) % 32
            self._car = x

        dx, goal, calls = _PATROL[self._leg]
        # In the park, keep searching to the west until we have Le
        # Fiend in custody. If he escapes, his hat icon blinks.
        hats = obs[:, 15:19, 73:79]
        if goal == 19 and not np.all(np.ptp(hats, axis=(1, 2)) >= 80):
            dx, goal = -1, None
        if self._block == goal:
            if goal in _ALLEYS:
                # Check that the car has turned into the alley.
                self._middle = (
                    self._middle + 1 if abs(self._car - 80) < 4 else 0
                )
                if self._middle < 3:
                    return direction(dx, -1)
                self._middle = 0
                self._block = _ALLEYS[goal]
                self._leg += 1
            elif dx * (self._car - (70 if dx > 0 else 40)) >= 0:
                self._leg += 1
            dx, _, calls = _PATROL[self._leg]

        if step < self._coast_until:
            return NOOP
        key = direction(dx, 0)
        if (
            step >= self._land_at
            and (coast := self._launch(view, dx, calls)) is not None
        ):
            self._land_at = step + 18
            self._coast_until = step + coast
            return FIRE if coast else with_fire(key)
        return key

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # The arrest in the park pays the same as the booking. Look
        # for the Police sign lit up where the treetops used to be.
        if (
            terminated
            and reward == 25000
            and np.ptp(obs[-1, 15:19, 34:50]) >= 80
        ):
            return "case_closed"
        return super()._outcome(obs, reward, terminated)
