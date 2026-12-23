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

"""Solve the Safecracker Suite by picking up the cash first.

Start outside the precinct. Count blocks east (+) or west (-) from
there. Across the alley to its right, start a new count at zero.
Addresses come from driving both streets and jumping at each marked
window. We had previously seen the booklet map (see the example).
"""

from collections.abc import Iterator

import numpy as np

from envpool.atari._controller import (
    NOOP,
    UP,
    JoystickSequence,
    direction,
    with_fire,
)

_X = (np.arange(5, 84) + 0.5) * 160 / 84
_JUMP = 19


class PrivateEye(JoystickSequence):
    """Collect both pieces of evidence and book Le Fiend."""

    task = "PrivateEye-v5"

    def play(self) -> Iterator[int]:
        """Visit all ten windows and file both pieces of evidence."""
        self._block = self._seen = self._land = 0
        self._car = 36.0
        route = self._patrol()
        while True:
            self._locate()
            yield next(route, NOOP)

    def _locate(self) -> None:
        car = np.count_nonzero(self.obs[-1, 57:70, 5:] < 19, axis=0)
        if car.any():
            x = float(car @ _X / car.sum())
            n = round((self._car - x) / 128)
            # On a crossing, the pooled image can show two cars.
            dt = self.step - self._seen
            if abs(n * 128 + x - self._car) <= 5 * dt + 8:
                self._car, self._seen = x, self.step
                self._block += n

    def _gap(self, block: int, address: int) -> float:
        return (block - self._block) * 128 + address - self._car

    def _danger(self, dx: float) -> bool:
        ahead = (_X - self._car) * (1 if dx > 0 else -1)
        road = self.obs[-1, 70, 5:]
        if np.any(((road < 45) | (road > 159)) & (ahead > 13) & (ahead < 40)):
            return True

        then, now = self.obs[-3::2, 64:68, 5:].astype(int)
        blade = (now < 118) & (then - now >= 64) & (ahead < 64)
        # We won't always see the blade before it hits. Watch
        # for the thug's shirt dropping as he winds up.
        duck = (then[0] < 98) & (now[0] - then[0] >= 65) & (ahead < 51)
        return bool(np.any((blade | duck) & (ahead > 14)))

    def _drive(
        self,
        block: int,
        address: int = 80,
        coast: tuple[int, int] | None = None,
        escort: bool = False,
    ) -> Iterator[int]:
        while True:
            d = self._gap(block, address)
            hats = self.obs[:, 15:19, 73:79]
            if escort and not np.all(np.ptp(hats, axis=(1, 2)) >= 80):
                d = -np.inf  # His hat blinks. Search farther west.
            grounded = self.step >= self._land
            if grounded and abs(d) <= 5:
                return
            if coast and self._block == coast[0]:
                for _ in range(coast[1]):
                    yield NOOP
                coast = None
                continue
            stick = direction(d, 0)
            if grounded and self._danger(d):
                self._land = self.step + _JUMP
                stick = with_fire(stick)
            yield stick

    def _window(
        self, block: int, x: int, coast: tuple[int, int] | None = None
    ) -> Iterator[int]:
        # A running jump carries us about 28 pixels on the way up.
        dx = 1 if self._gap(block, x) >= 0 else -1
        stick = direction(dx, 0)
        yield from self._drive(block, x - 28 * dx, coast)
        self._land = self.step + _JUMP
        yield with_fire(stick)
        while self.step < self._land:
            yield stick

    def _on_road(self) -> bool:
        # The roadster lifts off this line when we turn
        # into an alley. Its width alone can vary as we drive.
        return bool(np.any(self.obs[-1, 67, 5:] < 19))

    def _alley(self, block: int, exit_block: int) -> Iterator[int]:
        yield from self._drive(block)
        while self._on_road():
            d = self._gap(block, 80)
            yield UP if abs(d) < 6 else direction(d, 0)
        while not self._on_road():
            yield NOOP
        self._block = exit_block

    def _patrol(self) -> Iterator[int]:
        yield from self._window(-2, 72)
        yield from self._alley(-3, 6)
        yield from self._window(9, 40)  # Stolen cash
        yield from self._alley(6, -3)

        yield from self._window(2, 136)
        yield from self._window(4, 24, coast=(3, 5))  # Wait out the flowerpots
        yield from self._window(6, 24)
        # Deliver the cash as we pass the bank (7).
        yield from self._window(8, 72)
        yield from self._window(10, 24)
        # Graze the east edge so we clear the lower window as we fall.
        yield from self._window(12, 88 + 7)
        yield from self._window(14, 136)  # Gun

        yield from self._alley(1, 0)
        yield from self._window(5, 24)  # Pass the gun store (4).
        # Head west to the park. Let the bird fly over us before we
        # jump the pothole. Make sure Le Fiend's still with us on
        # our way back to the alley.
        yield from self._drive(0, coast=(1, 16), escort=True)
        yield from self._alley(0, 1)
        yield from self._drive(0)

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
