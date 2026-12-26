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

"""Traverse the pyramid, opening both locks before the treasure room."""

from collections.abc import Iterator
from itertools import count, repeat

import numpy as np

from envpool.atari._controller import (
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    JoystickSequence,
    walk,
)


class MontezumaRevenge(JoystickSequence):
    """Synchronize a tour of each floor with the skulls and moving gates."""

    task = "MontezumaRevenge-v5"
    supports_raw = True

    def _gate(self, outer: bool) -> bool:
        # Sample above the player's head in two adjacent frames.
        if self.raw:
            x = 16 if outer else 36
            return bool(
                self.obs[0, 56:68, x].any() or self._previous[0, 56:68, x].any()
            )
        x = 8 if outer else 19
        return bool(self.obs[-1, 22:27, x : x + 2].any())

    def _wait(self, outer: bool = False) -> Iterator[int]:
        # A crossing fits in one dark pulse. If already dark when
        # we arrive, wait for the next one to get its full width.
        while not self._gate(outer):
            yield NOOP
        while self._gate(outer):
            yield NOOP
        self._opened = self.step

    def _corridor(self, direction: int, *runs: int) -> Iterator[int]:
        # From the east we can only see the inner bars. Stop between
        # pairs of bars and wait for a full pulse before moving again.
        for steps in runs:
            yield from self._wait(direction == RIGHT)
            yield from repeat(direction, steps)

    def _bridge_visible(self) -> bool:
        if self.raw:
            return bool(
                self._previous[1, 92:100, 54].any()
                or self.obs[1, 92:100, 54].any()
            )
        return bool(self.obs[-1, 38, 28])

    def _bridge(self, delay: int) -> Iterator[int]:
        # Time the approach from the disappearance, so the bridge is
        # solid under our feet. The pooled edge can lag a gate by a tick.
        while self._bridge_visible():
            yield NOOP
        phase = (self.step - self._opened) * self.skip // 4 % 32
        yield from repeat(NOOP, delay - int(phase == 1))

    def _skull(
        self,
        top: int = 165,
        bottom: int = 182,
        left: int = 47,
        right: int = 115,
    ) -> float:
        # Center of the rolling white skull, in native pixels. It
        # disappears on contact and stays gone after a respawn.
        if self.raw:
            x: np.ndarray = (
                np.where(self.obs[0, top:bottom, left:right] == 236)[1] + left
            )
        else:
            x0, x1 = round(left * 84 / 160), round(right * 84 / 160)
            patch = self.obs[
                -1, round(top * 84 / 210) : round(bottom * 84 / 210), x0:x1
            ]
            x = (np.where(patch > 155)[1] + x0) * (160 / 84)
        return float(x.mean()) if x.size else 0.0

    def _key(self, floor: int) -> Iterator[int]:
        # Climb down on the right. On floors 1 and 2 approach as
        # the skull heads right through x=70. Later it's twice as
        # fast again. It moves left as we reach the foot of the ladder.
        if floor == 1:
            yield from walk("D13 R10 RF1 R4 RF1 R6 D10")
        else:
            if floor == 2:
                yield from repeat(NOOP, 5)
            yield from walk("RF1 R11 RF1 R6 D10")
        if floor >= 3:
            # The skull doubles back near x=60. We start at x=135,
            # then close at eight pixels per tick. Leave two ticks
            # to get airborne before meeting it on the return leg.
            run = max(6, round((self._skull() - 2) / 8))
            yield from walk(f"L{run} LF1 L{27 - run}")
            if self._spares():
                yield from walk("U10 L2 RF1 R22")
                return
        else:
            if self._skull() > 70.5:
                while self._skull() >= 61:
                    yield NOOP
            while 0 < self._skull() < 69.8:
                yield NOOP
            yield from walk("L10 LF1 L17" if floor == 1 else "L8 LF1 L19")
        # With a spare life, return to the center by dropping off the
        # ledge with the key. Otherwise take the long way via the rope.
        yield from walk("U13 L2 F6")
        if self._spares():
            yield from repeat(RIGHT, 22)
            return
        yield from walk("R2 D10")
        yield from walk("R14 RF1 R14" if floor == 2 else "R10 RF1 R18")
        yield from walk("U10 L2 LF1 L3 LF1 L8 U12")

    def _spares(self) -> int:
        # Count lit pixels in the row of spare hats above the inventory.
        icons = self.obs[0, 17, 52:108] if self.raw else self.obs[-1, 7, 28:57]
        return int(np.count_nonzero(icons))

    def _open(self, floor: int) -> Iterator[int]:
        # If we take a hit, wait for the respawn on the center platform.
        # Keep the key if it's already in the inventory.
        while True:
            for cmd in self._key(floor):
                # The key itself can earn an extra life before the fall.
                lives = self._spares()
                yield cmd
                if self._spares() < lives:
                    break
            else:
                break
            while not (
                (self.obs[0, 75:87, 74:86] == 200).any()
                if self.raw
                else (self.obs[-1, 30:35, 39:45] > 86).any()
            ):
                yield NOOP
            yield NOOP
            key = (
                self.obs[0, 30:44, 56:64]
                if self.raw
                else self.obs[-1, 12:17, 29:33]
            )
            if key.any():
                break
            if floor == 1:
                yield FIRE
        yield from walk("R2 RF1")
        if floor == 1:
            yield from walk("R36 D31 L16 F1 R41 N10")
        elif floor == 2:
            yield from walk("R50 F7 L14 D31 R19 N2")
        else:
            yield from walk("R19 RF1 R7")
            # Take off near x=40 for the second snake. In pooled gray
            # the two snakes are part of the same group of bright pixels.
            if self.raw:
                x = np.where(self.obs[0, 72:90] == 200)[1]
                short = x.size and x.min() + x.max() < 80
            else:
                x = np.where(self.obs[-1, 28:36, 8:34] > 88)[1] + 8
                short = x.size and x.mean() < 20.5
            yield from walk("R1 RF1 R8" if short else "RF1 R9")
            yield from walk("D30 R1 RF1 R18 N2")

        # Beyond the eastern gates is a key, or a jewel on floor two.
        # Turn back for the ladder once the bars go dark again.
        yield from self._corridor(RIGHT, 5, 19, 6)
        yield from repeat(FIRE, 7)
        yield from self._wait(True)

    def _first_floor(self) -> Iterator[int]:
        # Let the spider approach the sword. Jump between ropes for
        # the third key and keep jumping for three jewels in the dark.
        yield from walk("L13 D28 N15 R27")
        yield from walk("RF1 R6 U6 RF1 R6 D6 LF1 D16 R2 D12")
        yield from walk("R20 " + "RF1 R6 " * 6)
        yield from walk("L43")
        yield from self._bridge(9)
        yield from walk("L21 LF1 L25 LF1 L6 R3 U29 L24")
        yield from self._corridor(LEFT, 7, 6, 7, 20)
        yield from walk("LF1 L10 D33 L15 N7")
        # Cross for two more jewels, then take the amulet on the return.
        yield from walk("R39")
        yield from self._bridge(6)
        yield from walk("R13 RF1 R9 RF1 R8 F7 L5")
        yield from self._bridge(9)
        yield from walk("L19 LF1 L44 F7")
        yield from walk("N11 L6 N4 L13 LF1 L10 LF1")

    def _second_floor(self) -> Iterator[int]:
        # Jump for the high key. Pause on the ladder to line up the
        # spider jump on the way to the last key.
        yield from walk("L12 D28 R6 RF1 R21 RF1 R13 U12 R2 F7")
        yield from walk("L2 D20 R3 D6 N12 D5 L7 LF1 L45 F7")
        yield from walk("R15 U29 L6 LF1 L18")
        yield from self._corridor(LEFT, 7, 7, 6, 30)
        yield from walk("D32 N7 L25")
        while self._bridge_visible():
            yield NOOP
        yield from walk("N7")
        yield from walk(
            "L3 LF1" if self._skull(77, 95, 33, 126) > 75 else "L11 LF1"
        )

    def _lower_floors(self) -> Iterator[int]:
        yield from walk("L13 D28 L31")
        yield from self._corridor(LEFT, 7, 6, 13)
        # The two bouncing skulls move together. Duck under them
        # both ways, saving the sword for the spider below.
        yield from walk("N6 L42")
        yield from self._bridge(4)
        yield from walk("LF1 L25 LF1 L5 R24 RF1 R12")
        yield from walk("N9 R19 D30 R24")
        # Jump for the last key just before the bridge disappears.
        # Start back as soon as we land.
        yield from self._bridge(4)
        yield from walk("RF1 R25 RF1 R5 L24 LF1 L54")
        # Clear the skull on the last bridge. Jump again as it disappears.
        if self._skull(74, 94, 33, 127) > 60:
            yield from self._bridge(6)
            yield from walk("L17 LF1 L5 LF1")
        else:
            yield from self._bridge(3)
            yield from walk("L2 LF1 L18 LF1")

    def _in_treasure_room(self) -> bool:
        return bool(
            np.count_nonzero(self.obs[2, 70, 16:144:12]) >= 9
            if self.raw
            else np.count_nonzero(self.obs[-1, 28, 8:76:6]) >= 10
        )

    def _treasure(self) -> Iterator[int]:
        # A diagonal jump covers about 20 pixels. When heading away
        # from the center, walk up to a nearby jewel to avoid landing
        # too far out for the next one. Check the feet before takeoff.
        near, center = (5, 77) if self.raw else (7, 80)
        previous = None
        scale = 1 if self.raw else 84 / 160
        # The floor drops just after 620 frames. Release the stick while
        # falling so we land on the next ladder without starting a move.
        for _ in range(157 * (4 // self.skip)):
            if not self._in_treasure_room():
                return
            if self.raw:
                gems = np.where(
                    np.minimum(
                        self._previous[2, 54:66].min(0),
                        self.obs[2, 54:66].min(0),
                    )
                    < 20
                )[0]
                player = np.where(self.obs[0, 70:91] == 200)[1]
            else:
                gems = np.where(self.obs[-1, 22:26].max(0) > 65)[0]
                player = np.where(self.obs[-1, 29:37] > 75)[1]
            grounded = (
                (self.obs[0, 88] == 200).any()
                if self.raw
                else (self.obs[-1, 36] > 75).any()
            )
            if not grounded or not gems.size or not player.size:
                yield NOOP
                continue
            x = (player.min() + player.max()) / 2 if self.raw else player.mean()
            goal = gems.mean()
            dx = (goal - x) / scale
            offset = x - center * scale
            edge = 20 if not self.raw and abs(offset) > 32 * scale else 18
            # Near the limit of a vertical jump, a pooled image can
            # put the same jewel just out of reach. Step closer next time.
            missed = not self.raw and goal == previous and abs(dx) > 5
            previous = None
            if abs(dx) <= near and not missed:
                previous = goal
                yield FIRE
            elif (
                missed
                or dx < -23
                or dx > 22
                or (offset * dx > 0 and abs(dx) < edge)
            ):
                yield RIGHT if dx > 0 else LEFT
            else:
                yield RF if dx > 0 else LF

        while self._in_treasure_room():
            yield NOOP

    def _tour(self, floor: int) -> Iterator[int]:
        yield from self._open(floor)
        if floor == 1:
            yield from self._first_floor()
        elif floor == 2:
            yield from self._second_floor()
        else:
            yield from self._lower_floors()
        while not self._in_treasure_room():
            yield LEFT

    def play(self) -> Iterator[int]:
        """Use four-frame ticks in the corridors. Take every shot at jewels."""
        # Start the first jump even if the opening omitted FIRE.
        yield from repeat(FIRE, 4 // self.skip)
        for floor in count(1):
            for cmd in self._tour(floor):
                if self.raw:
                    # The gates and the jewels flicker at half the frame rate.
                    yield from repeat(cmd, 3)
                    self._previous = self.obs.copy()
                yield cmd
            for cmd in self._treasure():
                if self.raw:
                    self._previous = self.obs.copy()
                yield cmd
            # Resume the tour on the original four-frame cadence.
            while self.raw and self.step % 4:
                yield NOOP
