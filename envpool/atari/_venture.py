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


"""Raid Venture's chambers and steer clear of the roaming Hallmonsters."""

from collections.abc import Iterator

import numpy as np

from envpool.atari._controller import (
    DOWN,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    JoystickSequence,
    walk,
)


class Venture(JoystickSequence):
    """Clear the rooms in pairs, then go through the electric gates."""

    task = "Venture-v5"

    def _take(self, button: int) -> Iterator[int]:
        # Keep going until the hundreds or thousands digit changes.
        score = self.obs[-1, 3:7, 9:17].copy()
        while np.array_equal(self.obs[-1, 3:7, 9:17], score):
            yield button

    def _out(self, button: int) -> Iterator[int]:
        # Watch for a wall of the small-scale map. Pink on the first
        # floor and blue on the second, at different places on screen.
        while True:
            f = self.obs[-1]
            if (f[4, 59] == 95 and f[32, 36] >= 80) or f[13, 12] == 85:
                return
            yield button

    def _west_gate(self) -> Iterator[int]:
        # Cross the upper and lower moving gaps at different times.
        yield from walk("D14 R22 N1 U7 L3 U24 R22 N6 D26 R11")
        yield from walk("N12 L10 U27 L22 D26 L18")
        yield from self._out(LEFT)

    def play(self) -> Iterator[int]:
        """Use the score to turn back, then watch for the hall to reappear."""
        while self.obs[-1, 71, 35]:
            yield UP
        yield from walk("U11 L19 D2 LF1 U8 L39 D15")
        yield from self._take(LEFT)
        yield from walk("L5 R68 U7 R44")
        yield from self._out(RIGHT)
        yield from walk("U23 R16 D12 R19 U26 R47 DF2 N36 D48")
        yield from self._take(LEFT)
        yield from walk("L7 R79 U2 UF1 N18 U41 R25")
        yield from self._out(RIGHT)
        yield from walk("R13 U37 L28")
        if self.obs[-1, 12, 9] == 0:
            # A Hallmonster caught us. Approach from the restart square.
            yield from walk("R90 U66 L28 N1 D19 DLF1 N15 L7")
            yield from self._take(DOWN)
            yield from walk("D12")
        else:
            yield from walk("DF1 N20 D25 DF1 N15 L8")
            yield from self._take(DOWN)
            yield from walk("D15")
        yield from walk("U44")
        yield from self._out(RIGHT)
        # Enter the Wall Room from the right. Wait for the two gaps
        # to line up on the way in and again before crossing back.
        yield from walk("R16 U10 L83 D14 L22 N1 U7 R3 U24 L22 N6 D26")
        yield from self._take(LEFT)
        yield from walk("L4 N8 R11 U27 R22")
        yield from self._out(DOWN)
        while self.obs[-1, 4, 59] != 85:
            yield NOOP
        # With all three spares left the patrols are still coming
        # from the right. Approach the lower room from the other end.
        early = self.obs[-1, 4, 68] == 85
        patrol = False
        if early:
            yield from walk("N10 L50 U14 R21 D5 RF1 N28 R19 U17")
            yield from self._take(RIGHT)
            yield from walk("R1 D11 L18 N22")
            yield from self._out(LEFT)
            yield from walk("L17 U13 R56")
            # Let the monsters pass on the right before heading north.
            patrol = bool(self.obs[-1, 10:60, 76:].any())
            if patrol:
                yield from walk("N32")
            yield from walk("N33")
        else:
            yield from walk("N10 R80 U14 L21 D5 LF1 N60 L16 U17")
            yield from self._take(LEFT)
            yield from walk("L1 D12")
            yield from self._out(RIGHT)
            yield from walk("R22 U13 L60 N12")
        # Scoop up the crown at the end of the passage. Turn before
        # the score settles so the guards can't catch up to us.
        yield from walk("U65")
        yield from self._out(DOWN)
        # In the T-shaped room two guards share the same corridor.
        # Shoot both of them before turning the corner for the third.
        if patrol:
            yield from walk(
                "D6 R36 N2 U38 R13 U2 UF1 N55 UF1 N43 U24 R1 RF1 N30 R18"
            )
        else:
            yield from walk("D7 R36 N1" if early else "D6 R36")
            yield from walk("U34 R14 U2 UF1 N45 UF1 N42 U29 R2 RF1")
            yield from walk("N32 R17" if early else "N35 R17")
        yield from self._take(UP)
        yield from walk("U6" if patrol else "U7")
        yield from walk("D17 L20 D30 L14")
        yield from self._out(DOWN)
        yield from walk("D15" if patrol else "D13" if early else "D12")
        yield from walk("L15 U18 L23 U5")
        if early and not patrol:
            yield from walk("N25 L29 D15 L15")
        else:
            if patrol:
                yield from walk("N6")
            yield from walk("L32 D15 L12")
        yield from walk("D8 L18")
        yield from self._take(DOWN)
        if early and not patrol:
            yield from walk("D1 U34 R8 LF1 N10 LF1 N30 R20 U13")
        else:
            yield from walk("D6 U34 R8 LF1 N40 R16")
            yield from walk("U13" if patrol else "U14")
        yield from self._out(RIGHT)
        while self.obs[-1, 4, 59] != 95:
            yield NOOP
        # Same pink walls, faster guards. Watch the right-hand patrol
        # to time our shot across the lower passage this time.
        yield from walk("U25")
        edge = self.obs[-1, 40:65, 76:]
        low = bool(edge[10:13].any())
        high = bool(edge[:6].any())
        if high:
            yield from walk("L19 D7 L1 LF1 N36")
            leave = "U7 R1 RF1 R86"
        elif low:
            yield from walk("U1 L19 D5 L1 LF1 N18")
            leave = "U5 R7 RF1 N30 R80"
        else:
            yield from walk("U1 L19 D4 L1 LF1 N30")
            leave = "U4 R1 RF1 N30 R86" if early else "U4 R1 RF1 R86"
        yield from self._take(LEFT)
        yield from walk(leave)
        yield from self._out(RIGHT)
        # Cross the hall and enter the opposite chamber through its
        # narrow western door. Its guards can chase us to the corner.
        yield from walk(
            "R22 U17 R12 D9 R13 U25" if low else "R22 U18 R12 D10 R13 U25"
        )
        if not low and not high:
            # Fire before stepping into the guard's path.
            if early:
                yield from walk("R2 RF1 N32 R45 D1 DF1 N8 D47")
            else:
                yield from walk("R24 RF1 N36 R23 DF1 N38 D48")
            yield from self._take(LEFT)
            yield from walk("L8 R76 U2 UF1 N33 U39 R3 U2 R25")
            yield from self._out(RIGHT)
            if self.obs[-1, 71, 35] == 0:
                # Shoot the two guards in the eastern room. Race out
                # before the Hallmonster can get above the treasure.
                yield from walk("U28 L25 DF1 N20 D25 DF1 N13 L10")
                yield from walk("D27 UF1 U44 R36")
                yield from self._out(RIGHT)
                # A monster is guarding the Wall Room's eastern gate.
                # Take the western one, then time the electric gates.
                yield from walk("U10 L106")
                yield from self._west_gate()
                while self.obs[-1, 4, 59] != 85:
                    yield NOOP
        else:
            yield from walk("R47 DF2")
            yield from self._out(DOWN)
        # On later attempts, check the map again after each patrol.
        while True:
            if self.obs[-1, 4, 59] == 85:
                yield from walk(
                    "R80 U14 L21 D5 LF1 N60 L16 U17 L20 D12 R60 U13 L60 U65 D55"
                )
            else:
                while self.obs[-1, 71, 35]:
                    yield UP
                yield from walk("U58 L42")
                yield from self._west_gate()
                yield from walk("R70 U24 R20 D62")
