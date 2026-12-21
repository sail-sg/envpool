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

"""Run set plays at the check ball in Double Dunk."""

from collections.abc import Iterator

import numpy as np

from envpool.atari._controller import (
    DF,
    DL,
    DLF,
    FIRE,
    NOOP,
    UF,
    UL,
    UP,
    UR,
    Atari,
)


def _shoot(delay: int) -> tuple[int, ...]:
    # Jump. Release FIRE, then press it again on the way up.
    return (DF,) + (NOOP,) * delay + (FIRE,)


def _cut(strides: int) -> tuple[int, ...]:
    # Dribble around the defender on the right, then cut back into the lane.
    return (UR,) * strides + (UL,) * strides


_OPENING = _cut(9) + _shoot(4)
_CHASE = (UP,) * 8 + (UF,) + (UP,) * 15
_FAST_BREAK = (NOOP,) + (UP,) * 11 + _shoot(3)

# At the check ball, call the outside play or defend the lane.
_WAIT = (NOOP,) * 6
_INBOUND = _WAIT + (DF,) + _cut(11) + _shoot(1)
_CONTEST = _WAIT + (UF, DL, DLF)


class DoubleDunk(Atari):
    """Cut to the hoop as soon as we take possession."""

    task = "DoubleDunk-v5"

    def _reset(self) -> None:
        self._blank = 0
        self._defending = False
        self._play: Iterator[int] = iter(())

    def move(self, obs: np.ndarray, step: int) -> int:
        """Call a play when the green team's OFF or DEF sign flashes."""
        sign = obs[-1, 72:76, 18:33]
        blank = not sign.any()
        defense = sign[3, 5] >= 20  # Bottom stroke of the E in DEF.
        if not step:
            self._play = iter(_CHASE if defense else _OPENING)
        elif not blank and not (sign[:, 10:] > 20).any():
            # Defend even on a partial flash. Wait for a full one to inbound.
            if self._blank >= (1 if defense else 3):
                self._defending = bool(defense)
                self._play = iter(_CONTEST if defense else _INBOUND)
            elif self._defending and not defense:
                self._defending = False
                self._play = iter(_FAST_BREAK)
        self._blank = self._blank + 1 if blank else 0
        return next(self._play, DL if self._defending else NOOP)
