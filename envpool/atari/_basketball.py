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

"""Run set plays in Double Dunk."""

import numpy as np

from envpool.atari._controller import (
    DF,
    DL,
    DLF,
    FIRE,
    NOOP,
    RIGHT,
    UF,
    UL,
    UP,
    UR,
    Atari,
)


def _shoot(delay: int) -> tuple[int, ...]:
    # Jump. Release FIRE, then press it again on the way up.
    return (DF,) + (NOOP,) * delay + (FIRE, NOOP)


def _cut(strides: int) -> tuple[int, ...]:
    # Dribble around the defender on the right, then cut back into the lane.
    return (UR,) * strides + (UL,) * strides


# Hold the last input of each play until we see the cue for the next.
_OPENING = _cut(9) + _shoot(4)
_CHASE = (UP,) * 8 + (UF,) + (UP,) * 15 + (NOOP,)
# Stay under the rim and contest putbacks until we secure the rebound.
_TIP = (UP,) * 18 + (UF,)
# Dribble back beyond the arc before turning to shoot.
_REBOUND = (NOOP,) + (DL,) * 15 + (RIGHT,) * 6 + _shoot(2)
_FAST_BREAK = (NOOP,) + (UP,) * 11 + _shoot(3)

# At the check ball, call the outside play or defend the lane.
_WAIT = (NOOP,) * 6
_INBOUND = _WAIT + (DF,) + _cut(11) + _shoot(1)
_CONTEST = _WAIT + (UF, DL, DLF, DL)


class DoubleDunk(Atari):
    """Cut to the hoop as soon as we take possession."""

    task = "DoubleDunk-v5"

    def _reset(self) -> None:
        self._blank = 0
        self._play: tuple[int, ...] = (NOOP,)
        self._called = 0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Call a play when possession changes or the ball needs clearing."""
        board = obs[-1, 72:76]
        sign = board[:, 18:33]
        defense = sign[3, 5] >= 20  # Bottom stroke of the E in DEF.
        # Look for "CLEAR THE BALL!" while we're waiting for the rebound.
        clear = self._play in (_TIP, _REBOUND) and board[:, 38:46].any()
        blank = not (clear or sign.any())
        call: tuple[int, ...] = ()
        if step == 0:
            call = _CHASE if defense else _OPENING
        elif clear:
            if self._play is _TIP:
                call = _REBOUND
        elif not blank:
            if self._blank >= (1 if defense else 3):
                call = _CONTEST if defense else _INBOUND
            elif self._play is _CONTEST and not defense:
                call = _FAST_BREAK
            elif defense and self._play not in (_CHASE, _CONTEST, _TIP):
                call = _TIP
        self._blank = self._blank + 1 if blank else 0
        if call:
            self._play, self._called = call, step
        i = step - self._called
        # Once we're in reach, contest the shot as the ball rises above
        # the paint. If it's already higher up, stay on the ground.
        if (
            self._play is _CHASE
            and i >= 17
            and obs[-1, 28, 40:44].any()
            and not obs[:, 21:28, 40:44].any()
        ):
            self._play, self._called = _TIP, step + 1
            return DF
        return self._play[min(i, len(self._play) - 1)]
