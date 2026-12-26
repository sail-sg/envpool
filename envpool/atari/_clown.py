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

"""Break out of the starting tunnel in Mr. Do!"""

from collections.abc import Iterator

from envpool.atari._controller import (
    DOWN,
    FIRE,
    FOUR_WAY,
    LEFT,
    NOOP,
    UF,
    UP,
    JoystickSequence,
    with_fire,
)


class MrDo(JoystickSequence):
    """Dig to the left edge and shoot the monsters following us there."""

    task = "MrDo-v5"
    actions = (NOOP, FIRE, *FOUR_WAY, *map(with_fire, FOUR_WAY))

    def play(self) -> Iterator[int]:
        """Time each break from the spawn point using the hat and apples."""
        sweep = (DOWN,) * 4 + (LEFT,) * 6 + (UP,) * 6
        start = None
        first = True
        stationary = 0
        while True:
            frame = self.obs[-1]
            # A new field holds the clown at the bottom centre. Don't
            # restart the dig when he just crosses the same spot.
            if frame[63:69, 37:44].max() > 180:
                stationary += 1
                if stationary == 12:
                    start = None
            else:
                stationary = 0
            if start is None:
                # The white hat clears the bottom row before the feet.
                # In a four-frame observation we may already see the
                # next row by the time we regain control.
                hat = frame[58:64, 37:44]
                if hat.max() <= 180:
                    yield UF
                    continue
                high = hat[:-1].max() > 180
                phase = 0
                if high:
                    phase = 5 if first else 11
                # On later fields an apple hanging over the west exit
                # can drop on us. Change when we turn back up to dig.
                if not first and frame[59:62, 15:21].max() > 148:
                    phase += 4
                start = self.step - phase
                first = False
            # Fire on a separate five-count to get shots both along
            # the passage and into the vertical shafts.
            t = self.step - start
            move = sweep[(t + 6) % len(sweep)]
            yield move if t % 5 == 4 else with_fire(move)
