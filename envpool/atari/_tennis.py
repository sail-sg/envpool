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

"""Serve from the center mark and put the return out wide."""

from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    DF,
    DLF,
    DOWN,
    DR,
    LEFT,
    NOOP,
    RIGHT,
    ULF,
    UP,
    UR,
    JoystickSequence,
)


def _first_ball() -> Iterator[int]:
    # This rally has started by the time control passes to the player.
    # Get to the net, then back off four strides for the winning volley.
    yield DF
    yield from repeat(DOWN, 31)
    yield from repeat(UP, 4)
    yield from repeat(NOOP)


class Tennis(JoystickSequence):
    """Play a singles set from either end of the court."""

    task = "Tennis-v5"

    def _rally(
        self, near: bool, serve: bool, game: int, point: int
    ) -> Iterator[int]:
        net, approach = (UP, UR) if near else (DOWN, DR)
        if serve:
            # Serve left and step back toward center. They return to
            # our right. Take six strides to try for an angled return. Open the third game a stride wider.
            yield NOOP
            yield NOOP
            yield ULF if near else DLF
            yield approach
            yield NOOP if near else net
            yield from repeat(NOOP, 14)
            yield from repeat(RIGHT, 7 if (game, point) == (3, 1) else 6)
        elif point == 2 or (game, point) == (6, 4):
            # Take these serves early. Run toward the right-hand net
            # post, then plant both feet. The game swings automatically.
            yield NOOP
            yield net
            yield from repeat(approach, 9)
        else:
            # Return from deep in the right corner and cut across
            # the ball. Leave a stride early if we see the far server
            # start the swing.
            shoulders = self.obs[-2:, 8:14, 33:37]
            early = near and np.any(shoulders[0] != shoulders[1])
            yield from repeat(NOOP, 3 if early else 4)
            yield from repeat(DR if near else UR, 13)
            yield from repeat(LEFT)
        yield from repeat(NOOP)

    def play(self) -> Iterator[int]:
        """Read the scoreboard after each stroke to detect the next point."""
        game = point = 1
        serving = True
        rally = _first_ball()
        while True:
            for button in rally:
                yield button
                old, new = self.obs[-2:, 2:5]
                if np.any(new != old):
                    break

            # The players stand still after a point (about two seconds)
            # and then return to their baselines. Let them set up.
            yield from repeat(NOOP, 47)
            court = self.obs[-1]
            # We're orange, the brighter of the two. Blue stands
            # left of center to serve and to the right to receive.
            near = bool(court[64:67, 42:45].max() > 148)
            head = 10 if near else 64
            our_ball = bool(court[head : head + 3, 44:50].max() > 120)
            if our_ball == serving:
                point += 1
            else:
                serving = our_ball
                game += 1
                point = 1
            rally = self._rally(near, serving, game, point)
