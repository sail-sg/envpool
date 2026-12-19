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

"""Find the next flag in at most four digs from the top left.

Your address is printed on the chart at your current square. Append
the clue you just saw. Go to the square with that longer address.
For example, from home, seeing a 4 sends you to column five, row
three. If you get an up arrow there, go two squares north (4↑).
For a bomb (#), use the address where you dug, even though the
explosion has sent you home.

To make the chart we took pictures of what the game showed at each
square, then found the flag. Choose a dig that splits the remaining
flag locations into groups with different clues. Require the dig
itself to be one of those locations. Every square then appears
exactly once in the tree, so we can fit it on the board.
"""

from collections.abc import Iterator
from functools import cache
from itertools import repeat

import numpy as np

from envpool.atari._controller import (
    DR,
    FIRE,
    NOOP,
    JoystickSequence,
    move_wrapped_cursor,
)
from envpool.atari._vision import coverage

_ADDRESS = (
    "·   #↖↑ #↑  →←  4↑  #↗  →   72  8↑ "
    "1   #↖  2#  3↗  ↘↖# 54  ↘## ↘↖↗ 8 "
    "2   2→  #   #→  4   ↘#↗ 6#  7   ↘↑ "
    "3←  ↘#↖ 3   ↘5  ↘4  ↘3  ↘↖  7#  82 "
    "4↙# 4↙1 4↙  ↘#  ↘↖↙ ##  #↘  ↘#→ 83 "
    "55  ↘#↙ ↘6↑ ↘52 51  5   ↘#↘ 73  ↘ "
    "6   ↘7  ↘6  ↘#↓ 6## ↘3↓ ↘2  ↘1← ↘1 "
).split()
_ADDRESS[0] = ""  # Home
_SQUARE = {w: i for i, w in enumerate(_ADDRESS)}
# Opening guess. After finding a flag on 4 or 6, we often found
# the next one just south of home.
_SQUARE["4F"] = _SQUARE["6F"] = 9

# 8 × 8 photographs of the explorer, bomb, flag and clues, in that order.
_GLYPHS = "@#F12345678←↑→↓↖↗↘↙"
_PHOTOS = bytes.fromhex(
    "3c18ff1818244281 18183c7effff7e3c 007e7e7e40404040 "
    "000818280808083c 003c04040810203c 003c04043c04043c 002424243e040404 "
    "003c20203c04243c 3820203c24243c00 003c040810202020 003c24243c24243c "
    "102040ff40201000 1038549210101010 080402ff02040800 1010101092543810 "
    "f8c0a09088040201 1f03050911204080 804020110905031f 0102048890a0c0f8"
)


@cache
def _tiles() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Take the 5 × 3 pixels fully inside each square. Print our photos
    # at the observation's scale. Each source scanline is drawn twice.
    def axis(
        edge: np.ndarray, n: int, pitch: int, screen: int
    ) -> tuple[np.ndarray, np.ndarray]:
        samples = (edge[:, None] * 84 + screen - 1) // screen + np.arange(n)
        paint = coverage(edge[:, None] + pitch * np.arange(8), pitch, screen)
        return samples, np.take_along_axis(paint, samples[:, None], axis=2)

    i = np.arange(63)
    x, u = axis(12 + i % 9 * 16, 3, 1, 160)
    y, v = axis(26 + i // 9 * 24, 5, 2, 210)
    ink = np.unpackbits(np.frombuffer(_PHOTOS, np.uint8)).reshape(-1, 8, 8)
    darkness = v[:, None].swapaxes(2, 3) @ ink @ u[:, None]
    stamps = (192 - 59 * darkness).round().astype(np.int16)
    return y[:, :, None], x[:, None, :], stamps


class FlagCapture(JoystickSequence):
    """Read the chart as we walk. An unexpected clue sends us home."""

    task = "FlagCapture-v5"

    def move(self, obs: np.ndarray, step: int) -> int:
        """Read whatever mark is on the board."""
        y, x, stamps = _tiles()
        board = obs[-1, y, x]
        i = self._place = int(board.argmin()) // board[0].size
        errors = np.abs(stamps[i] - board[i]).max(axis=(1, 2))
        j = errors.argmin()
        self._mark = _GLYPHS[j] if errors[j] <= 1 else ""
        return super().move(obs, step)

    def _walk(self, dest: int) -> Iterator[int]:
        heading = NOOP
        while True:
            if self._mark == "@":
                if self._place == dest:
                    return
                heading = next(move_wrapped_cursor(self._place, dest, 9, 7))
            yield heading

    def play(self) -> Iterator[int]:
        """Keep the pace that paid off in timed games."""
        here, previous = 0, ""
        while True:
            yield from self._walk(here)
            yield FIRE
            if self._mark == "@":
                continue
            # The first exposure can superimpose the previous clue.
            quick = (previous, self._mark) in (("", "4"), ("F", "6"))
            if not quick:
                yield FIRE
                if self._mark == "@":
                    continue
            clue = self._mark or "#"  # The bomb blinks.
            dest = _SQUARE.get(_ADDRESS[here] + clue, 0)
            if not previous and clue == "4":
                # Time our last stride to the first tick of the seconds
                # digit and our tap to when we saw the 4. If the
                # stride is two frames late, the tap is two early.
                # The 14-frame cooldown still puts the dig on time.
                dig_at = self.step + 36
                clock = np.s_[-1, 2:8, 58:67]
                start = self.obs[clock].copy()
                for _ in range(8):
                    yield DR
                    if np.any(self.obs[clock] < start):
                        break
                last_stride = self.step + 25
                yield from self._walk(dest - 1)
                yield from repeat(NOOP, last_stride - self.step)
                yield from self._walk(dest)
                yield from repeat(NOOP, dig_at - self.step)
            elif here == 0 and clue == "6" and quick:
                # The clue came into focus at once. We can afford a
                # clear picture of the flag on the first tap.
                yield from self._walk(dest)
                yield from repeat(NOOP, 3)
            here, previous = dest, clue
