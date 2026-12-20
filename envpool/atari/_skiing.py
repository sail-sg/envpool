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

"""Take the shortest line through the posts on the first slalom course."""

from collections.abc import Iterator
from itertools import repeat

import numpy as np

from envpool.atari._controller import LEFT, NOOP, RIGHT, JoystickSequence
from envpool.atari._vision import ACTIVISION_DIGITS, print_glyphs, read_display

# Pace notes from watching a straight run. Upright, you can clear a gate
# anywhere from 1 to 28 pixels right of its left flag. Draw a straight
# line downhill, sliding it sideways only as far as each gate requires.
# It touches the poles at gates 1, 3, 10, 14, 17 and 20.
#
# After the opening turn, read each note as
# "when these flags rise to this height, turn toward this x limit."
# For example, start the final traverse while gate 18 is still ahead.
# Start too early and you'll hit its right post. Too late and you can't
# reach the finish.
_LINE = (  # landmark gate, left flag x, height on screen, target
    (2, 75, 123, 84),
    (8, 59, 85, 58),
    (12, 42, 73, 62),
    (16, 39, 127, 57),
    (18, 44, 91, 107),
)

_TRACK = np.arange(20, 141)
_Y, _X, _HAT = print_glyphs(
    bytes.fromhex("18183c7cfebabafa"), _TRACK, np.full_like(_TRACK, 41)
)
_PHOTOS = 236 - 108 * _HAT[:, 0]


_CY, _CX, _COUNTER = print_glyphs(
    ACTIVISION_DIGITS, np.array([66, 74]), np.array([6, 6])
)
_DISPLAY = 236 * (1 - _COUNTER)


def _skier(pic: np.ndarray) -> int:
    error = ((_PHOTOS - pic[_Y, _X]) ** 2).sum(axis=(1, 2))
    return int(_TRACK[error.argmin()])


def _flags(pic: np.ndarray, left: int, height: int) -> bool:
    # Look for two dark pennants 32 pixels apart on the same row.
    center = (height + 3) * 84 // 210
    strip = pic[center - 1 : center + 2]
    x = (left - 1) * 84 // 160
    y = (left + 31) * 84 // 160
    return bool(
        np.any(
            (strip[:, x - 1 : x + 2].min(1) < 145)
            & (strip[:, y - 1 : y + 2].min(1) < 145)
        )
    )


def _traverse(x: int, limit: int, right: bool) -> tuple[int, list[int]]:
    """Reach a post with as little downhill speed loss as possible.

    On film, a pole rises 9 rows in 8 frames at full speed. Compare
    its rise over the same time with a shallow turn in the middle.
    For an n-frame turn it falls short by min(2n-1, n+15) eighths of
    a row. The skis move a quarter pixel sideways per lost eighth
    after the first 34 (right, n ≥ 20) or 4 (left).
    """
    distance = 4 * limit - x if right else x - (4 * limit + 3)
    if distance <= 0:
        return 0, []
    overhead = 34 if right else 4
    choices = []
    # When traversing left we can trim the distance to the nearest
    # quarter pixel with short strokes. Each costs 15 eighths. Stay
    # facing left between strokes to pay the overhead only once.
    for short in range(1 if right else 4):
        needed = distance + overhead - 15 * short
        frames = max(8, (needed + 2) // 2, needed - 15)
        steps = (frames + 3) // 4
        loss = min(8 * steps - 1, 4 * steps + 15) + 15 * short
        choices.append((loss, short, steps))
    loss, short, steps = min(choices)
    dx = loss - overhead
    return (dx if right else -dx), [2] * short + [steps]


class Skiing(JoystickSequence):
    """Watch the flags and set a shallow edge for each traverse."""

    task = "Skiing-v5"
    actions = (NOOP, RIGHT, LEFT)

    @staticmethod
    def read_result(frame: np.ndarray) -> tuple[int, int]:
        """Read (gates left, centiseconds) from a native RGB render.

        At game over this gives the miss count and time including penalties.
        In a max-pooled observation two clock readings can overlap.
        """
        ink = frame[:, :, 0] == 0
        gates = read_display(ink, 6, 66, 74)
        time = read_display(ink, 16, 50, 58, 67, 74, 83, 90)
        return int(gates), 6000 * int(time[:2]) + int(time[2:])

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if terminated:
            digits = obs[-1, _CY, _CX]
            error = ((_DISPLAY - digits[:, None]) ** 2).sum((2, 3))
            if tuple(error.argmin(1)) == (10, 0):  # space, zero
                return "all_gates"
        return super()._outcome(obs, reward, terminated)

    def play(self) -> Iterator[int]:
        """Make the first turn while accelerating, then follow the pace notes."""
        # Watch the foot of the first pole cross two rows. Counting
        # steps between them measures how we entered the turn. On exit
        # each step leaves us a quarter pixel closer to the right post.
        while self.obs[-1, 67, 24] < 204:
            yield NOOP
        origin, when = 3, self.step
        fraction = 0
        for tap in (LEFT, NOOP, LEFT):
            fraction += int(self.obs[-1, 65, 24] < 173)
            yield tap
        yield from repeat(NOOP, 3)
        if fraction == 2:
            # Extend by 3/4 pixel to line up for the next left post.
            yield NOOP
            fraction = 3
        yield from (RIGHT, NOOP, RIGHT)

        last = 73
        for gate, left, height, limit in _LINE:
            distance = 157 + (gate - 1) * 104 - height
            # Don't mistake an earlier gate for this one. Allow a
            # margin of 25 rows for detecting the flags.
            earliest = when + (distance - origin - 25) * 8 // (9 * self.skip)
            yield from repeat(NOOP, earliest - self.step)
            while not _flags(self.obs[-1], left, height):
                yield NOOP
            origin, when = distance, self.step

            right = limit > last
            x = 4 * _skier(self.obs[-1]) + fraction
            dx, strokes = _traverse(x, limit, right)
            if strokes:
                if not right:
                    yield from (LEFT, NOOP)
                for i, duration in enumerate(strokes):
                    if i:
                        yield from repeat(NOOP, 3)
                    yield RIGHT if right else LEFT
                    yield from repeat(NOOP, duration - 1)
                    yield LEFT if right else RIGHT
                if not right:
                    yield from (NOOP, RIGHT)
                fraction = (x + dx) % 4
            last = limit
        yield from repeat(NOOP)
