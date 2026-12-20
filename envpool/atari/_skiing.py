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
from functools import cache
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


_CY, _CX, _DIGITS = print_glyphs(
    ACTIVISION_DIGITS, np.array([66, 74, 83, 90]), np.array([6, 6, 16, 16])
)
_DISPLAY = 236 * (1 - _DIGITS)


def _hud(pic: np.ndarray) -> np.ndarray:
    # Two counter digits and the two decimal places of the clock.
    error = ((_DISPLAY - pic[_CY, _CX][:, None]) ** 2).sum((2, 3))
    return np.asarray(error.argmin(1))


def _skier(pic: np.ndarray) -> int:
    error = ((_PHOTOS - pic[_Y, _X]) ** 2).sum(axis=(1, 2))
    return int(_TRACK[error.argmin()])


_FEET = np.arange(48, 173)


@cache
def _posts(left: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Match the last four scanlines of both flagpoles and some
    # empty snow below them. Even in a max-pooled image the bottom
    # of a dark pole gives its *latest* position as it rises.
    y, x, ink = print_glyphs(
        bytes.fromhex("1010101000000000"),
        np.repeat([left - 2, left + 30], len(_FEET)),
        np.tile(_FEET - 3, 2),
    )
    return y, x, 236 - 151 * ink[:, 0]


def _height(pic: np.ndarray, left: int) -> int:
    y, x, posts = _posts(left)
    errors = ((posts - pic[y, x]) ** 2).reshape(2, len(_FEET), -1)
    return int(_FEET[errors.sum(axis=(0, 2)).argmin()]) - 13


def _lean(right: bool, steps: int, hold: bool, trim: int = 0) -> Iterator[int]:
    """Carve from the right upright stance and return to it."""
    press, release = (RIGHT, LEFT) if right else (LEFT, RIGHT)
    # Cross both upright stances when we need the one-frame delay.
    if right and hold:
        yield from (LEFT, NOOP)
    if hold or not right:
        yield press
        yield press if hold else NOOP
    yield press
    yield from repeat(NOOP, steps - 1)
    yield release
    for _ in range(trim):
        yield from repeat(NOOP, 3)
        yield from (press, NOOP, release)
    if not right:
        yield from (NOOP, RIGHT)


def _traverse(x: int, limit: int, right: bool) -> tuple[int, Iterator[int]]:
    """Reach a post with as little downhill speed loss as possible.

    On film, a pole rises 9 rows in 8 frames at full speed. Compare
    its rise over the same time with a shallow turn in the middle.
    For an n-frame turn it falls short by min(2n-1, n+15) eighths of
    a row. The skis move a quarter pixel sideways per lost eighth
    after the first 34 (right, n ≥ 20) or 4 (left).

    Tapping twice puts 8 frames between stance changes. Holding the
    stick gives 9. Release on the same beat to shorten a carve by a
    single frame, even though each action lasts four frames.
    """
    distance = 4 * limit - x if right else x - (4 * limit + 3)
    if distance <= 0:
        return 0, iter(())
    overhead = 34 if right else 4
    choices = []
    # When traversing left we can trim the distance to the nearest
    # quarter pixel with short strokes. Each costs 15 eighths. Stay
    # facing left between strokes to pay the overhead only once.
    for trim in range(1 if right else 4):
        needed = distance + overhead - 15 * trim
        frames = max((needed + 2) // 2, needed - 15)
        for hold in (False, True):
            steps = max(2, (frames + hold + 3) // 4)
            span = 4 * steps - hold
            loss = min(2 * span - 1, span + 15) + 15 * trim
            choices.append((loss, trim, hold, steps))
    loss, trim, hold, steps = min(choices)
    dx = loss - overhead
    return (dx if right else -dx), _lean(right, steps, hold, trim)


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
        if terminated and tuple(_hud(obs[-1])[:2]) == (10, 0):  # space, zero
            return "all_gates"
        return super()._outcome(obs, reward, terminated)

    def play(self) -> Iterator[int]:
        """Make the first turn while accelerating, then follow the pace notes."""
        at = _height(self.obs[-1], 45)
        # Read the clock on the first observation, before two frames
        # can overlap. It shows the time one frame before this picture.
        _, _, tens, ones = _hud(self.obs[-1])
        cs = int(10 * tens + ones)
        early = at >= 152 and cs <= 30
        rolling = at < 138
        if early:
            # Roll at frames 16–19. By the time we're upright again
            # we're as far downhill as if we'd coasted straight.
            frame = 1 + round(cs * 3 / 5)
            yield from repeat(NOOP, (19 - frame) // 4)
        else:
            # Past that window, tap at the flag. If someone hands us
            # the sticks well down the hill, wait for cruising speed
            # and take a shorter stroke.
            while _height(self.obs[-1], 45) > (107 if rolling else 150):
                yield NOOP
        origin, when = 157 - _height(self.obs[-1], 45), self.step
        hold = early or rolling
        yield from _lean(False, 3 if rolling else 4, hold)
        # On exit we can see the column. The first pixel gained in a
        # test traverse gave its fraction for each of these two strokes.
        fraction = 3 if hold else 0

        last = 73
        for gate, left, height, limit in _LINE:
            distance = 157 + (gate - 1) * 104 - height
            # Don't mistake an earlier gate for this one. Allow a
            # margin of 25 rows for detecting the flags.
            earliest = when + (distance - origin - 25) * 8 // (9 * self.skip)
            yield from repeat(NOOP, earliest - self.step)
            while abs(_height(self.obs[-1], left) - height) > 5:
                yield NOOP
            origin, when = distance, self.step

            right = limit > last
            x = 4 * _skier(self.obs[-1]) + fraction
            dx, strokes = _traverse(x, limit, right)
            yield from strokes
            fraction = (x + dx) % 4
            last = limit
        yield from repeat(NOOP)
