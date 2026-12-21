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


"""Play the spelling games by reading the letters on the screen."""

from collections.abc import Iterator
from itertools import repeat
from string import ascii_uppercase

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    JoystickSequence,
)
from envpool.atari._vision import phase_detector, window_reduce


def _tiles(
    obs: np.ndarray, top: int, bottom: int, cols: np.ndarray
) -> np.ndarray:
    """Cut out the places where the letters appear."""
    return obs[-1, top:bottom][:, cols].swapaxes(0, 1)


# A guess order and mutually exclusive groups in Hangman Game 1, by word
# length. E.g. a six-letter word can have at most one of I, O and U.
_GROUPS = {
    4: (
        "AETLHOPMWINJFRSBGVDKCYU",
        (
            "AJO BDFMVW BGHP BIJOY BMR CGSVW CJLR DFPVW "
            "DTV EFJ EG FNR FO GNV GO HN KRS LS"
        ),
    ),
    5: ("AEHBRTOIDVSGCYLMNPKFWU", "HY CGSY KOP SW MT BDFHMV DIS BDE IOV AV EK"),
    6: ("ATBERILSPCOFYUWMNVGDH", "CFT IOU CDMV GRS"),
}
_DASH_X = np.array([4, 17, 29, 42, 55, 67])[:, None] + np.arange(10)


class Hangman(JoystickSequence):
    """Cross off letters as the blanks fill in."""

    task = "Hangman-v5"

    @staticmethod
    def revealed(obs: np.ndarray) -> np.ndarray:
        """See which of the underlined spaces already contain a letter."""
        ink = _tiles(obs, 53, 75, _DASH_X) > 100
        underlined = ink[:, -2, 4]
        return np.any(ink[underlined, :16], axis=(1, 2))

    def _selector(self) -> bytes:
        return self.obs[-1, 27:43, 57:67].tobytes()

    def _dial(self, clicks: int) -> Iterator[int]:
        for _ in range(abs(clicks)):
            before = self._selector()
            while self._selector() == before:
                yield UP if clicks > 0 else DOWN
            yield NOOP  # Let the old letter clear from the pooled image.

    def play(self) -> Iterator[int]:
        """Use the ink above the dashes to tell if a guess worked."""
        yield FIRE  # Submit A, which may already have been guessed at reset.
        # Three- and four-letter words use the same groups.
        length = max(4, self.revealed(self.obs).size)
        order, groups = _GROUPS[length]
        excluded: set[str] = set()
        used: set[str] = set()
        current = "A"
        ink = 0
        for letter in order:
            if letter in excluded:
                continue
            if letter != current:
                # Already guessed letters disappear from the dial.
                dial = "".join(
                    c
                    for c in ascii_uppercase + " "
                    if c == current or c not in used
                )
                n = len(dial)
                forward = (dial.index(letter) - dial.index(current)) % n
                yield from self._dial(
                    forward if 2 * forward <= n else forward - n
                )
                yield FIRE
                yield NOOP
            after = int(self.revealed(self.obs).sum())
            if after > ink:
                for group in groups.split():
                    if letter in group:
                        excluded.update(group)
                ink = after
            used.add(letter)
            current = letter
        yield from repeat(NOOP)


# Lit pixels in the top five scanlines and in the whole glyph. These
# are the 16 letters in Word Zapper's English words.
_FONT = {
    (30, 74): "A",
    (27, 60): "C",
    (30, 72): "D",  # Or O if the top left corner is rounded.
    (27, 72): "E",
    (27, 55): "F",
    (20, 64): "H",
    (22, 50): "I",
    (10, 44): "L",
    (34, 76): "M",
    (29, 76): "N",
    (31, 66): "P",
    (31, 78): "R",
    (27, 76): "S",
    (28, 44): "T",
    (20, 62): "U",
}
_scroll = phase_detector((np.arange(84) + 0.5) / 0.525, 16)
_ALPHABET = ascii_uppercase + " "  # The final slot is the Freebie.
_TILE_X = np.array([18, 26, 35, 43, 51, 60])[:, None] + np.arange(6)


def _read(tile: np.ndarray) -> str:
    unit = 179 * (0.525 * 0.4)  # Area resizing preserves the total light.
    key = round(float(tile[:2].sum()) / unit), round(float(tile.sum()) / unit)
    letter = _FONT.get(key, "?")
    return "O" if letter == "D" and tile[0, 0] < tile[1, 0] else letter


class WordZapper(JoystickSequence):
    """Read the word before it vanishes and chase its letters."""

    task = "WordZapper-v5"

    @staticmethod
    def card(obs: np.ndarray) -> np.ndarray:
        """Photograph the six letter tiles at the bottom of the screen."""
        return _tiles(obs, 68, 74, _TILE_X)

    @staticmethod
    def spelling(card: np.ndarray) -> str:
        """Read the word in a photo of the card."""
        return "".join(_read(t) if t.any() else " " for t in card).rstrip()

    def play(self) -> Iterator[int]:
        """End each word by shooting the Freebie that follows Z."""
        self._prev = NOOP
        length = 0
        while True:
            # Each new word fills one of the blanks left by the last.
            while not self.card(self.obs)[length].any():
                yield NOOP
            yield NOOP  # Let the flashed word fill both pooled frames.
            card = self.card(self.obs)
            word = self.spelling(card)
            if not word.isalpha():
                continue
            length = len(word)
            letters = word + " "
            self._a = 40.0  # A starts here in the scrolling alphabet.
            while np.array_equal(card[0], self.card(self.obs)[0]):
                yield NOOP
            for i, letter in enumerate(letters):
                ready = 0
                # Watch the question mark turn back into the same letter
                # (or back into a blank when we hit the Freebie). On the
                # final word there's no blank and the game ends on the hit.
                while i == 6 or not np.array_equal(
                    card[i], self.card(self.obs)[i]
                ):
                    # A zap stops the scroll for half a second. The ship
                    # can still move, so line up the next shot.
                    wait = 4 * max(0, ready - self.step)
                    target = letters[i + 1] if wait and i < length else letter
                    self._prev = self._aim(_ALPHABET.index(target), wait)
                    if self._prev == FIRE:
                        ready = self.step + 8
                    yield self._prev

    def _aim(self, letter: int, wait: int) -> int:
        f = self.obs[-1]
        # Follow the bright columns as the alphabet scrolls left.
        phase = _scroll(np.flatnonzero(f[12:18].max(0) > 90))
        self._a += (phase - self._a + 8) % 16 - 8
        lap = 27 * 16
        x = 33 + (self._a + 16 * letter - 1.5 - 33) % lap
        u = int(0.525 * x)
        # Zapped letters are blank until they come around again.
        if 41 < x < 118 and f[12:18, u - 1 : u + 2].max() <= 75:
            x += lap

        # The hull is the longest bright streak in these lanes.
        light = window_reduce(f[30:65].astype(np.uint16), 1, 8, np.add)
        j, i = divmod(int(light.argmax()), light.shape[1])
        y = (j + 30.5) / 0.4
        turret = (i + 4) / 0.525 + 3
        turret += 3 * ((self._prev == RIGHT) - (self._prev == LEFT))
        # Stay between asteroid lanes.
        if abs(y - 127) > 5:
            return UP if y > 127 else DOWN
        if not wait and abs(x - turret) <= 4.5 and 45 <= turret <= 109:
            return FIRE
        intercept = min(105.0, max(48.0, x - (0 if wait else 4)))
        if abs(intercept - turret) <= 4:
            return NOOP
        return RIGHT if intercept > turret else LEFT
