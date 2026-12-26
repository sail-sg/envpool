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
    NOOP,
    UP,
    JoystickSequence,
    direction,
)
from envpool.atari._vision import phase_detector, window_reduce


def _tiles(
    obs: np.ndarray, top: int, bottom: int, cols: np.ndarray
) -> np.ndarray:
    """Cut out the places where the letters appear."""
    return obs[-1, top:bottom][:, cols].swapaxes(0, 1)


# After A, prefer letters that could complete a familiar English pair.
# Break ties by the number of words containing the letter in our games
# across the four levels, then by approximate English letter frequency.
_ORDER = "ERPCTONSDLUYBQIHWGMFVKJXZ"
_PAIRS = "AD AY BR CH EA ED ER IN NG OW PL QU SH TH TY UE".split()
_DASH_X = np.array([4, 17, 29, 42, 55, 67])[:, None] + np.arange(10)


class Hangman(JoystickSequence):
    """Use letters next to the blanks to narrow down the next guess."""

    task = "Hangman-v5"

    @staticmethod
    def revealed(obs: np.ndarray) -> np.ndarray:
        """See which of the underlined spaces already contain a letter."""
        # Other game levels can put dark letters on a bright background.
        tiles = _tiles(obs, 53, 75, _DASH_X)
        underlined = tiles[:, -2, 4] != tiles[:, -4, 4]
        return np.ptp(tiles[underlined, :16], axis=(1, 2)) != 0

    def _selector(self) -> bytes:
        return self.obs[-1, 27:43, 57:67].tobytes()

    def _dial(self, clicks: int) -> Iterator[int]:
        for _ in range(abs(clicks)):
            before = self._selector()
            while self._selector() == before:
                yield UP if clicks > 0 else DOWN
            yield NOOP  # Let the old letter clear from the pooled image.

    def play(self) -> Iterator[int]:
        """Track the pattern by watching which blanks fill after each guess."""
        pattern = ["_"] * len(_DASH_X)
        remaining = _ORDER
        dial = ascii_uppercase + " "
        current = "A"
        yield FIRE  # A may already have been guessed at reset.
        while remaining:
            yield NOOP
            revealed = self.revealed(self.obs)
            for i in np.flatnonzero(revealed):
                if pattern[i] == "_":
                    pattern[i] = current
            word = "".join(pattern[: revealed.size])
            # Each possible neighboring pair gets one vote.
            clues = ""
            for pair in _PAIRS:
                if pair[0] + "_" in word:
                    clues += pair[1]
                if "_" + pair[1] in word:
                    clues += pair[0]
            letter = max(remaining, key=clues.count)
            # Turn the shorter way. A guessed letter drops out once we move.
            n = len(dial)
            delta = (dial.index(letter) - dial.index(current) + n // 2) % n
            yield from self._dial(delta - n // 2)
            dial = dial.replace(current, "")
            remaining = remaining.replace(letter, "")
            current = letter
            yield FIRE
        yield from repeat(NOOP)


# Identify letters we've seen in Word Zapper's English words by counting
# lit pixels in the top five scanlines and in the whole glyph.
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
_PITCH = 8.4  # One letter every four decisions at 2.1 pixels per step.
_scroll = phase_detector((np.arange(84) + 0.5) / _PITCH, 1)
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
            self._a = 20.5 / _PITCH  # A starts here in the scrolling alphabet.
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
                    wait = self.step < ready
                    target = letters[i + 1] if wait and i < length else letter
                    action = self._aim(_ALPHABET.index(target), wait)
                    if action == FIRE:
                        ready = self.step + 8
                    yield action

    def _aim(self, letter: int, wait: bool) -> int:
        f = self.obs[-1]
        # Track A in letter widths, even after it leaves the screen.
        phase = _scroll(np.flatnonzero(f[12:18].max(0) > 90))
        self._a += (phase - self._a + 0.5) % 1 - 0.5
        lap = len(_ALPHABET) * _PITCH
        x = 20 + ((self._a + letter) * _PITCH - 20) % lap
        # A zapped letter leaves an empty space until the next lap.
        u = int(x)
        if x < 62 and f[12:18, u - 1 : u + 2].max() < 60:
            x += lap

        # Find the ship by its bright hull. Stay between asteroid lanes.
        ink = (f[18:63].astype(np.int16) - 60).clip(min=0)
        light = window_reduce(ink, 5, 9, np.add)
        row, col = divmod(int(light.argmax()), light.shape[1])
        ship = col + 4
        dy = 51 - (row + 20)
        # Aim just left of the letter as it scrolls into range.
        aim = x - 1.5
        if not wait and 23 <= ship <= 53 and abs(aim - ship) <= 1.5:
            return FIRE
        dx = min(53, max(24, aim if wait else aim - 2)) - ship
        return direction(dx if abs(dx) > 2 else 0, dy if abs(dy) > 1 else 0)
