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

from envpool.atari._controller import DOWN, FIRE, NOOP, UP, JoystickSequence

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


class Hangman(JoystickSequence):
    """Cross off letters as the blanks fill in."""

    task = "Hangman-v5"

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
        yield NOOP  # The opening FIRE submits A.
        # Three- and four-letter words use the same groups.
        length = 4 + sum(
            bool(self.obs[-1, 53:75, x : x + 10].max() > 100) for x in (55, 67)
        )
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
            after = int(np.count_nonzero(self.obs[-1, 53:71] > 100))
            if after > ink:
                for group in groups.split():
                    if letter in group:
                        excluded.update(group)
                ink = after
            used.add(letter)
            current = letter
        yield from repeat(NOOP)
