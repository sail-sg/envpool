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

"""Read the two Atari blackjack tables."""

from collections.abc import Callable, Iterator
from functools import cache, lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._vision import Cell, fixed_display

# A through K as printed on white card stock, one byte per row.
_TALL = (
    "1c22223e222222 3e02023e20203e 3e02020e02023e 2024243e040404"
    "3e20203e02023e 3e20203e22223e 3e020202020202 3e22223e22223e"
    "3e22223e02023e 2e2a2a2a2a2a2e 0e04040404243c 3c2424242c3c02"
    "22242830282422"
)
_SHORT = (
    "1c223e2222 3e023e203e 3e020e023e 20243e0404 3e203e023e"
    "3e203e223e 3e02040808 3e223e223e 3e223e023e 4e4a4a4a4e"
    "0e0404243c 3c242c3c02 2428302824"
)
# 0-9, ?, space. Three ink columns and a gutter.
_CHIPS = "eaaae44444e2e8ee262e8ae22e8e2ee8eaee2222eaeaeeae2ee260400000"
# The first eight columns of DBLE, STAY, HIT, SPLIT, PASS and INSR.
# Group WIN, LOSE, BUST, PUSH, BJ and space under the same label.
_HEADINGS = (
    "eeaaaeaaee ee84e424e4 9594f49494 ee8aee28e8 eeaaee8a8a"
    "a2b2aaa6a2 454545556d 4745454577 7555755577 7555754547"
    "0705070507 0000000000"
)
_WORDS = dict(d="DBLE", s="STAY", h="HIT", x="SPLIT", p="PASS", i="INSR")


def _dots(glyphs: str, rows: int = 5, cols: int = 8) -> np.ndarray:
    bits = np.frombuffer(bytes.fromhex(glyphs), np.uint8)
    return np.unpackbits(bits).reshape(-1, rows, cols).repeat(2, axis=1)


def _style(
    labels: str, dots: np.ndarray, bg: int, inks: tuple[int, ...]
) -> tuple[str, np.ndarray]:
    return labels * len(inks), np.concatenate([
        np.where(dots, ink, bg) for ink in inks
    ])


def _print(casino: bool) -> Iterator[Cell]:
    felt, pencils = (104, (236,)) if casino else (132, (214, 41))
    positions = ((44, 53), (76, 53)) if casino else ((37, 44), (37, 59))
    digits = _dots(_CHIPS, cols=4)[:, :, :3]
    for field, (x, y) in enumerate(positions):
        for i in range(4):
            left = x + 4 * i - 1 + int(casino and field == 1 and i == 3)
            pad = np.pad(digits, ((0, 0), (2, 2), (1, 4 if i == 3 else 1)))
            labels = "0123456789? "
            if not casino and i == field == 0:
                # The thousands digit is only printed when we break
                # the bank. Its 1 is flush right in the cell.
                labels, pad = "1 ", np.roll(pad[[1, -1]], 1, axis=2)
            yield left, y - 2, *_style(labels, pad, felt, pencils)

    words = _style("dshxpi      ", _dots(_HEADINGS), felt, pencils)
    for y in (53, 129) if casino else (74,):
        yield 108 if casino else 36, y, *words

    faces, inks = (
        (_dots(_SHORT), (0, 148)) if casino else (_dots(_TALL, 7), (41, 129))
    )
    paper = pencils[0]
    ranks, tiles = _style(
        "A23456789TTTT", np.pad(faces, ((0, 0), (1, 1), (0, 0))), paper, inks
    )
    blank = np.full_like(tiles[:3], np.array([paper, felt, 132])[:, None, None])
    deck = ranks + "?  ", np.concatenate([tiles, blank])
    for j in (0, 32):
        yield (12 + j, 12, *deck) if casino else (44 + j, 3, *deck)
    if casino:
        for row in (68, 106, 144, 182):
            for x in range(12, 141, 32):
                yield x, row + 4, *deck
    else:
        for j in range(6):
            yield 44, 88 + 19 * j, *deck


class Ante(NamedTuple):
    """The player has a bankroll and the dealer is asking how much to bet."""

    chips: int
    showing: int


class Play(NamedTuple):
    """What the player knows when the dealer offers a choice."""

    chips: int
    stake: int
    cards: str
    up: str
    other: str
    seat: int
    insurance: bool


Turn = tuple[Ante | Play, str] | None


@lru_cache(256)
def _turn(text: str, casino: bool) -> Turn:
    wallet, bid = text[:4].strip(), text[4:8]
    if not wallet.isdecimal() or not (chips := int(wallet)):
        return None
    if "?" in bid:
        wager = bid.replace("?", "").strip()
        if wager.isdecimal() and int(wager):
            return Ante(chips, int(wager)), ""
        return None
    stake = (bid[:3] if casino else bid[2:]).strip()
    offset = 10 if casino else 9
    up, hole = text[offset], text[offset + 1]
    if (
        not stake.isdecimal()
        or not (bet := int(stake))
        or up in "*? "
        or hole != "?"
    ):
        return None

    seats = text[offset + 2 :]
    cards = seats[:10].strip(), seats[10:].strip()
    # Casino plays the bottom split hand first. Its last decision
    # can stay on screen while we're playing the top hand.
    j = int(casino and text[8] not in "dsh" and text[9] in _WORDS)
    word = _WORDS.get(text[8 + j])
    if not word or len(cards[j]) < 2 or any(c in "".join(cards) for c in "*? "):
        return None
    if cards[1] and (len(cards[1]) < 2 or word == "SPLIT"):
        return None
    return Play(
        chips,
        bet,
        cards[j],
        up,
        cards[1 - j],
        j,
        word in ("PASS", "INSR"),
    ), word


@cache
def display(casino: bool) -> Callable[[np.ndarray], str]:
    """Read the printed chips, menu and cards."""
    return fixed_display(_print(casino))


def table(casino: bool) -> Callable[[np.ndarray], Turn]:
    """Read what we can do and where the dial is pointing."""
    read = display(casino)
    return lambda frame: _turn(read(frame), casino)
