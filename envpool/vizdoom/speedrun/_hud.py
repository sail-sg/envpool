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

"""Read the numbers by sampling pixels that distinguish status-bar digits.

Our digit photographs include empty slots, labelled as zeros, and different
screen samples of a few digits. Choose sampling locations once at startup.
"""

from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np


class HUD(NamedTuple):
    clip: int
    health: int
    armor: int
    bullets: int
    shells: int
    rockets: int
    cells: int
    weapons: np.ndarray


def choose_pixels(images: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Give priority to pairs of digits that are still hard to tell apart."""
    different = np.tri(len(images), k=-1, dtype=bool) & (
        labels[:, None] != labels
    )
    disagreement = (images[:, None] != images)[different]
    margins = np.zeros(len(disagreement))
    picks: list[int] = []
    for _ in range(11):
        scores = np.sum(disagreement * 0.24 ** margins[:, None], axis=0)
        scores[picks] = -1
        j = int(scores.argmax())
        picks.append(j)
        margins += disagreement[:, j]
    assert margins.min() > 0
    return np.asarray(picks)


class Reading:
    def __init__(
        self,
        templates: np.ndarray,
        label: str,
        width: int,
        x: np.ndarray,
        y: np.ndarray,
    ) -> None:
        labels = np.array(list(map(int, label)))
        images = templates.reshape(len(labels), -1)
        ix = choose_pixels(images, labels)
        self.x = x[:, None] + ix % width
        self.y = y[:, None] + ix // width + 302
        self.bits = 1 << np.arange(len(ix))
        all_inputs = np.arange(1 << len(ix))[:, None] & self.bits
        distance = ((all_inputs != 0)[:, None, :] != images[:, ix]).sum(2)
        self.lut = labels[distance.argmin(1)]

    def __call__(self, mask: np.ndarray) -> list[int]:
        return (
            self.lut[mask @ self.bits].reshape(-1, 3) @ np.array([1, 10, 100])
        ).tolist()


@cache
def instruments() -> tuple[Reading, Reading]:
    with np.load(
        Path(__file__).with_name("fonts-from-playing.npz"), allow_pickle=False
    ) as f:
        x = np.repeat([128, 197, 394], 3) - np.tile(np.arange(3) * 19, 3)
        a = Reading(f["big"], "0013457961820694287", 15, x, np.full(len(x), 4))
        b = Reading(
            f["small"],
            "00142536897",
            5,
            np.tile([506, 500, 494], 4),
            np.repeat([9, 20, 31, 41], 3),
        )
        return a, b


def read(rgb: np.ndarray) -> HUD:
    big, small = instruments()
    # Flashes tint the HUD too. Sample the ink of '%' and the last zero
    # in the maximum-ammo column on this very frame.
    darkest, g0, b0 = rgb[:, 317, 221]
    r, g, b = rgb[:, big.y, big.x]
    red = (r >= darkest) & (g == g0) & (b == b0)
    ink = rgb[:, 311, 547]
    yellow = np.all(rgb[:, small.y, small.x] == ink[:, None, None], axis=0)
    rack = rgb[:, 304:342, 242:293]
    bright = np.all(rack == ink[:, None, None], axis=0).reshape(2, 19, 3, 17)
    owned = np.r_[False, True, bright.any((1, 3)).ravel()]
    clip, hp, armor = big(red)
    bullets, shells, rockets, cells = small(yellow)
    return HUD(clip, hp, armor, bullets, shells, rockets, cells, owned)
