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

"""Spatial filters for locating sprites in an Atari observation."""

from collections.abc import Callable
from itertools import groupby

import numpy as np

# 0–9 and space, photographed on the Skiing timer.
ACTIVISION_DIGITS = bytes.fromhex(
    "3c66666666663c00 3878181818187e00 7c46063c60607e00"
    "3c46060c06463c00 0c1c2c4c7e0c0c00 7e60607c06467c00"
    "3c62607c66663c00 7e42060c18181800 3c66663c66663c00"
    "3c66663e06463c00 0000000000000000"
)


def _strokes(glyph: bytes) -> bytes:
    # A stroke can be doubled vertically (e.g., on Freeway's scoreboard).
    return bytes(row for row, _ in groupby(glyph)).strip(b"\0")


_DIGITS = {
    _strokes(ACTIVISION_DIGITS[8 * i : 8 * i + 8]): ch
    for i, ch in enumerate("0123456789 ")
}


def read_display(
    ink: np.ndarray, top: int, *left: int, extra: dict[str, str] | None = None
) -> str:
    """Read 8 × 8 digits at native resolution, using '?' for unknown glyphs.

    For game-specific symbols, map the eight packed hex rows to a character.
    """
    text = []
    for x in left:
        glyph = np.packbits(ink[top : top + 8, x : x + 8]).tobytes()
        digit = _DIGITS.get(_strokes(glyph), "?")
        text.append(extra.get(glyph.hex(), digit) if extra else digit)
    return "".join(text)


def coverage(starts: np.ndarray, width: int, screen: int) -> np.ndarray:
    """Fraction of each of the 84 output pixels painted by a sprite."""
    edges = np.linspace(0, screen, 85, dtype=np.float32) - starts[..., None]
    return np.diff(edges.clip(0, width)).astype(np.float32) * (84 / screen)


def print_glyphs(
    glyphs: bytes, left: np.ndarray, top: np.ndarray, row_height: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Print 8 × 8 silhouettes at observation scale at each screen position.

    Return y and x indices entirely inside each box, and the fraction
    of each pixel covered by ink. Ignore pixels shared with other glyphs.
    """

    def axis(
        edge: np.ndarray, pitch: int, screen: int
    ) -> tuple[np.ndarray, np.ndarray]:
        lo = (edge * 84 + screen - 1) // screen
        hi = (edge + pitch * 8) * 84 // screen
        sample = lo[:, None] + np.arange((hi - lo).min())
        ink = coverage(edge[:, None] + pitch * np.arange(8), pitch, screen)
        return sample, np.take_along_axis(ink, sample[:, None], axis=2)

    x, u = axis(left, 1, 160)
    y, v = axis(top, row_height, 210)
    bits = np.unpackbits(np.frombuffer(glyphs, np.uint8)).reshape(-1, 8, 8)
    stamps = v[:, None].swapaxes(2, 3) @ bits @ u[:, None]
    return y[:, :, None], x[:, None, :], stamps


def phase_detector(
    centers: np.ndarray, pitch: int
) -> Callable[[np.ndarray], float]:
    """Locate a repeating pattern from the indices of its lit pixels."""
    # One turn spans one letter, alien column, etc. Even a partial row
    # tells us where the grid lines up.
    turns = np.exp(centers * (2j * np.pi / pitch))

    def phase(indices: np.ndarray) -> float:
        return float(np.angle(turns[indices].sum()) * (pitch / (2 * np.pi)))

    return phase


def window_reduce(
    pixels: np.ndarray, height: int, width: int, op: np.ufunc
) -> np.ndarray:
    """Reduce overlapping windows of power-of-two size in logarithmic passes."""
    for axis, size in enumerate((height, width)):
        shift = 1
        while shift < size:
            pixels = (
                op(pixels[:-shift], pixels[shift:])
                if axis == 0
                else op(pixels[:, :-shift], pixels[:, shift:])
            )
            shift *= 2
    return pixels


def groups(
    y: np.ndarray, x: np.ndarray, dx: int = 1, dy: int = 1
) -> np.ndarray:
    """Label sparse foreground pixels in row order, such as from np.nonzero.

    Two pixels are neighbors if they differ by at most dx columns and dy
    rows. This lets one sprite span interlaced scanlines.
    """
    if not x.size:
        return np.empty(0, dtype=np.intp)
    split = np.empty(len(x), bool)
    split[0] = True
    split[1:] = (y[1:] != y[:-1]) | ((x[1:] - x[:-1]) > dx)
    row, left = y[split], x[split]
    right = np.r_[x[:-1][split[1:]], x[-1]]

    # Only compare runs with those in the preceding dy rows.
    first = row.searchsorted(row - dy)
    count = row.searchsorted(row) - first
    total = count.cumsum()
    labels = np.arange(len(row))
    current = labels.repeat(count)
    prev = np.arange(total[-1]) + (first + count - total)[current]
    overlap = (left[current] <= right[prev] + dx) & (
        left[prev] <= right[current] + dx
    )
    i, j = current[overlap], prev[overlap]

    while True:
        a, b = labels[i], labels[j]
        if np.array_equal(a, b):
            return np.unique(labels[split.cumsum() - 1], return_inverse=True)[1]
        np.minimum.at(labels, np.maximum(a, b), np.minimum(a, b))
        labels = labels[labels]
