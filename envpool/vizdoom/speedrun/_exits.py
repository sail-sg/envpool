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

"""Read an EXIT plaque at a slant. Learned from a sign in our own game.

The top and bottom of the sign are straight in the photograph. Its
apparent height along those lines gives the relative range of each
column. Read the lettering in the original frame before trusting its range.
"""

from collections.abc import Iterator
from itertools import combinations
from typing import NamedTuple

import numpy as np

from . import _navigation as nav
from ._doors import Gate
from ._goals import Target
from ._sight import Thing, View

# Camera measured in play, for a 640 x 360 picture with the status bar visible.
CX, CY, FX, FY = 319.5, 151.5, 240.7, 288.0
HEIGHT = 13.0


class Sign(NamedTuple):
    left: complex
    right: complex
    width: int
    above_eye: float  # In plaque heights.

    @property
    def center(self) -> complex:
        return 0.5 * (self.left + self.right)

    @property
    def low(self) -> bool:
        return self.above_eye < -1.1

    @property
    def front(self) -> complex:
        return 1j * unit(self.right - self.left)


def _red(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb
    return (r >= 35) & (g == 0) & (b == 0)


def _black(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb
    return (r <= 7) & (g == r) & (b == r)


def _ink(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb
    # The shadow in each letter on the right-hand plaque on training map 286 (tic 173).
    shadow = (r == 23) & (g == 15) & (b == 7)
    return _red(rgb) | shadow


def _interior(rgb: np.ndarray) -> np.ndarray:
    return _ink(rgb) | _black(rgb)


def _seeds(preview: np.ndarray) -> Iterator[tuple[int, int]]:
    """Start from red ink and look for a frame around it."""
    red = _red(preview)
    rows = np.flatnonzero(red.any(1))
    if not rows.size:
        return
    width = preview.shape[2]
    colors = preview[:, rows]
    pad = ((0, 0), (1, 1))
    ink = np.pad(red[rows], pad)
    strokes = np.flatnonzero(~ink[:, :-1] & ink[:, 1:])
    field = np.pad(_interior(colors), pad)
    edges = np.flatnonzero(field[:, :-1] != field[:, 1:])
    left, right = edges[::2], edges[1::2]
    # Each stroke is inside one of these runs. Seed that run once.
    i = np.unique(right.searchsorted(strokes))
    row, a = np.divmod(left[i], width + 1)
    b = right[i] % (width + 1)
    seen = (b - a >= 5) & (a > 0) & (b < width)
    a, b, y = a[seen], b[seen], rows[row[seen]]
    r, g, blue = preview[:, y, [a - 1, b]]
    bezel = ((r == g) & (r == blue) & (r >= 27)).any(0)
    for u, v in zip((a[bezel] + b[bezel]) // 2, y[bezel], strict=True):
        yield int(3 * u), int(3 * v + 2)


def _span(rgb: np.ndarray, i: int) -> tuple[int, int]:
    gaps = np.flatnonzero(~_interior(rgb))
    j = gaps.searchsorted(i)
    if not j or j == len(gaps):
        return i, i  # Need both edges.
    return int(gaps[j - 1]) + 1, int(gaps[j])


# Pixel column, top and height at each end of the plaque.
type Face = tuple[np.ndarray, np.ndarray, np.ndarray]


def _faces(preview: np.ndarray, full: np.ndarray) -> Iterator[Face]:
    """Trace the inside of the bezel. Fit both edges to subpixel precision."""
    tried: list[tuple[int, int, float, float]] = []
    for x, y in _seeds(preview):
        if any(left <= x < right and t <= y < b for left, right, t, b in tried):
            continue
        t, b = _span(full[:, :, x], y)
        h = b - t
        if h < 5:
            continue
        row = (t + b) // 2
        left, right = _span(full[:, row], x)
        tried.append((left, right, t, b))
        if not max(5, 0.19 * h) <= right - left <= 4 * h:
            continue

        u = np.rint(np.linspace(left, right - 1, 11)).astype(int)
        start = max(0, t - h)
        i = row - start
        outside = ~_interior(full[:, start : b + h, u])
        rise = outside[i::-1].argmax(0)
        fall = outside[i:].argmax(0)
        if rise.min() == 0 or fall.min() == 0:
            continue
        edges = np.vstack((row - rise + 0.5, rise + fall - 1))
        # Fit y and apparent height as functions of screen column.
        mid = u.mean()
        du = u - mid
        at = np.array([left - 0.5, right - 0.5])
        top, height = edges.mean(1, keepdims=True) + np.outer(
            edges @ du, (at - mid) / (du @ du)
        )
        if height.min() >= 5:
            tried[-1] = (left, right, top.min() - 1, (top + height).max() + 1)
            yield at, top, height


# The lettering occupies the last 15 columns of the 28 by 13 plaque
# interior we saw on training map 189 at tic 61. The figure to its left changes.
_BLANK = "." * 15
_WORD = (
    [_BLANK] * 2
    + ["###.###.#.###.."] * 2
    + ["###.###.#..#..."] * 6
    + [_BLANK, "############...", _BLANK]
)
_INK = np.array([list(line) for line in _WORD]) == "#"
_X = (np.arange(13, 28) + 0.5) / 28
_Y = (np.arange(13)[:, None] + 0.5) / 13


def _exit_word(
    full: np.ndarray, x: np.ndarray, y: np.ndarray, h: np.ndarray
) -> bool:
    # Perspective gives the nearer end more of the screen.
    w = _X * h[0] / (_X * h[0] + (1 - _X) * h[1])
    cols = np.rint((1 - w) * x[0] + w * x[1]).astype(int)
    rows = np.rint(
        (1 - w) * (y[0] + _Y * h[0]) + w * (y[1] + _Y * h[1])
    ).astype(int)
    word = full[:, rows.clip(0, full.shape[1] - 1), cols]
    correct = np.where(_INK, _ink(word), _black(word))
    return bool(correct.sum() >= 0.8 * _INK.size)


def read(preview: np.ndarray, screen: np.ndarray) -> list[Sign]:
    """Check for the underlined EXIT and locate the sign's two ends."""
    full = screen[:, :906]
    out = []
    for x, y, h in _faces(preview[:, :302], full):
        if not _exit_word(full, x, y, h):
            continue
        left, right = 3 * FY * HEIGHT / h * (1 + 1j * (x / 3 - CX) / FX)
        above = float(np.mean(((3 * CY + 2) - (y + 0.5 * h)) / h))
        out.append(Sign(left, right, int(x[1] - x[0]), above))
    return sorted(out, key=lambda s: -s.width)


def lamps(im: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A bank of full-bright lamps stays white in a dark room.
    grey = im[:, :300:2, ::2]
    white = (grey.min(0) >= 190) & (np.ptp(grey, axis=0) < 39)
    n = white.sum(0)
    height = 150 - white[::-1].argmax(0) - white.argmax(0)
    through = (white[48:82].sum(0) >= 2) & (white[75:98].sum(0) >= 1)
    active = (n >= 5) & (n > height * 0.31) & through
    (edges,) = np.nonzero(np.diff(np.r_[False, active, False]))
    start, end = edges[::2], edges[1::2]
    x = (start + end - 1) // 2
    h = height[x].astype(float)
    spans = white[:, x]
    pile = (spans[1:] & ~spans[:-1]).sum(0)
    good = (h >= 2.3 * (end - start)) & ((end - start >= 2) | (pile >= 2))
    return 2 * x[good] + 1, 2 * h[good], pile[good]


def jambs(im: np.ndarray) -> list[tuple[float, float, float]]:
    x, h, n = lamps(im)
    i, j = np.triu_indices(len(x), 1)
    if not i.size:
        return []
    size = np.sqrt(h[i] * h[j])
    ratio = (x[j] - x[i]) / size
    ok = (ratio > 0.29) & (ratio < 1.10) & (abs(h[i] - h[j]) < size * 0.44)
    candidates = []
    for a, b, k, t in zip(i[ok], j[ok], size[ok], ratio[ok], strict=False):
        if any((x > x[a]) & (x < x[b]) & (h > k * 0.68)):
            continue
        mid = (x[a] * h[b] + x[b] * h[a]) / (h[a] + h[b])
        stripe = im[
            :,
            int(max(0, 151 - k * 0.18)) : int(min(300, 151 + k * 0.14)) : 2,
            int(0.3 * x[a] + 0.7 * mid) : int(0.3 * x[b] + 0.7 * mid),
        ]
        r, g, blue = stripe.astype(np.int16).reshape(3, -1)
        orange = (r > 94) & (r - g > 30) & (g > blue + 25)
        lever = orange.sum() >= max(1, k * k * 0.0007)
        segmented = min(n[a], n[b]) >= 4 and abs(n[a] - n[b]) <= 2
        confidence = (2.0 * lever + segmented + 1) / (
            1 + 2 * abs(t - (0.59 if segmented else 0.41))
        )
        candidates.append((confidence, float(mid), float(k)))
    return sorted(candidates, reverse=True)


def beside_monster(
    u: float, distance: float, foes: list[Thing], v: View
) -> bool:
    for enemy in foes:
        local = (enemy.z - v.pos) / v.heading
        across = (u - 320) / 240 * local.real
        if (
            0.34 * distance < local.real < 1.8 * distance
            and abs(across - local.imag) < 52
        ):
            return True
    return False


def dot(z: complex, w: complex) -> float:
    return (z * w.conjugate()).real


def unit(z: complex) -> complex:
    return z / max(1e-5, abs(z))


def choices(signs: list[Sign]) -> Iterator[tuple[str, complex, complex]]:
    """Head between paired signs. Look where a single sign points."""
    # Look between signs hung at the same height (within one plaque).
    for a, b in combinations(signs[:4], 2):
        if abs(a.above_eye - b.above_eye) > 1:
            continue
        p = a.center
        q = b.center
        distance = abs(q - p)
        if not 64 < distance < 336:
            continue
        middle = 0.5 * (p + q)
        across = unit(q - p)
        normal = -1j * across
        if dot(middle, normal) < 0:
            normal = -normal
        if dot(middle, normal) < 12:
            continue
        # Two high signs facing one another can flank a switch on a wall.
        if a.low or b.low or dot(a.front - b.front, across) < 1:
            yield "passage", middle, normal
    for a in signs[:2]:
        p = a.center
        facing = -a.front
        if not a.low:
            # A high sign over a switch. Run under it.
            if a.above_eye > 1.15:
                yield "crown", p, facing
            else:
                # A sign on the side wall faces across the alcove.
                # Move into its middle. The far end likely has a switch.
                side = 1j * facing
                if dot(side, p) < 0:
                    side = -side
                projected = p - 64 * facing + 40 * side
                yield "inferred", projected, side
        yield "read", p, facing


class Clue:
    def __init__(self, kind: str, point: complex, direction: complex) -> None:
        self.p, self.n = point, direction
        self.kind = kind
        self.confirmations = self.past = 0.0
        self.time = 0

    def feature(self, z: complex, i: int) -> Target:
        if self.kind == "read":
            action, value = nav.LOOK, 3.9
            if abs(z - (self.p - 75 * self.n)) < 120:
                self.past += 1.6
        elif self.kind == "passage":
            if 59 < ((z - self.p) / self.n).real and abs(z - self.p) < 360:
                self.past += 3
            action, value = nav.HINT, 5
        else:
            action = nav.LOOK if self.kind == "inferred" else nav.BUTTON
            value = 6 if self.kind == "booth" else 11
        value *= min(1, 0.5 + 0.15 * self.confirmations) / (
            1 + self.past**2 + 0.0015 * self.time**2
        )
        return Target(action, i, self.p, self.n, 32, value)


class Signs:
    def __init__(self) -> None:
        self.clues: list[Clue] = []

    def read(
        self,
        image: np.ndarray,
        full: np.ndarray,
        v: View,
        foes: list[Thing],
        doors: list[Gate],
    ) -> list[Target]:
        signs = read(image, full)
        options = list(choices(signs))
        # Once that door rises, we can sometimes see right to the back
        # of the exit booth. Keep the switch as a destination even if
        # we turn around to fight and temporarily lose sight of it.
        for gate in doors:
            if gate.panel.name != "EXITDOOR":
                continue
            offset = (v.pos - gate.p) / gate.n
            if abs(offset) > 570 or (v.heading / gate.n).real < 0.3:
                continue
            wall = offset + v.points / gate.n
            rear = v.measured & ((v.normal / gate.n).real > 0.95)
            through = (
                rear
                & (abs(wall.imag) < 24)
                & (wall.real > 48)
                & (wall.real < 320)
            )
            if np.count_nonzero(through) >= 3:
                depth = float(np.median(wall.real[through]))
                point = (gate.p + gate.n * depth - v.pos) / v.heading
                options.append(("booth", point, gate.n / v.heading))
        for score, x, h in jambs(image)[:2]:
            if beside_monster(x, FY * 80 / h, foes, v):
                continue
            if score < 2.6 and not any(not s.low for s in signs):
                continue
            p = FY * 80 / h * (1 + 1j * (x - CX) / FX)
            n = unit(p)
            options.append(("switch", p, n))
        for kind, p, n in options:
            if abs(p) > 925:
                continue
            z = v.pos + v.heading * p
            n *= v.heading
            clue = min(
                (
                    q
                    for q in self.clues
                    if q.kind == kind and abs(q.p - z) < 105
                ),
                key=lambda q: abs(q.p - z),
                default=None,
            )
            if clue is None:
                clue = Clue(kind, z, n)
                self.clues.append(clue)
            clue.p, clue.n = z, n
            clue.confirmations += 0.7
        return [clue.feature(v.pos, i) for i, clue in enumerate(self.clues)]

    def mark(self, gates: list[Gate]) -> None:
        # Which real panel is at the exit we saw?
        for hint in self.clues:
            if hint.kind not in ("inferred", "crown", "booth"):
                continue
            for g in gates:
                if g.sign:
                    continue
                offset = (hint.p - g.p) / g.n
                if (
                    -64 < offset.real < 96
                    and abs(offset.imag) < g.panel.width * 0.5 + 62
                ):
                    if hint.confirmations > 1.9:
                        g.sign = True
