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
column, even when the other end of the sign is out of shot.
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
    low: bool
    support: int
    elevation: float


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.nonzero(mask.T)
    return x, y


def read(rgb: np.ndarray) -> list[Sign]:
    r, g, b = rgb[:, :302]
    red = (g == 0) & (b == 0) & (r >= 91)
    text = red & (r >= 179)
    if not text.any():
        return []
    black = (r == 7) & (g == 7) & (b == 7)
    ink = np.pad(red | black, ((1, 1), (0, 0)), "constant")
    xx, yy = runs(ink[1:] != ink[:-1])
    x = xx[::2]
    t = yy[::2]
    end = yy[1::2]
    ok = (end - t >= 3) & (end < 302) & (t > 0)
    x, t, end = (v[ok] for v in (x, t, end))
    if len(x) < 3:
        return []
    # Include columns where a distant border falls between two pixels.
    silver = (r == 139) & (g == 139) & (b == 139)
    h = end - t
    good = (
        silver[t - 1, x]
        | silver[end, x]
        | black[t + 1, x]
        | text[t + h // 2, x]
    )
    x, t, h = (v[good] for v in (x, t, h))
    continuity = (
        (np.diff(x) <= 2) & (abs(np.diff(t)) <= 3) & (abs(np.diff(h)) <= 3)
    )
    edges = np.r_[0, np.flatnonzero(~continuity) + 1, len(x)]

    # Retain the whole face, including the dark part between letters.
    keep = np.diff(edges) >= 3
    if not keep.any():
        return []
    samples = t[None, :] + (h[None, :] * np.arange(1, 8)[:, None] // 8)
    strength = red[samples, x].mean(axis=0)

    def fraction(v: np.ndarray) -> np.ndarray:
        total = np.r_[0.0, v.cumsum()]
        return np.diff(total[edges]) / np.maximum(1, np.diff(edges))

    lit = fraction(strength)
    blackness = fraction(black[samples, x].mean(axis=0))
    edge = fraction((silver[t - 1, x].astype(int) + silver[t + h, x]) * 0.5)
    keep &= (lit > 0.11) & (blackness > 0.10)
    # With only a side border visible the estimate is less reliable.
    out = []
    for i in np.flatnonzero(keep):
        part = slice(edges[i], edges[i + 1])
        u = x[part]
        heights = h[part]
        width = u[-1] - u[0] + 1
        if (
            width < 3
            or width < heights.mean() * 0.19
            or width > heights.mean() * 4
        ):
            continue
        sides = x[[edges[i], edges[i + 1] - 1]] + [-1, 1]
        side = silver[
            samples[:, [edges[i], edges[i + 1] - 1]], sides.clip(0, 639)
        ].mean()
        if edge[i] + side < 0.30:
            continue
        # Fit the two edges. Inverse range varies linearly across a plane.
        d = u - u.mean()
        at = np.array([u[0] - 0.5, u[-1] + 0.5])
        want = at - u.mean()
        values = np.vstack((t[part], heights))
        y, fit = values.mean(axis=1)[:, None] + np.outer(
            values @ d, want
        ) / max(1.0, d @ d)
        if fit.min() <= 0:
            continue
        a, c = FY * HEIGHT / fit * (1 + 1j * (at - CX) / FX)
        elevation = float(np.mean((y + 0.5 * fit - CY) / fit))
        if not 7 <= abs(c - a) <= 84:
            continue
        if edge[i] + side < 0.7 and width < 6:
            continue
        out.append(Sign(a, c, elevation > 1.1, len(u), elevation))
    return sorted(out, key=lambda s: -s.support)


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
    """Infer entrances and switch positions from where the EXIT signs hang."""
    # A pair on the floor often straddles the entrance to a passage.
    for a, b in combinations(signs[:4], 2):
        if a.low != b.low:
            continue
        p = 0.5 * (a.left + a.right)
        q = 0.5 * (b.left + b.right)
        distance = abs(q - p)
        if not 96 < distance < 272:
            continue
        middle = 0.5 * (p + q)
        normal = -1j * unit(q - p)
        if dot(middle, normal) < 0:
            normal = -normal
        if dot(middle, normal) < 12:
            continue
        kind = "passage" if a.low else "alcove"
        yield kind, middle, normal
    for a in signs[:2]:
        p = 0.5 * (a.left + a.right)
        facing = -1j * unit(a.right - a.left)
        if not a.low:
            # A high sign over a switch. Run under it.
            if a.elevation < -1.15:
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
            action, value = nav.LOOK, 1.3
            if abs(z - (self.p - 75 * self.n)) < 120:
                self.past += 1.6
        elif self.kind == "passage":
            if 59 < ((z - self.p) / self.n).real and abs(z - self.p) < 360:
                self.past += 3
            action, value = nav.HINT, 5
        else:
            action = (
                nav.LOOK if self.kind in ("inferred", "alcove") else nav.BUTTON
            )
            value = 6 if self.kind == "booth" else 11
        value *= min(1, 0.5 + 0.15 * self.confirmations) / (
            1 + self.past**2 + 0.0015 * self.time**2
        )
        return Target(action, i, self.p, self.n, 32, value)


class Signs:
    def __init__(self) -> None:
        self.clues: list[Clue] = []

    def read(
        self, image: np.ndarray, v: View, foes: list[Thing], doors: list[Gate]
    ) -> list[Target]:
        signs = read(image)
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
        # EXIT on a door lintel or jamb.
        for hint in self.clues:
            if hint.kind not in ("alcove", "inferred", "crown"):
                continue
            for g in gates:
                if g.sign or g.button:
                    continue
                offset = (hint.p - g.p) / g.n
                if (
                    -64 < offset.real < 96
                    and abs(offset.imag) < g.panel.width * 0.5 + 62
                ):
                    if hint.confirmations > 1.9:
                        g.sign = True
