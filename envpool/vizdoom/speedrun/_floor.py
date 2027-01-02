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

"""Recognize previously seen floor and ceiling tiles.

Project the lightness changes back onto a horizontal plane. Comparing
gradients lets us recognize a tile even if it's much darker this time.
Comparing in Fourier space tests all 64 x 64 possible shifts at once.
"""

from functools import cache, cached_property

import numpy as np

from . import _navigation as nav
from ._sight import library


class Flat:
    def __init__(
        self,
        basis: complex,
        ceiling: bool,
        phase: complex,
        quality: float,
        tile: np.ndarray,
    ) -> None:
        self.pitch = -abs(basis) if ceiling else abs(basis)
        self.yaw = basis / abs(basis)
        self.phase, self.quality, self.tile = phase, quality, tile

    @cached_property
    def fft(self) -> np.ndarray:
        return np.fft.rfft2(self.tile) / max(
            1.0e-8, float(np.linalg.norm(self.tile))
        )


@cache
def lighting() -> tuple[np.ndarray, np.ndarray]:
    book = library()
    brightness = np.zeros(256, np.float32)
    brightness[: len(book.colors)] = book.colors @ np.array([
        0.299,
        0.587,
        0.114,
    ])
    palette, chart = book.colors, book.shades
    n = len(palette)
    intensity = palette[chart[:, :n]].astype("f").mean((1, 2))
    colors = chart[np.argsort(intensity)][:, :n]
    d = np.zeros((256, 256))
    for j, t in enumerate(colors):
        others = colors[max(0, j - 6) : j + 7]
        np.add.at(d, (np.tile(t, len(others)), others.ravel()), 1)
    return np.ascontiguousarray(
        np.maximum(
            0.85 * np.eye(256), d / (d + 1 + 0.15 * d.max(1, keepdims=True))
        ),
        np.float32,
    ), brightness


def find(im: np.ndarray, yaw: complex, ceiling: bool) -> list[Flat]:
    surfaces = nav.planes(im, ceiling)
    if not len(surfaces):
        return []
    h, x, y = surfaces[np.argsort(-np.abs(surfaces[:, 2]))].T
    rotate = 1j ** np.rint(np.angle(yaw / h) * (2 / np.pi))
    new = h * rotate
    phase = -(np.angle(x) + 1j * np.angle(y)) * rotate / (2 * np.pi)
    merit = abs(y) + 0.33 * abs(x)
    angle = abs(new / abs(new) / yaw - 1)
    focus = merit * (0.6 + 0.4 / (1.0 + (angle / 0.055) ** 2))
    keep = np.nonzero(
        (abs(new) > 21) & ((angle < 0.31) | (merit > 0.038)) & (merit > 0.011)
    )[0]
    candidates: list[Flat] = []
    for i in keep[np.argsort(-focus[keep])]:
        if len(candidates) >= 2:
            break
        if any(
            abs(abs(p.pitch) - abs(new[i])) < 3
            and abs(p.yaw - new[i] / abs(new[i])) < 0.04
            for p in candidates
        ):
            continue
        p = Flat(
            complex(new[i]),
            ceiling,
            *nav.texture(im, *lighting(), ceiling, new[i], phase[i]),
        )
        if p.quality > 0.0025:
            candidates.append(p)
    return sorted(candidates, key=lambda p: -p.quality)


_FY = np.exp(-2j * np.pi * np.arange(64)[:, None] * np.arange(64) / 64)
_FX = _FY[:, :33]


def align(tiles: Flat, at: complex) -> np.ndarray:
    shift = at - tiles.phase
    ix = int(round(shift.real)) % 64
    iy = int(round(shift.imag)) % 64
    return tiles.fft * _FY[iy, :, None] * _FX[ix, None, :]


class Surface:
    def __init__(self, f: Flat, at: complex, t: int) -> None:
        self.appearance = align(f, at)
        self.last = at
        self.visited = t
        self.weight = f.quality
        self.best = self.weight
        self.pitch = f.pitch

    def add(self, f: Flat, at: complex, t: int) -> None:
        if 3 * f.quality > self.best:
            prefer = f.quality**2 / (f.quality**2 + self.weight**2)
            self.appearance = (1 - prefer) * self.appearance + prefer * align(
                f, at
            )
            self.weight = (1 - prefer) * self.weight + prefer * f.quality
            self.best = max(self.best, f.quality)
        self.pitch = f.pitch
        self.last, self.visited = at, t


def compare(
    f: Flat, at: complex, history: list[Surface], t: int
) -> tuple[float, Surface | None, complex]:
    # A floor texture usually repeats after 64 units in both directions.
    # When several copies fit, prefer the one nearest the motion prediction.
    pitch = f.pitch
    if not history:
        return 0.0, None, at
    order = sorted(
        history,
        key=lambda b: (
            abs(b.pitch - pitch)
            + 0.04 * min(abs(at - b.last), 640)
            + 0.05 * (t - b.visited)
        ),
    )
    possible = order[:5]
    pos = at - f.phase
    dx = (np.arange(64) - pos.real + 32) % 64 - 32
    dy = (np.arange(64) - pos.imag + 32) % 64 - 32
    prior = 0.029 * np.log1p((dy[:, None] ** 2 + dx**2) / 54)
    correlation = np.fft.irfft2([s.appearance * f.fft.conj() for s in possible])
    selection = correlation - prior
    j, y, x = np.unravel_index(selection.argmax(), selection.shape)
    return float(correlation[j, y, x]), possible[j], at + complex(dx[x], dy[y])
