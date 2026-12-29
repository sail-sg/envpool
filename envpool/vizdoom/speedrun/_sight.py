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

"""Distinguish objects from their surroundings in the first-person view.

We have photographs of monsters and pickups, taken at different distances,
angles and times in practice rooms. A sighting gives us a name, a bearing,
and an apparent size (hence a range). Remember it briefly if it's occluded.
"""

from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import _navigation as nav

AXES = np.exp(1j * np.pi * np.arange(8) / 4)
RAYS = 1 + 1j * (np.arange(2, 640, 5) - 319.5) / 240
HOSTILE = frozenset([
    "rifleman",
    "shotgunner",
    "gunner",
    "imp",
    "demon",
    "spectre",
    "revenant",
    "cacodemon",
    "pain-elemental",
    "lost-soul",
    "arachnotron",
    "mancubus",
    "hell-knight",
    "baron",
    "arch-vile",
    "spider",
    "cyberdemon",
])


class Thing(NamedTuple):
    name: str
    z: complex
    step: int
    motion: complex = 0j


class View:
    """Positions are relative to spawn. Imaginary points right on screen."""

    def __init__(
        self, rgb: np.ndarray, pos: complex, prediction: complex
    ) -> None:
        self.pos = pos
        self.scene = nav.Scene(rgb, float(np.angle(prediction)))
        self.heading = complex(np.exp(1j * self.scene.yaw))
        self.free, distance, index = self.scene.ranges.T
        self.measured = index >= 0
        self.normal = AXES[index.astype(int)]
        self.points = RAYS * self.heading * distance


class Book:
    def __init__(self, name: str) -> None:
        with np.load(
            Path(__file__).with_name(name + ".npz"), allow_pickle=False
        ) as f:
            self.sizes = f["shapes"].astype(np.int16)
            self.colors = f["palette"]
            self.shades = f["shades"]
            self.names = f["names"]
            details = (
                f["telltales"]
                if "telltales" in f
                else np.empty((0, 256, 3), np.uint8)
            )
            self.photos = nav.Reference(
                self.sizes, f["pictures"], self.shades, details
            )


@cache
def library() -> Book:
    return Book("observed")


@cache
def panels() -> Book:
    return Book("panels")


@cache
def palette() -> np.ndarray:
    table = np.full(1 << 24, 255, np.uint8)
    # When we get hit, even the letters on our HUD turn red. We measured
    # this blend on those letters. Index the practice photos as they'd look
    # during a hit too, wherever the color still identifies just one ink.
    ink = library().colors.astype(np.int32)
    opacity = np.arange(257)[:, None, None]
    tinted = ink + opacity * (np.array([255, 0, 0]) - ink) // 256
    rgb = tinted @ np.array([65536, 256, 1])
    label = np.arange(len(ink))
    table[rgb] = label
    table[rgb[table[rgb] != label]] = 255
    table[rgb[0]] = label  # Prefer an exact match to the photograph.
    return table


def visible(cols: np.ndarray, v: View, t: int) -> list[Thing]:
    book = library()
    seen: list[Thing] = []
    for model, x, _, size, _ in sorted(
        book.photos.locate(cols), key=lambda match: -match[4]
    ):
        distance = 288 / size
        z = v.pos + distance * (1 + 1j * (x - 320) / 240) * v.heading
        if all(abs(z - other.z) >= max(44, 0.08 * distance) for other in seen):
            seen.append(Thing(str(book.names[model]), z, t))
    return seen


def associate(
    v: View, t: int, now: list[Thing], earlier: list[Thing]
) -> list[Thing]:
    """Match nearby sightings and measure monster velocity in units per decision."""
    tracks = []
    for x in now:
        relatives = [
            (abs(y.z - x.z), j)
            for j, y in enumerate(earlier)
            if y.name == x.name and abs(y.z - x.z) < 128
        ]
        if relatives:
            _, j = min(relatives)
            was = earlier.pop(j)
            if x.name in HOSTILE:
                dz = (x.z - was.z) / max(t - was.step, 1)
                if abs(dz) > 25:
                    dz *= 25 / abs(dz)
                x = x._replace(motion=0.5 * (was.motion + dz))
        tracks.append(x)
    for x in earlier:
        elapsed = t - x.step
        expires = 13 if x.name in HOSTILE else 16
        distance = abs(x.z - v.pos)
        if x.name not in HOSTILE and distance < 34:
            continue
        if elapsed <= expires:
            tracks.append(x)
    return tracks
