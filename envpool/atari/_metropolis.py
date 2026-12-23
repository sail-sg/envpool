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

"""Streets explored and people photographed in our Superman games."""

from functools import cache, lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    DL,
    DOWN,
    DR,
    LEFT,
    NOOP,
    RIGHT,
    UL,
    UP,
    UR,
)
from envpool.atari._paths import Links, distances
from envpool.atari._vision import SpriteLocator

Place = tuple[int, int, int]  # Street, x, y in TV pixels.

# Number the streets in walking order, going right from the booth.
# Each row gives the two vertical exits, luma of sky and stone, and
# three rows of masonry read from top left. Each 20-bit row mirrors
# itself on the other side of the street.
_BLOCKS = (
    (19, 11, 137, 192, 0x01F07_3DBCD_2FEED),
    (11, 19, 121, 192, 0x00E00_39AE0_2FFB8),
    (5, 20, 214, 173, 0x07FF0_0D558_3FFFE),
    (6, 9, 193, 192, 0x00C07_0EE75_3BED7),
    (7, 14, 164, 193, 0x0FFFF_01B6D_83FFF),
    (9, 2, 159, 170, 0x0001F_3EE37_7FFBF),
    (10, 3, 161, 170, 0x0FBF0_0FFFF_C3B70),
    (11, 4, 159, 170, 0xC003E_63E3A_BABAF),
    (12, 18, 182, 214, 0x01E07_1D70C_17BCF),
    (3, 5, 193, 192, 0x03FE7_C7576_F7FF7),
    (14, 6, 137, 192, 0x39F7C_2D554_2DFFE),
    (15, 7, 169, 170, 0x00002_3FC1F_1083F),
    (16, 8, 192, 173, 0x1F038_1F67E_3FF7F),
    (17, 19, 189, 192, 0x01E07_1D70C_17BCF),
    (4, 10, 168, 170, 0x1F000_1BF30_3FF76),
    (18, 11, 193, 214, 0x0F8E7_0FFA5_0FFF7),
    (19, 12, 161, 192, 0x01F00_01FF0_0FFF8),
    (20, 13, 214, 173, 0xE038C_B86BE_D9FFF),
    (8, 15, 200, 121, 0x07EFC_1DFF4_17FFE),
    (13, 16, 189, 150, 0x0001F_3EE37_7FFBF),
    (2, 17, 168, 192, 0x003F0_00F78_1FFF8),
)
_N = len(_BLOCKS)
_CENTERS = np.floor((2 + 4 * np.arange(40)) * 84 / 160).astype(int)
_AT = np.array([13, 23, 36, 49])[:, None], _CENTERS


@cache
def _skylines() -> np.ndarray:
    blocks = np.array(_BLOCKS)
    mask = blocks[:, -1:] >> np.arange(59, -1, -1) & 1
    mask = np.pad(mask, ((0, 0), (20, 0)))  # Open sky above the first row.
    left = np.where(mask, blocks[:, 3:4], blocks[:, 2:3]).reshape(_N, 4, 20)
    return np.concatenate((left, left[:, :, ::-1]), axis=2).astype(np.int16)


def street(image: np.ndarray) -> int | None:
    """Identify the skyline despite people in front. Ignore cut frames."""
    cost = np.minimum(8, np.abs(_skylines() - image[_AT])).sum((1, 2))
    k = int(cost.argmin())
    return k if cost[k] < 128 else None


def indoors(image: np.ndarray) -> bool:
    """Recognize the four stations and the Planet by their wall and floor."""
    return (int(image[13, 8]), int(image[81, 8])) in (
        (142, 193),
        (142, 146),
        (142, 121),
        (142, 169),
        (214, 150),
    )


# Our photos of a gunman, Lex, Superman, Lois, Clark and a kryptonite
# satellite. The first row starts four scanlines down on each person
# and at the tip of the satellite. Each row spans two TV scanlines.
# Dots let the skyline show through.
_NEGATIVES = """\
.444.... ..4..... ....4444 ..444... ..444... .......1
.444.... ..4.444. ..555555 ..444... ..444... .1......
.44..... ..4.444. 11111111 ...44... ..44.... .....1..
.5555... ..4.444. 1111..11 ..888... ..aaa... ...11...
33333333 ..4.44.. 11...... ..8888.. .aaaa... ...11...
3333..3. ..99999. ........ .8.88.8. a.aaaa.. ..1.....
.555.... ..999999 ........ 8..88..8 a.aaa.aa ......1.
"""


class Sighting(NamedTuple):
    """Top left and facing of a figure in the photo."""

    who: int
    left: int
    top: int
    face: int


CAPE, LOIS, CLARK, KRYPTONITE = range(6, 10)


@cache
def _cast() -> tuple[SpriteLocator, np.ndarray]:
    ink = (-1, 85, 107, 111, 128, 129, 147, 148, 151, 172, 104)
    pixels = [ink[".123456789a".index(c)] for c in "".join(_NEGATIVES.split())]
    rows = np.asarray(pixels, np.float32).reshape(7, -1, 8)
    gun, *others, spark = rows.swapaxes(0, 1).repeat(2, axis=1)
    people = [
        np.where(
            (gun == 128) & (color == 172), 129, np.where(gun == 129, color, gun)
        )
        for color in (85, 107, 129, 147, 172)
    ] + others
    lineup = list(enumerate(people)) + [
        (KRYPTONITE, np.where(spark < 0, spark, color)) for color in (104, 148)
    ]
    # Either part of the skyline could be behind a person.
    photos = []
    labels = []
    for tone in np.unique(np.array(_BLOCKS)[:, 2:4]):
        for k, figure in lineup:
            for face in (1, -1):
                photos.append(np.where(figure < 0, tone, figure)[:, ::face])
                labels.append((k, face))
    tiles, first = np.unique(
        np.asarray(photos, np.float32), axis=0, return_index=True
    )
    return SpriteLocator(tiles), np.array(labels)[first]


def sightings(image: np.ndarray) -> list[Sighting]:
    """Find people and hazards in the pooled grayscale picture."""
    lens, labels = _cast()
    y, x, k = lens(image)
    return sorted({
        Sighting(
            n, u - (4 if n == CAPE else 0), v if n == KRYPTONITE else v - 4, d
        )
        for u, v, (n, d) in zip(
            x.tolist(), y.tolist(), labels[k].tolist(), strict=True
        )
        if v > 25
    })


CENTERS = tuple((k, 92, 62) for k in range(_N))
BOOTH, JAIL, PLANET = (0, 50, 159), (5, 80, 115), 13
WAY = (UR, UL, DR, DL, UP, LEFT, RIGHT, DOWN)
DX = {UR: 1, RIGHT: 1, DR: 1, UL: -1, LEFT: -1, DL: -1}
_DY = {UL: -1, UP: -1, UR: -1, DL: 1, DOWN: 1, DR: 1}


def stride(p: Place, key: int) -> Place:
    """Predict a three-frame move. Coasting lets the hero descend."""
    k, x, y = p
    if k == 0 and 40 <= x <= 62 and 140 <= y <= 185:
        y = 159  # Feet on the floor inside the booth.
    elif key == NOOP:
        y = max(y, min(159, y + 8))
    else:
        y += 8 * _DY.get(key, 0)
    x += 4 * DX.get(key, 0)
    if x < 11:
        return (k - 1) % _N, 150, y
    if y < 27:
        return _BLOCKS[k][0], x, 197
    if y > 197:
        return _BLOCKS[k][1], x, 27
    if x > 154:
        return (k + 1) % _N, 11, y
    return k, x, y


def doorway(p: Place) -> float:
    """How far must we fly to clear a subway entrance?"""
    k, x, y = p
    if k == PLANET:
        u, top, bottom, r = 80, 71, 143, 20
    elif k in (2, 10, 16, 18):
        u, top, bottom, r = 59, 105, 159, 12
    else:
        return 0
    return max(0, min(r - abs(x - u), (y - top) * 0.5, (bottom - y) * 0.5))


# For directions across town use a graph at the resolution of one
# stride. For a landing refine the approach in actual TV pixels.
_H, _W = 22, 36


def cell(p: Place) -> int:
    """Index a place in the flight graph, allowing for its border."""
    k, x, y = p
    i = min(_H, max(1, 1 + (y - 24) // 8))
    j = min(_W, max(1, 1 + (x - 9) // 4))
    return (k * (_H + 2) + i) * (_W + 2) + j


@cache
def _streets() -> tuple[np.ndarray, Links]:
    fly = np.zeros((_N, _H + 2, _W + 2), bool)
    edges = []
    for k, i, j in np.ndindex(_N, _H, _W):
        p = k, 11 + 4 * j, 27 + 8 * i
        fly[k, i + 1, j + 1] = not doorway(p)
        if i in (0, _H - 1) or j in (0, _W - 1):
            for key in WAY:
                q = stride(p, key)
                if q[0] != k:
                    edges.append((cell(p), cell(q)))
    exits, entrances = np.asarray(edges).T
    return fly, Links(exits, entrances)


@lru_cache(128)
def toward(goal: Place | int) -> bytes:
    """Strides to a landing point, or to a street if the target moves."""
    fly, links = _streets()
    finish = np.zeros_like(fly)
    if isinstance(goal, int):
        finish[goal] = True
    else:
        finish.flat[cell(goal)] = True
    return distances(fly, finish, links).tobytes()
