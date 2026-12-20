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


"""Catch Lost Luggage's suitcases before they burst."""

from collections.abc import Iterator
from functools import cache
from itertools import product

import numpy as np

from envpool.atari._controller import EIGHT_WAY, NOOP, Atari, direction
from envpool.atari._vision import SpriteLocator

_TINTS = (
    85,
    96,
    107,
    109,
    110,
    115,
    120,
    124,
    127,
    129,
    131,
    132,
    133,
    142,
    148,
)
_EXPOSURES = tuple(product(_TINTS, (-1, 0, 1), range(3)))


@cache
def _scanner() -> SpriteLocator:
    # Photograph of a case, including its handle. A fast, dark case
    # leaves only the overlap of two successive silhouettes.
    bits = np.frombuffer(bytes.fromhex("7848fcfcfcfcfc"), np.uint8)
    case = np.unpackbits(bits).reshape(7, 8)[:, :6]
    photos = []
    for ink, dx, dy in _EXPOSURES:
        tile = np.full((11, 10), 200, np.uint8)
        tile[2:9, 2:8] = np.where(case, ink, 200)
        photos.append(np.maximum(tile, np.roll(tile, (-dy, -dx), (0, 1))))
    return SpriteLocator(np.array(photos))


def _sightings(image: np.ndarray) -> Iterator[tuple[int, int, int, int]]:
    top, left, pose = _scanner()(image)
    seen: list[tuple[int, int]] = []
    for x, y, j in zip(
        (left + 4).tolist(), (top + 8).tolist(), pose.tolist(), strict=True
    ):
        if 73 <= y <= 171 and all(
            abs(x - u) + abs(y - v) >= 6 for u, v in seen
        ):
            seen.append((x, y))
            ink, dx, _ = _EXPOSURES[j]
            yield ink, x, y, dx


# Frame by frame through our next two actions, then further apart.
_AHEAD = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 26, 40, 64])[:, None]
_STEPS = np.array([
    (0, -1),
    (1, -1),
    (-1, -1),
    (1, 0),
    (-1, 0),
    (0, 0),
    (1, 1),
    (-1, 1),
    (0, 1),
])
_RUN = (4, 2)  # Native pixels per frame, from following both workers.


@cache
def _routes(crew: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # If we commit to a direction for four frames and then run freely,
    # which part of the hall is within reach at each future time?
    hall = (22, 95), (136, 153)
    walk = crew + np.minimum(_AHEAD[:, None], 4) * _STEPS * _RUN
    walk = walk.clip(*hall)
    room = np.maximum(_AHEAD[:, None] - 4, 0) * _RUN
    lo = (walk - room).clip(*hall)
    hi = (walk + room).clip(*hall)
    center = np.moveaxis((lo + hi) / 2, -1, 0)
    radius = np.moveaxis((hi - lo) / 2, -1, 0)
    return center, radius, walk[3].T


class LostLuggage(Atari):
    """Meet each suitcase with either of the two workers."""

    task = "LostLuggage-v5"
    actions = (NOOP, *EIGHT_WAY)

    def _reset(self) -> None:
        self._crew = (83, 153)
        self._previous: list[tuple[int, int, int, int]] = []
        self._fall = 0.4

    def _track(self, image: np.ndarray) -> None:
        cases = []
        drop = count = 0
        for ink, x, y, dx in _sightings(image):
            prior = min(
                (
                    (abs(x - u) + y - v, u, v)
                    for shade, u, v, _ in self._previous
                    if shade == ink and abs(x - u) < 7 and v <= y <= v + 10
                ),
                default=None,
            )
            if prior is not None:
                _, u, v = prior
                dx = int(x > u) - int(x < u)
                if v > 73:
                    drop += y - v
                    count += 1
            cases.append((ink, x, y, dx))
        # Cases move intermittently in the first few waves.
        if count:
            self._fall = max(
                3 / 8, self._fall + 0.25 * (drop / (4 * count) - self._fall)
            )
        self._previous = sorted(cases, key=lambda c: -c[2])[:3]

    def move(self, obs: np.ndarray, step: int) -> int:
        """Estimate when we could catch each bag after each first move."""
        speed = self._fall
        self._track(obs[-1])
        (cx, cy), (rx, ry), (left, top) = _routes(self._crew)
        # Break ties by staying up near the belt, to the left of center.
        loss = (8 * top + abs(left - 62)) * 0.004
        for rank, (_, x, y, dx) in enumerate(self._previous):
            projected_y = y + speed * _AHEAD
            projected_x = x + dx * speed * _AHEAD
            # Put a worker under the bag. Center it between them and
            # it can go right through the sixteen-pixel gap.
            across = abs(abs(cx - projected_x) - 8) - rx - 2
            below = abs(projected_y - cy - 9) - ry - 9
            short = np.maximum(across, below)
            effort = 3 * np.maximum(0, short) + 0.04 * short
            late = 6 * np.maximum(projected_y - 170, 0)
            loss += 0.25**rank * (_AHEAD + effort + late).min(axis=0)
        best = loss.argmin()
        self._crew = int(left[best]), int(top[best])
        return direction(*_STEPS[best].tolist())
