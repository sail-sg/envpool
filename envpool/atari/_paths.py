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

"""Plan paths through Atari playfields."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from envpool.atari._controller import NOOP


def reflect[T: (float, np.ndarray)](value: T, low: float, high: float) -> T:
    """Fold an unobstructed trajectory at each wall it would have crossed."""
    span = high - low
    return high - abs((value - low) % (2 * span) - span)


def first_visits(tiles: np.ndarray) -> np.ndarray:
    """Count each dot or cube only once along each path."""
    same = tiles[:, :, None] == tiles[:, None, :]
    return np.logical_not(np.tril(same, k=-1).any(axis=2))


def walks(neighbors: np.ndarray, start: list[int], length: int) -> np.ndarray:
    """Enumerate paths from any starting node, skipping negative links."""
    paths = np.array(start)[:, None]
    for _ in range(length - 1):
        steps = neighbors[paths[:, -1]]
        i, j = np.nonzero(steps >= 0)
        paths = np.column_stack((paths[i], steps[i, j]))
    return paths


def bit_range(start: int, stop: int) -> int:
    """Mark positions from start up to, but excluding, stop."""
    return (1 << stop) - (1 << start)


def shift_bits(mask: int, offset: int) -> int:
    """Move every marked position by a signed offset."""
    return mask << offset if offset >= 0 else mask >> -offset


def _bitmap(mask: np.ndarray) -> int:
    return int.from_bytes(np.packbits(mask, bitorder="little"), "little")


class Links:
    """One-step connections such as stairs or tunnels."""

    def __init__(self, depart: np.ndarray, arrive: np.ndarray) -> None:
        """Use flat cell indices. For a two-way trip, supply both edges."""
        self._ends = 0
        self._from: dict[int, int] = {}
        for a, b in zip(depart.tolist(), arrive.tolist(), strict=True):
            self._ends |= 1 << b
            self._from[b] = self._from.get(b, 0) | (1 << a)

    def predecessors(self, reached: int) -> int:
        """Places from which we can reach this layer in one move."""
        cells = 0
        pending = reached & self._ends
        # Each landing is visited at most once in the whole search.
        while pending:
            end = pending.bit_length() - 1
            cells |= self._from[end]
            pending ^= 1 << end
        return cells


# Use one bit per map cell in the search. Eight bitmaps hold the result.
_POWERS = np.array([1 << k for k in range(8)], np.uint8)
_BITS = [tuple(k for k in range(8) if depth & (1 << k)) for depth in range(256)]


def distances(
    space: np.ndarray, goal: np.ndarray, links: Links | None = None
) -> np.ndarray:
    """Count eight-way steps to the nearest goal, up to 254.

    Use boolean masks with a closed border so the shifts below can't wrap
    around the map. Unreachable cells have distance 255.
    """
    stride = space.shape[-1]
    free = _bitmap(space)
    front = _bitmap(goal) & free
    saved = [0] * 8
    # Write 255 - distance, so unvisited cells can start at zero.
    for savings in range(255, 0, -1):
        if not front:
            break
        for bit in _BITS[savings]:
            saved[bit] |= front
        free ^= front
        span = front >> 1 | front | front << 1
        neighbors = span >> stride | span | span << stride
        if links is not None:
            neighbors |= links.predecessors(front)
        front = neighbors & free
    width = (space.size + 7) // 8
    bits = b"".join(k.to_bytes(width, "little") for k in saved)
    planes = np.frombuffer(bits, np.uint8).reshape(8, width)
    bits_by_cell = np.unpackbits(planes, axis=1, bitorder="little")
    # Label eight cells at a time. The weighted sum for each cell
    # fits in its own byte, so there's no carry into the next one.
    values = (_POWERS @ bits_by_cell.view(np.uint64)).view(np.uint8)
    return (255 - values[: space.size]).reshape(space.shape)


@dataclass(frozen=True)
class Jump:
    """Each set bit in takeoffs(t) allows a safe jump starting at frame t."""

    takeoffs: Callable[[int], int]
    steps: int  # Decisions until we're back on foot.
    distance: int
    action: int


def crossing(
    clear: Callable[[int], int],
    start: int,
    goal: int,
    move: int,
    decisions: range,
    jump: Jump | None = None,
) -> list[int] | None:
    """Find the earliest safe crossing on the given decision clock.

    clear(t) marks places we're safe to stand or advance from in frame t.
    Number positions along the course, one bit per frame's walking distance.
    """
    if start >= goal:
        return []
    stride = decisions.step
    reached = 1 << start
    walked = [0]
    land = [0] * (jump.steps if jump else 1)
    for n, t in enumerate(decisions, 1):
        stay = run = reached
        for i in range(t, t + stride):
            allowed = clear(i)
            stay &= allowed
            run = (run & allowed) << 1
        walked.append(run)
        land.append(
            (reached & jump.takeoffs(t)) << jump.distance
            if reached and jump
            else 0
        )
        reached = stay | run | land[n]
        if reached.bit_length() > goal:
            break
        if not reached and not any(land[n + 1 :]):
            return None
    else:
        return None

    point = 1 << (reached.bit_length() - 1)
    path = [move] * n
    while n:
        if point & walked[n]:
            point >>= stride
        elif jump and point & land[n]:
            point >>= jump.distance
            n -= jump.steps - 1
            path[n - 1] = jump.action
        else:
            path[n - 1] = NOOP
        n -= 1
    return path
