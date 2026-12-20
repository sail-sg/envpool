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


def distances(
    space: np.ndarray, goal: np.ndarray, stairs: np.ndarray | None = None
) -> np.ndarray:
    """Count eight-way steps to the nearest goal, up to 254.

    Use boolean masks with a closed border so the shifts below can't wrap
    around the map. On a multi-floor map (floor, y, x), mark each stair's
    lower landing. One step takes you up or down at the same (y, x).
    """
    stride = 8 * space.shape[-1]
    level = stride * space.shape[-2]
    up = int.from_bytes(stairs.tobytes(), "little") if stairs is not None else 0
    free = int.from_bytes(space.tobytes(), "little")
    front = int.from_bytes(goal.tobytes(), "little") & free
    costs = (1 << (8 * space.size)) - 1
    for update in range(255, 0, -1):
        if not front:
            break
        costs -= front * update  # Write the whole layer at once.
        free ^= front
        span = front >> 8 | front | front << 8
        neighbors = span >> stride | span | span << stride
        if up:
            neighbors |= ((front & up) << level) | ((front >> level) & up)
        front = neighbors & free
    result = costs.to_bytes(space.size, "little")
    return np.frombuffer(result, np.uint8).reshape(space.shape)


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
