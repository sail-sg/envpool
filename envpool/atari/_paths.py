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


def earlier_visits(tiles: np.ndarray) -> np.ndarray:
    """For each landing, mark earlier stops on the same tile."""
    return np.tril(tiles[:, :, None] == tiles[:, None, :], k=-1)


def first_visits(tiles: np.ndarray) -> np.ndarray:
    """Count each dot or cube only once along each path."""
    return np.logical_not(earlier_visits(tiles).any(axis=2))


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


def mask_bits(mask: np.ndarray) -> int:
    """Pack a mask so the first element is the least significant bit."""
    return int.from_bytes(np.packbits(mask, bitorder="little"), "little")


class Aisles:
    """Plan routes and estimate the chance of meeting an enemy along each aisle."""

    def __init__(
        self,
        junctions: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        xscale: float,
        tick: int,
        lookahead: int,
        reach: int = 2,
    ) -> None:
        """Build from north, east, south and west neighbors (-1 at a wall).

        Distances are in TV lines, after scaling horizontal displacements
        by xscale to account for the players' relative speed along the
        two axes. Adjacent sites are an integer multiple of tick apart.
        """
        self.open = (junctions >= 0).any(1)
        start, toward = np.nonzero(junctions >= 0)
        self.heading = toward
        self.dest = junctions[start, toward]
        self._x, self._y = x[start], y[start]
        self._xscale = xscale
        self._unit = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)])[toward]
        self._tick = tick
        self._lookahead = lookahead

        dx = (x[self.dest] - self._x + 80) % 160 - 80
        lengths = abs(dx) * xscale + abs(y[self.dest] - self._y)
        self.length: np.ndarray = lengths.astype(np.int16)
        edges = np.full_like(junctions, -1)
        edges[start, toward] = np.arange(len(start))
        self.reverse = edges[self.dest, (toward + 2) % 4]
        dead_end = (junctions >= 0).sum(1) == 1

        costs = np.full((len(x), len(x)), 10000, np.int16)
        costs[start, self.dest] = self.length
        np.fill_diagonal(costs, 0)
        for row in np.flatnonzero(self.open):
            np.minimum(costs, costs[row] + costs[:, row, None], out=costs)
        self.dist = costs

        # At a junction an enemy chooses any exit but the way it came.
        dt = self.length // tick
        choices = edges[self.dest]
        legal = (choices >= 0) & (
            (choices != self.reverse[:, None]) | dead_end[self.dest, None]
        )
        self._successors = np.where(legal, choices, -1)
        probability = legal / legal.sum(1, keepdims=True)
        mass = np.zeros((49, len(start), len(x)), np.float32)
        mass[dt, np.arange(len(start)), self.dest] = 1
        for t in range(1, len(mass)):
            for j in range(4):
                prior = mass[np.maximum(0, t - dt), choices[:, j]]
                mass[t] += prior * probability[:, j, None]
        mass[0, np.arange(len(start)), start] = 1
        # Contact is possible when we get there up to a tile early
        # or late. Include encounters midway along a corridor.
        halo = mass.copy()
        for offset in range(1, reach + 1):
            halo[offset:] += mass[:-offset]
            halo[:-offset] += mass[offset:]
        np.minimum(halo, 1, out=halo)
        halo *= 255
        self.contact = halo.astype(np.uint8)

        self._walks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def locate(
        self, x: np.ndarray, y: np.ndarray, h: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project a sprite onto the nearest aisle, favoring its heading."""
        dx = ((x[..., None] - self._x + 80) % 160 - 80) * self._xscale
        dy = y[..., None] - self._y
        vx, vy = self._unit.T
        along = dx * vx + dy * vy
        d = np.clip(along, 0, self.length)
        cost = abs(along - d) + abs(dx * vy - dy * vx)
        edge = (cost + 2 * (self.heading != h[..., None])).argmin(-1)
        return edge, np.take_along_axis(d, edge[..., None], -1)[..., 0]

    def encounters(
        self,
        sites: np.ndarray,
        travel: np.ndarray,
        edges: np.ndarray,
        used: np.ndarray,
        reverse: np.ndarray,
    ) -> np.ndarray:
        """Forecast encounters at each site on our candidate routes.

        Start each enemy partway along its last observed edge. By the
        time we reach a site it will have traveled another `travel` TV
        lines. If it might be going the other way (probability `reverse`),
        consider both headings. Negative travel retraces the edge.
        """

        def chance(aisle: np.ndarray, offset: np.ndarray) -> np.ndarray:
            passed = travel + offset[:, None, None]
            tick = (
                (passed / self._tick)
                .round()
                .astype(int)
                .clip(0, len(self.contact) - 1)
            )
            mass = self.contact[tick, aisle[:, None, None], sites]
            return mass.astype(np.float32) * (1 / 255.0)

        weight = reverse[:, None, None]
        backing_up = travel < 0
        if backing_up.any():
            weight = np.where(backing_up, 1 - weight, weight)
            travel = abs(travel)
        forward = chance(edges, used)
        back = chance(self.reverse[edges], self.length[edges] - used)
        both: np.ndarray = forward * (1 - weight) + back * weight
        return both

    def routes(
        self, edge: int, used: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return walks starting in either direction along the edge."""
        if edge not in self._walks:
            paths = walks(
                self._successors,
                [edge, int(self.reverse[edge])],
                self._lookahead,
            )
            self._walks[edge] = (
                paths,
                first_visits(self.dest[paths]),
                self.length[paths].cumsum(1),
            )
        directions, fresh, lengths = self._walks[edge]
        already = np.where(
            directions[:, 0] == edge, used, self.length[edge] - used
        )
        return directions, fresh, lengths - already[:, None]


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
    space: np.ndarray,
    goal: np.ndarray,
    links: Links | None = None,
    *,
    diagonal: bool = True,
) -> np.ndarray:
    """Count four- or eight-way steps to the nearest goal, up to 254.

    Use boolean masks with a closed border so the shifts below can't wrap
    around the map. Unreachable cells have distance 255.
    """
    stride = space.shape[-1]
    free = mask_bits(space)
    front = mask_bits(goal) & free
    saved = [0] * 8
    # Write 255 - distance, so unvisited cells can start at zero.
    for savings in range(255, 0, -1):
        if not front:
            break
        for bit in _BITS[savings]:
            saved[bit] |= front
        free ^= front
        span = front >> 1 | front | front << 1
        sides = span if diagonal else front
        neighbors = sides >> stride | span | sides << stride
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
