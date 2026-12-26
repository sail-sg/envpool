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

"""Collect Venture's treasures and get them safely back out of each room."""

from collections.abc import Iterator

import numpy as np

from envpool.atari._controller import NOOP, Atari, direction, with_fire
from envpool.atari._paths import distances, reflect
from envpool.atari._venture_route import (
    DEPTH,
    DX,
    DY,
    MOVE,
    Motion,
    Plan,
    X,
    Y,
    exposure,
    nearest,
    route,
    shrink,
)
from envpool.atari._venture_screen import (
    GUARD,
    TREASURE,
    View,
    enlarge,
    figures,
    gate,
    spares,
)
from envpool.atari._vision import associate

_STEPS = np.arange(DEPTH + 1)[None, :, None]
_GUARD_TRAVEL = 0.75 * _STEPS[:, :, 0].astype(np.float32)
# In a room the archer takes about four paces per three decisions.
_ARRIVAL = np.rint(np.arange(DEPTH) * 0.75).astype(int)
_FLIGHT = np.arange(1, 61)


class _Guards:
    def __init__(self, wall: np.ndarray) -> None:
        self.wall = wall
        # Center, velocity, role and number of missed sightings.
        self._last = np.empty((0, 6), int)

    @property
    def live(self) -> np.ndarray:
        """Which of the tracks can still move and be shot."""
        return self._last[:, None, 4] == GUARD

    def _blocked(self, sites: np.ndarray) -> np.ndarray:
        x, y = np.moveaxis(sites.clip(0, [159, 104]), -1, 0)
        return np.asarray(self.wall[y, x])

    def watch(self, sites: np.ndarray, roles: np.ndarray) -> np.ndarray:
        """Track through flicker and predict movement up to the next wall."""
        old, velocity = self._last[:, :2], self._last[:, 2:4]
        error = (old + velocity)[:, None] - sites
        dist2 = (error * error).sum(2)

        pairs, missing, new = associate(
            len(old),
            len(sites),
            (
                (dist2[i, j], i, j, None)
                for i, j in zip(*np.where(dist2 <= 25), strict=True)
            ),
        )
        now = [
            (*sites[j], *(sites[j] - old[i]), roles[j], 0) for i, j, _ in pairs
        ]
        now.extend((*sites[j], 0, 0, roles[j], 0) for j in new)
        for i in missing:
            age = self._last[i, 5]
            if age < 7:
                pos = old[i] + velocity[i]
                now.append((*pos, *velocity[i], self._last[i, 4], age + 1))
        self._last = np.array(now, int).reshape(-1, 6)
        motion = self._last[:, None, 2:4]
        np.clip(motion, -1, 1, out=motion)
        route = self._last[:, None, :2] + _STEPS * motion
        hit = self._blocked(route)
        last = (hit.argmax(1) - 1).clip(0)
        until = np.where(hit.any(1), last, DEPTH)
        return np.take_along_axis(
            route, np.minimum(_STEPS, until[:, None, None]), 1
        )

    def shots(
        self, patrol: np.ndarray, sites: np.ndarray, aim: np.ndarray, delay: int
    ) -> Iterator[tuple[int, int, int]]:
        """Find the first guard an arrow would hit in each direction."""
        ray = sites[:, None] + MOVE[aim, None] * _FLIGHT[:, None]
        visible = ~np.maximum.accumulate(self._blocked(ray), 1)

        when = np.minimum(DEPTH, (_FLIGHT + 3) // 4 - 1 + delay)
        error = abs(ray[:, None] - patrol[None, :, when]).max(3)
        live = self.live
        hits = (error <= 2) & visible[:, None] & live & (_FLIGHT >= 4)
        distance = np.where(hits, _FLIGHT, 100).min(2)
        for i, guard in enumerate(distance.argmin(1)):
            if aim[i] != 8 and (reach := distance[i, guard]) != 100:
                yield int(guard), int(reach), i


def _danger(
    center: np.ndarray,
    patrol: np.ndarray,
    radius: int | np.ndarray,
    cost: float,
) -> np.ndarray:
    x, y = center
    a, b = patrol.transpose(2, 0, 1)[..., None, None]
    clearance = np.maximum(abs(x + DX - a), abs(y + DY - b)).astype(np.float32)
    return np.square(np.maximum(0, radius - clearance)) * cost


def _steer(
    center: np.ndarray,
    seen: np.ndarray,
    previous: np.ndarray,
    votes: np.ndarray,
) -> np.ndarray:
    # If we overlap a wall, include the move back to clear space.
    correction = center - seen
    bias = previous + 2 * np.clip(correction, -4, 4)
    move = MOVE[(votes - 0.01 * (MOVE @ bias)).argmin()]
    return np.asarray(np.sign(move + 3 * np.sign(correction)))


def shape(floor: np.ndarray, room: int) -> np.ndarray:
    """See a room in miniature, even when it fills the screen."""
    inside = floor == room
    positions = np.nonzero(inside)
    centers = [
        axis.min() + (np.arange(1, 32, 2) * (np.ptp(axis) + 1)) // 32
        for axis in positions
    ]
    return inside[np.ix_(*centers)]


class _Hall:
    """Plan the remaining crossings, including which way to leave each room."""

    def __init__(self, view: View, first: np.ndarray) -> None:
        self._moving = MOVE[-1]
        self.view = view
        doors = (view.floor == 0) & ~view.tiles
        dots = enlarge((view.floor == 1) | doors)
        dots &= np.roll(dots, 1, axis=0)  # The cursor spans two TV lines.
        self._entries = view.doors + view.inward
        x, y = self._entries.T
        dots[y, x] = True
        self._walk = np.array([
            route(dots, (X == i) & (Y == j))[0] for i, j in self._entries
        ])

        # Each time we return, all six monsters are back at their spawns.
        # How soon could any of them reach each spot in the hall?
        dot, beasts = view.dots(first, self._moving)
        lanes = shrink(dots, 5, 4)
        nearest_lane, _ = nearest(lanes.tobytes())
        origins = nearest_lane[tuple(beasts.clip(0, [159, 104]).T[::-1])]

        goals = np.zeros_like(lanes)
        goals[tuple(origins.T[::-1])] = True
        reach = shrink(distances(lanes, goals), 7, 5, outside=255)
        dots[:, [0, -1]] = False
        self._cost = self._walk + 6 * exposure(dots, reach, self._entries)
        self._paths = dots
        self._memo: dict[frozenset[int], np.ndarray] = {}
        self._todo = frozenset(view.rooms)
        self._dot = dot if dot is not None else np.array([80, 89])
        self.land()

    def _tour(self, rooms: frozenset[int]) -> np.ndarray:
        """Price a tour from each possible starting door."""
        if rooms not in self._memo:
            if rooms:
                x, y = self._entries.T
                stops = self._cost[:, y, x] + self._rest(rooms)[:, None]
                self._memo[rooms] = stops.min(0)
            else:
                self._memo[rooms] = np.zeros(len(self._entries))
        return self._memo[rooms]

    def _rest(self, rooms: frozenset[int]) -> np.ndarray:
        prices = np.full(len(self._entries), np.inf)
        for room in rooms:
            can_use = self.view.rooms == room
            # The treasure room lets us out through either of *its* doors.
            remaining = self._tour(rooms - {room})[can_use]
            prices[can_use] = remaining.min() * 0.6
        return prices

    def land(self, cleared: int | None = None) -> None:
        """Step back into the hall."""
        if cleared is not None:
            self._todo -= {cleared}
        self._guards = _Guards(~self._paths)
        self._plan: Plan | None = None

    def entered(self, room: View) -> int:
        """Match the inside of the room to its shape on the miniature."""
        here = shape(room.floor, room.rooms[0])
        sectors = set(map(int, self.view.rooms))
        return min(
            sectors,
            key=lambda n: np.count_nonzero(here ^ shape(self.view.floor, n)),
        )

    def exits(self, room: int, view: View) -> np.ndarray:
        """Price the next hall crossing if we take each exit."""
        keep = self.view.rooms == room
        legs = self._tour(self._todo - {room})[keep]
        prices = dict(
            zip(map(tuple, self.view.inward[keep]), legs, strict=True)
        )
        walk = np.array([prices.get(tuple(d), 0) for d in view.inward])
        return 1.25 * (walk - walk.min())

    def play(self, image: np.ndarray) -> int:
        if not self._todo:
            return NOOP

        dot, beasts = self.view.dots(image, self._moving)
        if dot is not None:
            self._dot = dot
        x, y = self._dot
        if self._plan is None:
            fare = self._rest(self._todo)
            fare += self._cost[:, y, x] - self._walk[:, y, x]
            cost = (self._walk + fare[:, None, None]).min(0)
            doors = self._walk[np.isfinite(fare)].min(0) == 0
            self._plan = Plan(cost, self._paths, finish=doors)

        forecast = self._guards.watch(beasts, np.zeros(len(beasts), int))
        center = self._plan.nearest[y, x]
        near = _danger(center, forecast[:, 1:], 11, 2)
        votes = self._plan.costs(center, near.max(0, initial=0), 0)
        this = _steer(center, self._dot, self._moving, votes)
        self._moving = this
        return direction(*this)


class _Chamber:
    def __init__(
        self, view: View, first: np.ndarray, prize: np.ndarray
    ) -> None:
        self.view, self._prize = view, prize
        x, y = prize
        self._patch = np.s_[
            (y - 2) * 4 // 5 : (4 * (y + 2) + 4) // 5,
            (x - 2) * 21 // 40 : (21 * (x + 2) + 39) // 40,
        ]
        stamp = first[self._patch]
        self._bright = stamp == stamp.max()
        self._score = first[3:7, 3:23].copy()
        self.got = False
        self.collected = False
        self._near = False
        self._open = enlarge(view.floor > 1)
        self._motion = Motion(shrink(self._open, 8, 6))

    def play(self, image: np.ndarray) -> int:
        face = self.view.face(image)
        if face is None:
            return NOOP
        at = self._motion.locate(face)

        if not self.collected:
            close = abs(at - self._prize).max()
            self._near |= bool(close < 12)
            if self._near:
                # Turn for the exit as soon as the score moves. For
                # a few frames our face can still hide the prize.
                # We haven't banked it until we see the empty spot.
                dark = image[self._patch][self._bright] == 0
                self.collected = bool(dark.any())
                changed = not np.array_equal(image[3:7, 3:23], self._score)
                self.got = self.collected or bool(close < 12 and changed)
        return self._choose(at, image)

    def _choose(self, at: np.ndarray, image: np.ndarray) -> int:
        raise NotImplementedError

    def _paths(
        self, free: np.ndarray, fares: np.ndarray, narrow: bool = False
    ) -> tuple[Plan, Plan]:
        # Connect each door to the walking space along its center line.
        # Include the cost of the next hall crossing in the way out.
        walking = free.copy()
        gates = []
        for (x, y), (dx, dy) in zip(
            self.view.doors, self.view.inward, strict=True
        ):
            along = (X - x) * dx + (Y - y) * dy
            across = (X - x) * dy + (Y - y) * dx
            lane = (across == 0) & (abs(along) < 10)
            self._motion.free |= lane
            walking |= lane
            gates.append(lane & (along <= -6))

        x, y = self._prize
        near = np.maximum(abs(X - x), abs(Y - y))
        close = near <= near[free].min() + (0 if narrow else 2)
        get, off_path = route(free, close)

        departures = [route(walking, hole) for hole in gates]
        costs, bumps = np.array(departures).swapaxes(0, 1)
        leave = (costs + fares[:, None, None]).min(0)
        if narrow:
            return (
                Plan(get, free, finish=get == 0),
                Plan(leave, walking, finish=costs.min(0) == 0),
            )

        # In a fight we'll sometimes have to leave our preferred route.
        clearance = distances(np.pad(np.ones_like(free), 1), np.pad(~free, 1))[
            1:-1, 1:-1
        ]

        def plan(length: np.ndarray, away: np.ndarray) -> Plan:
            fees = 3 * away - 0.015 * clearance + 0.075 * length
            return Plan(length, self._motion.free, fees)

        return plan(get, off_path), plan(leave, bumps.min(0))


class _Electric(_Chamber):
    """Watch for a gap between a pillar and a moving bar."""

    def __init__(
        self, view: View, first: np.ndarray, fares: np.ndarray
    ) -> None:
        super().__init__(view, first, np.array([80, 52]))
        # Stay out of the area swept by the short bars at either end.
        ends = ((20 <= Y) & (Y < 37)) | ((67 <= Y) & (Y < 84))
        vertical = (68 <= X) & (X < 92) & ends
        # Go around a pillar. Don't try to walk through an oncoming bar.
        between = (abs(abs(X - 80) - 28) <= 2) & (abs(Y - 52) < 6)
        floor = shrink(self._open & ~(vertical | between), 8, 6)
        self._routes = self._paths(floor, fares, narrow=True)
        self._offset = 0
        self._outward = 1

    def _choose(self, at: np.ndarray, image: np.ndarray) -> int:
        if (start := gate(image)) is not None:
            offset = start - 95
            if self._offset != offset:
                self._outward = 1 if self._offset < offset else -1
            self._offset = offset

        # In the time it takes us to walk a pixel, the bar moves one too.
        phase = self._offset * self._outward
        predicted = 97 + reflect(phase + np.arange(1, DEPTH + 1), 0, 24)
        plan = self._routes[self.got]
        center = plan.nearest[tuple(at[::-1])]
        x, y = center
        distance = abs(abs(x + DX - 80) - (predicted[:, None, None] - 80))
        overlap = np.minimum(7.5 - distance, 9.5 - abs(y + DY - 52))
        cost = (np.maximum(0, overlap) * 30).astype(np.float32)
        votes = plan.costs(center, cost, self._motion.paces)
        go = _steer(center, at, self._motion.action, votes)
        self._motion.action = go
        return direction(*go)


class _Guarded(_Chamber):
    def __init__(
        self,
        view: View,
        first: np.ndarray,
        prize: np.ndarray,
        fares: np.ndarray,
    ) -> None:
        super().__init__(view, first, prize)
        self._routes = self._paths(shrink(self._open, 9, 7), fares)
        self._guards = _Guards(enlarge(view.tiles))
        self._facing = 8  # No direction yet
        self._cooldown = 0

    def _fight(self, at: np.ndarray, patrol: np.ndarray) -> tuple[int, int]:
        """Compare dodging with taking a shot now or turning to aim."""
        plan = self._routes[self.got]

        def vote(near: np.ndarray) -> np.ndarray:
            cost = near.max(0, initial=0)[_ARRIVAL]
            return plan.costs(at, cost, self._motion.paces)

        # A live guard may turn. Widen its predicted path up to impact.
        radius = 13 + self._guards.live * _GUARD_TRAVEL
        danger = _danger(at, patrol, radius[:, :, None, None], 0.62)
        evade = vote(danger)
        go = int(evade.argmin())
        best, flight = evade[go], 0
        if self._cooldown > 0 or not len(patrol):
            return go, flight

        now = self._guards.shots(patrol, at[None], np.array([self._facing]), 0)
        facing = np.array([*range(8), self._facing])
        aim = self._guards.shots(patrol, at + MOVE, facing, 1)
        for delay, shots in enumerate((now, aim)):
            for guard, gap, heading in shots:
                # Allow movement through the turn the arrow arrives.
                # The body still hurts if we touch it.
                impact = delay + gap // 4
                risks = danger.copy()
                risks[guard, impact:] = danger[guard, impact : impact + 1]
                hit = vote(risks) - (6 if self.got else 0)

                # The further the shot, the less we rely on hitting.
                price = evade + (hit - evade) / (1 + gap / 40) + 0.08 * delay
                step = heading if delay else int(price.argmin())
                if price[step] < best:
                    best, go = price[step], step
                    flight = 0 if delay else gap
        return go, flight

    def _choose(self, at: np.ndarray, image: np.ndarray) -> int:
        sites, role = figures(image)
        enemies = role != TREASURE
        patrol = self._guards.watch(sites[enemies], role[enemies])
        self._cooldown -= 1
        step, flight = self._fight(at, patrol)
        if step != 8:
            self._facing = step
        self._motion.action = MOVE[step]
        cmd = direction(*self._motion.action)
        if flight:
            self._cooldown = max(2, flight // 4)
            return with_fire(cmd)
        return cmd


class Venture(Atari):
    """Read the dungeon, tour its rooms and fight for each treasure."""

    task = "Venture-v5"

    def _reset(self) -> None:
        self._hall: _Hall | None = None
        self._picture: View | None = None
        self._player: _Hall | _Chamber | None = None
        self._room = 0
        self._lives = 0

    def _zoom(self, image: np.ndarray, lives: int) -> bool:
        hall = self._hall
        if hall and hall.view.matches(image):
            # Dying with the treasure sends us back to the hall too.
            escaped = (
                isinstance(self._player, _Chamber)
                and self._player.collected
                and lives >= self._lives
            )
            hall.land(self._room if escaped else None)
            self._picture = hall.view
            self._player = hall
        else:
            view = View(image, hall.view.ink if hall else 0)
            if len(set(view.rooms)) != (4 if view.overhead else 1):
                return False
            self._picture = view
            if hall is None or view.overhead:
                self._hall = self._player = _Hall(view, image)
            else:
                self._room = hall.entered(view)
                self._player = None
        self._lives = lives
        return True

    def move(self, obs: np.ndarray, step: int) -> int:
        """Switch between the miniature and close-up as we cross a doorway."""
        if not step:
            return NOOP  # See both halves of the flickering picture.
        image = obs[-1]
        lives = spares(image)
        if self._picture is None or not self._picture.matches(image):
            if self._picture and self._picture.matches(obs[-2]):
                return NOOP
            if not self._zoom(image, lives):
                return NOOP
        self._lives = max(self._lives, lives)

        if self._player is None:
            view = self._picture
            assert view and self._hall
            fares = self._hall.exits(self._room, view)
            if gate(image) is not None:
                self._player = _Electric(view, image, fares)
            else:
                sites, role = figures(image)
                prizes = sites[role == TREASURE]
                if not len(prizes):
                    return NOOP
                self._player = _Guarded(view, image, prizes[0], fares)

        return self._player.play(image)
