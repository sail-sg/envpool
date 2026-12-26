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

"""Fly from the phone booth. Walk all the way back to the Daily Planet."""

from collections import Counter
from collections.abc import Iterator

import numpy as np

from envpool.atari import _metropolis as city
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
    JoystickSequence,
)

_STONES = ((14, 42, 175), (7, 117, 175), (9, 80, 175))
_GAP = (1, 90, 151)
_WANTED = (
    2,
    16,
    4,
    1,
    8,
    32,
)  # Mugshots across the top, in order of suit color.
_HEADS = np.arange(18, 60, 8) * 84 // 160


def _walk(a: city.Place, b: city.Place) -> float:
    return abs(a[1] - b[1]) / 4 + abs(a[2] - b[2]) / 8


def _near(a: city.Place, b: city.Place) -> bool:
    return a[0] == b[0] and abs(a[1] - b[1]) <= 4 and abs(a[2] - b[2]) <= 7


class Superman(JoystickSequence):
    """Chase by sight. Check the wanted poster after each trip to jail."""

    task = "Superman-v5"

    def _cape(self) -> Iterator[int]:
        # The city flashes blue during the title. Start on that beat.
        while self.obs[-1, 13, 0] == 64:
            yield NOOP
        for _ in range(3):
            yield NOOP
        # An eight-pixel drop on two consecutive clear frames tells
        # us which of the next three commands gets the extra stride.
        last: set[tuple[int, int]] = set()
        rhythm = 0
        while city.street(self.obs[-1]) != _GAP[0]:
            poses = {
                (p.left, p.top)
                for p in city.sightings(self.obs[-1])
                if p.who == city.CAPE
            }
            if any((x, y - 8) in last for x, y in poses):
                rhythm = (2 - self.step) % 3
            last = poses
            yield RIGHT
        # Clark saw the accident. Return to the booth to suit up.
        while True:
            yield LEFT
            phase = (self.step + rhythm) % 3
            k = city.street(self.obs[-1])
            for n, x, y, d in city.sightings(self.obs[-1]):
                if n == city.CAPE and k is not None and phase:
                    self._pos = self._previous = (k, x + 8, y)
                    self._phase, self._face = phase, d
                    self._wanted, self._poster = 63, 63
                    self._visited = Counter[int]()
                    self._checked = [-1] * len(city.CENTERS)
                    self._last: dict[int, tuple[int, city.Place]] = {}
                    self._satellite: tuple[int, city.Place] | None = None
                    self._held: int | None = None
                    return

    def _track(self, key: int) -> None:
        frame = self.obs[-1]
        street = city.street(frame)
        figures = city.sightings(frame) if street is not None else ()
        before = self._pos
        mid = city.stride(before, key)
        shown = before if self._phase == 0 else mid
        self._face = city.DX.get(key, self._face)
        if self._phase == 2:
            older, self._previous = before, mid
            k, x, y = city.stride(mid, key)
        else:
            older, self._previous = self._previous, before
            k, x, y = mid
            capes = [(s.left + 8, s.top) for s in figures if s.who == city.CAPE]
            if capes:
                u, v = min(capes, key=lambda p: abs(p[0] - x) + abs(p[1] - y))
                x, y = u, y if y == 27 and v == 29 else v
        if street is not None and shown[0] == k:
            k = street
        self._pos = k, x, y
        self._phase = (self._phase + 1) % 3

        # Wait for the poster to stop flickering.
        mask = int((frame[3, _HEADS] != frame[3, 2]) @ (1 << np.arange(6)))
        if street is not None and mask == self._poster:
            self._wanted = mask
        self._poster = mask
        if street is None:
            return
        self._visited[city.cell(self._pos)] += 1
        if self._phase == 1:
            self._checked[street] = self.step
        for person, u, v, facing in figures:
            if person == city.KRYPTONITE:
                self._satellite = self.step, (street, u + 4, v + 8)
                continue
            if person in (city.CAPE, city.CLARK):
                continue
            # In this exposure a passenger hangs from where we were
            # two strides ago. Lois and a fugitive both prevent a pickup.
            hand = older[1] + (7 if facing == 1 else -17)
            if (
                self._phase == 1
                and abs(u - hand) < 2
                and abs(v - older[2] - 1) < 2
            ):
                self._held = person
            elif person < 6:
                self._last[person] = self.step, (street, u + 4, v)

    def _press(self, key: int, n: int = 1) -> Iterator[int]:
        for _ in range(n):
            yield key
            self._track(key)
            while city.indoors(self.obs[-1]):
                yield UR
                self._track(UR)

    def _steer(self, goal: city.Place, chase: bool = False) -> int:
        cost = city.toward(goal[0] if chase else goal)

        def fee(key: int) -> float:
            at = self._pos
            total = 0.0
            for weight in (0.25, 1.0) if self._phase == 2 else (1.0,):
                at = city.stride(at, key)
                i = city.cell(at)
                close = at[0] == goal[0]
                distance = float(cost[i])
                if chase:
                    distance = _walk(at, goal) if close else 100 + distance
                else:
                    fine = 0.71 if close and distance < 5 else 0.001
                    distance += fine * (_walk(at, goal) - distance)
                total += weight * (distance + 0.5 * min(16, self._visited[i]))
                if not (chase and close and at[0] != city.PLANET):
                    total += 24 * city.doorway(at)
                if self._satellite:
                    t, (k, u, v) = self._satellite
                    if self.step - t <= 4 and at[0] == k:
                        # Leave room for the satellite to move towards us too.
                        gap = max(abs(u - at[1]), abs(v - at[2] - 8) / 2)
                        total += weight * 0.85 * max(0, 17 - gap) ** 2
            return total

        return min(city.WAY, key=fee)

    def _fly(self, goal: city.Place) -> Iterator[int]:
        self._visited.clear()
        for _ in range(128):
            if _near(self._pos, goal):
                return
            yield from self._press(self._steer(goal))

    def _build(self, source: city.Place) -> Iterator[int]:
        yield from self._fly(source)
        yield from self._fly(_GAP)
        for _ in range(20):
            dx = self._pos[1] - _GAP[1]
            if self._face < 0 and abs(dx) <= 3:
                break
            yield from self._press(
                LEFT if dx + 3 >= 4 * (1 + (self._phase == 2)) else RIGHT
            )
        # Alight facing upstream, leave the span in the gap, take off.
        yield from self._press(NOOP, 3)
        yield from self._press(UR, 4)

    def _jail(self) -> Iterator[int]:
        poster = self._wanted
        self._visited.clear()
        for _ in range(72):
            if self._wanted != poster or _near(self._pos, city.JAIL):
                break
            yield from self._press(self._steer(city.JAIL))
        for _ in range(6):
            if self._wanted != poster:
                break
            yield from self._press(DL if self._phase == 2 else DR)
        self._held = None
        self._visited.clear()

    def _sighting(self, local: bool) -> int | None:
        options = []
        i = city.cell(self._pos)
        for n, (when, spot) in self._last.items():
            same = spot[0] == self._pos[0]
            age = self.step - when
            if self._wanted & _WANTED[n] and age <= (
                12 if local and not same else 65
            ):
                reach = (
                    _walk(self._pos, spot)
                    if same
                    else 15 + city.toward(spot[0])[i]
                )
                options.append((reach + 0.15 * age - 4 * (n == 5), n))
        return min(options)[1] if options else None

    def _chase(self, who: int) -> Iterator[int]:
        seen, spot = self._last[who]
        if not _near(self._pos, spot) or self.step - seen < 5:
            yield from self._press(self._steer(spot, True))
            return
        k, x, y = spot
        d, edge = min(
            (x - 11, LEFT),
            (155 - x, RIGHT),
            ((y - 27) // 2, UP),
            ((197 - y) // 2, DOWN),
        )
        if d < 17:
            for _ in range(7):
                spot = city.stride(spot, edge)
                if spot[0] != k:
                    self._last[who] = seen, spot
                    return
        elif self.step - seen <= 11:
            yield from self._jail()
        self._last.pop(who, None)

    def _arrest(self, hint: city.Place | int | None) -> Iterator[int]:
        since, poster = self.step, self._wanted
        tip = city.CENTERS[hint] if isinstance(hint, int) else hint
        dest = None
        while self._wanted == poster:
            if self._held == city.LOIS:
                yield from self._fly((self._pos[0], 118, 145))
                yield from self._press(NOOP, 7)
                yield from self._press(UL if self._face > 0 else UR, 4)
                self._held = None
            elif self._held is not None:
                yield from self._jail()
            elif (person := self._sighting(tip is not None)) is not None:
                yield from self._chase(person)
            else:
                if tip and self._checked[tip[0]] >= since:
                    tip = None
                if tip:
                    goal = tip
                else:
                    k = self._pos[0]
                    i = city.cell(self._pos)
                    if dest is None or dest[0] == k:
                        dest = min(
                            city.CENTERS,
                            key=lambda p: (
                                city.toward(p)[i]
                                + 2 * self._checked[p[0]]
                                + 300 * (p[0] == k)
                            ),
                        )
                    goal = dest
                yield from self._press(self._steer(goal))
        self._held = None

    def _bridge(self) -> Iterator[int]:
        yield from self._cape()
        self._launch = self._pos[1]
        for stone in _STONES:
            yield from self._build(stone)

    def _file(self) -> Iterator[int]:
        self._visited.clear()
        while not any(
            p.who == city.CLARK for p in city.sightings(self.obs[-1])
        ):
            key = (
                DR if _near(self._pos, city.BOOTH) else self._steer(city.BOOTH)
            )
            yield from self._press(key)
        # ALE can end the game at a station. Walk overland so even
        # in that version Clark gets to file his story.
        while True:
            yield UR if city.street(self.obs[-1]) == city.PLANET else DR

    def play(self) -> Iterator[int]:
        """Repair three spans, arrest everyone on the poster and file."""
        yield from self._bridge()
        reports = iter(_TIPS.get(self._launch, ()))
        while self._wanted:
            yield from self._arrest(next(reports, None))
        yield from self._file()


# Streets worth checking after a delivery. If we know where someone
# was seen, fly in near that intersection. Skip a tip as soon as
# we've checked the street. None means to patrol without a tip.
#
# Starting on the flash leaves four departure positions as we emerge
# from the booth. From each, I tried different first streets, noted
# where new suspects appeared and tried going straight there on my
# next game. Keep the trips that got us back to jail sooner.
_TIPS: dict[int, tuple[city.Place | int | None, ...]] = {
    36: (
        (6, 91, 140),
        (15, 10, 172),
        (20, 10, 140),
        17,
        (17, 26, 180),
        (14, 42, 144),
    ),
    38: ((13, 56, 172), None, (4, 26, 144), 0, 10, (7, 52, 164)),
    40: (11, (14, 62, 190), 2, 14, 11, 1),
    44: ((20, 91, 160), 14, (9, 131, 132), 5, None, (3, 13, 136)),
}
