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

"""Defend Atlantis by watching ships cross marks on the skyline."""

from collections.abc import Sequence
from functools import cache, lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import FIRE, LF, NOOP, RF, Atari
from envpool.atari._vision import coverage

_COLUMNS = np.arange(84)
# Speeds in native pixels per frame. Tap the named gun as the ship
# crosses the column. Lead a fast ship on its return pass.
_SIGHTS = {
    1: ((47, LF),),
    2: ((25, LF),),
    3: ((28, LF), (47, RF)),
    4: ((36, RF),),
    -1: ((36, RF),),
    -2: ((25, LF),),
    -3: ((59, LF), (47, LF)),
    -4: ((25, RF),),
}
# For speed 3 there's time for a covering shot. That round can meet
# the next attacker even before we'd have had time to react to it.


class Atlantis(Atari):
    """Follow each attacker on a single scanline."""

    task = "Atlantis-v5"
    actions = (NOOP, FIRE, RF, LF)

    def move(self, obs: np.ndarray, step: int) -> int:
        """Check if we just crossed a firing mark."""
        light = obs[-2:, 9]
        light = light * (light >= 64)  # ignore faint dots from spent rounds
        mass = light.sum(axis=1)
        if np.any((mass < 128) | (mass > 2400)):  # empty sky or flash
            return NOOP
        prev, x = (light @ _COLUMNS) / mass
        speed = round((x - prev) * 160 / (4 * 84))
        for mark, gun in _SIGHTS.get(speed, ()):
            if prev < mark <= x or x <= mark < prev:
                return gun
        return NOOP


# Atlantis II keeps accelerating until ships can cross the sky in
# five decisions. Shoot one on its return and a second may already
# be shooting at the city.
type _Shot = tuple[int, int]  # time, gun


class _Flight(NamedTuple):
    """Time of entry into a lane, pixels per frame, and whether it's a Bandit."""

    entry: int
    speed: int
    bandit: bool

    def shifted(self, time: int) -> "_Flight":
        return _Flight(self.entry + time, self.speed, self.bandit)


def _crossing(speed: int) -> int:
    return (144 + (speed < 0) + abs(speed) - 1) // abs(speed)


# Read either a flight (relative to the time of the photo) or the
# eight-frame flashes left in an explosion. An explosion blocks a lane.
type _Sky = dict[bytes, _Flight | int | None]
_ROWS = (8, 16, 25, 33)
_LEVELS = np.maximum(0, (np.arange(256) - 20) // 16).astype(np.uint8)
_GRAY = _LEVELS.tobytes()


def _photos(tracing: str) -> list[np.ndarray]:
    """Trace the lit pixels in a row of gameplay photos."""
    columns = zip(
        *(line.split() for line in tracing.strip().splitlines()), strict=True
    )
    gray = np.array([130, 172, 115, 167, 181, 116, 95, 85], np.float32)[:, None]
    return [gray * (np.array(list(map(list, c))) == "#") for c in columns]


@cache
def _sky() -> list[_Sky]:
    """Read the speed from the streak in a single double exposure."""
    book: list[_Sky] = [{bytes(2 * 84): None} for _ in _ROWS]
    y = coverage(19 + 21 * np.arange(4)[:, None] + np.arange(8), 1, 210)

    def print_strip(
        colors: np.ndarray, x: np.ndarray, labels: Sequence[int | _Flight]
    ) -> None:
        left = x[:, None] + np.arange(colors.shape[1])
        weight = coverage(left, 1, 160)
        weight[left < 8] = 0  # left edge of the TV picture
        strips = colors @ weight
        for row, band, page in zip(_ROWS, y, book, strict=True):
            photos = band[:, row : row + 2].T @ strips
            for half in (0.4999, 0.5001):  # either rounding at a tie
                prints = _LEVELS[(photos + half).astype(np.int16)]
                for photo, label in zip(prints, labels, strict=True):
                    key = photo.tobytes()
                    if page.setdefault(key, label) != label:
                        page[key] = None

    def still(ink: np.ndarray, beats: int) -> None:
        x = np.arange(-5, 160)
        for side in (ink, ink[:, ::-1]):
            print_strip(side, x, [beats] * len(x))

    bomber, tail_a, tail_b, bandit_photo = _photos("""
        #####.....###..  ...............  ...............  .........
        .###.....#...#.  .##............  .##............  ####.....
        ..####..#..#..#  .####..........  .####..........  .#.......
        ...######.###.#  ########.......  ########.......  .##......
        ...######.###.#  .#.#.#.########  ..#.#.#########  #########
        ..####..#..#..#  ##########.....  ##########.....  .##......
        .###.....#...#.  ..#####........  ..#####........  .#.......
        #####.....###..  ######.........  ######.........  ####.....
    """)
    for poses in ((bomber,), (tail_a, tail_b), (bandit_photo,)):
        bandit = poses[0] is bandit_photo
        if not bandit:
            for pose in poses:
                still(pose, 4)  # just hit, frozen for one beat
        for speed, before, after in product(range(1, 8), poses, poses):
            streak = np.pad(before, ((0, 0), (0, speed)))
            streak[:, speed:] = np.maximum(streak[:, speed:], after)
            for v in (speed, -speed):
                age = np.arange(1, _crossing(v))
                start = (
                    (3 if bandit else 1) if v > 0 else (148 if bandit else 144)
                )
                left = start + v * age - max(0, v)
                passes = [_Flight(-n, v, bandit) for n in age.tolist()]
                print_strip(streak if v > 0 else streak[:, ::-1], left, passes)

    burst = _photos("""
        ................  ....#...........  ............#...
        ........#.......  ........#.#...#.  ..#...#.#.#....#
        ....##.......#..  ...#...#.#.#....  .....#...#..#...
        ...#..#.#.#.....  ..#..#..#.#.....  .#..#.#...#.....
        .....#.....#....  ....#..#....#...  .....#.......#..
        ...#..#.#.#..#..  .....#...#....#.  ...#....#.#....#
        ....#..#.#..#...  ...#..#.#..#....  .....#.#.#..#...
        ................  .............#..  ..#...#.......#.
    """)
    for beats, image in enumerate(reversed(burst), 1):
        still(image, beats)
    return book


def _ray(gun: int, frames: int) -> tuple[int, float]:
    """Where the round will be, in native pixels."""
    t = frames - 6  # measured as the shot emerges from the gun
    if gun == RF:
        return 133 - 3 * t, 97 - 2.1 * t
    if gun == LF:
        return 26 + 3 * t, 107.6 - 2.1 * t
    return 75, 97 - 3.2 * t


@cache
def _angles(v: int, lane: int, phase: int) -> tuple[tuple[_Shot, int], ...]:
    """When can each gun hit this ship, relative to its entry into the lane?"""
    hits: dict[_Shot, int] = {}
    for gun, travel in product((RF, LF, FIRE), range(48)):
        x, y = _ray(gun, travel)
        if not 20 <= round(y) - 21 * lane <= 26:
            continue
        for age in range(_crossing(v)):
            when = age - travel
            left = (0 if v > 0 else 144) + v * age
            if (phase + when) % 4 == 0 and left <= x <= left + 16:
                hits.setdefault((when, gun), age)
    return tuple(hits.items())


class _Hit(NamedTuple):
    time: int
    ship: int
    value: float


type _Hits = dict[_Shot, _Hit]


type _Traffic = tuple[tuple[int, _Flight], ...]  # lowest lane first


def _intercepts(
    traffic: _Traffic,
    free: list[int],
    beat: int,
    guns: tuple[int, ...],
    bullets: tuple[_Shot, ...],
) -> _Hits:
    """Project each ship along the empty lanes below it.

    The last flight in traffic is a possible new arrival. Gorgons
    can enter the top lane on a 32-frame beat if it's vacant.
    """
    book: _Hits = {}
    for ship, (altitude, (entry, v, bandit)) in enumerate(traffic):
        unknown = ship == len(traffic) - 1
        if unknown:
            entry = max(0, free[0])
            entry += (beat - entry) % 32
        for lane in range(altitude, 4):
            entry = max(free[lane], entry)
            killed = None
            for (press, gun), age in _angles(v, lane, entry % 4):
                if gun not in guns:
                    continue
                shot, hit = (entry + press, gun), entry + age
                if shot[0] < 0 and (shot not in bullets or hit < -1):
                    continue
                earlier = book.get(shot)
                if earlier is not None and earlier.time <= hit:
                    continue
                # A late hit can still pay the bounty after the
                # death ray has swept across our command post.
                late = lane == 3 and (
                    FIRE not in guns or v * age >= 58 or v * age <= -80
                )
                # How many 32-frame entries will the explosion block?
                lost = (
                    0 if lane or bandit else 1 + age // 32 - _crossing(v) // 32
                )
                bounty = (10 if bandit else 1) * (1 if gun == FIRE else 2)
                prize = 32 + 1.7 * bounty + 10 * bandit - 0.07 * hit
                defense = prize + 0.75 * lane - 4.5 * (lane == 3) - 13.5 * late
                bid = defense - 4.5 * lost
                value = max(0.0, bid) * (0.85 if unknown else 1.0)
                book[shot] = _Hit(hit, ship, value)
                if shot[0] < 0 and (killed is None or killed > hit):
                    killed = hit
            if killed is not None:
                free[lane] = killed + 33 - (killed - beat) % 8
                break
            entry += _crossing(v)
            free[lane] = entry + 1
    return book


def _gains(
    book: _Hits, bullets: tuple[_Shot, ...], guns: tuple[int, ...]
) -> list[float]:
    """Compare shooting now to waiting one more decision."""
    # Each ship can pay once. Discount the shots we'll lose
    # while both rounds are in the air.
    covered = {book[q].ship for q in bullets if q in book}
    # At most one slot is occupied when we get a choice.
    reload = 0
    if bullets:
        (q,) = bullets
        reload = book[q].time + 1 if q in book else q[0] + 56

    def future(ready: int, exclude: set[int]) -> float:
        best: dict[int, float] = {}
        for (press, _), hit in book.items():
            if press >= ready and hit.ship not in exclude:
                best[hit.ship] = max(hit.value, best.get(hit.ship, 0.0))
        return sum(best.values())

    wait = future(4, covered)
    gains = []
    for g in guns:
        aim = book.get((0, g))
        if aim and aim.ship not in covered:
            paid = covered | {aim.ship}
            value, delay = aim.value + 4.5, aim.time
        else:
            paid, value, delay = covered, 0.0, 56
        next_tap = max(8, min(delay + 1, reload))
        gains.append(value - 0.045 * delay + future(next_tap, paid) - wait)
    return gains


@lru_cache(4096)
def _fire(
    traffic: _Traffic,
    vacancy: tuple[int, ...],
    bullets: tuple[_Shot, ...],
    beat: int,
    speed: int,
    tower: bool,
) -> int:
    """Two rounds can be in the air. What hits would it cost us to fire?"""
    guns = (RF, LF, FIRE) if tower else (RF, LF)
    returns = []
    # The next intruder could enter from either side.
    for v in (speed, -speed):
        fleet = traffic + ((0, _Flight(0, v, False)),)
        book = _intercepts(fleet, list(vacancy), beat, guns, bullets)
        returns.append(_gains(book, bullets, guns))
    best, button = 0.001, NOOP
    east, west = returns
    for g, x, y in zip(guns, east, west, strict=True):
        value = 0.25 * min(x, y) + 0.375 * (x + y)
        if value > best:
            best, button = value, g
    return button


def _in_air(sky: np.ndarray, age: int, gun: int) -> bool:
    # Check the expected dot. For instance, between waves the stick
    # may not actually have fired the cannon.
    if age == 4:
        return True  # emerging from the gun
    if age > 52:
        return False
    x, y = _ray(gun, age - 2)
    if x < 8 or x >= 160 or y < 7:
        return age <= (36 if gun == FIRE else 52)
    u, w = int((x + 0.5) * 84 / 160), int((y + 0.5) * 84 / 210)
    return bool(sky[w - 1 : w + 2, u].any())


class Atlantis2(Atari):
    """Keep the city standing through the fastest waves."""

    task = "Atlantis2-v5"
    actions = Atlantis.actions

    def _empty(self, ready: int) -> None:
        # In an empty lane, keep the time it'll reopen.
        self._air: list[_Flight | int] = [ready] * 4
        self._queues: list[list[_Flight]] = [[] for _ in _ROWS]
        self._rounds: list[_Shot] = []
        self._ready = ready

    def _reset(self) -> None:
        self._empty(0)
        self._seen = [-1] * 4
        self._beat: int | None = None
        self._speed = 1

    def _survey(self, lane: int, now: int, stamp: _Flight | int | None) -> None:
        sky = self._air[lane]
        line = self._queues[lane]
        if isinstance(sky, _Flight):
            leaves = sky.entry + _crossing(sky.speed)
            if leaves <= now:
                if lane < 3 and not isinstance(stamp, int):
                    # Keep sight of ships that have left the screen. They
                    # turn up one lane lower as soon as it opens.
                    self._queues[lane + 1].append(sky._replace(entry=leaves))
                sky = leaves + 1
            elif stamp is None and now - self._seen[lane] > 8:
                sky = now

        if isinstance(stamp, _Flight):
            current = stamp.shifted(now)
            if sky != current:
                for j, expected in enumerate(line):
                    if (
                        expected[1:] == current[1:]
                        and expected.entry <= current.entry
                    ):
                        del line[j]  # ships can overtake each other
                        break
            sky = current
            self._seen[lane] = now
            if not lane:
                self._beat = current.entry % 32
                self._speed = max(
                    self._speed, min(5, abs(current.speed) - current.bandit)
                )
        elif stamp is not None and self._beat is not None:
            if isinstance(sky, int) and line and max(sky, line[0].entry) <= now:
                line.pop(0)  # hit before we even saw it move
            sky = now - (now - self._beat) % 8 + 8 * stamp + 1
        if isinstance(sky, int):
            while line and max(sky, line[0].entry) < now - 12:
                line.pop(0)
        self._air[lane] = sky

    def move(self, obs: np.ndarray, step: int) -> int:
        """Decide whether to wait for a better shot."""
        t = step * 4
        image = obs[-1]
        # A Bandit explosion clears the sky.
        if image[10, 2] > 200 and self._beat is not None:
            if obs[-2, 10, 2] <= 200:
                self._empty(t + 32 - (t - 1 - self._beat) % 8)
            return NOOP

        self._rounds = [
            (p, g) for p, g in self._rounds if _in_air(image, t - p, g)
        ]
        for lane, y in enumerate(_ROWS):
            strip = image[y : y + 2].tobytes().translate(_GRAY)
            # A ship in the photo is one frame behind the controls.
            self._survey(lane, t - 1, _sky()[lane].get(strip))

        if self._beat is None or t < self._ready or len(self._rounds) >= 2:
            return NOOP
        traffic = []
        free = [0] * 4
        for j in reversed(range(4)):
            air, line = self._air[j], self._queues[j]
            if isinstance(air, _Flight):
                free[j] = air.entry - t
                traffic.append((j, air.shifted(-t)))
            else:
                floor = min(t, line[0].entry) if line else t
                free[j] = max(air, floor) - t
            traffic.extend((j, f.shifted(-t)) for f in line)
        gun = _fire(
            tuple(traffic),
            tuple(free),
            tuple((p - t, g) for p, g in self._rounds),
            (self._beat - t) % 32,
            self._speed,
            bool(np.ptp(image[46, 38:42]) > 12),
        )
        if gun:
            self._rounds.append((t, gun))
            self._ready = t + 8
        return gun
