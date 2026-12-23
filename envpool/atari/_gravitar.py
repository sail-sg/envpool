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


"""Steer to each reactor, ignite it, then fly back out of the spiral."""

from collections.abc import Iterator
from functools import lru_cache

import numpy as np

from envpool.atari._controller import (
    FIRE,
    LEFT,
    NOOP,
    RIGHT,
    UF,
    UP,
    JoystickSequence,
)
from envpool.atari._vision import bitmap, coverage

# Silhouettes photographed while turning in place. Heading zero points
# down. Each click left advances one of the 16 headings.
_TILES = bitmap(
    "001c1c0808080808 00041c0c04040404 0008183028080404 001010181e262000 "
    "0020203c3c202000 000020261e181010 0004040828301808 00040404040c1c04 "
    "0008080808081c1c 0020202020303820 00202010140c1810 0000046478180808 "
    "0004043c3c040400 0008081878640400 0010180c14102020 0020383020202020",
    (16, 8, 8),
)


def _film(screen: int, period: int, span: int) -> np.ndarray:
    """Project the hull at each subpixel offset of the 84-pixel image."""
    centers = np.arange(period, 2 * period)
    weights = coverage(centers[:, None] + np.arange(-4, 4), 1, screen)
    sample = centers[:, None] * 84 // screen + np.arange(-span, span + 1)
    return np.take_along_axis(weights, sample[:, None], axis=2).transpose(
        0, 2, 1
    )


_HULLS = np.rint(
    162
    * _film(210, 5, 2)[None, :, None]
    @ _TILES[:, None, None]
    @ _film(160, 40, 3)[None, None].swapaxes(-1, -2)
).astype(np.int16)
_DX, _DY = [z.ravel() for z in np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))]
_IX, _IY = [z.ravel() for z in np.meshgrid(np.arange(-3, 4), np.arange(-2, 3))]


def _match(
    frame: np.ndarray, position: np.ndarray, headings: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match a ship within two pixels of the inertial prediction."""
    x = _DX + int(round(position[0]))
    y = _DY + int(round(position[1]))
    photo = frame[
        (y * 2 // 5)[:, None] + _IY, (x * 21 // 40)[:, None] + _IX
    ].astype(np.int16)
    tiles = _HULLS[headings[:, None], y % 5, x % 40].reshape(
        len(headings), len(x), -1
    )
    # Pooling can add strokes from the previous pose, so penalize
    # missing strokes more heavily than extra ones.
    diff = tiles - photo
    score = np.maximum(diff, 0).sum(2) + 0.25 * np.minimum(abs(diff), 45).sum(2)
    score += 0.85 * ((x - position[0]) ** 2 + (y - position[1]) ** 2)
    return score, x, y


class _Compass:
    """Estimate rotation phase by voting across successive ship images."""

    def __init__(self) -> None:
        """At the tunnel entrance the ship points down."""
        self.phase = np.arange(64)
        self.heading = np.zeros(64, dtype=int)
        self.error = np.zeros(64)
        self.aim = 0

    def observe(
        self, frame: np.ndarray, position: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Locate the ship using the most likely heading."""
        headings = (np.arange(-2, 3) + self.aim) % 16
        score, x, y = _match(frame, position, headings)
        # Occlusion can make every fit poor. Leave untested headings
        # at the maximum penalty even when the best fit is that bad.
        penalty = np.full(16, 74.0)
        penalty[headings] = np.minimum(74, score.min(1) - score.min())
        self.error += penalty[self.heading]
        vote = np.bincount(
            self.heading,
            weights=np.exp((self.error.min() - self.error) / 12),
            minlength=16,
        )
        i = int(vote[headings].argmax())
        j = int(score[i].argmin())
        return np.array([x[j], y[j]], float), int(headings[i])

    def turn(self, heading: int, key: int) -> None:
        """Advance the heading estimates using the stick command."""
        # A held turn advances 47 stops per 64 observations. Track all
        # possible initial phases until the sightings distinguish them.
        turn = int(key == LEFT) - int(key == RIGHT)
        self.phase += 47
        self.heading = (self.heading + turn * (self.phase >= 64)) % 16
        self.phase %= 64
        self.aim = heading + turn


_HALF = np.array([0, 0.5, 0.5, 1, 1, 1, 0.5, 0.5])
_HORIZONTAL = np.concatenate((_HALF, -_HALF))
_ACCEL = 0.172 * np.stack((_HORIZONTAL, np.roll(_HORIZONTAL, -4)), 1)


# The same spiral recurs with the lights out. Sample its centerline
# every pixel to give velocity and lookahead a common unit.
def _course(*, outbound: bool) -> np.ndarray:
    path = np.array([
        [28, 66],
        [27, 96],
        [26, 119],
        [27, 137],
        [31, 148],
        [52, 167],
        [63, 175],
        [76, 177],
        [115, 177],
        [127, 171],
        [144, 152],
        [146, 141],
        [146, 105],
        [143, 99],
        [126, 83],
        [111, 69],
        [103, 67],
        [78, 67],
        [66, 73],
        [62, 85],
        [62, 102],
        [75, 118],
        [79, 127],
    ])

    if outbound:
        # Stay above the lip of the chamber until the tail is clear.
        path[15:18] = [[129, 81], [115, 66], [100, 64]]
        path = np.vstack((path[::-1], [30, 33]))
    else:
        # Approach the upper right bend wide on the way in.
        path[12:14, 0] += 3
    lengths = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    arc = np.arange(lengths[-1] + 1)
    return np.stack([np.interp(arc, lengths, coord) for coord in path.T], 1)


_OUTBOUND = _course(outbound=True)
_INBOUND = _course(outbound=False)


@lru_cache(None)
def _burns(heading: int) -> tuple[np.ndarray, ...]:
    """Try coasting or turning, then thrusting in the time left."""
    turn = (np.arange(16) - heading + 8) % 16 - 8
    delay = abs(turn) * 1.36
    duration = np.minimum(np.arange(9), np.maximum(0, 8 - delay[:, None]))
    keep = np.diff(duration, axis=1, prepend=0) > 0
    keep[heading, 0] = True  # Turning without thrust costs more than coasting.
    aim, n = np.nonzero(keep)
    burn = duration[aim, n]
    velocity = _ACCEL[aim] * burn[:, None]
    drift = velocity * (8 - delay[aim] - burn / 2)[:, None]
    effort = 0.016 * burn + 0.02 * delay[aim]
    first = np.array([RIGHT, UP, LEFT])[1 + np.sign(turn[aim])]
    first[burn == 0] = NOOP
    return velocity, drift, effort, first


@lru_cache(None)
def _waypoints(outbound: bool, cruise: float) -> np.ndarray:
    """Choose targets 8 and 16 moves ahead from each point in the tunnel."""
    path = _OUTBOUND if outbound else _INBOUND
    speed = np.full(len(path), cruise)
    if outbound:
        speed[:45] = min(cruise, 2.31)
    else:
        speed[-45:] = 1.05
        speed[-26:] = 0.65

    def bend(radius: int) -> np.ndarray:
        i = np.arange(radius, len(path) - radius)
        offset = np.zeros_like(path)
        offset[i] = (path[i - radius] + path[i + radius]) / 2 - path[i]
        return offset

    # Brake before tight turns. Measure the distance from the center of
    # the tunnel to the chord we'd fly if we cut across the corner.
    deviation = np.linalg.norm(bend(20), axis=1)
    coming = np.array([deviation[i : i + 30].max() for i in range(len(path))])
    speed = np.minimum(speed, np.sqrt(60 / np.maximum(coming, 0.02)))
    # Approach wide, then cut gently inside as the bend gets closer.
    line = path + 0.7 * bend(5) - 0.1 * bend(10)
    ahead = np.arange(len(path))[:, None] + speed[:, None] * [8, 16]
    return line[ahead.astype(int).clip(max=len(path) - 1)]


class _Pilot:
    """Steer by looking ahead on the centerline and correcting drift."""

    def __init__(self, speed: float, gain: float, brake: float) -> None:
        """Start at rest just inside the entrance."""
        self.x = np.array([29.0, 67.0])
        self.v = np.zeros(2)
        self.speed = speed
        self.gain = gain
        self.brake = brake
        self.out = False
        self.firing = False
        self.shots = 0

    def fly(self, observed: np.ndarray, heading: int) -> int:
        """Correct for drift and steer toward the next bend."""
        error = observed - self.x
        self.x += 0.68 * error
        self.v += self.gain * error
        route = _OUTBOUND if self.out else _INBOUND
        index = int(((route - self.x) ** 2).sum(1).argmin())
        left = len(route) - index
        if (
            not self.out
            and left < 14
            and self.x[1] > 115
            and self.x[1] + 6 * max(0, self.v[1]) > 123
        ):
            self.firing = True
        if self.firing:
            # Drift across the firing line, pointing right at the core.
            self.x += self.v
            turn = (4 - heading + 8) % 16 - 8
            if (self.x[1] >= 126 and not turn) or self.shots >= 7:
                self.out = True
                self.firing = False
            if turn:
                return LEFT if turn > 0 else RIGHT
            if self.x[1] >= 123:
                self.shots += 1
                return FIRE if self.shots % 2 else NOOP
            return NOOP
        if self.out and left < 33 and self.v[1] < -0.5:
            # Turning through the exit would rotate the next ship too.
            self.x += self.v
            return NOOP

        # Compare short burns after turning to each possible heading.
        # Score the resulting position after 8 and 16 decisions and
        # how well the coasting velocity follows the next straight.
        change, drift, effort, keys = _burns(heading)
        near, far = _waypoints(self.out, self.speed)[index]
        midpoint = self.x + self.v * 8 + drift
        velocity = self.v + change
        end = midpoint + velocity * 8
        cost = 0.6 * ((midpoint - near) ** 2).sum(1) + ((end - far) ** 2).sum(1)
        cost += self.brake * 64 * ((velocity - (far - near) / 8) ** 2).sum(1)
        key = int(keys[(cost + effort).argmin()])
        if key == UP:
            self.x += 0.6 * _ACCEL[heading]
            self.x += self.v
            self.v += _ACCEL[heading]
            return UP
        self.x += self.v
        return key


# Up to two burns (heading, duration) per solar system. Reverse gravity
# in the second and fourth galaxies requires a different approach.
_BURNS = (
    ((12, 16),),
    ((5, 22),),
    ((12, 7), (13, 19)),
    ((8, 2), (10, 25)),
    ((8, 9), (7, 22)),
    ((9, 1), (10, 22)),
)
_PORTS = ((52, 39), (52, 42), (41, 43))


class Gravitar(JoystickSequence):
    """Activate the reactor and escape through the spiral in each system."""

    task = "Gravitar-v5"
    cruise = (2.8, 0.098438, 0.7634)
    sprint = (2.91, 0.0795, 0.7316)

    def _tunnel(self) -> bool:
        # Countdown digits, also present in the two dark galaxies.
        return bool(self.obs[-1, 12:15, 48:54].sum() > 145)

    def _lights(self) -> list[int]:
        frame = self.obs[-1]
        return [
            int(frame[y - 1 : y + 2, x - 1 : x + 2].sum()) for y, x in _PORTS
        ]

    def _launch(
        self, system: int, phase: int | None, retry: bool
    ) -> Iterator[int]:
        start = self.step
        heading = 8
        burns = _BURNS[system % 6]
        if system % 12 == 6:
            burns = ((12, 18), (13, 10))
        elif system and system % 12 == 0:
            # On later laps, coast a beat longer to let gravity pull
            # us up before we cross the first base.
            burns = ((12, 15),)
        for aim, duration in burns:
            while (
                heading != aim and not self._tunnel() and self.step - start < 40
            ):
                turn = 1 if (aim - heading) % 16 < 8 else -1
                key = LEFT if turn > 0 else RIGHT
                if phase is None:
                    # At the first port, and on short turns after a collision,
                    # read the heading against the launch ring itself.
                    yield key
                    poses = np.array([heading, (heading + turn) % 16])
                    origin = ((74, 130), (81, 130), (82, 104))[system % 3]
                    score, _, _ = _match(self.obs[-1], np.array(origin), poses)
                    heading = int(poses[score.min(1).argmin()])
                else:
                    # Don't turn near a timing boundary. A crash can restart
                    # the rotation clock, so on a retry choose a beat that
                    # works both with and without that restart.
                    elapsed = 47 * (self.step - start)
                    clock = (phase + elapsed) % 64
                    if min(clock, 64 - clock, abs(clock - 17)) <= 1 or (
                        retry
                        and (clock < 19 or not 19 <= (47 + elapsed) % 64 <= 61)
                    ):
                        yield NOOP
                    else:
                        yield key
                        if clock >= 17:
                            heading = (heading + turn) % 16
            for _ in range(duration):
                if self._tunnel():
                    return
                yield UP
        while not self._tunnel():
            if self.step - start < 66:
                yield NOOP
            elif self._lights()[system % 3] > 635:
                return
            else:
                # Leave a planet through the top if we overshot the base.
                yield UF if self.obs[-1, 16:20, 42:46].any() else FIRE

    def play(self) -> Iterator[int]:
        """Use the turn timing learned in the tunnel for the next launch."""
        yield FIRE
        phase = None
        retry = False
        system = 0
        while True:
            yield from self._launch(system, phase, retry)
            if not self._tunnel():
                phase = None
                continue
            pilot = _Pilot(*(self.sprint if system % 6 == 5 else self.cruise))
            compass = _Compass()
            while self._tunnel():
                # Leave room for the full matching window. Keep the clock
                # moving through a collision, even if the ship disappears.
                heading, key = compass.aim, NOOP
                if 8 <= pilot.x[0] <= 152 and 7 <= pilot.x[1] <= 202:
                    point, heading = compass.observe(self.obs[-1], pilot.x)
                    key = pilot.fly(point, heading)
                compass.turn(heading, key)
                yield key
            phase = int(compass.phase[compass.error.argmin()])
            # Each successive portal is in a different place. If we
            # reappear at the same one, we still need to clear this base.
            retry = int(np.argmax(self._lights())) != (system + 1) % 3
            if not retry:
                system += 1
            elif system % 6 == 5:
                phase = None
