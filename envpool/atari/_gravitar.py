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
    UL,
    UP,
    UR,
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


class _Ship:
    """Follow the hull on screen while steering."""

    def __init__(self, start: np.ndarray, heading: int) -> None:
        """Start at rest in the ring or at the tunnel entrance."""
        self.x = start.astype(float)
        self.v = np.zeros(2)
        self.phase = np.arange(64)
        self.heading = np.full(64, heading)
        self.error = np.zeros(64)
        self.aim = heading

    def _locate(self, frame: np.ndarray) -> tuple[np.ndarray, int]:
        """Locate the ship using the most likely heading."""
        headings = (np.arange(-2, 3) + self.aim) % 16
        score, x, y = _match(frame, self.x, headings)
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

    def _turn(self, heading: int, key: int) -> None:
        """Advance the heading estimates using the stick command."""
        # A held turn advances 47 stops per 64 observations. Track all
        # possible initial phases until the sightings distinguish them.
        turn = int(key in (LEFT, UL)) - int(key in (RIGHT, UR))
        self.phase += 47
        self.heading = (self.heading + turn * (self.phase >= 64)) % 16
        self.phase %= 64
        self.aim = heading + turn

    def in_view(self) -> bool:
        """Is there room to see the whole hull?"""
        return bool(8 <= self.x[0] <= 152 and 7 <= self.x[1] <= 202)

    def _steer(self, heading: int) -> tuple[int, np.ndarray | None]:
        raise NotImplementedError

    def fly(self, frame: np.ndarray) -> int:
        """See how far we drifted before planning our next burn."""
        if not self.in_view():
            return NOOP
        observed, heading = self._locate(frame)
        error = observed - self.x
        self.x += 0.68 * error
        self.v += 0.11 * error
        key, force = self._steer(heading)
        self.x += self.v
        if force is not None:
            self.x += 0.5 * force
            self.v += force
        self._turn(heading, key)
        return key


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
        [125, 169],
        [142, 150],
        [146, 141],
        [146, 105],
        [143, 99],
        [126, 83],
        [111, 69],
        [103, 67],
        [78, 67],
        [68, 72],
        [64, 82],
        [65, 95],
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


def _maneuvers(
    heading: int, turns: np.ndarray, powered: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Predict the thrust as we rotate toward each heading."""
    reach = (np.arange(powered.shape[1]) + 0.5) * 47 / 64
    pose = (heading + np.clip(turns[:, None], -reach, reach)) % 16
    angle = pose.astype(int)
    part = (pose - angle)[..., None]
    thrust = powered[..., None] * (
        _ACCEL[angle] * (1 - part) + _ACCEL[(angle + 1) % 16] * part
    )
    keys = np.array([[NOOP, LEFT, RIGHT], [UP, UL, UR]])
    return keys[powered[:, 0].astype(int), np.sign(turns).astype(int)], thrust


# The ring, sun and reactor base on the three star charts.
_CHARTS = np.array([
    [[74, 130], [81.5, 86], [21, 106]],
    [[81, 130], [51.5, 86], [126, 66]],
    [[82, 104], [111.5, 66], [22, 86]],
])
_TIME = np.arange(1, 53)[:, None]


@lru_cache(None)
def _approaches(heading: int) -> tuple[np.ndarray, ...]:
    """Try accelerating all the way to the base."""
    keys, a = _maneuvers(heading, np.arange(-8, 8), np.ones((16, len(_TIME))))
    return (a.cumsum(1) - 0.5 * a).cumsum(1), keys, a[:, 0]


class _Launch(_Ship):
    """Steer for the earliest predicted crossing of the base."""

    def __init__(self, system: int) -> None:
        """Gravity reverses in alternate galaxies."""
        ring, self.sun, self.base = _CHARTS[system % 3]
        super().__init__(ring, 8)
        self.pull = 0.045 if system % 6 < 3 else -0.045

    def _steer(self, heading: int) -> tuple[int, np.ndarray]:
        gravity = self.pull * np.sign(self.sun - self.x)
        coast = self.x + _TIME * (self.v + 0.5 * _TIME * gravity)
        paths, keys, thrust = _approaches(heading)
        miss = np.linalg.norm(paths + coast - self.base, axis=2)
        cost = _TIME[:, 0] + 0.82 * (miss - 1).clip(min=0) ** 1.5
        path, arrival = divmod(cost.argmin(), len(_TIME))
        if arrival < 2:
            # Coast if we expect to cross within two decisions.
            return NOOP, gravity
        return int(keys[path]), thrust[path] + gravity


@lru_cache(None)
def _burns(heading: int) -> tuple[np.ndarray, ...]:
    """Compare short turns and burns inside the tunnel."""
    times = np.arange(8) + 0.5
    yaw, after, until = np.mgrid[-8:9, :2, :9].reshape(3, -1)
    start = abs(yaw) * after
    # Include coasting (yaw = until = 0).
    keep = (abs(yaw) <= until) & ((after == 0) | (start > 0) & (start < until))
    yaw, start, until = (a[keep] for a in (yaw, start, until))
    powered = (times >= start[:, None]) & (times < until[:, None])
    keys, a = _maneuvers(heading, yaw * 47 / 64, powered)
    effort = 0.02 * abs(yaw) + 0.016 * (until - start)
    return a.sum(1), (a * (8 - times)[:, None]).sum(1), effort, keys, a[:, 0]


class _Spiral(_Ship):
    """Shoot across the last bend and follow the spiral back out."""

    def __init__(self) -> None:
        """Start on the inward leg."""
        super().__init__(np.array([29, 67]), 0)
        self.out = False

    def _steer(self, heading: int) -> tuple[int, np.ndarray | None]:
        route = _OUTBOUND if self.out else _INBOUND
        index = int(((route - self.x) ** 2).sum(1).argmin())
        left = len(route) - index
        speed = 3.2
        if not self.out:
            if left < 32:
                speed = 1.5
            # A shot at heading 3 travels down and right, keeping
            # y - x constant. At 27 it clears the lip of the tunnel
            # and hits the reactor. Line it up as we approach.
            gap = 27 - (self.x[1] - self.x[0])
            closing = self.v[1] - self.v[0]
            if left < 20 and gap <= 5 * closing:
                turn = (3 - heading + 8) % 16 - 8
                if turn:
                    return LEFT if turn > 0 else RIGHT, None
                if gap <= 0:
                    self.out = True
                    return FIRE, None
                return NOOP, None
        else:
            if index < 45:
                speed = 2.2
            if left < 33 and self.v[1] < -0.5:
                # Already flying out through the top.
                return NOOP, None

        # Compare short burns and turns.
        # Score the resulting position after 8 and 16 decisions and
        # how well the coasting velocity follows the next straight.
        change, drift, effort, keys, thrust = _burns(heading)
        near, far = route[
            np.minimum(
                len(route) - 1, (index + speed * np.array([8, 16])).astype(int)
            )
        ]
        midpoint = self.x + self.v * 8 + drift
        coast = (self.v + change) * 8
        end = midpoint + coast
        delta = far - near
        normal = np.array([-delta[1], delta[0]])
        normal /= max(1.0, float(normal @ normal) ** 0.5)

        def miss(error: np.ndarray) -> np.ndarray:
            # Across the course there's a wall. Along it we can make
            # up time by coasting a little longer.
            return (error**2).sum(1) + 2 * (error @ normal) ** 2

        cost = 0.6 * miss(midpoint - near) + miss(end - far)
        cost += 0.75 * ((coast - delta) ** 2).sum(1)
        plan = int((cost + effort).argmin())
        return int(keys[plan]), thrust[plan]


# Sample the same rings on the 84-pixel screen.
_PORTS = ((_CHARTS[:, 0] + 0.5) * 84 / (160, 210)).astype(int)


class Gravitar(JoystickSequence):
    """Activate the reactor and escape through the spiral in each system."""

    task = "Gravitar-v5"

    def _tunnel(self) -> bool:
        # Countdown digits, also present in the two dark galaxies.
        return bool(self.obs[-1, 12:15, 48:54].sum() > 145)

    def _lights(self) -> list[int]:
        frame = self.obs[-1]
        return [
            int(frame[y - 1 : y + 2, x - 1 : x + 2].sum()) for x, y in _PORTS
        ]

    def _launch(self, system: int) -> Iterator[int]:
        ship = _Launch(system)
        for _ in range(60):
            if self._tunnel():
                return
            if not ship.in_view():
                break
            yield ship.fly(self.obs[-1])
        while not self._tunnel() and self._lights()[system % 3] <= 635:
            # If we strayed into another planet, leave through the top.
            yield UF if self.obs[-1, 16:20, 42:46].any() else FIRE

    def play(self) -> Iterator[int]:
        """The next ring lights up when we've escaped."""
        yield FIRE
        system = 0
        while True:
            yield from self._launch(system)
            if self._tunnel():
                ship = _Spiral()
                while self._tunnel():
                    yield ship.fly(self.obs[-1])
                lights = self._lights()
                next_port = int(np.argmax(lights))
                # In a bunker all three ports can be dark.
                if next_port == (system + 1) % 3 and lights[next_port] > 635:
                    system += 1
