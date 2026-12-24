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

"""Rescue Lyssa in Krull.

Intercept the frontmost Slayer at the wedding. At the center of the
web, watch for a brief glint over one of the eight doors. Ride to the
castle, dig under the left corner of Lyssa's cell, then throw the
Glaive at the Beast. A rescue takes us back to the wedding.

We learned the quest, including where to look for the glint, from
https://www.atariage.com/2600/manuals_old/krull.html. We measured the
motion of the strands and practiced the final throw in our own games.
"""

from collections.abc import Iterator
from functools import cache
from math import gcd

import numpy as np

from envpool.atari._controller import (
    FIRE,
    NOOP,
    UP,
    JoystickSequence,
    direction,
    with_fire,
)
from envpool.atari._vision import coverage, playfield_residual, window_reduce

_WEDDING, _RIDE, _WEB, _CASTLE = range(4)


def _scene(f: np.ndarray) -> int:
    if np.count_nonzero(f[25:65:8, 9::8] == 40) >= 30:
        return _WEDDING
    if f[67, 2] == 71:
        return _RIDE
    if f[10, 41] > 128:  # Top of the cocoon, even after a spider bite.
        return _WEB
    return _CASTLE


# Horizontal positions are in TV pixels, vertical positions in
# pairs of scanlines unless we need the slope of a spear.
_X = (np.arange(83) + 1) * 160 / 84
_AISLE = ((np.arange(47) + 24) * 105 / 84)[:, None]
_STRANDS = ((np.arange(57) + 13) * 105 / 84)[:, None]


def _figure(
    weights: np.ndarray, x: int, y: int, *, web: bool = False
) -> tuple[int, int]:
    # Favor a silhouette near our last sighting, but allow a fresh
    # detection farther away (e.g. after a respawn).
    rows, rate, cap = (_STRANDS, 16, 28) if web else (_AISLE, 8, 32)
    gap = abs(_X - x) + abs(rows - y)
    i, j = divmod(int((weights - rate * np.minimum(gap, cap)).argmax()), 83)
    return round(float(_X[j])), round(float(rows[i, 0]))


def _steer(gap: float, tolerance: int) -> int:
    return int(gap > tolerance) - int(gap < -tolerance)


def _lance(sky: np.ndarray) -> tuple[float, float, int] | None:
    # Three bright pixels in a line with sky on at least one side.
    rays = []
    for d in (-1, 0, 1):
        light = (
            sky[1:-1, 1:-1] + sky[:-2, 1 - d : 83 - d] + sky[2:, 1 + d : 83 + d]
        )
        rays.append(light[:, 2:-2] - np.minimum(light[:, 4:], light[:, :-4]))
    signal = np.stack(rays)
    k, r, c = map(int, np.unravel_index(signal.argmax(), signal.shape))
    if signal[k, r, c] < 150:
        return None
    slope = k - 1
    return (c + 3.5) * (160 / 84) + 3 * slope, (r + 19.5) * 2.5 + 3, slope


# Stand still, four compass directions, then diagonals.
_U, _V = np.asarray((
    (0, 0),
    (0, -1),
    (1, 0),
    (-1, 0),
    (0, 1),
    (1, -1),
    (-1, -1),
    (1, 1),
    (-1, 1),
)).T

# A glint can last just one observation. Look for a vertical arm
# attached to a hot center to distinguish it from the spider.
_CENTER = np.array((12, 29, 49, 66))
_ARM = _CENTER + (-1, 1, -1, 1)
_LIGHT = np.array((214, 144, 191, 191))[:, None]
_EDGE = np.array((50, 144, 97, 97))[:, None]

_SPINDLES = np.array((55, 79, 103))
_SILK = slice(6, 70)
_STRIDE = 4 / 3
_PERIOD = 24


@cache
def _silk() -> np.ndarray:
    # Match the slopes of the three moving diamonds. We may only
    # see part of a diamond in one observation.
    rows = np.arange(16, 174)
    radius = np.arange(32, 56)[:, None, None]
    half_width = radius - abs((rows[:, None] + 1) // 2 - 49)
    cols = np.concatenate(
        (_SPINDLES - half_width, _SPINDLES + half_width), axis=2
    )
    lines = coverage(rows, 1, 210).T[_SILK] @ coverage(cols, 1, 160).sum(2)
    edges = playfield_residual(lines.reshape(-1, 84)).reshape(_PERIOD, -1)
    return edges / np.linalg.norm(edges, axis=1, keepdims=True)


def _silk_phase(f: np.ndarray) -> int:
    return int((_silk() @ f[_SILK].astype(np.float32).ravel()).argmax())


# Ground positions where Colwyn can land, one walking step apart.
_ROWS = (np.arange(15, 65) * 4 / 3)[:, None]
_COLS = np.arange(12, 106) * 4 / 3


@cache
def _strand_risk() -> np.ndarray:
    phase = np.arange(32, 56)[:, None, None]
    half_width = phase - abs(_ROWS - 4 - 49)
    # A strand across our body can make both the stick and the
    # jump button unresponsive and sweep us into the wrong door.
    gap = np.minimum.reduce([
        abs(_COLS - center - side * half_width)
        for center in _SPINDLES
        for side in (-1, 1)
    ])
    return (3 * (gap <= 5) + (gap <= 6)).astype(np.int16)


@cache
def _travel(pace: int, side: int, height: int, later: bool) -> np.ndarray:
    if side:
        edge = (_COLS >= 139) if side > 0 else (_COLS <= 16.5)
    else:
        edge = abs(_COLS - 80) < 4
    door = edge & (abs(_ROWS - height) <= 3)
    posts = ((_COLS < 22) | (_COLS > 136)) & ~door
    risk = _strand_risk() + (2 * posts).astype(np.int16)
    # Leave room to land above the exit. Drifting into the top strand
    # cost us the return trip from the Widow.
    if later and height > 28:
        risk += 32 * (_ROWS < 24)

    phases, rows, cols = risk.shape
    times = np.full((phases, rows + 2, cols + 16), 255, np.int16)
    web = times[:, 1:-1, 8:-8]
    web[:, door] = 0

    # Work backwards from the exit. Walking lets us move one cell
    # in any direction. In a jump we can steer eight cells horizontally.
    # A whole turn without finding a shorter route means we're done.
    cycles = gcd(_PERIOD, pace)
    for start in range(cycles):
        phase, stable = start, 0
        while stable < _PERIOD // cycles:
            walk = times[phase, :, 7:-7]
            for _ in range(2):
                walk = window_reduce(walk, 2, 2, np.minimum)
            phase = (phase - pace) % _PERIOD
            jump = times[(phase + 8 * pace) % _PERIOD, 1:-1]
            for extent in (16, 2):
                jump = window_reduce(jump, 1, extent, np.minimum)
            cost = np.minimum(1 + walk, 8 + jump) + risk[phase]
            best = web[phase]
            stable = 0 if np.any(cost < best) else stable + 1
            np.minimum(cost, best, out=best)
    return web.astype(np.uint8)


@cache
def _landings(
    remaining: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    moves = [(x, 0, remaining) for x in range(-remaining, remaining + 1)]
    if remaining == 8:  # Still on foot.
        moves[:0] = [(x, y, 1) for x in (0, -1, 1) for y in (0, -1, 1)]
    dx, dy, steps = np.array(moves).T
    return dx * _STRIDE, dy * _STRIDE, steps


_SPIDER_X = (np.arange(81) + 2) * (160 / 84)
_SPIDER_Y = (np.arange(61)[:, None] + 10) * 1.25


class _Crossing:
    """Cross the web to the cocoon or the door that lit up."""

    def __init__(self, rescues: int) -> None:
        self.pace = 1 + rescues // 2
        self.later = rescues > 0
        self.phase = -1
        self.motion = 0.0
        self.spider = 80.0, 48.0
        self.vx = self.vy = 0.0
        self.takeoff = -100
        self.ground = 20
        self.heading = 0, 0

    def watch(self, f: np.ndarray, web: np.ndarray) -> None:
        light = window_reduce(web, 2, 4, np.add)
        x, y = self.spider
        cost = np.minimum(25, abs(_SPIDER_X - x) + abs(_SPIDER_Y - y))
        i, j = divmod(int((light - 12 * cost).argmax()), 81)
        u, v = float(_SPIDER_X[j]), float(_SPIDER_Y[i, 0] + 1)
        if abs(u - x) + abs(v - y) < 6:
            self.vx = 0.75 * self.vx + 0.25 * (u - x)
            self.vy = 0.75 * self.vy + 0.25 * (v - y)
        else:
            self.vx *= 0.6
            self.vy *= 0.6
        self.spider = u, v

        phase = _silk_phase(f)
        if self.phase >= 0:
            delta = (phase - self.phase + 12) % _PERIOD - 12
            self.motion = max(-4, min(4, 0.6 * self.motion + delta))
            if self.pace * self.motion < 0 and abs(self.motion) > 1:
                self.pace *= -1
        self.phase = phase

    def _clearance(
        self,
        x: int,
        y: int,
        a: np.ndarray,
        b: np.ndarray,
        steps: np.ndarray,
    ) -> np.ndarray:
        u, v = self.spider
        dx = a - 0.4 * steps * self.vx
        dy = b - 0.4 * steps * self.vy
        # Check both midway up in the air and at the landing.
        halfway = np.maximum(abs(x + dx / 2 - u), abs(y + dy / 2 - v - 4) * 1.2)
        landing = np.maximum(abs(x + dx - u), abs(y + dy - v) * 1.2)
        return np.where(steps > 1, np.minimum(halfway, landing), landing)

    def step(
        self, x: int, y: int, side: int, height: int, t: int, margin: int
    ) -> int:
        age = t - self.takeoff
        if age < 8:
            lift = (0, 2, 5, 5, 5, 5, 5, 2)[age]
            if age < 2 or abs(y + lift - self.ground) <= 3:
                y = self.ground
            else:  # We pressed fire but didn't leave the ground.
                self.takeoff, age = -100, 8
        airborne = age < 8
        if side * (x - 79) > 54 and abs(y - height) <= 6:
            return direction(side, height - y)

        dx, dy, steps = _landings(8 - age if airborne else 8)
        u, v = x + dx, y + dy
        col, row = u.clip(16, 140), v.clip(20, 85.5)
        i = np.rint(row * 0.75).astype(int) - 15
        j = np.rint(col * 0.75).astype(int) - 12
        phase = (self.phase + steps * self.pace) % _PERIOD
        eta = steps + _travel(self.pace, side, height, self.later)[phase, i, j]

        outside = abs(row - v) + abs(col - u)
        bitten = np.maximum(0, margin - self._clearance(x, y, dx, dy, steps))
        wrong = (abs(u - 78) > 61) & (
            (side * (u - 78) <= 0) | (abs(v - height) >= 7)
        )
        direct = abs(80 + 66 * side - u) + abs(height - v)
        turn = abs(np.sign(dx) - self.heading[0]) + abs(
            np.sign(dy) - self.heading[1]
        )
        cost = (
            eta
            + 2 * outside
            + 0.2 * turn
            + 5 * bitten
            + 12 * wrong
            + 0.067 * direct
        )
        k = cost.argmin()
        self.heading = int(np.sign(dx[k])), int(np.sign(dy[k]))
        action = direction(*self.heading)
        if not airborne and steps[k] > 1:
            self.ground, self.takeoff = y, t
            return with_fire(action)
        return action


class Krull(JoystickSequence):
    """Follow Colwyn through the wedding, web and castle."""

    task = "Krull-v5"
    _via_gaps: bool | None

    def _fence(self) -> Iterator[int]:
        x, row = 78, 80
        facing = 1
        spear = None
        seen = swung = -10
        while True:
            field = self.obs[-1, 18:70].astype(np.int16) - 40
            # Find Lyssa by the flare of her dress. Mask her out when
            # looking for Colwyn's narrower head, shoulders and boots.
            body = field.copy()
            skirt = window_reduce(body, 2, 4, np.add)
            i, j = divmod(int(skirt.argmax()), 81)
            bride = round((j + 2) * 160 / 84)
            if skirt[i, j] > 560:
                body[max(0, i - 4) : i + 2, j : j + 4] = 0
            light = window_reduce(np.minimum(body, 104), 2, 2, np.add)
            shape = (light[:-4] + light[2:-2] + light[4:]).astype(float)
            shape[:-2] -= 0.65 * light[6:]
            x, row = _figure(shape, x, row)
            y = 2 * row

            # The Slayers wear dim armor and run straight at the bride.
            metal = np.minimum(field[:-1], 20) - 3 * np.maximum(
                0, field[:-1] - 50
            )
            mail = window_reduce(metal, 8, 2, np.add)
            r, c = np.nonzero(mail >= 144)
            dx, dy, swing = 0, -int(y > 138), False
            if c.size:
                cols, feet = _X[c], (24 + r) * 2.5 - 5
                k = (
                    3 * (170 - feet) + abs(cols - bride) - 0.015 * mail[r, c]
                ).argmin()
                side = _steer(cols[k] - x, 2) or facing
                across = cols[k] - x + 2 * side
                down = max(138, feet[k] + 19) - y
                dx, dy = _steer(across, 2), _steer(down, 3)
                swing = (
                    self.step - swung >= 3 and max(abs(across), abs(down)) < 14
                )
                if swing:
                    swung = self.step
                    if not dx and facing != side:
                        dx = side
                facing = dx or facing

            fresh = _lance(field[:25].clip(0))
            if fresh:
                spear, seen = fresh, self.step
            if spear and self.step - seen <= 2 and spear[1] >= 58:
                # Spears fly along the line the Slayer held them in.
                # Stay clear without giving up the interception if we can.
                sx, sy, slope = spear
                line = sx + slope * (y - 8 - max(85, sy))
                away = (x + 7.2 * _U).clip(17, 139) - line - slope * 3.6 * _V
                risk = 16 + abs(slope) * 6 - abs(away)
                crossing = (x - line) * away < 0
                risk = np.maximum(risk, crossing * min(4, abs(x - line)))
                k = (abs(dx - _U) + abs(dy - _V) + 5 * risk).argmin()
                dx, dy = _U[k], _V[k]
            key = direction(dx, dy)
            yield with_fire(key) if swing else key

    def _web(self, rescues: int, bitten: bool, reserves: int) -> Iterator[int]:
        x, y = 22, 82
        last, drift = 20, 0.0
        jumped = visited = -100
        inward = False
        guide = _Crossing(rescues)

        if bitten:
            # Jump clear of the starting strand.
            yield FIRE
        # With few men left, take the next gap we can cross from the
        # centre. After a bite we're already on a strand.
        early = not bitten and not rescues and reserves < 2
        # Set off when the web is in a favorable phase for crossing
        # the upper strands. Otherwise we can get swept to the top
        # of the screen and stuck against the ceiling.
        for _ in range(_PERIOD):
            phase = _silk_phase(self.obs[-1])
            if phase == 7 or (early and phase == 13):
                break
            yield NOOP
        side = exit_y = 0
        while True:
            field = self.obs[-1]
            # Paired bright spots (head and boots). Suppress the
            # cocoon and the Widow, both brighter than Colwyn.
            ink = field[7:69].astype(np.int16)
            ink[:14, 38:46] = 0
            guide.watch(field, ink)
            ink[ink > 154] = 0
            light = window_reduce(ink, 2, 2, np.add)
            x, y = _figure(light[:-4] + light[4:], x, y, web=True)
            drift = (drift + x - last) / 2
            last = x
            if abs(x - 80) < 20 and y < 40:
                visited = self.step
            if not side and self.step - visited <= 10:
                contrast = np.minimum(
                    field[_CENTER, 11:73:61] - _LIGHT,
                    field[_ARM, 11:73:61] - _EDGE,
                )
                stars = (contrast >= -2) & (contrast <= 3)
                if stars.any():
                    height, right = divmod(int(stars.argmax()), 2)
                    side = 1 if right else -1
                    exit_y = (17, 39, 63, 79)[height]

            if inward and rescues and self._via_gaps is None:
                # Go round the spider if he's still across the room
                # and we can reach the cocoon before sunrise.
                # Keep the same approach on retries.
                self._via_gaps = (
                    guide.spider[0] >= 80 and self._sunrise >= self.step + 64
                )
            if side or (inward and self._via_gaps):
                margin = 14 if self._via_gaps else 8
                yield guide.step(x, y, side, exit_y or 20, self.step, margin)
                continue
            inward |= y <= 40
            u = 80 if inward else 18
            dx = _steer(u - x, 2)
            stick = direction(dx, _steer(19 - y, 1))
            # Jump if a strand is slowing us down horizontally.
            # To climb you have to be standing on the web.
            if (
                inward
                and abs(u - x) >= 9
                and dx * drift <= 3
                and self.step - jumped >= 8
            ):
                stick = with_fire(stick)
                jumped = self.step
            yield stick

    def _ride(self) -> Iterator[int]:
        while True:
            if self.obs[-1, 40:47, 25:59].max() > 50:
                yield with_fire(UP)
            else:
                yield FIRE if self.step % 2 == 0 else NOOP

    def _castle(self, later: bool) -> Iterator[int]:
        # One of the shortest columns of bricks, and the space
        # we'll need to catch the Glaive away from the Beast.
        mark, room = (52, 44) if later else (56, 49)
        x, boss = 84, 0
        facing = heading = dodge = 1
        evaded = -20
        captive = freed = False
        dark = charge = serve = 0
        reload_at = fired = -100
        seen = 0

        while True:
            t, f = self.step, self.obs[-1]
            if 0 < t - fired <= 6 and f[41:45].max() > 155:
                seen = t

            giant = f[27:36].astype(np.int16)
            band = (2 * np.minimum(giant, 80) - giant).sum(0, keepdims=True)
            j = int(window_reduce(band, 1, 4, np.add).argmax())
            b = round((j + 2) * 160 / 84)
            if boss:
                heading = _steer(b - boss, 2) or heading
            boss = b

            figure = np.minimum(f[50:68].astype(np.int16), 155)
            j = int(window_reduce(figure, 8, 2, np.add).argmax()) % 83
            col = round(float(_X[j]))
            facing = _steer(col - x, 2) or facing
            x = col
            hand = x + 4 * facing

            if f[9:16, 26:58].max() > 120:
                captive, dark = True, 0
            else:
                dark += 1
                freed |= captive and dark >= 2

            # The Beast fires straight down. Dash through his column
            # as his hand passes overhead, leaving the shot behind.
            if -9 < (b - x) * heading <= 10:
                evaded, dodge = t, -heading
            if t - evaded < 4:
                dx = dodge
            elif abs(hand - mark) < 3:
                dx = 0
            else:
                dx = 1 if mark > x else -1
                if abs(mark - x) < 4:
                    dx = -dx

            if not freed and seen < fired < t - 6:
                # No Glaive rose when we let go of FIRE. Ride back for another.
                # If the Beast is close enough to catch us at the left edge,
                # dash underneath him and out the other side.
                leave = direction(-1 if b - x >= 35 else 1, 0)
                while True:
                    yield leave

            release = False
            if not freed:
                if serve and t - fired < 17 and abs(mark - b) > 8:
                    dx = 0
                release = (
                    charge >= 3
                    and abs(hand - mark) < 4
                    and (mark - b) * heading <= -room
                    and not dx
                )
            elif serve and t - fired <= 6:
                # The Glaive follows us on the outward leg.
                target = b + 4 * heading * (6 + fired - t)
                dx = _steer(target - (x + 4 * serve), 2)
            elif charge >= 3 and 0 <= (hand - b) * heading <= 28:
                release, dx = True, 0

            if release:
                fired, serve, charge = t, facing, 0
                depth = int(np.count_nonzero(f[16:22, mark * 84 // 160] == 0))
                reload_at = t + 30 + (2 * depth + 1) // 3
            key = direction(dx, -1)
            if t >= reload_at:
                key = with_fire(key)
                charge += 1
            yield key

    def play(self) -> Iterator[int]:
        """Pick up the next scene, even after losing a life."""
        scene = lives = -1
        rescues = 0
        twilight = 0
        self._sunrise = np.inf
        self._via_gaps = None
        coach = self._ride()
        while True:
            f = self.obs[-1]
            hall = _scene(f)
            if scene == _CASTLE and hall == _WEDDING:
                rescues += 1
                self._via_gaps = None
            prev, sky = self.obs[-2:, 2, 3]
            if prev == 73 and sky == 49:
                twilight = self.step
            elif prev == 87 and sky == 74:
                # A night lasts about 3.7 times as long as the
                # twilight leading into it. Measure each night
                # separately as the game speeds up.
                self._sunrise = self.step + 3.7 * (self.step - twilight)
            elif prev == 87 and sky == 85:
                self._sunrise = np.inf
            men = int((f[74:79, 31:40:4] > f[74:79, 1:2]).any(0).sum())
            if hall != scene or men < lives:
                if hall == _WEDDING:
                    coach = self._fence()
                elif hall == _RIDE:
                    coach = self._ride()
                elif hall == _WEB:
                    coach = self._web(rescues, scene == hall, men)
                else:
                    coach = self._castle(rescues > 0)
            scene, lives = hall, men
            yield next(coach)
