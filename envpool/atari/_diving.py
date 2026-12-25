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

"""Play Seaquest by tracking traffic in the shipping lanes.

The motion model can be measured in the game. Fire once and move up
while watching the shot. Its depth follows the sub throughout its
flight. Fish in adjacent lanes rise and fall together. The surface
patrol crosses from right to left, then spends time offscreen.
"""

import numpy as np

from envpool.atari._controller import DF, Atari, direction, with_fire
from envpool.atari._vision import window_reduce

# Each lane can hold a convoy of fish or submarines, and an individual
# swimmer or torpedo. The fifth lane is for the surface patrol alone.
_DEPTH = np.array([73, 97, 121, 145, 52])
_DIVER, _FISH, _SUB, _BOMB = range(4)

# Watch two fish in different lanes. Their fins rise and fall together,
# moving one pixel every four frames and reversing after eight positions.
_FIN = np.repeat(np.r_[0:8, 7:-1:-1] - 8, 4)
_BERTHS = np.arange(31, 142, 6)

_DX = np.tile([0, 1, -1], 5)[:, None]
# Try holding each of the nine directions. For the six that include
# vertical motion, also try releasing it after one move. A short dip
# can clear one fish without taking us into the row below it.
_DY = np.repeat([0, 1, -1, 1, -1], 3)[:, None]
# Vertical half-heights for dodging and aiming.
_RADIUS = np.array([1.0, 3.0, 5.0, 1.5])


def _arrival(
    dx: np.ndarray, v: np.ndarray, vertical: np.ndarray, reach: float
) -> np.ndarray:
    closing = np.maximum(0.1, 1 - np.sign(dx) * v)
    return np.maximum((abs(dx) - reach) / closing, vertical)


class Seaquest(Atari):
    """Steer a shot on the way to a rescue, then find a safe place to surface."""

    task = "Seaquest-v5"
    supports_raw = True

    def _reset(self) -> None:
        """Pick out the lanes, oxygen gauge and diver icons in either view."""
        a, b = self._sx, self._sy = (1.0, 1.0) if self.raw else (0.525, 0.4)
        self._w = round(8 * a)
        self._xs = (np.arange(round(160 * a)) + 0.5) / a
        self._ys = (np.arange(round(210 * b)) + 0.5) / b - 0.5

        # The lower bar is three TV lines down and two pixels to the
        # left. In grayscale the upper bar at depth 97 shares its light
        # equally between two rows; the other bars fall on one row.
        self._upper = (b * _DEPTH[:4]).astype(int)
        self._lower = (b * (_DEPTH[:4] + 3)).astype(int)
        self._blue = 200 if self.raw else 53
        self._top = (
            self._blue if self.raw else np.array([53, 43, 53, 53])[:, None]
        )
        self._bar_offset = round(2 * a)
        self._sample = np.arange(round(17.5 * b))
        self._lanes = np.r_[_DEPTH, 0]
        top = (b * (self._lanes - 10)).astype(int)
        self._rows = top[:, None] + self._sample
        self._across = np.arange(self._w)
        self._bay = slice(round(45 * b), round(154 * b))
        self._gauge = (round(172 * b), slice(round(49 * a), round(112 * a)))
        # Check for collisions between observations as well.
        self._times = np.array([self.skip, *range(1, self.skip), 6, 12, 18])
        self._level = np.full(_DY.shape, np.inf)
        self._level[9:] = self.skip
        self._rise = _DY * np.minimum(self._times, self._level)
        self._discount = 0.75 ** (self._times / 6)

        self._x, self._y, self._face, self._dy = 84.0, 53.0, 1, 0
        self._air = 0.0
        self._last_air = 0
        self._filling = True
        self._surface = False
        self._load = 0
        self._pace = 3 / 8
        self._next_fare = -1
        self._fit = np.zeros(len(_FIN))
        self._prev = np.zeros((len(_RADIUS), len(_DEPTH)))
        self._motion = np.zeros_like(self._prev)
        self._drift = 0.25
        self._patrol: float | None = None

    def _lights(self, obs: np.ndarray) -> tuple[np.ndarray, ...]:
        """Measure the amount and vertical spread of light in each bright spot."""
        a, b, w = self._sx, self._sy, self._w
        f = obs[1 if self.raw else -1]
        water = f[self._bay]
        hot = (
            water == 187
            if self.raw
            else np.maximum(32 - abs(water.astype(int) - 172), 0)
        )
        hull = window_reduce(hot.astype(np.float32), w // 2, 2 * w, np.add)
        r, c = np.unravel_index(hull.argmax(), hull.shape)
        if hull[r, c] > (27 if self.raw else 75):
            region = slice(max(0, r - round(6 * b)), r + w)
            weight = hot[region, c : c + 2 * w].sum(1)
            y = self._ys[self._bay][region]
            # Account for max-pooling the last two of four frames.
            lag = 0 if self.raw else 0.5 * self._dy
            self._x = (int(c) + w) / a
            self._y = float(weight @ y / weight.sum() + 0.95 + lag)

        # The last band includes our own firing line at any depth.
        self._rows[-1] = round(b * (self._y - 9)) + self._sample
        levels = self._ys[self._rows]
        rgb = obs[:, self._rows] if self.raw else None
        luma = (
            f[self._rows].astype(np.float32)
            if rgb is None
            else (0.30 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2])
        )
        # Sample the background on each scanline, including the waves.
        background = np.partition(luma[:, :, 12::14], 2)[:, :, 2:3]
        bands = np.maximum(luma - background, 0)
        if rgb is not None:
            # A fish and its captive can look like a single bright spot.
            # Give the blue wetsuits their own four lanes in the detector.
            suits = (rgb[0, :4] == 66) & (rgb[1, :4] == 72)
            swimmers = np.where(suits, bands[:4], 0)
            bands = np.concatenate((bands, swimmers))
            bands[:4] -= swimmers
        visible = bands[: len(self._lanes)]
        visible[
            (abs(levels[:, :, None] - self._y + 2) < 7)
            & (abs(self._xs - self._x) < 9)
        ] = 0

        m = window_reduce(bands.sum(1), 1, self._w, np.add)
        rises = np.diff(m, prepend=0, append=0)
        lane, left = np.nonzero(
            (rises[:, :-1] > 0)
            & (rises[:, 1:] <= 0)
            & (m > 200 * self._sx * self._sy)
        )
        col = left[:, None] + self._across
        patch = bands[lane[:, None], :, col]
        rows = patch.sum(1)
        total = rows.sum(1)
        x = (patch.sum(2) * self._xs[col]).sum(1) / total
        lane %= len(self._lanes)
        levels = levels[lane]
        y = (rows * levels).sum(1) / total
        spread = (rows * (levels - y[:, None]) ** 2).sum(1) / total
        light = total / (a * b)

        # The two types of torpedo can look alike. Ours has no vertical
        # extent and more than twice the luminosity of the faint blue one.
        flat = spread < 1.3
        shot = np.flatnonzero(
            flat & (light > 700) & (lane == 5) & (abs(y - self._y) < 1.5)
        )
        self._shot: tuple[float, int] | None = None
        if shot.size:
            pos = float(x[shot[light[shot].argmax()]])
            side = 1 if pos > self._x else -1
            self._shot = pos + (0 if self.raw else 2.5 * side), side

        # A swimmer is as faint as an enemy torpedo, but much taller.
        d = y - self._lanes[lane]
        diver = (spread > 5.5) & (light > 600) & (abs(d + 0.5) < 1.65)
        large = light > 1900
        keep = (lane < 5) & ~flat & (large | (diver & (lane < 4)))
        ship = ((spread > 4.8) & (light > 4300)) | (lane == 4)
        kind = np.where(large, np.where(ship, _SUB, _FISH), _DIVER)
        return lane[keep], kind[keep], x[keep], d[keep], light[keep]

    def _torpedoes(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offset = self._bar_offset
        f = obs[-1]
        bars = (f[self._upper, offset:] == self._top) & (
            f[self._lower, :-offset] == self._blue
        )
        if self.raw:
            pair = bars[:, 1:] & bars[:, :-1]
            bars = pair[:, 1:] & pair[:, :-1]
            center = 1.0
        else:
            bars[1] &= f[self._upper[1] + 1, offset:] == 43
            center = 0.0

        visible = bars.any(1)
        left = bars.argmax(1)
        right = bars.shape[1] - bars[:, ::-1].argmax(1)
        seen = (0.5 * (left + right + offset) + center) / self._sx

        # Keep dodging if the torpedo disappears under our hull.
        last = self._prev[_BOMB, :4]
        path = last + self.skip * self._motion[_BOMB, :4]
        crossing = (last > 0) & (path > 0) & (path < 160)
        lanes = np.flatnonzero(visible | crossing)
        return lanes, np.where(visible, seen, path)[lanes]

    def passengers(self, obs: np.ndarray) -> int:
        """Count the visible diver icons. A full load can blink."""
        row = obs[1, 180, 62:110:8] if self.raw else obs[-1, 72, 33:57:4]
        return int(np.count_nonzero(row < 115))

    def _read(self, obs: np.ndarray, step: int) -> tuple[np.ndarray, ...]:
        """Track the motion of each convoy and the phase of the fish."""
        f = obs[1 if self.raw else -1]
        air = int(np.count_nonzero(f[self._gauge] > 175))
        if air:
            if air != self._last_air:
                self._filling = air > self._last_air
            self._air = air / self._sx
            self._last_air = air
        else:
            self._air = max(0.0, self._air - self.skip / 32)
        visible = self.passengers(obs)
        if visible or self._filling:
            # Losing a life can cost us the sixth swimmer too. Watch
            # two get off, one fare period (16 TV frames) apart.
            if self._load == 6 and visible == 5:
                self._next_fare = step + 16 // self.skip
            elif self._load == 5 and visible == 4 and step <= self._next_fare:
                self._pace += 1 / 16
            self._load = visible

        lane, k, x, level, light = self._lights(obs)
        fins = level[(k == _FISH) & (lane != 4)] - 3.25
        self._fit = np.roll(self._fit, self.skip)
        if fins.size:
            self._fit *= 1 - self.skip / 24
            self._fit += np.minimum(1.5, abs(fins - _FIN[:, None])).mean(1)
        self._phase = int(self._fit.argmin())

        torpedoes, col = self._torpedoes(obs)
        if torpedoes.size:
            lane = np.concatenate((lane, torpedoes))
            k = np.concatenate((k, np.full(torpedoes.size, _BOMB)))
            x = np.concatenate((x, col))

        # Convoy members are 16 pixels apart. Even if a different
        # member is visible this frame, we can recover its velocity.
        here = np.zeros_like(self._prev)
        np.maximum.at(here, (k, lane), x)
        above = np.flatnonzero(lane == 4)
        if above.size:
            here[_SUB, 4] = x[above[light[above].argmax()]]

        tracked = (here > 0) & (self._prev > 0)
        miss = here - (self._prev + self.skip * self._motion)
        convoys = slice(_FISH, _SUB + 1)
        miss[convoys] = (miss[convoys] + 8) % 16 - 8
        born = np.where(here < 84, 0.9, -0.9)
        update = np.clip(self._motion + miss * 0.1, -4, 4)
        self._motion = np.where(tracked, update, born)

        # Each full crew increases convoy speed by 1/16 pixel per TV
        # frame. Swimmers travel at half that speed. In both cases
        # we still need to track which way they're heading.
        traffic = self._motion[:_BOMB, :4]
        np.copysign(self._pace, traffic, out=traffic)
        traffic[_DIVER] *= 0.5

        # An enemy torpedo travels five eighths of a pixel faster than
        # the submarine that fired it, including in later waves.
        delta = here[_BOMB, :4] - self._prev[_BOMB, :4]
        measured = tracked[_BOMB, :4] & (abs(delta) > 0.5)
        guess = np.where(
            ~tracked[_BOMB, :4] & (here[_SUB, :4] > 0),
            self._motion[_SUB, :4],
            self._motion[_BOMB, :4],
        )
        self._motion[_BOMB, :4] = np.copysign(
            self._pace + 0.625, np.where(measured, delta, guess)
        )
        self._prev = here
        velocity = self._motion[k, lane]
        if above.size:
            self._patrol = float(here[_SUB, 4])
            if self._y > 54 and tracked[_SUB, 4]:
                self._drift = 0.5 if self._motion[_SUB, 4] < -0.375 else 0.25
        elif self._patrol is not None and (self._filling or self._y > 54):
            self._patrol = (self._patrol - self.skip * self._drift) % 256
        sea = lane != 4
        return k[sea], x[sea], _DEPTH[lane[sea]], velocity[sea]

    def move(self, obs: np.ndarray, step: int) -> int:
        """Head for a rescue while guiding our torpedo into oncoming traffic."""
        k, x, y, v = self._read(obs, step)
        patrol = 166.0 if self._patrol is None else self._patrol
        if self._filling:
            self._surface = False
        elif self._load == 6 or self._load and self._air < 5:
            self._surface = True
        if not self._surface and self._y <= 60:
            self._dy = 1
            return DF

        fish = k == _FISH
        hull = fish | (k == _SUB)
        if self._surface:
            # Leave the patrol room to pass while we're immobilized.
            travel = np.maximum(abs(_BERTHS - self._x), self._y - 53)
            gap = (patrol + 18 - _BERTHS - self._drift * travel) % 256
            wait = np.where(gap < 104, gap / self._drift, 0)
            best = (travel + wait + 0.01 * abs(_BERTHS - self._x)).argmin()
            tx, ty = float(_BERTHS[best]), 53.0
        elif np.any(k != _BOMB):
            # Steer for a swimmer or firing position. Prefer the rescue.
            mark = x + 28 * hull * np.sign(self._x - x - 12 * v)
            u = mark - self._x
            depth = y + np.where(fish, _FIN[(self._phase + 6) % 64] + 3, -4)
            eta = _arrival(u, v, abs(depth - self._y), 8)
            meet = mark + v * np.minimum(eta, 42)
            missed = (meet < 19) | (meet > 152)
            priority = eta + 90 * (hull | missed)
            if not self.raw and self._load < 5:
                # With frame skip we can miss the second swimmer before
                # we get to steer again. Prefer an order that puts another
                # pickup within a lane change (24 TV frames).
                people = np.flatnonzero((k == _DIVER) & ~missed)
                if people.size > 1:
                    i, j = people[:, None], people
                    dx = x[j] + v[j] * eta[i] - meet[i]
                    dy = abs(depth[i] - depth[j]) - 2 * (5 + _RADIUS[_DIVER])
                    delay = _arrival(dx, v[j], np.maximum(0, dy), 20)
                    at = x[j] + v[j] * (eta[i] + delay)
                    reachable = (abs(at - meet[i]) <= delay + 20) & (i != j)
                    both = reachable & (19 <= at) & (at <= 152)
                    saved = np.where(both, np.maximum(0, 24 - delay), 0)
                    priority[people] -= 2 * saved.max(1)
            best = np.where(k == _BOMB, np.inf, priority).argmin()
            tx, ty = meet[best], depth[best]
        else:
            tx, ty = 85.0, 108.0

        t = self._times
        px = np.clip(self._x + _DX * t, 29, 142)
        py = np.clip(self._y + self._rise, 53, 148)
        distance = abs(px - np.clip(tx, 29, 142)) + abs(py - ty)
        cost = 0.5 * (distance[:, 0] + distance.min(1))
        if self.skip > 1:
            # A fish can enter our row between decisions. Leave
            # room to move clear on the side we can't shoot at.
            left, right = px - 8, 159 - px
            if self._shot:
                gap = left if self._shot[1] > 0 else right
            else:
                gap = np.minimum(left, right)
            reach = 12 + self._pace * (10 + self.skip)
            cost += np.maximum(reach - gap, 0).max(1)
        sweep = (patrol + 15 - px - self._drift * t) % 256
        limit = np.where(sweep < 96, 63, 0) if self._surface else 56
        cost += 24 * np.maximum(limit - py, 0).max(1)

        face = np.where(_DX, _DX, self._face)
        if k.size:
            diver = k == _DIVER
            center = y + (k == _BOMB) * 1.5 - 6 * diver
            height = _RADIUS[k]
            # Even after we release FIRE, a torpedo follows our depth.
            # Meet the first vessel to cross its path.
            origin, side = self._shot or (self._x + face * 8, face)

            def trace(
                start: float | np.ndarray,
                launch: float | np.ndarray,
                heading: int | np.ndarray,
            ) -> np.ndarray:
                gap = x + v * start - launch
                closing = 5 * heading - v
                # At the same speed, look for an overlap at launch.
                flight = np.divide(
                    gap,
                    closing,
                    out=np.where(gap == 0, 0.0, -1.0),
                    where=closing != 0,
                )
                eta = start + flight
                fin = _FIN[(self._phase + np.rint(eta).astype(int)) % 64]
                level = np.clip(
                    self._y + _DY * np.minimum(eta, self._level), 53, 148
                )
                lined = abs(center + fish * (fin + 3) - level) <= height
                return np.where(hull & (flight >= -0.5) & lined, eta, np.inf)

            hit = trace(0, origin, side)
            first = hit.min(1)
            struck = np.isfinite(hit) & (hit == first[:, None])
            if self.raw:
                # Prefer hitting the only enemy in sight at that depth.
                alone = (hull & (y[:, None] == y)).sum(1) == 1
                cost -= struck[:, alone].any(1) * np.maximum(0, 18 - first)

            # Reload when the shot hits or clears the screen. By then we
            # can have turned to face something on the other side.
            leaves = (np.where(side > 0, 161, 12) - origin) / (5 * side)
            ready = np.maximum(0, np.minimum(first[:, None], leaves) + 2)
            bow = np.clip(self._x + ready * _DX, 29, 142) + 8 * face
            follow = np.where(struck, np.inf, trace(ready, bow, face))
            second = follow.min(1)
            until = np.where(follow == second[:, None], follow, np.inf)
            sunk = np.where(struck, hit, until)[:, None] <= t[:, None]
            cost -= 24 * np.maximum(0, 1 - second / 32)

            # Measure clearance relative to our hull centre, two pixels
            # above the torpedo. A kill late in a collision won't help.
            bob = _FIN[(self._phase + t[:, None]) % 64] + 3
            rx = x + t[:, None] * v - px[:, :, None]
            ry = center + fish * bob - py[:, :, None] + 2
            cover = np.minimum(
                11 + hull - diver - abs(rx), 5 + height - abs(ry)
            )
            if not self._surface and diver.any():
                # Give a course credit for actually reaching a swimmer.
                pickup = cover[:, :, diver]
                near = np.clip(1 + pickup / 14, 0, 1)
                if self.raw:
                    # With frame-by-frame steering we can aim for a
                    # boarding. Give a near miss only partial credit.
                    near[pickup < 0] *= 0.25
                cost -= 84 * (near.max(2) * self._discount).max(1)
                if self._load < 5 and pickup.shape[2] > 1:
                    # With a new view each TV frame we can still steer
                    # toward a second diver we'll pass close to.
                    chance = near if self.raw else pickup >= 0
                    passengers = (chance * self._discount[:, None]).max(1)
                    slots = 6 - self._load
                    extra = np.sort(passengers, axis=1)[:, -slots:-1]
                    cost -= 48 * extra.sum(1)
            # A torpedo can come out of the bow even as we sink a sub.
            # Leave room for one from 4 to 18 pixels ahead of it.
            forward = np.where(v < 0, rx, -rx)
            barrel = np.minimum(18 - abs(forward - 11), 6.5 - abs(ry + 1.5))
            np.maximum(cover, barrel, out=cover, where=k == _SUB)
            danger = np.where(diver, 0, np.maximum(0, 5 + cover))
            risk = (danger * np.where(sunk, 0.2, 1.0)).max(2) * self._discount
            # With frame skip, favour an immediate hit. We have fewer
            # chances to correct the second shot in flight.
            weight = 24 if self.raw else 48
            cost += 36 * risk.max(1) - weight * np.maximum(0, 1 - first / 32)

        choice = int(cost.argmin())
        self._dy, self._face = int(_DY[choice, 0]), int(face[choice, 0])
        go = direction(_DX[choice, 0], self._dy)
        # At TV rate we can wait to see the hit. With four-frame moves,
        # hold FIRE if we'll have another target in the next volley.
        if self._shot and self.raw:
            return go
        if k.size and hull.any():
            eta = second if self._shot else first
            if eta[choice] > 32:
                return go
        return with_fire(go)
