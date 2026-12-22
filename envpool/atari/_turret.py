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

"""Choose a place to shoot on a safe path across the bottom of the screen."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    HORIZONTAL_FIRE,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._vision import (
    associate,
    boxes,
    coverage,
    print_tiles,
    roundings,
)


class Mount(NamedTuple):
    """Row of the cannon and native columns its muzzle can reach."""

    top: int
    gray: int
    poses: tuple[tuple[int, str], ...]  # Muzzle offset and bitmap of each pose.
    left: int
    right: int
    latency: int = 0


class Laser(NamedTuple):
    """What our own shot looks like."""

    row: int
    height: int
    gray: int
    rise: int
    cadence: int = 1
    offset: int = 0
    lag: int = 1
    dock: int | None = None
    fastest: int = 0

    @property
    def speed(self) -> float:
        """TV rows traversed per decision."""
        return 4 * self.rise / self.cadence


@lru_cache
def _silhouettes(
    gun: Mount, laser: Laser, key: int
) -> tuple[np.ndarray, np.ndarray]:
    # Both animation frames may be present in a pooled exposure.
    poses = np.zeros((len(gun.poses), 25, 18), np.uint8)
    for patch, (anchor, glyph) in zip(poses, gun.poses, strict=True):
        light = np.unpackbits(
            np.frombuffer(bytes.fromhex(glyph), np.uint8)
        ).reshape(-1, 8)
        patch[7 : 7 + len(light), 8 - anchor : 16 - anchor] = light * gun.gray
    if laser.dock is not None:
        # When the previous shot clears, a new round appears in
        # the muzzle. Don't swerve to avoid it.
        ready = poses.copy()
        y = 7 + laser.dock - gun.top
        ready[:, y : y + laser.height, 8 + laser.offset] = laser.gray
        poses = np.concatenate((poses, ready))
    # Include frames with no displacement: first appearance
    # of a new ship, or the previous exposure already at the wall.
    tiles = np.stack([
        np.maximum(now, np.roll(before, -dx, axis=1))
        for dx in ((key, 0) if key else (0,))
        for now in poses
        for before in poses
    ])
    muzzle = np.arange(gun.left, gun.right + 1)
    rows, cols, ink = print_tiles(
        tiles, muzzle - 8, np.full_like(muzzle, gun.top - 7)
    )
    n = len(muzzle)
    return (
        (84 * rows + cols).reshape(n, -1),
        ink.round().astype(np.int16).reshape(n, len(tiles), -1),
    )


def _gun(
    film: np.ndarray, gun: Mount, laser: Laser, key: int, guess: int
) -> int | None:
    sites, poses = _silhouettes(gun, laser, key)
    # Look at the predicted position first. Usually even the
    # one-pixel details of the pose are clear.
    j = guess - gun.left
    image = film.ravel()
    diff = image[sites[j]] - poses[j]
    errors = (abs(diff) * poses[j].any(0)).max(1)
    i = int(errors.argmin())
    if errors[i] > 1:
        excess = image[sites][:, None] - poses
        missing = np.maximum(0, -excess).sum(2)
        size = poses.sum(2)
        score = size - 2 * missing - 0.2 * np.maximum(0, excess).sum(2)
        score -= 2 * np.minimum(30, abs(j - np.arange(len(sites))[:, None]))
        score[missing > 0.4 * size] = -np.inf
        found = np.unravel_index(score.argmax(), score.shape)
        if not np.isfinite(score[found]):
            return None
        j, i = map(int, found)
        diff = excess[j]
    image[sites[j]] = np.maximum(0, diff[i])
    return gun.left + j


_KEYS = np.array([[-1], [0], [1]])
_STEPS = 6
_LAUNCH = np.arange(_STEPS + 1)[:, None]
_NOW = _LAUNCH[:-1]
_FRAMES = np.arange(1, 5)[:, None, None]
_TIME = np.arange(1, 4 * _STEPS + 1).reshape(_STEPS, 4, 1, 1, 1) / 4


@lru_cache
def lanes(
    origin: int, left: int, right: int, horizon: int, stride: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Reachable firing positions, including after reversing at a wall."""
    hops = stride * _KEYS
    x = np.array([origin])
    for _ in range(horizon):
        x = np.unique((x + hops).clip(left, right))
    to = x.searchsorted((x + hops).clip(left, right))
    # The graph has no successors for the last layer.
    return x, to.clip(max=len(x) - 1), int(x.searchsorted(origin))


def fire_from(
    links: np.ndarray,
    at: int,
    travel: np.ndarray,
    shot: np.ndarray,
    park: np.ndarray,
    hold: float | np.ndarray,
) -> tuple[int, bool, float]:
    """Return the move, trigger and cost of the best route.

    Keep pricing the route after the shot. The target can hit us
    before our laser reaches it. Prices can be per destination
    (turn, site) or per leg (turn, move, origin).
    """
    # Add each destination's cost once. All legs leading there
    # can share it. For leg prices, gather the onward costs first.
    by_site = travel.ndim == 2
    all_sites = slice(None)
    onward, legs = (all_sites, links) if by_site else (links, all_sites)
    first = links[:, at] if by_site else at
    fired, ready = park, park + hold
    for leg, cost in zip(travel[::-1], shot[::-1], strict=True):
        go = leg + fired[onward]
        now = go + cost
        later = leg + ready[onward]
        ready = np.minimum(now, later)[legs].min(0)
        fired = go[legs].min(0)
    choose = np.stack([now[..., first], later[..., first]])
    wait, key = divmod(int(choose.argmin()), len(links))
    return key, not wait, float(choose[wait, key])


class _Mark(NamedTuple):
    x: float
    y: float
    w: float
    h: float
    ship: bool
    vx: float
    vy: float
    fresh: bool = True
    missed: bool = False


class Turret(Atari):
    """Lead a target from a cannon that traverses one column per TV frame."""

    actions: tuple[int, ...] = HORIZONTAL_FIRE
    gun: Mount
    laser: Laser
    field: tuple[slice, slice]
    fall = 6.4
    drift = 12.0
    dive_spread = 0.0
    alternate = False
    margin = 7
    lead = 5
    approach = 0.0
    defer = 0

    def _reset(self) -> None:
        self._shade = self.laser.gray
        self._rise = self.laser.rise
        self._speed = self.laser.speed
        self._x = 80
        self._key = 0
        self._fire = False
        self._ray: tuple[float, float] | None = None
        self._fleet: list[_Mark] = []

    def _target(self, mark: np.ndarray, left: int) -> bool:
        return mark.shape[1] > 2

    def _track(self, now: list[_Mark]) -> None:
        offers = []
        predicted = [
            p._replace(x=p.x + p.vx, y=p.y + p.vy, missed=True)
            for p in self._fleet
        ]
        for i, p in enumerate(predicted):
            for j, q in enumerate(now):
                if p.ship == q.ship:
                    dx, dy = q.x - p.x, q.y - p.y
                    error = abs(dx) + abs(dy) + 0.4 * abs(p.h - q.h)
                    if error <= 14:
                        offers.append((error, i, j, (dx, dy)))
        matches, missing, _ = associate(len(predicted), len(now), offers)
        for i, j, (dx, dy) in matches:
            p, q = self._fleet[i], now[j]
            gain = (1 if p.fresh else 0.75) / (1 + p.missed)
            vx, vy = p.vx + gain * dx, p.vy + gain * dy
            if not p.ship:
                vx = max(-self.drift, min(self.drift, vx))
                vy = max(self.fall * 0.8, vy)
            now[j] = q._replace(vx=vx, vy=vy, fresh=False)
        now.extend(
            predicted[i]
            for i in missing
            if not self._fleet[i].fresh and not self._fleet[i].missed
        )
        self._fleet = now

    def _locate(self, sky: np.ndarray) -> int | None:
        return _gun(sky, self.gun, self.laser, self._key, self._x)

    def _scene(self, image: np.ndarray, missiles_only: bool = False) -> bool:
        sky = image.copy()
        own = self._locate(sky)
        if own is None:
            self._fleet.clear()
            self._ray = None
            return False
        shot = self._ray
        self._ray = None
        thin = self.laser.height
        low = min(thin, self.laser.rise)
        high = min(thin, self.laser.fastest or low)
        unit = self._shade * 84**2 / (160 * 210)
        newest = own + self.laser.offset
        top, left = (axis.start or 0 for axis in self.field)
        marks = []
        for a, b, w, h in boxes(sky[self.field] > 3):
            i, j = a + left, b + top
            patch = sky[j : j + h, i : i + w]
            ship = self._target(patch, i)
            if w >= 13 or missiles_only and ship:
                continue
            x, y = (i + w / 2) * 160 / 84 - 0.5, (j + h / 2) * 2.5 - 0.5
            if w <= 2:
                # Total light of a 1-TV-pixel-wide stroke after
                # shrinking. Pooling can show one or two exposures.
                # A fast shot can even appear as two disjoint marks.
                light = float(patch.sum())
                size = round(light / unit)
                # Inside a laser streak, each full row contains the
                # same amount of light. Gaps give away a falling lance.
                if (
                    (size == thin or low <= size - thin <= high)
                    and abs(light - size * unit) <= 4
                    and (
                        self.laser.rise > thin
                        or (abs(patch[1:-1].sum(1) - 2.5 * unit) <= w / 2).all()
                    )
                ):
                    row = y - (size - 1) / 2
                    rise = (
                        size - thin
                        if low != high and size > thin
                        else self._rise
                    )
                    speed = 4 * rise / self.laser.cadence
                    birth = (
                        self._fire
                        and abs(x - newest) < 5
                        and row > self.laser.row - speed - 2
                    )
                    rising = (
                        shot is not None
                        and abs(x - shot[0]) < 1.8
                        and abs(row - shot[1] + speed) <= 1.5 + rise
                    )
                    if birth or rising:
                        if self._ray is None or row < self._ray[1]:
                            self._ray = x, row
                            self._rise, self._speed = rise, speed
                        continue
            marks.append(
                _Mark(
                    x, y, w * 0.8, h * 1.25, ship, 0, 0 if ship else self.fall
                )
            )
        self._track(marks)
        # Start at the instant the next command will take effect.
        self._x = self._edge(own + self.gun.latency * self._key)
        return True

    def _edge(self, x: int) -> int:
        return max(self.gun.left, min(self.gun.right, x))

    def _hazards(self, sites: np.ndarray, scene: np.ndarray) -> np.ndarray:
        # Even a slow shot may cross the whole ship between decisions.
        # Check each of the four TV frames, including on turns at a wall.
        _, y, _, h, _, _, vy = scene
        close = y + h + np.maximum(2, vy) * (_STEPS + 1) >= self.gun.top - 16
        if not close.any():
            return np.zeros((_STEPS, 3, len(sites)))
        x, y, w, h, ship, u, v = scene[:, close]
        path = (sites + _FRAMES * _KEYS).clip(self.gun.left, self.gun.right)
        across = abs(x + u * _TIME - path[:, :, :, None]) - w
        if self.dive_spread:
            # Leave room on either side of the extrapolated dive.
            # A ship can speed up or turn before crossing our row.
            across -= self.dive_spread * _TIME * ship
        radius = len(bytes.fromhex(self.gun.poses[0][1])) / 2
        above = abs(y + v * _TIME - (self.gun.top + radius)) - h - radius
        miss = np.maximum(across, above).min(axis=(1, 4))
        return (
            4
            * np.maximum(0, self.margin - miss) ** 2
            / (1 + 0.25 * _NOW[:, :, None])
        )

    def _aim(
        self, muzzle: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, float | np.ndarray]:
        x, y, w, _, _, u, v = targets
        reload = 0.0
        speed = np.maximum(2, self._speed + v)
        if self._ray is not None:
            col, row = self._ray
            time = np.maximum(0, (row - y) / speed)
            hit = (row > y) & (abs(x + time * u - col) < w)
            # Once the ray clears a target or the sky we can fire again.
            reload = time[hit].min(initial=max(0, (row - 24) / self._speed))
        flight = np.maximum(0.5, (self.laser.row - y - _LAUNCH * v) / speed)
        eta = flight + _LAUNCH
        ahead = x + u * np.minimum(self.lead, eta)
        late = np.maximum(0, y + v * eta - self.laser.row)
        urgency = np.maximum(0, y - 87) / 20
        line = abs(ahead[:, None, None, :] - muzzle[:, :, None]) - np.minimum(
            w, 2
        )
        delay = 0.6 * _LAUNCH + 0.12 * flight + 2 * late - urgency
        gap = np.maximum(0, line)
        # Some targets take longer than six turns to reach.
        # If we end the plan still loaded, price the remaining
        # travel to a firing position. Reload while we move.
        extra = np.maximum(gap[-1, 1] / 4, reload - _STEPS)
        hold = (self.defer + 0.6 * extra + delay[-1]).min(1) if x.size else 0.0
        cost = gap[:-1] + delay[:-1, None, None, :]
        price = cost.min(3, initial=np.inf)
        return price + 6 * np.maximum(0, reload - _NOW[:, :, None]), hold

    def _plan(self) -> tuple[int, bool, float]:
        x, links, start = lanes(
            self._x, self.gun.left, self.gun.right, _STEPS, 4
        )
        scene = np.array(self._fleet).reshape(-1, len(_Mark._fields))[:, :7].T
        scene[:2] += (0.125 + self.gun.latency / 4) * scene[5:7]
        risk = self._hazards(x, scene)
        # A new shot normally first appears on the second TV frame.
        # With the muzzle lag that's one step into our next move.
        stride = 2 - self.gun.latency - self.laser.lag
        aim = (x + stride * _KEYS).clip(self.gun.left, self.gun.right)
        shot, decline = self._aim(
            aim + self.laser.offset, scene[:, scene[4] > 0]
        )
        if self.alternate and self._fire:
            shot[0] = np.inf
        # Prefer moving early. Two routes may arrive at the same firing
        # position just as the laser reloads.
        travel = risk + 0.001 * abs(x[links] - 80)
        if self.approach:
            travel += self.approach * np.minimum(100, shot)
        k, trigger, _ = fire_from(
            links, start, travel, shot, 0.05 * abs(x - 80), decline
        )
        return k - 1, trigger, float(risk[0, k, start])

    def _press(self, side: int, trigger: bool, down: bool = False) -> int:
        self._key, self._fire = side, trigger
        # Expected position in the next picture, before input lag.
        self._x = self._edge(self._x + (4 - self.gun.latency) * side)
        stick = direction(side, int(down))
        return with_fire(stick) if trigger else stick

    def move(self, obs: np.ndarray, step: int) -> int:
        """Take the first step of the firing plan."""
        if not self._scene(obs[-1]):
            return self._press(0, True)
        side, pull, _ = self._plan()
        return self._press(side, pull)


class Galaxian(Turret):
    """Line up early on a diver and let it fly into our beam."""

    task = "Galaxian-v5"
    gun = Mount(170, 236, ((4, "183c5a183c1899bdffffdb998181"),), 20, 140)
    laser = Laser(167, 3, 167, 6, 2, -1, dock=167)
    field = (slice(7, 74), slice(9, 75))
    # Bombs fall straight down. Only the ships gain sideways speed.
    drift = 0.0
    fall = 5.0
    margin = 4
    defer = 1
    dive_spread = 2.6


@lru_cache
def _trails() -> np.ndarray:
    """Read a row of pixels lit by falling bolts (gray 176).

    A DQN pixel is five half-scanlines high and spans two or
    three TV columns. Where two samples share a TV column,
    they must agree on how many of its half-scanlines were lit.
    Carry a bit for each possible count (0 to 5) into the next pixel.
    """
    i = np.arange(21)  # 40 TV columns become 21 observation columns.
    left = i * 40 // 21
    last = (i + 1) * 40 // 21 - left
    area = coverage(left[:, None] + np.arange(3), 1, 160)[i, :, i]
    lit = np.indices((6,) * 3).reshape(3, -1)
    samples = roundings((176 / 5 * (area @ lit)).reshape(-1, 1))
    gray = samples.reshape(len(i), lit.shape[1], -1).transpose(2, 0, 1)
    paths = np.zeros((len(i), 6, 256), np.uint8)
    np.bitwise_or.at(paths, (i[:, None], lit[0], gray), 1 << lit[last])
    mask = (np.arange(64)[:, None] & (1 << np.arange(6))) != 0
    return np.bitwise_or.reduce(paths[:, None] * mask[:, :, None], axis=2)


class DemonAttack(Turret):
    """Cross underneath a demon between lances."""

    task = "DemonAttack-v5"
    gun = Mount(174, 115, ((3, "282828286c6ceeeec6c6c6c6"),), 28, 138)
    laser = Laser(172, 8, 174, 3, dock=175, fastest=6)
    field = (slice(10, 75), slice(None))
    fall = 8.0
    drift = 1.0
    lead = 3
    defer = 1
    approach = 0.01

    def _target(self, mark: np.ndarray, left: int) -> bool:
        # Even fairly broad, flat marks can be two lances side
        # by side. See if their ink alone explains the picture.
        h, w = mark.shape
        if w < 3 or h >= 5:
            return False
        table = _trails()
        counts = table[left % 21, 63, mark[:, 0]]
        for i in range(1, w):
            if not counts.all():
                return True
            counts = table[(left + i) % 21, counts, mark[:, i]]
        return not counts.all()

    def _locate(self, sky: np.ndarray) -> int | None:
        first = super()._locate(sky)
        if first is not None and not sky[10:65].any():
            # Between waves the cannon reappears at x=90.
            # Both old and new positions can be in one image.
            launch = 90 + self._key
            other = _gun(sky, self.gun, self.laser, 0, launch)
            if other == launch:
                return launch
        return first
