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

"""Climb through the gaps and attack from below.

We took the flip-and-kick tactic and use of the POW block from
https://www.atariage.com/2600/manuals_old/mario_bros.html.
We measured the jumps and drew the templates from our game screens.
"""

from collections.abc import Iterator
from functools import cache
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import Atari, direction, with_fire
from envpool.atari._vision import SpriteLocator, associate, bitmap, spans

# The middle shelf and the two ledges beside it are on the same floor.
_FLOOR, _LOW, _MIDDLE, _SIDES, _TOP = range(5)
_LEVEL = (0, 1, 2, 2, 3)
_FEET = (172, 132, 92, 54)


def _shelf(x: float, level: int) -> int:
    return (0, 1, 2 + (x < 24 or x >= 136), 4)[level]


def _toward(home: int, x: float, goal: float) -> float:
    # On the floor Mario can go either way round the screen.
    if home == _FLOOR:
        return (goal - x + 80) % 160 - 80
    if home == _MIDDLE:
        return goal - x
    return (goal - 80) % 160 - (x - 80) % 160


# All but the middle shelf wrap around the screen.
_CENTER = (0, 0, 80, 0, 0)
_HALF = (80, 48, 48, 16, 64)
_BELOW = (_FLOOR, _FLOOR, _LOW, _LOW, _MIDDLE)


def _lip(row: int, sign: int, margin: int = 0) -> int:
    return (_CENTER[row] + (_HALF[row] + margin) * sign) % 160


class _Trip(NamedTuple):
    leave: float
    jump_dx: int
    arrive: float
    cost: float


@cache
def _routes(a: int, b: int) -> list[_Trip]:
    # The shelves form a tree with two ways between each
    # pair of neighbors. Which neighbor leads toward b?
    c = b
    while c and _BELOW[c] != a:
        c = _BELOW[c]
    up = bool(c)
    if not up:
        c = _BELOW[a]
    upper = c if up else a
    paths = []
    for lip, sign in sorted((_lip(upper, s), -s if up else s) for s in (-1, 1)):
        takeoff, jump = (
            lip + sign * ((-14 if a == _LOW else -12) if up else 8),
            sign if up else 0,
        )
        landed, cost = lip + sign * (6 if up else 5), 14
        if c == b:
            paths.append(_Trip(takeoff, jump, landed, cost))
        else:
            for leg in _routes(c, b):
                walk = abs(_toward(c, landed, leg.leave))
                paths.append(
                    _Trip(takeoff, jump, leg.arrive, cost + walk + leg.cost)
                )
    return paths


# The four pairs of coins in the bonus round are stationary.
_ROWS = (np.array([154, 110, 74, 32]) * 0.4).astype(int)[:, None] + [-1, 0, 1]


def _bonus_coins(f: np.ndarray) -> list[tuple[int, int]]:
    body = f[_ROWS] == 96
    core = body.all(1)
    return [
        (j, round((a + b) * 80 / 84))
        for j, line in enumerate(body[:, 1])
        for a, b in spans(line).tolist()
        if 2 <= b - a <= 4 and core[j, a:b].any()
    ]


# Images of the moving and flipped pests on the shelves.
_TURTLE, _TURTLE_FLAT, _CRAB, _ANGRY, _CRAB_FLAT, _FLY, _FLY_FLAT, _COIN = (
    range(8)
)
_PESTS = (
    "0205377afcfc784890 02050603327afefc4848",
    "0808485b7ef5faf870 0808485b7efdfaf870 38281092387c7c7c3828286c",
    "60c0c0e68783a5a5bde57f7f3c66c342 06030367e1c1a5a5bdbffe7e3c7e24",
    "60c0c0e68783a5bd99e5677f3c66c342 06030367e1c1a5bd99bffe7e3c7e24",
    "42c3663c7f7ffd99bda58387e6c0c060 247e3c7efebf99bda5c1e167030306",
    "c6eeeec6387c547cee38446c 284438bad67c6c3844",
    "6c4438ee7c547c38c6eeeec6 44386c7cd6ba384428",
)
_FLAME = "3c6e06839b3dbf3f3f3e3e1c 187c7c5edebebebedc40701c 3078f8fcfdfcfcfdd9627e38 18047072f8fafaf6fe7c7c38"


def _shapes(text: str) -> list[np.ndarray]:
    return [bitmap(w, (-1, 8)) for w in text.split()]


@cache
def _pests() -> tuple[SpriteLocator, list[int]]:
    tiles = []
    ids = []
    for j, line in enumerate(_PESTS):
        for mask in _shapes(line):
            tail = np.pad(mask[-9:], ((0, 0), (1, 1)))
            for arr in (tail, tail[:, ::-1]):
                for step in (-1, 0, 1):
                    pale = arr | np.roll(arr, step, 1)
                    tiles.append(
                        pale[:, 2:9]
                        * (133 if j < _CRAB else 129 if j < _FLY else 107)
                    )
                    ids.append(j)
    # Bodies can change as they get up. Recognize them by
    # the feet and shell, which remain visible for longer.
    return SpriteLocator(np.array(tiles), tops=np.array(_FEET) - 6), ids


@cache
def _fire() -> SpriteLocator:
    cards = set()
    shapes = _shapes(_FLAME)
    for a in shapes:
        for other in shapes:
            for face in (1, -1):
                for dx in (-1, 0, 1):
                    image = a[:, ::face] | np.roll(other[:, ::face], dx, 1)
                    cards.add(image[1:10, 1:7].tobytes())
    body = np.frombuffer(b"".join(sorted(cards)), np.uint8).reshape(-1, 9, 6)
    return SpriteLocator(167 * body, tops=np.array(_FEET) - 22)


class _Target(NamedTuple):
    shelf: int
    x: float
    kind: int
    when: int
    speed: float = 0.0

    @property
    def flat(self) -> bool:
        return self.kind in (_TURTLE_FLAT, _CRAB_FLAT, _FLY_FLAT)

    @property
    def dangerous(self) -> bool:
        return self.kind != _COIN and not self.flat


def _falls(
    e: _Target, dt: int, horizon: int
) -> Iterator[tuple[int, float, float, float]]:
    # Shelf, when it starts walking, x there, when it falls.
    # It drops straight down and carries on the same way.
    r, x, v = e.shelf, e.x, e.speed
    s = 1 if v > 0 else -1
    start = -float(dt)
    while r != _FLOOR and start < horizon:
        if not v:
            yield r, start, x, horizon
            break
        dest, end = _BELOW[r], _lip(r, s, 2)
        fall = start + max(0, s * _toward(r, x, end)) / abs(v)
        yield r, start, x, fall
        r, x, start = dest, end, fall + 5


def _meetings(pest: _Target, dt: int) -> Iterator[tuple[int, int, float]]:
    # Approach a shelled pest while it still has ground
    # under its feet. Later we may find it on a lower shelf.
    for row, start, x, fall in _falls(pest, dt, 64):
        for t in range(2, int(min(64, fall)), 6):
            if t >= start:
                yield t, row, (x + pest.speed * (t - start)) % 160


class _Goal(NamedTuple):
    cost: float
    x: float
    jump_dx: int
    punch_now: bool = False


def _beneath(shelf: int, x: float) -> tuple[int, float]:
    if _LEVEL[shelf] < 2:
        return _FLOOR, x
    row = _shelf(x, _LEVEL[shelf] - 1)
    # Stand back from the lip.
    center = _CENTER[row]
    span = _HALF[row] - (4 if row == _MIDDLE else 3)
    dx = min(span, max(-span, _toward(_FLOOR, center, x)))
    return row, (center + dx) % 160


def _solid(tier: int, x: float, margin: int) -> bool:
    if not 0 <= tier < len(_FEET):
        return False
    ledge = _shelf(x, tier)
    return abs(_toward(_FLOOR, _CENTER[ledge], x)) <= _HALF[ledge] + margin


_STEPS = tuple((dx, hop) for hop in (False, True) for dx in (0, -1, 1))
type _Move = tuple[int, bool]  # dx, jump
_HORIZON = 14
_TIME = np.arange(1, _HORIZON + 1)


@cache
def _arcs(column: int, tier: int, brick: bool) -> np.ndarray:
    # Where each action can put him. After landing he can run
    # left or right. A decision takes him about 2.5 pixels
    # sideways, or up a fifth of the way to the next platform.
    paths = np.empty((3, 6, 2, _HORIZON), "f")
    start = column * 1.25
    for i, (dx, hop) in enumerate(_STEPS):
        u = (start + 6 * dx) % 160
        roof = (
            tier == 3
            or _solid(tier + 1, u, 3)
            or tier == 0
            and brick
            and abs(u - 80) <= 11
        )
        peak = (2 if roof else 5) if hop else 0
        for j, after in enumerate((-1, 1)):
            x, y, pace, on_floor = start, 5 * tier, dx, not hop
            for k in range(1, _HORIZON + 1):
                x = (x + 2.5 * pace) % 160
                if k <= peak:
                    y += 1
                elif y % 5 == 0 and _solid(y // 5, x, 1):
                    pace, on_floor = after, True
                else:
                    if on_floor:
                        pace, on_floor = 0, False
                    y -= 1
                paths[:, i, j, k - 1] = (x, y * 8, k == peak == 2)
    return paths


_SILVER = np.rint(0.4 * (np.array(_FEET) - 8)).astype(int)[:, None] + np.arange(
    -2, 4
)


def _rolling_coins(f: np.ndarray) -> Iterator[tuple[int, float]]:
    # Each stripe paints the full width of the coin. Even when
    # the colors change, the edge pixels are shaded in proportion
    # to the center of that row.
    for level, strip in enumerate(f[_SILVER]):
        for a, b in spans(strip[2:].min(0) > 6).tolist():
            if 2 <= b - a <= 6:
                tile = strip[:, max(0, a - 2) : b + 2].astype("f")
                ink = tile[2:]
                rows = ink.sum(1)
                if rows.min() <= 0.75 * rows.max():
                    profile = ink.sum(0) / rows.sum()
                    if (
                        tile[0] @ profile < 2
                        and abs(ink - np.outer(rows, profile)).max() <= 2
                    ):
                        yield level, (((a + b - 1) // 2) + 0.5) * 160 / 84


_AX = np.arange(7)


# Mario's lit face is above his blue shirt. His face alone
# can be quite dim depending on how it was resized. A spinning
# coin can also be bright, but doesn't have shoulders or feet.
def _pose(
    f: np.ndarray,
    prior: tuple[float, float],
) -> tuple[float, float] | None:
    r, c = np.nonzero(f[10:68] > 156)
    r = r + 10
    cols = c[:, None, None] + _AX - 3
    card = f[r[:, None, None] + np.arange(-4, 6)[:, None], cols % 84].astype(
        "h"
    )
    left = card[:, 1:, 2:5]
    whole = left[:, :8].max(2).min(1) >= 30
    if not whole.any():
        return None
    head, body = left[:, :5], left[:, 5:]
    count = np.count_nonzero((body > 32) & (body < 139), (1, 2))
    need = head[:, :2].max(2).sum(1) * 0.18
    face = card[:, 3:5, 2:5]
    peak = np.minimum(face, 199).mean((1, 2))
    side = (card[:, 1:9, 0] + card[:, 1:9, 6]).mean(1)
    # Negative space around the face and under the boots.
    score = 3 * count + need + peak - 0.35 * side
    position = (c + 0.5) * 160 / 84
    foot = (r + 0.5) * 2.5 + 11.5
    u, v = prior
    travel = abs((position - u + 80) % 160 - 80) + 0.35 * abs(foot - v)
    score = np.where(whole, score - np.minimum(28, travel), -np.inf)
    i = int(score.argmax())
    bib = card[i, 4:, 1:6]
    row = (((bib > 40) & (bib <= 125)).sum(0) - 1).clip(0, 4)
    center = float(row @ (np.arange(5) - 2)) / max(1, int(row.sum()))
    x = (c[i] + 0.5 + center) * 160 / 84
    return x, float(foot[i])


class MarioBros(Atari):
    """Use both ends of the screen as routes onto and between shelves."""

    task = "MarioBros-v5"

    def _reset(self) -> None:
        self._home = _FLOOR
        self._x, self._y = 33.0, 172.0
        self._ground = False
        self._dx, self._speed = 1, 0.0
        self._leap = self._bag = -100
        self._last: list[_Target] = []
        self._flame = (0, 0, 0, -99)
        self._pow = -99

    def _see(self, f: np.ndarray) -> None:
        self._ground = False
        here = _pose(f, (self._x, self._y))
        if here is None:
            return
        u, v = here
        du = _toward(_FLOOR, self._x, u)
        self._speed = (du + self._speed) / 2 if abs(du) < 8 else 0.0
        self._x = u
        row = min(3, max(0, round((172 - v) / 40)))
        # After losing a life he can stand in the gap at the top.
        # He starts to descend as soon as he moves.
        height = 50 if row == 3 and abs(u - 77) < 6 else _FEET[row]
        if abs(v - height) <= 5 and abs(v - self._y) < 4:
            self._ground = True
            self._home = _shelf(u, row)
        self._y = v

    def _walk(self, r: int, x: float) -> float:
        return _toward(r, self._x + self._speed * 0.2, x)

    def _journey(self, dest: int, goal: float) -> _Goal:
        if self._home == dest:
            return _Goal(abs(_toward(dest, self._x, goal)), goal, 0)
        return min(
            (
                _Goal(
                    r.cost
                    + abs(_toward(self._home, self._x, r.leave))
                    + abs(_toward(dest, r.arrive, goal)),
                    r.leave,
                    r.jump_dx,
                )
                for r in _routes(self._home, dest)
            ),
            key=lambda g: g.cost,
        )

    def _go(self, x: float, jump: int | None) -> _Move:
        u = self._walk(self._home, x)
        if jump is not None and (
            abs(u) <= (1.75 if self._home == _LOW else 2.5)
            or jump != 0
            and abs(u) <= 5
            and not _solid(_LEVEL[self._home] + 1, self._x + 6 * jump, 5)
        ):
            return jump, True
        return int(u > 0) - int(u < 0), False

    def _bonus(self, coins: set[tuple[int, int]]) -> _Move:
        # Two coins hang in the gaps, ten pixels from the ends
        # of the lowest shelf. Jump through each from the floor.
        row, u = min(
            coins, key=lambda p: (p[0], abs(self._walk(self._home, p[1])))
        )
        if row == 1 and self._home == _FLOOR:
            return self._go(u, 0)
        goal = self._journey((_FLOOR, _LOW, _SIDES, _TOP)[row], u)
        return self._go(goal.x, goal.jump_dx or None)

    def _look(self, f: np.ndarray, step: int) -> None:
        scan, kinds = _pests()
        before = self._last
        current: list[_Target] = []
        for y, x, j in zip(*(a.tolist() for a in scan(f)), strict=True):
            row = _FEET.index(y + 6)
            u = x + 3
            r = _shelf(u, row)
            if any(r == e.shelf and abs(u - e.x) <= 6 for e in current):
                continue
            current.append(_Target(r, u, kinds[j], step))
        current.extend(
            _Target(_shelf(x, row), x, _COIN, step)
            for row, x in _rolling_coins(f)
        )

        def dropped(a: _Target, b: _Target) -> bool:
            if a.shelf == _FLOOR or abs(a.speed) < 0.4:
                return False
            dest, edge = (
                _BELOW[a.shelf],
                _lip(a.shelf, 1 if a.speed > 0 else -1, 2),
            )
            return (
                b.shelf == dest
                and a.kind == b.kind
                and abs(_toward(_FLOOR, b.x, edge)) < 11
            )

        pairs, missing, _ = associate(
            len(before),
            len(current),
            (
                (abs(d), i, j, d)
                for i, a in enumerate(before)
                for j, b in enumerate(current)
                if (a.shelf == b.shelf or dropped(a, b))
                and (a.kind == _COIN) == (b.kind == _COIN)
                and abs(d := _toward(a.shelf, a.x, b.x)) <= 14
            ),
        )
        for i, j, delta in pairs:
            e = before[i]
            speed = (
                (e.speed + delta / (step - e.when)) / 2
                if current[j].shelf == e.shelf
                else e.speed
            )
            current[j] = current[j]._replace(speed=speed)
        self._last = current + [
            before[i] for i in missing if step - before[i].when <= 10
        ]
        rows, starts, _ = _fire()(f)
        if rows.size:
            a, row = int(starts[0]) + 3, _FEET.index(int(rows[0]) + 22)
            b, tier, way, when = self._flame
            if row == tier and abs(b - a) <= 20 and step - when <= 6:
                if a != b:
                    way = 1 if a > b else -1
            else:
                way = 1 if a < 80 else -1
            self._flame = a, row, way, step

    def _goals(self, brick: bool, step: int) -> Iterator[_Goal]:
        center = self._journey(_FLOOR, 80)
        yield center._replace(cost=np.inf)
        live = [e for e in self._last if e.dangerous and step - e.when <= 4]
        for e in self._last:
            dt = step - e.when
            if not e.dangerous:
                g = self._journey(e.shelf, (e.x + e.speed * dt) % 160)
                yield g._replace(
                    cost=g.cost + 5 * dt + (-120 if e.flat else 50)
                )
                continue
            for wait, row, target in _meetings(e, dt):
                shelf, spot = _beneath(row, target)
                g = self._journey(shelf, spot)
                travel = 2.5 * (wait - 2)
                late = max(0, g.cost - travel - 4)
                bias = 5 * dt - 10 * (e.kind == _ANGRY)
                cost = (
                    max(travel, g.cost)
                    + 3 * late
                    + 4 * abs(_toward(_FLOOR, spot, target))
                    + bias
                )
                yield g._replace(cost=cost)
                if wait == 2 and self._home == shelf:
                    d = self._walk(shelf, target)
                    # Pick the headbutt that leaves us closest
                    # to the step up to the flipped pest.
                    route = self._journey(row, target)
                    approach = self._walk(shelf, route.x)
                    for dx in (1, -1, 0):
                        if abs(d - 6 * dx) < 7 and _solid(
                            _LEVEL[row], self._x + 6 * dx, 2
                        ):
                            slip = not _solid(
                                _LEVEL[shelf], self._x + 11 * dx, 0
                            )
                            miss = abs(approach - 11 * dx) - abs(approach)
                            price = bias - 16 + miss + 50 * slip
                            yield _Goal(price, spot, dx, True)

        # Spend a POW charge to flip several pests at once, or
        # to hit a crab that's already too low for us to bump.
        if brick and step - self._pow > 28:
            low = (
                not any(e.flat for e in self._last)
                and center.cost < 95
                and any(e.shelf == _FLOOR for e in live)
            )
            if low or len(live) >= 2:
                here = self._home == _FLOOR and abs(self._walk(_FLOOR, 80)) <= 2
                yield center._replace(
                    cost=center.cost - (200 if low else 80), punch_now=here
                )

    def _dodge(self, step: int, brick: bool, choice: _Move) -> _Move:
        # Reject a move if it'll leave us with nowhere to stand.
        fire, tier, sign, seen = self._flame
        burning = step - seen < 11
        foes = [e for e in self._last if step - e.when <= 6 and e.dangerous]
        if not burning and not foes:
            return choice
        here = _LEVEL[self._home]
        # Run ahead of the fireball or jump towards it if
        # we're up on the top shelf with nowhere to fall.
        gap = (self._x - fire) * sign - 3.25 * (step - seen)
        if burning and here == tier and -8 < gap < 21:
            choice = (-sign, True) if gap < 15 and here == 3 else (sign, False)

        x, y, punch = _arcs(round(0.8 * self._x) % 128, here, brick)
        danger = np.zeros_like(x, bool)
        if burning:
            flame = fire + sign * 3.25 * (_TIME + step - seen)
            danger |= (abs(x - flame) < 10) & (abs(y - tier * 40 - 3) < 15)
        on_pow = brick & (abs(x - 80) < 8) & (y < 28)
        for e in foes:
            floor: int | np.ndarray = 40 * _LEVEL[e.shelf]
            pest = e.x + e.speed * (_TIME + step - e.when)
            contact = np.ones(len(_TIME), bool)
            for _, _, _, fall in _falls(e, step - e.when, _HORIZON):
                if fall >= _HORIZON:
                    break
                air = (_TIME - fall).clip(0, 5)
                pest -= e.speed * air
                floor = floor - 8 * air
                contact &= (air == 0) | (air == 5)
            dx = abs((x - pest + 80) % 160 - 80)
            hit = (punch > 0) & (
                (abs(y - (floor - 24)) < 10) & (dx < 7) | on_pow
            )
            hit &= contact
            awake = ~np.logical_or.accumulate(hit, axis=-1)
            danger |= awake & (abs(y - floor) < 15) & (dx < 9)
        exits = np.where(danger, _TIME, _HORIZON).min(-1)
        time = exits.max(-1)
        # Letting go doesn't stop him. He can brake immediately
        # by reversing or by jumping straight up.
        if abs(self._speed) >= 0.5:
            still = 1 if self._speed < 0 else 2
            time[0] = time[still]
        return max(
            zip(_STEPS, time.tolist(), strict=True),
            key=lambda p: (p[1], p[0] == choice, p[0][0] == choice[0]),
        )[0]

    def move(self, obs: np.ndarray, step: int) -> int:
        """Flip enemies from below, climb to kick them off, then get the coins."""
        f = obs[-1]
        self._see(f)
        self._look(f, step)
        # If he fell through the floor, release the stick so we
        # can choose where to land once he's ready again.
        if self._y > 176:
            self._dx = 0
        if step - self._leap < 6 or not self._ground:
            return direction(self._dx, 0)
        coins = set(_bonus_coins(f)) | set(_bonus_coins(obs[-2]))
        brick = bool(f[58, 42])
        if len(coins) >= 4 or coins and step - self._bag < 25:
            self._bag = step
            choice = self._bonus(coins)
        else:
            goal = min(self._goals(brick, step), key=lambda g: g.cost)
            choice = (
                (goal.jump_dx, True)
                if goal.punch_now
                else self._go(goal.x, goal.jump_dx or None)
            )
            choice = self._dodge(step, brick, choice)
        self._dx, leap = choice
        button = direction(self._dx, 0)
        if leap:
            self._leap = step
            if (
                brick
                and self._home == _FLOOR
                and abs(self._x + 5 * self._dx - 80) < 8
            ):
                self._pow = step
            return with_fire(button)
        return button
