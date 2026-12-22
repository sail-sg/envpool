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

"""Get the band to their ship with money to take to the next show.

Meeting the manager earns as much as saving 99 seconds on the clock.
It's worth turning back to reach him. Look one row closer, though,
and you might see a promoter who would pin you there. Charge such a
route both for his fee and the risk of missing the manager.
"""

from functools import cache
from itertools import product
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    DOWN,
    FIRE,
    UF,
    UP,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._paths import reflect
from envpool.atari._vision import spans, window_reduce

_SX, _SY = 160 / 84, 230 / 84
# Dollar stakes. Also value protection from a roadie and boarding on time.
_FAN, _CAMERA, _PROMOTER = -300, -600, -2000
_ROADIE, _MANAGER, _SHIP = 1, 9_900, 50_000


class _Pace(NamedTuple):
    lane: int
    roadie: int
    hurry: int
    berth: int = 0


# Weigh a roadie's protection against the time spent backing up.
# For each musician I also tuned the return lane and boarding position.
# The next musician starts with the time the previous one saved.
_SS, _JC, _RV, _NS, _SP = 238, 218, 209, 258, 244
_PACE = {
    _SS: _Pace(104, 150, 400),
    _JC: _Pace(80, 3000, 125),
    _RV: _Pace(72, 1200, 500, -4),
    _NS: _Pace(128, 1200, 80, -16),
    _SP: _Pace(40, 500, 100),
}


_FUTURE = np.arange(1, 17, dtype=np.float32)
_X = (np.arange(84, dtype=np.float32) + 0.5) * _SX - 0.5
_Y = (np.arange(31, 65, dtype=np.float32) + 0.5) * _SY
_HEAD, _SHIRT, _PANTS = np.maximum(
    0, 20 - np.abs(np.array([[131], [147], [64]]) - np.arange(256))
).astype(np.uint8)


def _runner(f: np.ndarray, x: float, y: float) -> tuple[float, float]:
    # Swatches of his head, shirt and pants. If another face looks just
    # as likely, prefer the one our last step would have taken us to.
    match = (
        _HEAD[f[31:65]] * 2
        + _HEAD[f[32:66]]
        + 2 * (_SHIRT[f[33:67]] + _SHIRT[f[34:68]])
        + _PANTS[f[35:69]]
        + _PANTS[f[36:70]]
        + _PANTS[f[37:71]]
    )
    distance = np.abs(_X - x) + np.abs(_Y[:, None] - y)
    i, j = divmod(
        int((match - np.minimum(distance * distance * 0.24, 125)).argmax()), 84
    )
    return (float(_X[j]), float(_Y[i])) if match[i, j] >= 50 else (x, y)


def _stakes(p: np.ndarray) -> int:
    light = p.max(axis=1)
    if np.count_nonzero(light == 193) >= 3:
        return _SHIP
    face = np.flatnonzero(light == 150)
    # Both have the same face. Look for gold. Crown or shoes?
    if face.size >= 2 and (p[: max(0, face[-1] - 1)] >= 164).sum() >= 2:
        return _MANAGER
    if np.count_nonzero(p == 150) >= 3:
        return _PROMOTER
    if light.max() <= 142 and np.count_nonzero(light == 141) >= 2:
        return _ROADIE
    return _CAMERA if light.max() >= 200 else _FAN


class _Row(NamedTuple):
    """A person (sometimes in two or three copies) at one height."""

    bottom: float
    xs: tuple[float, ...]
    width: float
    stake: int
    speed: float = 0

    def leftmost(self, steps: np.ndarray) -> np.ndarray:
        lo = 8 + self.width / 2
        hi = 152 - self.width / 2 - (self.xs[-1] - self.xs[0])
        return reflect(self.xs[0] + steps * self.speed, lo, max(lo + 1, hi))


def _people(f: np.ndarray, x: float, y: float) -> list[_Row]:
    # Mask the runner. Leave lights visible even when he overlaps them.
    field = f[11:72]
    mask = field > 62
    i, j = round(y / _SY) - 11, round(x / _SX)
    runner = np.s_[i - 2 : i + 9, j - 3 : j + 3]
    mask[runner] = field[runner] >= 167
    # Keep 2 × 2 blocks of light to filter out the stars.
    mask = window_reduce(mask, 2, 2, np.logical_and)
    seen = []
    for top, bottom in spans(np.any(mask, axis=1)).tolist():
        parts = spans(np.any(mask[top:bottom], axis=0)).tolist()
        centers = tuple((a + b + 1) * _SX / 2 - 0.5 for a, b in parts)
        width = max(b - a + 1 for a, b in parts) * _SX
        person = field[top : bottom + 1]
        stake = _stakes(person) if top > 1 else _FAN
        if stake == _SHIP:
            cols = np.nonzero(person == 193)[1]
            centers = ((float(np.median(cols)) + 0.5) * _SX,)
            width = 16.0
        seen.append(_Row((bottom + 12) * _SY, centers, width, stake))
    return seen


def _crowd(f: np.ndarray, x: float, y: float, rows: list[_Row]) -> list[_Row]:
    """Keep tracking a photographer even after the light goes out."""
    seen = _people(f, x, y)
    crowd = []
    for old in rows:
        end = old.bottom + (8 if y <= 91 else 4)
        speed = dx = old.speed
        new = min(seen, key=lambda r: abs(r.bottom - end), default=None)
        if new is not None and abs(new.bottom - end) < 10:
            shift = min(
                (b - a for b in new.xs for a in old.xs),
                key=lambda d: abs(d - speed),
            )
            # The light marks the door even when the ship turns mid-approach.
            door = new.stake == _SHIP
            if door or abs(shift - speed) < 6:
                seen.remove(new)
                end, dx, speed = new.bottom, shift, (speed + 2 * shift) / 3
                # Once alongside, the runner can hide part of a row.
                # Track the shape we saw when it was farther away.
                if door or new.bottom < y - 2:
                    # Remember the bonus or, failing that, the highest fee.
                    stake = max(
                        old.stake, new.stake, key=lambda v: (v > 0, abs(v))
                    )
                    crowd.append(new._replace(speed=speed, stake=stake))
                    continue
        if end < y + 46:
            crowd.append(
                old._replace(
                    bottom=end, xs=tuple(a + dx for a in old.xs), speed=speed
                )
            )
    for n in seen:
        if n.bottom < y and all(abs(n.bottom - r.bottom) >= 14 for r in crowd):
            crowd.append(n)
    return crowd


@cache
def _lanes(
    start: int, boarding: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Lateral position and progress in TV pixels by route and time.

    Sprint to a gap, with the option of swerving again in four steps.
    Try backing up for two steps. At the door, we can also run
    through a gap *then* brake to let the ship draw alongside.
    Each step, traffic approaches our head by 8 pixels if we run forward,
    0 if we hold DOWN. With FIRE we can move back 4 pixels. FIRE also
    doubles our side step.
    """
    bend = 4
    stride = 2 * bend
    sides = range(max(-stride, -start), min(stride, 34 - start) + 1)
    never = len(_FUTURE)
    delays = (never, 0, bend) if boarding else (never, 0)
    dx, turn, brake = np.array(
        list(product(sides, (-stride, 0, stride), delays)), dtype=np.float32
    ).T
    buttons = []
    for sideways, delay in zip(dx, brake, strict=True):
        b = direction(sideways, 1 if delay == 0 else -1)
        buttons.append(with_fire(b) if abs(sideways) >= 2 else b)
    back = np.clip(_FUTURE - brake[:, None], 0, 2)
    steer = np.where(brake == bend, turn, dx)
    fast = np.minimum(back, np.abs(steer[:, None]) // 2)
    y = 8 * (_FUTURE - back) - 4 * fast
    reach = 2 * _FUTURE
    first = np.clip(dx[:, None], -reach, reach)
    later = np.maximum(0, reach - stride)
    second = np.clip(turn[:, None], -later, later)
    x = 12.5 + 4 * np.clip(start + first + second, 0, 34)
    return x, y, back[:, -1], buttons


def _initials(f: np.ndarray) -> int:
    """Sample both letters. Overlaid names are brighter than any one name."""
    return int(f[7, 58]) + int(f[7, 60])


def _flash(f: np.ndarray) -> bool:
    # The backdrop lights up on boarding. A photographer can stay black.
    return bool(np.median(f[14:69:6, 8:76:4]) > 5)


def _route(
    x: float, y: float, crowd: list[_Row], pace: _Pace
) -> tuple[int, float, float]:
    start = min(34, max(0, round((x - 12.5) / 4)))
    arriving = any(r.stake == _SHIP and y - r.bottom <= 16 for r in crowd)
    lane, gain, back, buttons = _lanes(start, arriving)
    cash = -back * (5000 if y > 160 else pace.hurry) - np.abs(
        lane[:, -1] - pace.lane
    )
    clear = np.ones(lane.shape[0], np.float32)
    covered = np.zeros_like(clear, bool)
    for r in sorted(crowd, reverse=True):
        approach = lane - r.leftmost(_FUTURE)
        if r.stake == _SHIP and r.bottom < y:
            # Aim ahead of or behind the light. When we board affects who
            # the next musician meets. Once alongside, aim for the door.
            approach -= pace.berth * np.sign(r.speed)
        dx = np.abs(approach)
        for u in r.xs[1:]:
            np.minimum(dx, np.abs(approach - (u - r.xs[0])), out=dx)
        gap = dx - r.width / 2
        dy = r.bottom - y + gain
        if r.stake > 0:
            miss = gap + np.maximum(0, np.abs(dy - 17) - 6) + _FUTURE * 0.25
            odds = clear / (1 + np.maximum(0, miss.min(axis=1)) / 5)
            prize = pace.roadie * ~covered if r.stake == _ROADIE else r.stake
            cash += prize * odds
            covered |= odds > 0.8
        else:
            risk = np.clip(0.5 + (4 - gap) / (7 + 0.35 * _FUTURE), 0, 1)
            hits = ((dy > -2) & (dy <= 42)) * risk / (1 + 0.1 * _FUTURE)
            loss = (hits.max(axis=1) + hits.sum(axis=1) * 0.4) * ~covered
            cash += (r.stake - 250) * loss
            # A collision could also cost us the next pickup.
            clear /= 1 + 2 * loss
    best = int(cash.argmax())
    height = max(88.0, min(174.0, y + 4 - float(gain[best, 0])))
    return buttons[best], float(lane[best, 0]), height


class JourneyEscape(Atari):
    """Get SS, JC, RV, NS and SP to the ship, keeping the tour money."""

    task = "JourneyEscape-v5"
    actions = tuple(b for b in Atari.actions if b not in (FIRE, UF))

    def _arrive(self, initials: int) -> None:
        self.initials = initials
        self.x, self.y = 97.0, 174.0
        self.crowd: list[_Row] = []

        # Wait for a clear reading if two names overlap.
        closest = min(_PACE, key=lambda ink: abs(ink - initials))
        if abs(closest - initials) <= 2:
            self.pace = _PACE[closest]

    def _reset(self) -> None:
        self._arrive(_SS)
        self.opening = True
        self.through = False
        self.entry_x = self.x

    def move(self, obs: np.ndarray, step: int) -> int:
        f = obs[-1]
        name = _initials(f)
        if self.initials != name:
            self._arrive(name)
        if _flash(f):
            return UP
        x, y = self.x, self.y = _runner(f, self.x, self.y)
        self.crowd = _crowd(f, x, y, self.crowd)
        if self.opening:
            # Start up the gap when the pair comes alongside.
            # This works even with a late handoff from the reset NOOPs.
            if not step:
                self.entry_x = x
            for r in self.crowd:
                if (
                    len(r.xs) == 2
                    and abs(self.entry_x - r.xs[0] - 8) < 6
                    and abs(r.xs[1] - self.entry_x - 8) < 6
                    and r.bottom < y + 43
                    and step < 35
                ):
                    self.through |= r.bottom - y >= 12
                    return UP if self.through else DOWN
            self.opening = False
        button, self.x, self.y = _route(x, y, self.crowd, self.pace)
        return button

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if (
            terminated
            and abs(_initials(obs[-1]) - _SP) <= 2
            and _flash(obs[-1])
        ):
            return "all_aboard"
        return super()._outcome(obs, reward, terminated)
