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

"""Steer down a beam to collect a yellow rejuvenator."""

from functools import lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import (
    FIRE,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UL,
    UP,
    UR,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._turret import fire_from, lanes
from envpool.atari._vision import (
    _ROUNDING,
    associate,
    bitmap,
    boxes,
    coverage,
    monochrome_rows,
)


@lru_cache
def _pods(row: int, height: int) -> np.ndarray:
    # A yellow pod's silhouette changes with distance.
    # Total light per row survives the resize even where the
    # sprite straddles two observation columns.
    holds = []
    depth = row * 2.5
    top = np.arange(5)[:, None]
    for low, high, bits in [
        (41, 66, "40e0"),
        (66, 85, "4040e0a0"),
        (85, 114, "606060f090"),
        (114, 156, "50507070f8f888"),
    ]:
        if low - 5 <= depth <= high:
            glyph = bitmap(bits, (-1, 8))
            tile = np.pad(glyph, ((3, 0), (1, 1)))
            light = coverage(top + np.arange(len(tile)), 1, 210) * (
                172 * 84 / 160
            )
            for k in product(range(-3, 1), (-1, 0, 1)):
                both = np.maximum(tile, np.roll(tile, k, axis=(0, 1)))
                for view in both.sum(1) @ light:
                    signal = view[view > 0]
                    if len(signal) == height:
                        holds.append(signal)
    return np.unique(np.asarray(holds).reshape(-1, height), axis=0)


# It takes three decisions to cross from one beam to the next.
_STEPS = 12
_PLACES, _NEXT, _ = lanes(6, 0, 12, _STEPS, 1)
_LANES = (_PLACES - 6) / 3
_STRIDE = _LANES[_NEXT] - _LANES
_COAST = _PLACES % 3 != 0
_TIME = np.arange(_STEPS)[:, None, None]
_WHEN = np.arange(_STEPS + 1)[:, None]


class _Contact(NamedTuple):
    lane: float
    depth: float
    light: float
    pod: bool = False
    u: float = 0
    v: float = -0.15
    seen: bool = False
    gap: int = 0


def _sky(frame: np.ndarray) -> list[_Contact]:
    air = frame[18:65, 5:].astype(np.int16)
    deck = np.partition(air, 34, axis=1)[:, 34:35]
    film = air - deck
    scene = []
    for x, y, w, h in boxes(film > 4):
        patch = film[y : y + h, x : x + w].clip(min=0)
        if patch.sum() <= 42:
            continue
        left = 5 + x
        cx = (left + w / 2) * 160 / 84 - 0.5
        cy = (18 + y + h / 2) * 2.5 - 0.5
        # Undo the perspective of the fanning beams.
        lane = (cx - 83.5) / (5 + cy / 8)
        depth = 890 / (cy + 10) - 5
        light = float(air[y : y + h, x : x + w].max())
        pod = False
        if 2 <= w <= 6 and h <= 5 and not deck[y : y + h].any():
            errors = abs(_pods(y + 18, h) - patch.sum(1)).max(1)
            # A grey fighter can have exactly the same silhouette as a
            # yellow rejuvenator. Only spare it if we can tell them apart.
            pod = (
                bool(np.any(errors <= w * _ROUNDING))
                and monochrome_rows(patch, left, 172)
                and not monochrome_rows(patch, left, 170)
            )
        scene.append(_Contact(round(lane) if pod else lane, depth, light, pod))
    return scene


class BeamRider(Atari):
    """Lead saucers and keep a clear lane for the Sentinel shot."""

    task = "BeamRider-v5"
    actions = (NOOP, FIRE, UP, RIGHT, LEFT, UR, UL, RF, LF)

    def _reset(self) -> None:
        self._at = 6
        self._sentinel: float | None = None
        self._drift = 0.0
        self._tracks: list[_Contact] = []

    def _ship(self, f: np.ndarray) -> None:
        band = f[69:72, 8:80].sum(0)
        body = np.convolve(band, np.ones(5), mode="same")
        x = int(body.argmax())
        if body[x] > 200:
            left = max(0, x - 5)
            view = band[left : x + 6]
            cols = 8.5 + left + np.arange(len(view))
            center = float(view @ cols / view.sum()) * 160 / 84 - 0.5
            self._at = max(0, min(12, 6 + round((center - 83.5) / 8.5)))

    def _cruiser(self, f: np.ndarray) -> float | None:
        lights = f[16, 4:]
        before = self._sentinel
        self._sentinel = None
        mass = int(lights.sum())
        if 180 < mass < 1900 and np.count_nonzero(lights) < 16:
            center = (
                float(lights @ (np.arange(len(lights)) + 4.5) / mass) * 160 / 84
                - 0.5
            )
            self._sentinel = center
            if before is not None and abs(center - before) < 5:
                self._drift = 0.65 * self._drift + 0.35 * (center - before)
                return center
            self._drift = 1.25 if center < 83 else -1.25
        return None

    def _follow(self, now: list[_Contact]) -> None:
        pairs = []
        for i, (x, z, p, _, u, v, _, n) in enumerate(self._tracks):
            dt = 1 + n
            for j, q in enumerate(now):
                dx, dz = q.lane - x - dt * u, q.depth - z - dt * v
                cost = 2 * abs(dx) + abs(dz) + 0.002 * abs(q.light - p)
                if p < 135 and v > 0.6 and q.light >= 145:
                    cost += 0.8
                if cost < 1 + 0.35 * n:
                    pairs.append((cost, i, j, (dx / dt, dz / dt)))
        pairs_used, missing, _ = associate(len(self._tracks), len(now), pairs)
        for i, j, (dx, dz) in pairs_used:
            old, q = self._tracks[i], now[j]
            pod = old.pod or q.pod
            gain = 0.45 if old.seen else 1.0
            speed = old.v + dz * gain
            now[j] = q._replace(
                lane=old.lane if old.pod else q.lane,
                light=max(old.light * 0.94, q.light),
                pod=pod,
                u=0 if pod else old.u + dx * gain,
                v=min(-0.08, speed) if pod else speed,
                seen=True,
            )
        for i in missing:
            old = self._tracks[i]
            keep = old.pod or old.seen and old.gap < 2
            if keep and old.depth + (old.gap + 1) * old.v > -0.5:
                now.append(old._replace(gap=old.gap + 1))
        self._tracks = now

    def _cross(self, scene: np.ndarray) -> np.ndarray:
        _, z, _, pod, _, v, _ = scene
        nearby = (
            (pod == 0) & (v < 0.25) & (z <= 0.55 + np.maximum(0.1, -v) * _STEPS)
        )
        x, y, _, _, u, v, _ = scene[:, nearby]
        speed = np.maximum(0.1, -v)
        begin = (y - 0.55) / speed
        end = (y + 0.18) / speed
        at = _TIME[:, :, :, None]
        # Trace our path over the interval when a ship or mine
        # will cross the deck. Don't strafe straight through it.
        here = _LANES[:, None] - x

        def side(t: np.ndarray) -> np.ndarray:
            return np.asarray(
                here + t * _STRIDE[:, :, None] - u * np.minimum(2, at + t)
            )

        a = side((begin - at).clip(0, 1))
        b = side((end - at).clip(0, 1))
        gap = np.maximum(np.minimum(a, b), np.minimum(-a, -b))
        cover = (begin <= at + 1) & (end >= at)
        close = np.where(cover, 0.9 - gap, 0).max(-1, initial=0)
        price: np.ndarray = 4 * close**2 / (1 + 0.2 * _TIME) + 0.001 * abs(
            _LANES[_NEXT]
        )
        for lane, depth, _, _, _, vz, _ in scene[:, pod > 0].T:
            # Steer onto the Rejuvenator's beam before it reaches
            # the deck. Depth from one pooled sighting is uncertain.
            arrival = (depth - 0.5) / max(0.08, -vz)
            near = np.maximum(0, 1 - abs(_TIME + 0.5 - arrival) / 4)
            price -= 1.5 * near * (_LANES[_NEXT] == lane)
        # Between beams, letting go has the same effect as
        # continuing in one of the two directions.
        price[:, 1, _COAST] += 1e4
        return price

    def _aim(
        self, targets: np.ndarray, cruiser: float | None
    ) -> tuple[np.ndarray, np.ndarray]:
        x, z, light, pod, u, v, seen = targets
        there = z + _WHEN * v
        flight = (there / (1 - np.minimum(0.8, v))).clip(min=0.25)
        target = x + u * np.minimum(5, _WHEN + flight)
        gap = abs(_LANES[:, None] - target[:, None, :])
        live = (seen > 0) & (there > -0.1)
        if cruiser is None:
            valid = live & (pod == 0) & (light >= 155)
            delay = 0.1 * (_WHEN + 0.25 * flight)
            value = (1 + 0.008 * (light - 155)) * valid
            merit = value[:, None, :] / (1 + gap / 0.32 + delay[:, None, :])
            shot = 1 - merit.max(-1, initial=0)
            lined = np.any(valid[0] & (light >= 177) & (gap[0] < 0.85), axis=1)
        else:
            # Blockers intercept the torpedo.
            blocked = ((1 - gap) * live[:, None, :]).max(2, initial=0)
            future = cruiser + self._drift * (_WHEN + 12)
            miss = abs(future - (83.5 + 10 * _LANES))
            shot = 0.03 * np.maximum(0, miss - 3) + blocked + 0.001 * _WHEN
            lined = (miss[0] < 5) & (blocked[0] < 0.48)

        # Don't shoot an extra ship. We can still take down an enemy
        # in that lane if the shot will hit it before reaching the ship.
        if pod.any():
            hold = np.isin(_LANES, x[pod > 0])[None, :]
            if cruiser is None:
                beam = np.where(gap < 0.35, flight[:, None], np.inf)
                next_ship = beam[:, :, pod > 0].min(-1)
                ahead = (beam + 0.75 < next_ship[:, :, None]) & valid[:, None]
                hold = hold & ~ahead.any(-1)
            np.copyto(shot, 20, where=hold)
            lined &= ~hold[0]
        shot[:, _COAST] = 20
        return shot, lined

    def move(self, obs: np.ndarray, step: int) -> int:
        """Shoot from one beam or start crossing to another."""
        frame = obs[-1]
        self._ship(frame)
        self._follow(_sky(frame))
        cruiser = self._cruiser(frame)
        if not self._tracks and cruiser is None:
            # Launch the next ship.
            return LEFT
        scene = np.asarray(self._tracks).reshape(-1, 8).T
        scene[:2] += (scene[7] + 0.125) * scene[4:6]
        outgoing = (scene[5] > 0.4) & (scene[2] < 145)
        scene = scene[:7, ~outgoing]

        risk = self._cross(scene)
        shot, ready = self._aim(scene, cruiser)
        at = self._at
        key, fire, _ = fire_from(
            _NEXT,
            at,
            risk,
            shot[:-1, None],
            0.03 * abs(_LANES),
            np.minimum(1, shot[-1]),
        )
        stick = direction(key - 1, 0)
        now = fire and not _COAST[at] and ready[at]
        if cruiser is not None:
            return UP if now else stick
        arrive = _NEXT[key, at]
        takes_shot = (
            now or ready[arrive] and not (_COAST[at] and _COAST[arrive])
        )
        return with_fire(stick) if takes_shot else stick
