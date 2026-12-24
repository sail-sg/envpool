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

"""Crossbow. Keep both the companion and the next threat within reach."""

from collections import deque
from typing import NamedTuple

import numpy as np

from envpool.atari._controller import DL, DR, FIRE, NOOP, Atari, direction
from envpool.atari._vision import boxes

# Time in decisions, sampled twice per turn. A shot lights the sight
# for 11 TV frames. Start moving on turn three, fire again on turn four.
_TIME = np.arange(0.5, 34, 0.5)
_FIRST = np.ceil(_TIME - 2.25)
_LAST = np.floor(_TIME - 0.5)
# We can move the sight one turn before we can fire again.
_RELOAD = 4


class _Target(NamedTuple):
    name: str
    x: float | np.ndarray
    y: float | np.ndarray
    half_width: float
    half_height: float
    points: int
    present: bool | np.ndarray
    path_end: int = 0


_Aim = tuple[float, float, str | None]


class _Shot(NamedTuple):
    cost: float
    aim: _Aim
    needed: bool
    can_wait: bool


class _Room:
    """Follow the person and schedule shots before hazards reach them."""

    bounds: tuple[int, int, int, int]
    start_y: int
    face: int
    body: int
    opening: tuple[tuple[int, int], ...] = ()
    lead: int
    guard: int
    background_period = 0
    home_cost = 0.12
    # A long detour for extra points can leave us too far away to
    # defend the companion when a new threat appears.
    watch = 48
    detour = 0.4

    def __init__(self) -> None:
        self.x, self.y = 82, self.start_y
        self.friend = 6.0
        self.reload = 0
        self._opening = deque(self.opening)
        self._background: dict[int, deque[np.ndarray]] = {}

    def _change(self, pic: np.ndarray, step: int) -> np.ndarray:
        scene = pic.astype(np.int16)
        phase = step % (self.background_period or 1)
        views = self._background.setdefault(phase, deque(maxlen=3))
        still = views[0] if views else scene
        if len(views) == 3:
            # Median of three views at the same point in the lava cycle.
            a, b, c = views
            still = np.maximum(
                np.minimum(a, b), np.minimum(c, np.maximum(a, b))
            )
        if self.background_period or not views:
            views.append(scene)
        return scene - still

    def _follow(self, pic: np.ndarray) -> None:
        # Read the face above a solid coat. Looking for anything moving
        # at ground level can leave us following the lowered drawbridge
        # long after the next companion has entered from the left.
        top = self.face * 2 // 5
        hat, skin, _, coat, hem = pic[top : top + 5, 4:]
        dressed = (coat == 63) | (coat == 142) | (coat == 167) | (coat == 170)
        cols = np.flatnonzero(
            dressed & (coat == hem) & (hat != coat) & (skin >= 110)
        )
        if cols.size:
            self.friend = float(cols.mean() + 4.5) * 160 / 84
        else:
            # May be behind the sight or stepping down a ledge.
            self.friend = min(160.0, self.friend + 0.5)

    def _window(self, target: _Target, wait: int, park: float) -> _Shot | None:
        name, u, v, w, h, points, present, barrier = target
        left, top, right, bottom = self.bounds
        # Nearest sight position on our grid when the target passes.
        dx = np.rint((u - self.x) / 6).clip(-_LAST, _LAST)
        dy = np.rint((v - self.y) / 6).clip(-_LAST, _LAST)
        x = (self.x + 6 * dx).clip(left, right)
        y = (self.y + 6 * dy).clip(top, bottom)
        travel = np.ceil(np.maximum(abs(x - self.x), abs(y - self.y)) / 6)
        first = np.maximum(_FIRST, np.maximum(wait, travel))
        rim = np.maximum(abs(x - u) / w, abs(y - v) / h)
        feasible = (rim <= 1) & (first <= _LAST) & present
        if not feasible.any():
            return None
        walker = self.friend + 2 + 0.5 * _TIME
        if barrier:
            due = max((barrier - walker[0]) * 2, first[feasible].min() + 1)
        else:
            danger = (
                (abs(walker - u) < w + 3)
                & (np.abs(self.body - v) < h + 12)
                & present
            )
            due = _TIME[danger.argmax()] if danger.any() else np.inf
        saves = feasible & (_TIME <= due + 0.25)
        needed = bool(due <= _TIME[-1] and saves.any())
        cost = first + 0.3 * _TIME + 3 * rim - 2 * np.log2(points / 100)
        across, above = abs(park - x), abs(self.guard - y)
        cost += self.home_cost * (across + above)
        if barrier:
            cost -= 14
        if needed:
            feasible = saves
            cost -= 40 / (1 + due / 20)
        else:
            cost += self.detour * (np.maximum(across, above) - self.watch).clip(
                min=0
            )
        i = np.where(feasible, cost, np.inf).argmin()
        return _Shot(
            float(cost[i]),
            (x[i], y[i], name if not first[i] else None),
            needed,
            bool(_LAST[i] >= _RELOAD + max(0, travel[i] - 1)),
        )

    def _plan(self, targets: list[_Target], wait: int) -> _Aim:
        park = self.friend + self.lead
        shots = [
            shot
            for t in targets
            if (shot := self._window(t, wait, park)) is not None
        ]
        # If we could save someone on this turn, set aside any targets
        # that we could still hit after reloading and moving the sight.
        if any(s.needed and s.aim[2] for s in shots):
            shots = [s for s in shots if not s.can_wait]
        if shots:
            best = min(shots, key=lambda s: (not s.needed, s.cost))
            if best.cost < 20 or best.needed:
                return best.aim
        return park, self.guard, None

    def _targets(self, pic: np.ndarray, step: int) -> list[_Target]:
        return []

    def _shot(self, name: str) -> None:
        return

    def play(self, pic: np.ndarray, step: int) -> int:
        self._follow(pic)
        targets = self._targets(pic, step)
        if step < self.reload - 1:
            return NOOP
        x: float
        y: float
        if self._opening:
            # Aim at the center. A shot can miss the sloping rock on
            # the riverbank even when the sight touches its top edge.
            x, y = self._opening[0]
            target = "obstacle"
        else:
            x, y, target = self._plan(targets, self.reload - step)
        left, top, right, bottom = self.bounds
        self.x, dx = _turn(self.x, x, left, right)
        self.y, dy = _turn(self.y, y, top, bottom)
        if target and not (dx or dy) and step >= self.reload:
            self.reload = step + _RELOAD
            if self._opening:
                self._opening.popleft()
            self._shot(target)
            return FIRE
        return direction(dx, dy)


def _turn(p: int, aim: float, low: int, high: int) -> tuple[int, int]:
    aim = max(low, min(high, aim))
    if p < aim - 3 or p < aim == high:
        return min(high, p + 6), 1
    if p > aim + 3 or p > aim == low:
        return max(low, p - 6), -1
    return p, 0


class _Drawbridge(_Room):
    bounds = 16, 32, 157, 157
    start_y, body = 96, 160
    face = 151
    lead, guard = 6, 103
    watch, detour = 64, 0.25
    opening = (142, 127), (158, 127)

    def __init__(self) -> None:
        super().__init__()
        self._archer: deque[np.ndarray] = deque(maxlen=8)
        self._release = -100.0
        self._arrow: tuple[float, int] | None = None
        self._bird: tuple[int, float, float] | None = None

    def _tower(self, pic: np.ndarray, step: int) -> None:
        # Arrows disappear against the grass after pooling. The bowman
        # rises and ducks in the same sequence of poses, so we can see
        # when and where he fired. He shoots farther for a distant walker.
        view = pic[12:16, 69:]
        self._archer.appendleft(view.copy())
        if step - self._release < 12 or np.all(view == 104):
            return
        for lag, before in enumerate(self._archer):
            if lag >= 2 and np.array_equal(before, view):
                top = self._archer[lag // 2]
                if not np.array_equal(top, view):
                    _, u = np.nonzero(top[1:] != 104)
                    if u.size >= 4:
                        self._release = step - lag * 0.5
                        column = float(u.mean() + 69.5) * 160 / 84
                        self._arrow = column, 4 if self.friend < 81 else 2
                        break

    def _targets(self, pic: np.ndarray, step: int) -> list[_Target]:
        self._tower(pic, step)
        for i, j, w, h in boxes(pic[32:62, 5:] < 58):
            if w > 7 or h > 8:
                continue
            x = (i + 5 + w / 2) * 160 / 84
            y = (j + 32 + h / 2) * 2.5
            if abs(x - self.x) >= 4 or abs(y - self.y) >= 5:
                self._bird = step, x, y
        targets: list[_Target] = []
        if self._bird is not None and step - self._bird[0] <= 4:
            then, u, v = self._bird
            age = _TIME + step - then
            column = u + 1.5 + 3.5 * age
            row = np.minimum(140, v + 3.2 * (age + 0.25))
            targets.append(
                _Target("vulture", column, row, 4.5, 4, 200, column < 159)
            )
        if self._arrow is not None:
            start, speed = self._arrow
            # The shaft crosses row 80 about 13 game frames after release.
            age = _TIME + step - self._release - 3.3
            column = start - 8.4 - speed * (age + 4)
            row = 80 + 8 * age
            targets.append(_Target("arrow", column, row, 4, 6, 50, row < 177))
        return targets

    def _shot(self, name: str) -> None:
        if name == "arrow":
            self._arrow = None


class _Cavern(_Room):
    bounds = 16, 40, 151, 118
    start_y, body = 82, 109
    face = 104
    lead, guard = 6, 84
    watch, detour, home_cost = 64, 0.2, 0.36
    opening = ((112, 45),)

    def __init__(self) -> None:
        super().__init__()
        self._ice: tuple[int, float, float] | None = None
        self._bat: deque[tuple[int, float, float]] = deque(maxlen=4)

    def _targets(self, pic: np.ndarray, step: int) -> list[_Target]:
        # The falling ice stays the color of the ceiling. The sight
        # flashes red or white; don't take it for another icicle.
        rows, cols = np.nonzero(pic[19:40, 6:] == 85)
        if rows.size >= 2 and np.ptp(cols) < 6:
            self._ice = (
                step,
                float(cols.mean() + 6.5) * 160 / 84,
                float(rows.mean() + 19.5) * 2.5 + 3,
            )
        targets = []
        if self._ice is not None and step - self._ice[0] <= 3:
            then, x, y = self._ice
            fall = y + 5 * (_TIME + step - then)
            targets.append(_Target("ice", x, fall, 4, 7, 50, fall < 121))
        for i, j, w, h in boxes(pic[18:45, 6:] < 25):
            if w >= 2:
                self._bat.append((
                    step,
                    (i + 6 + w / 2) * 160 / 84,
                    (j + 18 + h / 2) * 2.5,
                ))
                break
        if len(self._bat) > 1 and step - self._bat[-1][0] <= 1:
            before, u, v = self._bat[0]
            then, x, y = self._bat[-1]
            if then - before <= 5 and abs(x - u) < 6 * (then - before):
                t = (_TIME + step - then + 0.25) / (then - before)
                path = x + t * (x - u)
                arc = np.clip(y + t * (y - v), 40, 118)
                targets.append(
                    _Target(
                        "bat",
                        path,
                        arc,
                        5,
                        4,
                        100,
                        (path >= 9) & (path < 160) & (_TIME <= 12),
                    )
                )
        return targets


class _Volcano(_Room):
    bounds = 16, 72, 148, 174
    start_y, body = 114, 168
    face = 157
    lead, guard = 4, 108
    background_period = 8
    opening = ((64, 174),)

    def __init__(self) -> None:
        super().__init__()
        self._sky: np.ndarray | None = None
        self._ember: tuple[int, float, float] | None = None

    def _targets(self, pic: np.ndarray, step: int) -> list[_Target]:
        light = pic[6:23, 6:]
        if self._sky is None:
            self._sky = light == 17
        # Aim down the middle of several views. A spark flickering
        # either side of the cinder can move the apparent center far
        # enough for us to pick the wrong column of the sight grid.
        peak = abs(self._change(pic, step)[6:23, 6:]) > 13
        peak[:, :29] = peak[:, 43:] = False
        rows, cols = np.nonzero((self._sky & (light > 24)) | peak)
        if rows.size >= 3 and rows[-1] >= 3 and np.ptp(cols) < 7:
            x = (float(cols.mean()) + 6.5) * 160 / 84
            y = (rows[-1] + 7) * 2.5 - 3
            if self._ember is not None:
                then, u, v = self._ember
                dt = step - then
                if dt <= 4 and abs(x - u) < 4:
                    x = 0.6 * u + 0.4 * x
                    # If it goes behind the mountain, only the tail
                    # might still be visible.
                    if rows[-1] >= 14:
                        y = max(y, _drop(v, float(dt)))
            self._ember = step, x, float(y)
        if self._ember is None or step - self._ember[0] > 14:
            return []
        then, x, y = self._ember
        fall = _drop(y, _TIME + step - then)
        return [_Target("lava", x, fall, 3.5, 6, 50, fall < 181)]


def _drop(y: float, t: float | np.ndarray) -> float | np.ndarray:
    return y + t * ((1.8 * y + 14) ** 0.5 + 0.45 * t)


class _Hall(_Room):
    bounds = 15, 38, 154, 143
    start_y, body = 74, 140
    face = 131
    lead, guard = 7, 122
    home_cost = 0.24

    def __init__(self) -> None:
        super().__init__()
        self._blade: tuple[int, float, float] | None = None
        self._arrow: tuple[int, float] | None = None
        self._wind, self._speed = 0, -4

    def _targets(self, pic: np.ndarray, step: int) -> list[_Target]:
        delta = self._change(pic, step)
        for i, j, w, h in boxes(delta[12:44, 5:] > 15):
            if w > 7 or h < 3:
                continue
            x, y = (i + 5 + w / 2) * 160 / 84, (j + 12 + h / 2) * 2.5
            # The sight, torches and flashing staff are also bright.
            if abs(x - self.x) < 6 and abs(y - self.y) < 5:
                continue
            if abs(y - 60) <= 7 and min(abs(x - 48), abs(x - 112)) <= 4:
                continue
            if (
                y > 74
                and 70 < x < 79
                and (self._blade is None or abs(self._blade[1] - x) > 4)
            ):
                continue
            if self._blade is not None:
                t, u, v = self._blade
                age = step - t
                if (
                    0 < age <= 5
                    and abs(x - u) < 4 * age + 2
                    and abs(y - v - 8 * age) < 5
                ):
                    self._wind = -4 if (x - u) / age < -2 else 0
            self._blade = step, x, y
        # A wall arrow sweeps the floor. At the feet of the statue
        # it's white. Don't track our sight or the fixed arrow slit.
        shaft = pic[58, 5:]
        mask = (
            (pic[59, 5:] == 17)
            & (pic[56, 5:] == 85)
            & ((shaft > 83) | (shaft < 32))
        )
        cols = (np.flatnonzero(mask) + 5.5) * 160 / 84
        valid = cols[
            (cols < 155) & ((abs(cols - self.x) > 4) | (abs(self.y - 145) > 4))
        ]
        if valid.size:
            x = float(valid.mean())
            if self._arrow is not None:
                t, u = self._arrow
                rate = (x - u) / (step - t)
                if 1.5 < abs(rate) < 6:
                    self._speed = 4 if rate > 0 else -4
            self._arrow = step, x
        offers = []
        if self._blade is not None:
            then, u, v = self._blade
            elapsed = _TIME + step - then
            fall = v + 8 * elapsed
            offers.append(
                _Target(
                    "blade",
                    u + self._wind * elapsed,
                    fall,
                    4,
                    8,
                    100,
                    fall < 158,
                )
            )
        if self._arrow is not None and step - self._arrow[0] < 4:
            then, u = self._arrow
            across = u + self._speed * (_TIME + step - then)
            offers.append(
                _Target(
                    "arrow",
                    across,
                    146,
                    4,
                    3.5,
                    100,
                    (across >= 7) & (across <= 160),
                )
            )
        # Striking the staff opens the hatch briefly. Wait for this
        # companion and check the floor to see if it's already open.
        if 76 <= self.friend <= 90 and pic[61, 43] >= 70:
            offers.append(_Target("staff", 74, 78, 3, 3, 200, True, 86))
        for i, j, w, h in boxes(
            (delta[10:49, 7:] < -35) & (pic[10:49, 7:] < 38)
        ):
            if 3 <= w <= 9 and 2 <= h <= 7:
                offers.append(
                    _Target(
                        "eye",
                        (i + 7 + w / 2) * 160 / 84,
                        (j + 10 + h / 2) * 2.5,
                        5,
                        5,
                        1000,
                        True,
                    )
                )
        return offers

    def _shot(self, name: str) -> None:
        if name == "blade":
            self._blade = None


_ROOMS = {111: _Volcano, 41: _Cavern, 124: _Drawbridge, 85: _Hall}


class Crossbow(Atari):
    """Take the short path to the castle and escort each friend in turn."""

    task = "Crossbow-v5"

    def _reset(self) -> None:
        self._room: _Room | None = None
        self._turn = DL

    def move(self, obs: np.ndarray, step: int) -> int:
        """Read the scene once it covers the GET READY screen."""
        pic = obs[-1]
        hue = int(np.bincount(pic[29:48, 4:66].ravel()).argmax())
        if hue == 172:  # Choose a ribbon on the map.
            if self._room is not None:
                self._turn = DR if isinstance(self._room, _Cavern) else DL
                self._room = None
            ribbon = pic[68:72, 65:] if self._turn == DR else pic[68:72, 5:21]
            return FIRE if ribbon.max() > 194 else self._turn
        stage = _ROOMS.get(hue)
        if stage is None:
            return NOOP
        if not isinstance(self._room, stage):
            self._room = stage()
        return self._room.play(pic, step)
