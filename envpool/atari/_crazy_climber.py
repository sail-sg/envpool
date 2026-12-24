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

"""Climb via open windows, and stop to grip before a projectile hits."""

from functools import cache

import numpy as np

from envpool.atari._controller import DOWN, LEFT, RIGHT, UP, Atari
from envpool.atari._vision import coverage, groups, window_reduce

# The hands can also straddle two adjacent windows.
_COLUMNS = np.array([48, 60, 72, 88, 100, 112])
_STANCES = np.arange(11)
_LEFT = _STANCES // 2
_RIGHT = (_STANCES + 1) // 2
_CENTER = 1 + (_COLUMNS[_LEFT] + _COLUMNS[_RIGHT]) * 0.5
_FLOORS = 164 - 13 * np.arange(9)[:, None, None]
_ROWS = (_FLOORS * 2 // 5) + np.arange(4)
_GLASS = np.ceil((_COLUMNS - 4) * 84 / 160).astype(int)[:, None] + np.arange(3)
_JAMBS = (_COLUMNS[:, None] + np.array([-6, 6])) * 84 // 160
_RAILS = (_FLOORS.ravel() - 3) * 2 // 5
_PIXELS = (np.arange(84) + 0.5) * 160 / 84
# How much of the glass would each shutter height cover?
_SHUTTER = np.take_along_axis(
    np.stack([coverage(_FLOORS[..., 0], h, 210) for h in range(9)]),
    _ROWS[None],
    axis=-1,
)
_RAIL = 1.0 - _SHUTTER[-1]


def _paint(samples: np.ndarray) -> int:
    tones = np.bincount(samples.ravel(), minlength=256)
    tones[0] = 0
    return int(tones.argmax())


def _windows(frame: np.ndarray) -> tuple[np.ndarray, bool]:
    """Read shutter heights in TV pixels. A missing window has height 9."""
    rails = frame[_RAILS[:, None], _GLASS[:, 1]]
    posts = frame[_ROWS[:, :, 1:3, None], _JAMBS[:, None]]
    missing = (rails == 0) | ~(posts > 0).any(axis=2).all(axis=2)
    pane = frame[_ROWS[:, :, :, None], _GLASS[:, None]].min(3)
    horizontal, vertical = _paint(rails), _paint(posts)
    pred = _RAIL * horizontal + _SHUTTER * vertical
    visible = pane <= max(horizontal, vertical) + 6
    error = np.minimum(abs(pane - pred), 16) * visible
    height = np.where(missing, 9, error.sum(3).argmin(0))
    return height, bool(missing[1:].all())


def _position(frame: np.ndarray, previous: float) -> float:
    """Locate the green shirt. Discount very bright objects like signs."""
    patch = frame[59:77, 18:66].astype(np.int16)
    green = patch - 3 * np.maximum(0, patch - 168)
    signal = window_reduce(green.clip(78), 4, 2, np.add).max(axis=0)
    offset = abs(np.arange(len(signal)) + 19 - previous * 84 / 160)
    strength = signal - np.minimum(200, 15 * offset)
    i = int(strength.argmax())
    if signal[i] < 900:
        return previous
    a, b, c = strength[np.clip([i - 1, i, i + 1], 0, len(signal) - 1)]
    dx = 0.5 * (c - a) / max(1, 2 * b - a - c)
    return float((i + 19 + np.clip(dx, -0.5, 0.5)) * 160 / 84)


@cache
def _sideways(openings: bytes) -> np.ndarray:
    """Walking cost between pairs of stances on a single floor."""
    shut = ~np.frombuffer(openings, bool)
    sections = shut.cumsum()
    separated = (sections != sections[:, None]) | shut | shut[:, None]
    return np.where(separated, -1000, -3 * abs(_STANCES - _STANCES[:, None]))


def _rotor(frame: np.ndarray) -> float | None:
    """Look for a helicopter against the open sky above the roof."""
    sky = frame[16:61]
    lit = np.count_nonzero(sky)
    if not 12 < lit < 230:
        return None
    y = np.flatnonzero(sky.any(axis=1))
    rotor = sky[y[0]]
    # Even when pooling shows both facings as it turns around, the
    # blades are narrower than the 22-pixel ledge of a two-window tower.
    if y[-1] - y[0] < 7 or np.count_nonzero(rotor) >= 20:
        return None
    return float(np.average(_PIXELS, weights=rotor))


def _climb(openings: np.ndarray, start: int, tried: np.ndarray) -> int:
    """Work down from the highest reachable handholds to our floor."""
    openings[0, [_LEFT[start], _RIGHT[start]]] = True
    grips = openings[:, _LEFT] & openings[:, _RIGHT]
    value = np.zeros(11)
    for row in grips[:0:-1]:
        value = (_sideways(row.tobytes()) + np.maximum(0, 9 + value)).max(1)
    value[tried] = -50
    return int(
        (
            _sideways(grips[0].tobytes())[start] + np.maximum(0, 9 + value)
        ).argmax()
    )


class CrazyClimber(Atari):
    """Choose windows where both hands can get a grip."""

    task = "CrazyClimber-v5"
    actions = (0, *range(2, 10))

    def _reset(self) -> None:
        self.x = 49.0
        self.height = np.zeros((9, 6), int)
        self.closing = np.zeros((9, 6), int)
        self.retry = np.zeros(11, int)
        self.gesture: list[int] = []
        self.attempt: tuple[int, int, bool] | None = None
        self.score = b""
        self.paid = self.holding = self.paint = 0
        self.until = 0.0
        self.objects: list[tuple[float, float, float, float, int]] = []

    def _open(self, height: np.ndarray, step: int) -> np.ndarray:
        return height < 5 - 3 * (self.closing[: len(height)] > step)

    def _reach(self, frame: np.ndarray, step: int) -> int:
        self.x = _position(frame, self.x)
        score = frame[12:16, 23:59].tobytes()
        if self.score != score:
            self.score, self.paid = score, step
            self.height[:-1] = self.height[1:]
            self.closing[:-1] = self.closing[1:]
            self.retry.fill(0)
        if self.gesture:
            return self.gesture.pop()

        k = int(abs(_CENTER - self.x).argmin())
        stuck = False
        if self.attempt:
            last, began, up = self.attempt
            stuck = self.paid <= began and last == k
            if stuck and up:
                self.retry[k] = step + 30

        height, roof = _windows(frame)
        self.closing[height > self.height] = step + 28
        self.closing[height < self.height] = 0
        self.height = height
        openings = self._open(height, step)
        delta = _climb(openings, k, self.retry > step) - k
        since = step - self.paid
        if not delta and self.retry[k] > step:
            delta = -1 if since % 64 < 32 else 1
        if delta:
            self.gesture = [RIGHT if delta > 0 else LEFT] * 3
            if stuck:
                self.gesture.append(UP)
        else:
            columns = [_LEFT[k], _RIGHT[k]]
            if not roof and not openings[1, columns].all():
                if since < 150 and height[0, columns].min() < 5:
                    self.attempt = None
                    return DOWN
            # Reach with each hand, then pull up to the ledge.
            self.gesture = [DOWN] * 3 + [UP] * 3
        self.attempt = k, step, not delta
        return self.gesture.pop()

    def _look_up(self, frame: np.ndarray, step: int, sidle: int) -> np.ndarray:
        wall = np.bincount(frame[22:59, 20:64].ravel())
        rails = np.flatnonzero(wall >= 43)
        if rails.size and rails[-1]:
            self.paint = int(rails[-1])
        rows, cols = np.nonzero(frame[19:63] >= self.paint + 19)
        labels = groups(rows, cols)
        fresh_grip = self.paint == 47 and step - self.paid < 4
        hit = np.zeros_like(_CENTER, bool)
        fresh = []
        soonest = 12.0
        for i in np.flatnonzero(np.bincount(labels) >= 2):
            obj = labels == i
            u = cols[obj]
            w = int(np.ptp(u)) + 1
            if w >= 42:
                continue
            x = (float(u.mean()) + 0.5) * 160 / 84
            y = (float(rows[obj].mean()) + 19.5) * 2.5
            vx, vy, n = 0.0, 0.0, 0
            if self.objects:
                a, b, dx, dy, age = min(
                    self.objects,
                    key=lambda o: (
                        (x - o[0] - o[2]) ** 2 + (y - o[1] - o[3]) ** 2
                    ),
                )
                if abs(x - a) <= 10 and -14 < y - b < 24:
                    vx = 0.55 * dx + 0.45 * (x - a)
                    vy = 0.8 * dy + 0.2 * (y - b)
                    n = age + 1
            fresh.append((x, y, vx, vy, n))
            if n >= 2 and vy > 0.4 and y >= 84:
                approach = (166 - y) / max(2.0, vy)
                reach = 2 * min(3.0, approach)
                target = self.x + sidle * reach
                impact = x + approach * vx
                radius = w * 80 / 84 + 7
                if fresh_grip:
                    stops = np.clip(_CENTER, self.x - reach, self.x + reach)
                    hit |= abs(stops - impact) < radius
                if approach <= soonest and abs(impact - target) < radius:
                    soonest = approach
                    self.until = step + max(3, min(12, approach + 3))
        self.objects = fresh
        return hit

    def move(self, obs: np.ndarray, step: int) -> int:
        """Climb, sidle along a ledge or wait for the falling object to pass."""
        frame = obs[-1]
        key = self._reach(frame, step)
        rotor = _rotor(frame)
        if rotor is not None:
            self.attempt = None
            self.gesture.clear()
            if abs(rotor - self.x) < 9:
                return UP
            return RIGHT if rotor > self.x else LEFT
        hit = self._look_up(frame, step, (key == RIGHT) - (key == LEFT))
        if step >= self.until:
            self.holding = 0
        elif self.holding < 24:
            self.holding += 1
            self.attempt = None
            self.gesture.clear()
            if hit.any():
                # We just pulled up to a new ledge. Can we sidle clear?
                k = int(np.argmin(abs(_CENTER - self.x)))
                height, _ = _windows(frame)
                floor = self._open(height[:1], step)
                delta = _climb(floor, k, hit) - k
                if abs(delta) == 1:
                    return RIGHT if delta > 0 else LEFT
            return DOWN
        return key
