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

"""Aim a paddle at the ball's predicted return point."""

from functools import cache
from itertools import product
from math import ceil

import numpy as np

from envpool.atari._controller import (
    FIRE,
    HORIZONTAL,
    HORIZONTAL_FIRE,
    LEFT,
    NOOP,
    RIGHT,
    Atari,
)
from envpool.atari._paths import reflect

_DIAL_LIMIT = 16.58


def _centroid(
    frame: np.ndarray,
    bounds: tuple[int, int, int, int],
    background: int,
) -> tuple[float, float] | None:
    x, y, right, bottom = bounds
    patch = frame[y:bottom, x:right]
    j, i = np.nonzero(patch > background)
    if not i.size:
        return None
    w = patch[j, i] - background
    area = int(w.sum())
    # Intensity weights retain subpixel position after area resizing.
    return (
        (x + 0.5 + int(i @ w) / area) * 160 / frame.shape[1],
        (y + 0.5 + int(j @ w) / area) * 210 / frame.shape[0],
    )


@cache
def _plans(
    frames: int, skip: int, analog: bool, decay: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    levels = (0.0, -1.0, 1.0, -0.55, 0.55) if analog else (0.0, -1.0, 1.0)
    orders = np.array(list(product(levels, repeat=ceil((frames - 1) / skip))))
    # A turn shifts the dial now but first affects the sprite next frame.
    moves = np.repeat(orders, skip, axis=1)[:, : frames - 1]
    offsets = np.pad(moves.cumsum(axis=1), ((0, 0), (1, 0)))
    weights = (1 - decay) * decay ** np.arange(frames - 1, -1, -1)
    return orders[:, 0], offsets, weights


class _Paddle(Atari):
    # A paddle command changes the *setting*. The sprite follows with a
    # lag, so steering on the sprite alone tends to oscillate.
    center: float
    gain: float
    decay: float
    limits: tuple[float, float]
    supports_raw = True

    def _reset(self) -> None:
        """Start with a centered paddle and no ball in flight."""
        self._dial = 0.0
        self._sprite = self.center
        self._contact: int | None = None
        self._ball: tuple[float, float, int] | None = None
        self._target = self.center

    def _aim(self, step: int, *, serve: bool) -> tuple[int, float]:
        lo, hi = self.limits
        target = min(hi, max(lo, self._target))
        wait = (self._contact or 0) - step * self.skip
        if 1 < wait <= 3 * self.skip + 1:
            controls, offsets, weights = _plans(
                wait, self.skip, self.continuous, self.decay
            )
            path = self.center + self.gain * (self._dial + offsets)
            end = self._sprite * self.decay**wait + path.clip(lo, hi) @ weights
            turn = float(controls[np.argmin(self._cost(end, target))])
        else:
            error = (
                (self._target - self.center) / self.gain - self._dial
            ) / self.skip
            if abs(error) < (0.26 if self.continuous else 0.5):
                turn = 0.0
            else:
                turn = (
                    min(1.0, max(0.51, abs(error))) if self.continuous else 1.0
                )
                if error < 0:
                    turn = -turn
        for _ in range(self.skip):
            setting = min(hi, max(lo, self.center + self.gain * self._dial))
            self._sprite = setting + self.decay * (self._sprite - setting)
            self._dial = max(-_DIAL_LIMIT, min(_DIAL_LIMIT, self._dial + turn))
        if turn == 0:
            return (FIRE if serve else NOOP), 1.0
        return (RIGHT if turn > 0 else LEFT), abs(turn)

    def _cost(self, end: np.ndarray, target: float) -> np.ndarray:
        return abs(end - target)

    def _velocity(self, x: float, y: float, t: int) -> tuple[float, float]:
        previous = self._ball
        self._ball = x, y, t
        if previous is None or t - previous[2] > 24:
            return 0, 0
        px, py, then = previous
        return (x - px) / (t - then), (y - py) / (t - then)


class Pong(_Paddle):
    """Lead the incoming ball through wall bounces and hit off-center."""

    task = "Pong-v5"
    actions = HORIZONTAL_FIRE
    center, gain, decay = 103.3, -5.78, 0.70
    edge = 7.5
    limits = (32.0, 198.0)

    def move(self, obs: np.ndarray, step: int) -> tuple[int, float]:
        """Return toward midcourt while the ball travels away."""
        ball = (
            _centroid(obs[1], (20, 34, 140, 194), 230)
            if self.raw
            else _centroid(obs[-1], (11, 14, 73, 77), 87)
        )
        if ball is not None:
            x, y = ball
            dx, dy = self._velocity(x, y, step * self.skip)
            if dx > 0.5:
                speed = min(4, max(1, round(dx)))
                lag = 0 if self.raw else 0.5
                frames = ceil((140 - round(x + lag * speed)) / speed)
                slope = round(dy)
                intercept = reflect(y + (frames + lag) * slope, 34, 195)
                self._target = intercept + (
                    -self.edge if intercept < 114 else self.edge
                )
                self._contact = step * self.skip + frames
            elif dx < -0.5:
                self._target = 114
                self._contact = None
        return self._aim(step, serve=ball is None)

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if terminated:
            return "win" if reward > 0 else "loss"
        return "time_limit"


class Breakout(_Paddle):
    """Predict the ball's return from its flight below the bricks."""

    task = "Breakout-v5"
    actions = HORIZONTAL
    center, gain, decay = 107.1, 5.75, 0.49
    limits = (16.0, 152.0)

    safe = 7
    rephase = 3
    _rows = np.arange(60, 93, 6)
    _columns = np.arange(12, 152, 8)
    _velocities = np.r_[np.arange(-2.0, 0.0, 0.5), np.arange(0.5, 2.1, 0.5)]
    _fast_speeds = np.array([-2.0, 2.0])
    _descent = (1.0, 1.5, 2.0, 3.375)

    def _reset(self) -> None:
        """Forget the previous wall and shots."""
        super()._reset()
        self._flight: list[tuple[float, float, int]] = []
        self._tried: dict[tuple[int, int], int] = {}
        self._remaining = 0
        self._second = self._cleared = False
        self._shot: int | None = None
        self._fast = False
        self._narrow = False
        self._rallies = 0
        self._offset = self._hit_x = 0.0
        self._nudge = 0

    def _cost(self, end: np.ndarray, target: float) -> np.ndarray:
        # Prefer the opposite shot to an edge hit that risks a miss.
        error = abs(end - self._hit_x)
        risk = np.maximum(0, error - (self.safe - 2 * self._narrow))
        return abs(end - target) + 4 * risk

    def _intercept(self) -> tuple[float, int, float]:
        xs, ys, ticks = np.asarray(self._flight).T
        age = ticks[-1] - ticks
        lag = 0 if self.raw else 0.5
        # Max-pooling and resizing can clip a ball touching a wall or a
        # paddle. Anchor the fit on the last unobscured sighting.
        clear = (xs > 12) & (xs < 148) & (ys < 184)
        anchor = np.flatnonzero(clear)[-1] if np.any(clear) else -1
        delta = age[anchor] - age
        speeds = self._fast_speeds if self._fast else self._velocities
        rays = xs[anchor] + speeds[:, None] * delta
        reflected = reflect(rays, 8, 152)
        vx = float(speeds[np.argmin(((reflected - xs) ** 2).sum(axis=1))])
        slope = float((delta @ (ys - ys[anchor])) / (delta @ delta))
        vy = (
            3.375
            if self._fast
            else min(self._descent, key=lambda v: abs(v - slope))
        )
        yend = (
            float(np.mean((ys + vy * age)[ys < 187]))
            if np.any(ys < 187)
            else ys[-1]
        )
        frames = ceil((187.5 - yend) / vy - lag)
        estimate = xs[anchor] + vx * (age[anchor] + lag + frames)
        hit = reflect(float(estimate), 8, 152)
        return hit, frames, vy

    def _wall(self, obs: np.ndarray) -> np.ndarray:
        if self.raw:
            wall = obs[0, self._rows[:, None], self._columns] > 0
        else:
            wall = (
                obs[
                    -1,
                    (self._rows[:, None] * 0.4).astype(int),
                    (self._columns * 84 / 160).astype(int),
                ]
                > 40
            )
        return wall

    def _side(self, obs: np.ndarray, x: float, vy: float) -> int:
        rows, cols = np.nonzero(self._wall(obs))
        if (count := rows.size) != self._remaining:
            # The next wall can appear before the ball returns to the paddle.
            if self._remaining < 54 and count > 80 and self._rallies:
                self._second = True
            self._tried.clear()
            self._remaining = count
            self._rallies = self._nudge = 0
        self._rallies += 1
        if not count:
            self._cleared = self._second
            return 0
        # Touch a rail to change which spots the dial can reach if the
        # ball keeps following the same path between the last few bricks.
        if self._rallies % (2 * self.rephase) == self.rephase:
            self._nudge = 1
        elif self._rallies % (2 * self.rephase) == 0:
            self._nudge = -1

        # Check each brick on the way up and again after a ceiling bounce.
        distance = np.array([
            188 - self._rows[rows],
            188 - 2 * 33 + self._rows[rows],
        ])
        velocities = np.array([-1.0, 1.0]) * min(2, vy)
        ray = x + velocities[:, None, None] * (distance / vy)
        bounced = reflect(ray, 8, 152)
        left, right = abs(bounced - self._columns[cols]).min(axis=(1, 2))
        sector = round(x / 4)
        tried = self._tried
        left_tries, right_tries = (tried.get((sector, d), 0) for d in (-1, 1))
        side = -1 if left + 9 * left_tries <= right + 9 * right_tries else 1
        tries = left_tries if side < 0 else right_tries
        tried[sector, side] = tries + 1
        # Holding a button for four frames can keep missing the same brick.
        # After two cycles of six returns, switch to an odd period and
        # catch the ball four pixels off center.
        if not (self.raw or self.continuous) and self._rallies >= 12:
            self._nudge = 1 if self._rallies % 7 >= 3 else -1
            self._offset = 4
        else:
            # Try five contacts a quarter pixel apart, then change strips.
            strip, cut = divmod(tries + 2, 5)
            self._offset = 2 - 1.25 * strip + 0.25 * cut
        return side

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        if terminated and not self._wall(obs).any():
            return "empty_wall"
        return super()._outcome(obs, reward, terminated)

    def move(self, obs: np.ndarray, step: int) -> tuple[int, float]:
        """Catch the ball on the half of the paddle facing the target."""
        if self._cleared:
            # ALE ends the game when the final ball falls, even after a win.
            self._target, self._contact = 16, None
            return self._aim(step, serve=True)
        ball = (
            _centroid(obs[0], (8, 96, 152, 189), 0)
            if self.raw
            else _centroid(obs[-1], (5, 39, 79, 75), 0)
        )
        if (
            32 < self._sprite < 130
            and abs(self.center + self.gain * self._dial - self._sprite) < 0.5
            and (ball is None or ball[1] < 175)
        ):
            width = (
                int(np.count_nonzero(obs[0, 190, 8:152]))
                if self.raw
                else int(obs[-1, 76, 5:79].sum()) * 160 / (84 * 110)
            )
            if 11 < width < 18:
                self._narrow = width < 14

        t = step * self.skip
        if ball is None:
            # The dial can reach a rail while the ball is still above
            # our search window. Start back before it comes down.
            if self._nudge * self._dial >= _DIAL_LIMIT:
                self._nudge = 0
                self._target = 80
            return self._aim(step, serve=True)
        x, y = ball
        _, dy = self._velocity(x, y, t)
        if not self._flight or t - self._flight[-1][2] > self.skip or dy < 0:
            self._flight = [(x, y, t)]
        else:
            self._flight.append((x, y, t))
            if t - self._flight[0][2] > 16:
                self._flight.pop(0)
        if dy > 0 and len(self._flight) >= 2:
            _, y0, t0 = self._flight[0]
            if t - t0 >= 4 and y < 185:
                self._fast = (y - y0) / (t - t0) > 2.75
            hit, frames, vy = self._intercept()
            if self._shot is None and t - t0 >= 8 and y >= 132:
                self._shot = self._side(obs, hit, vy)
            self._hit_x = hit + 2 * self._narrow
            self._target = self._hit_x - (self._shot or 0) * self._offset
            self._contact = t + frames
        elif dy < 0:
            if self._nudge and self._dial * self._nudge < _DIAL_LIMIT:
                self._target = self.center + 25 * self.gain * self._nudge
            else:
                self._nudge = 0
                self._target = 80
            self._contact = self._shot = None
        return self._aim(step, serve=False)
