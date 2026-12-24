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

"""Swim between the breathing tube and the swaying tips of the octopus."""

from functools import lru_cache

import numpy as np

from envpool.atari._controller import (
    HORIZONTAL_FIRE,
    Atari,
    direction,
    with_fire,
)


def _pixel(u: float) -> float:
    return (u + 0.5) * 160 / 84 - 0.5


def _muzzle(frame: np.ndarray, guess: float) -> float:
    # The gun barrel is bright and has the diver's body just below it.
    rise = frame[55].astype(int) - frame[54]
    row = np.minimum(rise, frame[56:60].min(0).astype(int) - 41)
    row[:8] = row[75:] = 0
    j = round(guess * 84 / 160)
    i = int(row[j - 2 : j + 3].argmax()) + j - 2
    if row[i] < 8:
        i = int(row.argmax())
        if row[i] < 12:
            return guess
    a, b, c = row[i - 1 : i + 2].clip(0, 25).tolist()
    return _pixel(i + (c - a) / max(1, a + b + c))


_ARM = np.arange(8)
_DEPTH = np.arange(14)[:, None]
_ROWS = (65 + 7 * _DEPTH) * 2 // 5
_COLS = np.arange(4, 36) * 84 // 40 + 1
_SWAY = np.array([0, 1, 2, 3, 3, 2, 1, 0])
_POSTURES = _SWAY[(_ARM[:, None, None] - _DEPTH) % 8]

# Each arm has four columns. The column at the top sways back
# and forth, sending a wave down the arm. It advances every 32,
# 16, then 8 TV frames as the game speeds up. Try all eight poses
# and all offsets. Arm j moves j TV frames later (mod 8).
_INTERVAL = np.array([8, 16, 32])
_PERIOD = np.repeat(_INTERVAL, 8 * _INTERVAL)
_ORIGIN = np.concatenate([np.arange(8 * q) for q in _INTERVAL])[:, None] + _ARM


@lru_cache
def _poses(t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index, age = np.divmod(4 * t - _ORIGIN, _PERIOD[:, None])
    last = (index % 8).astype(np.uint8)
    earlier = (last - (age == 0)) % 8
    return earlier, last, age.astype(np.uint8)


class _Octopus:
    def __init__(self) -> None:
        self.error = np.zeros_like(_ORIGIN, dtype=np.float32)
        self.length = np.zeros(8, int)
        self.retreat = np.zeros(8, int)
        self.pose = _ARM
        self.since = np.zeros(8)
        self.interval = np.full(8, 8.0)
        self.hit = -1
        self.arrival = 0.0

    def watch(self, frame: np.ndarray, step: int) -> None:
        grid = (frame[_ROWS, _COLS] < 13).reshape(14, 8, 4)
        count = grid.sum(2)
        if (count > 1).sum() > 4:
            return
        dark = count == 1
        loss = ((_POSTURES != grid.argmax(2)) & dark).sum(1)
        # A dark point in the max-pool was dark in both exposures.
        first, last, elapsed = _poses(step % 64)
        self.error *= 0.953
        self.error += loss[first, _ARM] + loss[last, _ARM]
        # Group the candidates by the mod-8 offset they share.
        trials = self.error.reshape(-1, 8, 8)
        across = trials.min(0).sum(1)
        best = (trials + across[:, None]).reshape(-1, 8).argmin(0)
        self.pose = last[best, _ARM].astype(int)
        self.since = elapsed[best, _ARM] * 0.25
        self.interval = _PERIOD[best] * 0.25
        old = self.length
        visible = ((_DEPTH + 1) * dark).max(0)
        self.length = np.maximum(visible, np.where(self.since == 0, old, 0))
        self.retreat = np.where(
            self.length < old,
            step + 2 * self.length,
            np.where(self.length > old, 0, self.retreat),
        )

    def shots(self, step: int, gun: float) -> tuple[float, float, int]:
        live = (self.length > 0) & (self.length <= 10) & (self.retreat <= step)
        if step < self.arrival:
            live[self.hit] = False
        if not live.any():
            return -1.0, gun, -1

        arms = _ARM[live]
        n = self.length[live]
        flight = (11 - n) * 0.5
        beat = self.interval[live, None]
        col = _SWAY[(self.pose[live, None] + 1 - n[:, None] + _ARM) % 8]
        x = 16 * arms[:, None] + 17.5 + 4 * col
        opens = beat * _ARM - (self.since[live] + 0.15 + flight)[:, None]
        closes = opens + beat + 0.125
        first = np.ceil(opens - 0.125)
        value = 1 + 0.035 * (n - 1) ** 2

        def eta(
            start: float | np.ndarray,
            pause: float | np.ndarray,
            ready: float | np.ndarray,
        ) -> np.ndarray:
            swim = np.ceil((abs(x - start) - 2.0) / 4)
            earliest = np.maximum(ready, pause + swim)
            # If we can't get there before this pose ends, try
            # the same column on the next sway.
            loops = np.maximum(
                0.0, 1 + np.floor((earliest - closes) / (8 * beat))
            )
            return np.maximum(earliest, first + 8 * beat * loops)

        launch = eta(gun, 0.0, 0.0)
        after = launch.min(1)
        spots = x[np.arange(len(arms)), launch.argmin(1)]
        rate = value / (after + 0.5 * flight + 4)
        if len(n) > 1:
            second = eta(
                spots[:, None, None],
                after[:, None, None],
                (after + flight)[:, None, None],
            )
            cost = second.min(2) - after[:, None] + 0.5 * flight + 4
            np.fill_diagonal(cost, np.inf)
            rate += 0.35 * (value / cost).max(1) / (1 + 0.05 * after)
        cut = np.flatnonzero((after == 0) & (abs(spots - gun) < 2.2))
        best = len(rate) - 1 - int(rate[::-1].argmax())
        send = -1
        if len(cut):
            here = int(cut[0])
            # A spear spent in transit may still be in the water when
            # we reach the tentacle we want to cut.
            if here == best or after[best] >= 0.8 * (flight[here] + 0.5):
                send = int(arms[here])
        return float(rate[best]), float(spots[best]), send


_LANES = (40 + 14 * np.arange(7)) * 2 // 5
_PAIR = (np.arange(83) + 1) * 160 / 84 - 0.5


class _Shark:
    def __init__(self) -> None:
        self.seen = -10
        self.lane = 0
        self.x = -1.0
        self.sign = 1
        self.speed = [4.0] * 7

    def watch(self, frame: np.ndarray, step: int) -> None:
        rows = frame[_LANES].astype(int)
        pairs = np.minimum(rows[:, :-1], rows[:, 1:])
        # Subtract vertical features such as the breathing tube.
        ink = np.maximum(0, pairs - np.partition(pairs, 3, axis=0)[3] - 40)
        mass = ink.sum(1)
        j = int(mass.argmax())
        if mass[j] < 80:
            return
        x = float(ink[j] @ _PAIR / mass[j])
        age = step - self.seen
        v = (x - self.x) / age
        if j == self.lane and age < 6 and 1 < abs(v) < 24:
            self.sign = 1 if v > 0 else -1
            self.speed[j] += 0.15 * (abs(v) - self.speed[j])
        elif j > self.lane or abs(v) > 24:
            self.sign = 1 if x < 80 else -1
        self.seen, self.x, self.lane = step, x, j

    def steer(
        self, gun: float, turn: int, step: int, reload: float, best: float
    ) -> tuple[int, bool, float]:
        # The shark speeds up on its way down to the diver,
        # reversing at each edge. Fire before it crosses our column.
        pass_at = float(self.seen - step)
        x, sign, speed = self.x, self.sign, 4
        fire = False
        due = np.inf
        hunt = None
        for j in range(self.lane, 7):
            speed = max(speed, 4 * round(self.speed[j] / 4))
            v = sign * speed
            edge = 150.0 if sign > 0 else 10.0
            duration = (edge - x) / v
            start = pass_at - (6.95 - j)
            end = start + duration
            # The shark is worth more as it gets closer.
            if j >= 5 and end >= -0.25:
                intercept = x - v * start
                if (
                    start <= 0.2
                    and end >= -0.2
                    and abs(gun - intercept) <= 3.8 + 0.25 * speed
                ):
                    fire = True
                if self.seen >= step - 1:
                    # Meet the shark head on. Its position when the spear
                    # reaches this row is intercept + v * (time to fire).
                    # Diver and shark close the gap at 4 + speed per step.
                    ahead = sign * (gun - intercept)
                    cross = np.ceil(
                        max(
                            0,
                            reload - 0.25,
                            start - 0.2,
                            (ahead - 4) / (speed + 4),
                        )
                    )
                    spot = intercept + v * cross
                    if (
                        cross <= end + 0.2
                        and abs(gun - spot) <= 4 * cross + 4
                        and 14 <= spot <= 143
                    ):
                        worth = 1.2 / (cross + (7 - j) * 0.5 + 4)
                        if worth > best:
                            best = worth
                            dx = spot - gun
                            hunt = int(dx > 3) - int(dx < -3), cross
                wait = max(start, (gun - intercept) / v)
                if due == np.inf and -0.25 <= wait < 8 and wait <= end + 0.2:
                    due = wait
                    if wait < 4:
                        turn = 0
                    if j == 6 and wait <= reload + 1:
                        turn = sign
            pass_at += duration
            x, sign = edge, -sign
        if hunt is not None and due >= 4:
            turn, due = hunt
        return turn, fire, due


class NameThisGame(Atari):
    """Cut the longer arms first, saving our next shot for an incoming shark."""

    task = "NameThisGame-v5"
    actions = HORIZONTAL_FIRE

    def _reset(self) -> None:
        self._x = 79.0
        self._swim = 0
        self._ready = 0.0
        self._sent = 0
        self._boat = -1.0
        self._sail = 0.0
        self._octopus = _Octopus()
        self._shark = _Shark()

    def move(self, obs: np.ndarray, step: int) -> int:
        """Head for the next shot or breath and intercept sharks on the way."""
        f = obs[-1]
        gun = max(
            17.5,
            min(140.0, _muzzle(f, self._x - self._swim) + 1.5 * self._swim),
        )
        arms = self._octopus
        arms.watch(f, step)
        rate, x, cut = arms.shots(step, gun)

        # Follow the boat as air runs low. The mouth is six pixels
        # from the gun; swim alongside so it faces the descending tube.
        crew = 200 - f[5, 3:].astype(int)
        boat = _pixel(float(crew @ np.arange(3, 84) / max(1, crew.sum())))
        motion = boat - self._boat
        self._boat = boat
        if abs(motion) < 2:
            self._sail += 0.4 * (motion - self._sail)
        breathe = (
            boat
            + (6 if self._sail > 0 else -6)
            + self._sail * min(16.0, abs(boat - gun) / 4)
        )
        tube = (f[40:55] > 90).sum(0).max() >= 7
        air = np.count_nonzero(f[76] < 140) / 67
        need = 4 * tube + 10 * max(0.0, 0.8 - air) ** 2 * (
            3 if tube or air < 0.35 else 0.25
        )
        air_worth = need / (abs(breathe - gun) / 4 + 4)
        if air_worth > rate:
            x = breathe
        turn = int(x - gun > 1.9) - int(x - gun < -1.9)
        self._shark.watch(f, step)
        turn, fire, due = self._shark.steer(
            gun, turn, step, self._ready - step, max(rate, air_worth)
        )
        flight = (11 - int(arms.length[cut])) * 0.5 if cut >= 0 else np.inf
        available = due > flight + 1.5
        fire |= available and step + 0.5 >= self._ready
        if self._shark.lane == 0 and air > 0.99 and not arms.length.any():
            fire = True
        if step - self._sent > 40 and self._shark.lane < 4:
            fire = True
        if fire and step >= self._ready - 0.25:
            self._sent = step
            self._ready = step + (flight + 0.5 if available else 7.75)
            if available:
                arms.hit, arms.arrival = cut, self._ready
        self._swim = turn
        self._x = max(18.0, min(139.0, gun + 4 * turn))
        key = direction(turn, 0)
        return with_fire(key) if fire else key
