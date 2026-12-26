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

"""Catch falling bombs, planning for all three buckets on the paddle."""

from functools import cache

import numpy as np

from envpool.atari._controller import FIRE, HORIZONTAL, LEFT, RIGHT, Atari
from envpool.atari._paddle import _DIAL_LIMIT, _plans

_Bomb = tuple[int, int, int]
from envpool.atari._vision import SpriteLocator, bitmap


@cache
def _bombs() -> SpriteLocator:
    # The body of a bomb photographed below its flickering fuse.
    photo = np.full((9, 9), 104, np.float32)
    photo[[0, 5], 3:6] = 74
    photo[[1, 4], 3:6] = 111
    photo[2:4, 2:7] = 142
    photo[6, 4] = 0
    prints = []
    for v in range(1, 6):
        before = np.pad(photo[v:], ((0, v), (0, 0)), constant_values=104)
        prints.append(np.maximum(before, photo))
    return SpriteLocator(np.array(prints))


_RIMS = np.array([[59, 60], [65, 66], [72, 73]])


def _buckets(frame: np.ndarray) -> int:
    columns = frame[_RIMS, 6:78].astype(int) - frame[_RIMS, 5, None]
    ink = (abs(columns) > 5).any(1)
    aligned = np.logical_and.accumulate(ink[:, 4:] & ink[:, :-4])
    return int(aligned.any(1).sum())


@cache
def _openings(count: int) -> tuple[np.ndarray, np.ndarray, int]:
    cup = bitmap("1ff81fe0666666666666666666667ffe", (8, 16))
    bomb = bitmap("41042239dffb9c40", (64,))[:60].reshape(12, 5)
    i, j = np.nonzero(cup)
    y, x = np.nonzero(bomb)
    # For each height, find all the horizontal offsets between the
    # leftmost and rightmost contacts we can make in the photos.
    # y tracks the bottom of the bomb.
    wet = np.zeros((256, 25), bool)
    for rim in range(148, 148 + 16 * count, 16):
        wet[rim + 12 + i[:, None] - y, 6 + j[:, None] - x] = True
    wet[189:] = False
    offset = np.arange(-12, 13)
    low = np.where(wet, offset, 99).min(1)
    high = np.where(wet, offset, -99).max(1)
    return low, high, int(np.flatnonzero(wet.any(1))[-1])


@cache
def _weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    frames = np.arange(1, n + 1)
    return frames, np.triu(0.5 ** (1 + frames - frames[:, None]))


class Kaboom(Atari):
    """Turn the paddle in time to catch the next group of bombs."""

    task = "Kaboom-v5"
    actions = HORIZONTAL

    def _reset(self) -> None:
        self.dial, self.x = 0.0, 80.0
        self.seen: set[_Bomb] = set()
        self.live: set[_Bomb] = set()
        self.count = self.previous = 3

    def _miss_cost(
        self,
        volley: list[tuple[_Bomb, np.ndarray]],
        bottom: int,
        path: np.ndarray,
        aim: np.ndarray,
    ) -> np.ndarray | float:
        """Price the catches still to make at the end of a paddle move."""
        fine = self.continuous
        fast = all(v >= 3 for (_, _, v), _ in volley)
        last = fast and self.count == 1
        if last:
            # The bucket lags behind the dial. Check the trip at
            # several speeds when there's only one chance to catch.
            speed, carry, radius = (4.2, 1.0, 6.0) if fine else (3.6, 0.4, 5.25)
            spread = 0.54 if fine else 0.27
            speeds = [speed - spread, speed, speed + spread]
        elif fine:
            (_, y, v), _ = volley[0]
            # At this speed the two bombs land within nine frames.
            if not (
                fast
                and v >= 4
                and len(volley) > 1
                and volley[1][0][1] - y == 36
            ):
                return 0.0
            speeds, carry, radius = [5.75], 1.75, 5.25
        else:
            speeds, carry, radius = [3.0], 0.0, 5.0
        pace = np.asarray(speeds)[:, None]
        end = (path[:, -1] + carry * (aim[:, -1] - path[:, -1])) / pace
        reserve = 2 if fine else 0

        # Divide x by paddle speed. To reach R by time T from a
        # position p to its left, leave by T - R + p. Working back
        # from the final catch gives a bound for each direction.
        right = left = deadline = np.full_like(end, np.inf)

        def latest_departure(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
            """When can we leave the interval and still make the next catch?"""
            return np.minimum(deadline, np.minimum(right + hi, left - lo))

        worst = total = np.zeros_like(end)
        for (x, y, v), taken in volley:
            lo, hi = max(25, x - radius) / pace, min(133.3, x + radius) / pace
            opens = max(1, (149 - y + v - 1) // v - path.shape[1])
            reach = np.maximum(opens, np.maximum(lo - end, end - hi))
            first = np.where(taken, -np.inf, reach + reserve)
            due = (bottom - y) // v - path.shape[1]
            leave = latest_departure(lo, hi)
            visit = np.minimum(due, leave)
            worst = np.maximum(worst, first - visit)

            # Several buckets may catch bombs out of order. Check each
            # pair. With one bucket, leave time to make *all* the later
            # catches, including changes of direction.
            closes = np.where(taken, np.inf, visit if last else due)
            deadline = np.minimum(deadline, closes - 1)
            right = np.minimum(right, closes - lo)
            left = np.minimum(left, closes + hi)
            if last:
                # Is there still time to make this trip from where
                # our planned paddle move ends?
                late = (reserve - latest_departure(end, end)).clip(0)
                total = total + np.where(taken, 0.0, late)
            elif fine:
                total = total + (first - due).clip(0) + (first - leave).clip(0)

        if last:
            worst = worst.clip(max=8)
        if last or fine:
            return (32 if last else 75) * (worst + total / 3).mean(0)
        possible = worst[0] == 0
        if possible.any():
            return np.where(possible, 0.0, np.inf)
        return 0.0

    def _steer(self) -> float:
        low, high, bottom = _openings(self.count)
        fine = self.continuous
        targets = self.live
        if not fine:
            # With a coarse control and a fast string of bombs we can
            # lose a bucket by waiting for a second sighting. Plan for
            # a new drop if it's distinct from every bomb in the string.
            speeds = {v for _, _, v in self.live if v >= 3}
            targets = targets.union([
                (x, y, v)
                for x, y, v in self.seen
                if v in speeds
                and y <= 90
                and all(w != v or abs(y - row) >= 16 for _, row, w in self.live)
            ])
        todo = sorted(targets, key=lambda b: (bottom - b[1]) / b[2])
        turns, dial, _ = _plans(16 if fine else 12, 4, fine, 0.5)
        if not todo:
            self.x = float(np.clip(80.35 + 5.32 * self.dial, 25, 133.3))
            return 0.0
        frames, filter_ = _weights(dial.shape[1])
        setting = self.dial + dial
        # Even at full strength we can't reach both stops during a plan.
        overflow = np.maximum.accumulate(setting - _DIAL_LIMIT, 1).clip(0)
        underflow = np.minimum.accumulate(setting + _DIAL_LIMIT, 1).clip(max=0)
        knob = setting - overflow - underflow
        aim = (80.35 + 5.32 * knob).clip(25, 133.3)
        path = aim @ filter_ + self.x * 0.5**frames

        cost = np.zeros(len(dial))
        # Missing one can cost a bucket. Catch early enough that we
        # can still move across to the other bombs in flight.
        closest = np.zeros(len(dial))
        # Allow a game frame per catch. Give first choice to the higher
        # bombs, which haven't yet had a go at all three buckets.
        occupied = np.zeros((len(dial), len(frames) + 1), bool)
        ids = np.arange(len(dial))
        volley: list[tuple[_Bomb, np.ndarray]] = []
        left = []
        for rank in reversed(range(len(todo))):
            x, y, v = todo[rank]
            rows = (y + v * frames).clip(max=255)
            d = x - path
            slack = np.minimum(d - low[rows], high[rows] - d)
            slack[occupied[:, :-1]] = -np.inf
            hit = slack >= (1 if fine else 0)
            taken = hit.any(1)
            time = np.where(taken, hit.argmax(1), len(frames))
            cost += time * (0.6 if fine else 0.05)
            cost += np.where(
                taken,
                0.0,
                (2.0 - np.minimum(2.0, slack.max(1))).clip(max=6.0) * 0.2,
            )
            final = x - (path if fine else aim)[:, -1]
            more = (bottom - y) // v - len(frames)
            gap = abs(x - path[:, -1]) - 6
            volley.append((todo[rank], taken))
            if more <= 0:
                cost += np.where(
                    taken, 0.0, 10_000.0 * (0.9 if fine else 1) ** rank + gap
                )
            else:
                cost += np.where(
                    taken,
                    0.0,
                    (gap - (2 if fine else 5) * (more - 1)).clip(0) * 3,
                )
            closest = np.where(taken, closest, abs(final))
            if (x, y, v) in self.live and y + 4 * v <= bottom:
                left.append((
                    (x, y + 4 * v, v),
                    ~(slack[:, :4] >= (0.5 if fine else 1.5)).any(1),
                ))
            occupied[ids, time] = True
        cost += closest * 0.01
        cost += self._miss_cost(volley, bottom, path, aim)
        k = int(cost.argmin())
        turn = float(turns[k])
        self.live = {b for b, alive in left if alive[k]}
        # Column 0 is the current dial setting. The bucket is a
        # frame behind, so at the next decision it's at path[3].
        self.dial = float(knob[k, 4])
        self.x = float(path[k, 3])
        return turn

    def move(self, obs: np.ndarray, step: int) -> tuple[int, float]:
        """Keep a falling bomb in view until it reaches the buckets."""
        frame = obs[-1]
        count = _buckets(frame)
        if count and self.previous == count and count != self.count:
            self.count = count
            self.live.clear()
        self.previous = count
        rows, cols, tiles = _bombs()(frame)
        now = {
            (x + 4, y + 7, v + 1)
            for x, y, v in zip(
                cols.tolist(), rows.tolist(), tiles.tolist(), strict=True
            )
            if 50 <= y <= 139
        }
        # Some marks on the scoreboard or paddle can look like bombs.
        # Require two sightings with the measured falling speed.
        self.live.update(
            (x, y, v) for x, y, v in now if (x, y - 4 * v, v) in self.seen
        )
        self.seen = now
        if self.continuous:
            for x, y, v in tuple(self.live):
                if y >= 144 and abs(x - self.x) > 8:
                    j = (y - 5) * 84 // 210
                    k = x * 84 // 160
                    if frame[j : j + 2, k - 1 : k + 2].max() <= 109:
                        self.live.remove((x, y, v))
        turn = self._steer()
        return (RIGHT if turn > 0 else LEFT if turn < 0 else FIRE), abs(
            turn
        ) or 1.0
