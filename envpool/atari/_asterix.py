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

"""Cross several streams of treasure while dodging the lyres."""

from bisect import bisect_right
from functools import cache
from itertools import product

import numpy as np

from envpool.atari._controller import EIGHT_WAY, NOOP, Atari, direction
from envpool.atari._vision import SpriteLocator

# Photographed facing right. The two heroes alternate during play.
_PORTRAITS = """
......+ @@@..... ...@@.
..++.++ ..@@.... ..@@@@
.++.++. @@..@... ...@@@
++...+. .@@@.... @@@@@@
::::::. ..@@@@.. @@@@@@
++...+. ...@@@.. .@@@@@
::::::. ....@.@@ ..@@@@
++...+. ...@@@@@ ..@@@.
.++.++. ....@@@. ....@.
..++.++ ....@@@. ...@@@
......+ .....@@. ....@.
"""
_GRAY = {".": 0, ":": 90, "+": 146, "@": 172}
_TOP = 25 + 16 * np.arange(8)
_ROWS = ((_TOP[:, None] + 1) * 84 + 209) // 210 + np.arange(4)
_COLS = (np.arange(84) + 0.5) * (160 / 84)
_WAY = np.tile(np.array([1, -1], dtype=np.int16), 4)


@cache
def _portraits() -> tuple[SpriteLocator, np.ndarray]:
    photos, poses = [], []
    for kind in range(3):
        glyph = np.array(
            [[_GRAY[c] for c in line] for line in _PORTRAITS.split()[kind::3]],
            dtype=np.uint8,
        )
        spare = 8 - glyph.shape[1]
        for side in (1, -1):
            facing = np.pad(
                glyph[:, ::side], ((1, 1), (spare // 2, (spare + 1) // 2))
            )
            paper = np.pad(facing, ((0, 0), (8, 8)))
            for speed in range(4):
                dx = speed * side * (2 if kind else 1)
                photos.append(np.maximum(facing, paper[:, 8 + dx : 16 + dx]))
                poses.append((kind, side, speed))
    return SpriteLocator(np.asarray(photos), tops=_TOP), np.asarray(poses)


def _sight(gray: np.ndarray) -> np.ndarray:
    finder, poses = _portraits()
    top, x, ids = finder(gray)
    kind, side, speed = poses[ids].T
    lane = (top - 25) // 16
    keep = (kind != 0) | (side == _WAY[lane])
    return np.stack((kind, side, speed, lane, x))[:, keep]


@cache
def _gestures() -> np.ndarray:
    paths = np.asarray(list(product((-1, 0, 1), repeat=3)), dtype=np.int16)
    # In a tie, favor fewer turns, then fewer button presses.
    turns = (np.diff(paths) != 0).sum(axis=1)
    order = np.lexsort((abs(paths).sum(axis=1), turns))
    return paths[order].repeat(4, axis=1)


_COUNT = np.asarray(list(map(int.bit_count, range(256))), dtype=np.int16)
_FRAMES = 12
_TIMES = np.arange(1, _FRAMES + 1, dtype=np.int16)
_TICKS = 1 << (_TIMES - 1)
_SOON = 12
# When planning, aim a little closer than what we'd count as contact.
_TOUCH = 6
_REACH = _TOUCH - 1
_MARGIN = 7
_SLACK = 3


@cache
def _departures(beat: int) -> list[int]:
    # Age of each of the last seven opportunities to change lanes.
    times = [t + 1 for t in range(28) if (beat - t) % 127 % 4 == 0]
    return [0, *times[:7]]


def _reachable(
    prizes: list[tuple[int, int, int, int]],
    beat: int,
    pace: int,
    within: int,
    end_x: np.ndarray,
    end_y: np.ndarray,
    taken: np.ndarray,
) -> np.ndarray:
    """Estimate how many prizes we can collect on a single trip.

    Work backward from each prize's last catchable position. To add
    a stop before it, allow enough frames to cover both the horizontal
    gap and the lane changes, plus three spare frames. For each set of
    prizes and choice of first stop keep the latest feasible arrival.
    Ignore lyres beyond the current 12-frame forecast.
    """
    routes = {
        (1 << j, i): min(last, within)
        for i, (j, _, _, last) in enumerate(prizes)
    }
    regions = []
    while routes:
        longer: dict[tuple[int, int], int] = {}
        for (mask, i), deadline in routes.items():
            if deadline < _FRAMES:
                continue
            lane, start, speed, _ = prizes[i]
            target = start + speed * deadline
            turns = _departures((beat + deadline - 1) % 127)
            budget = max(0, deadline - _FRAMES - _SLACK)
            width = 2 * pace * budget + _REACH
            height = bisect_right(turns, budget) - 1
            regions.append((mask, target, lane, width, height))

            for k, (other, x, v, expires) in enumerate(prizes):
                if (mask >> other) & 1:
                    continue
                dx = target - (x + v * deadline)
                closing = 2 * pace - v * (1 if dx > 0 else -1)
                walk = (abs(dx) - 2 + closing - 1) // closing
                cost = _SLACK + max(turns[abs(lane - other)], walk)
                key = mask | (1 << other), k
                latest = min(expires, deadline - cost)
                if latest >= _FRAMES and latest > longer.get(key, 0):
                    longer[key] = latest
        routes = longer

    if not regions:
        return _COUNT[taken]
    masks, xs, ys, widths, heights = np.asarray(regions, dtype=np.int16).T[
        :, :, None, None
    ]
    visit = (abs(end_y[:, None] - ys) <= heights) & (abs(end_x - xs) <= widths)
    return _COUNT[taken | np.where(visit, masks, 0)].max(axis=0)


def _walk(start: int, steps: np.ndarray, lo: int, hi: int) -> np.ndarray:
    path = np.empty_like(steps)
    pos = np.full(len(path), start)
    for i, step in enumerate(steps.T):
        allowed = np.where(step < 0, pos > lo, pos < hi)
        pos += allowed * step
        path[:, i] = pos
    return path


@cache
def _across(x: int, pace: int) -> np.ndarray:
    return _walk(x, _gestures() * (2 * pace), 24, 128)


@cache
def _lanes(y: int, pulse: bytes) -> tuple[np.ndarray, np.ndarray]:
    path = _walk(y, _gestures() * np.frombuffer(pulse, np.bool_), 0, 7)
    return path, (path == np.arange(8)[:, None, None]) @ _TICKS


class Asterix(Atari):
    """Look for a route to several prizes with a safe way out."""

    task = "Asterix-v5"
    actions = (NOOP, *EIGHT_WAY)

    def _reset(self) -> None:
        self.x, self.y, self.pace = 76, 3, 1
        self.beat: int | None = None
        self.banner = False
        self.receipts = np.full(8, -100, dtype=np.int16)
        self.places = np.full(8, -100.0)
        self.lyres = np.zeros(8, bool)
        self.trail = self.y, self.x

    def _observe(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kind, _, speed, row, left = _sight(gray)
        tuning = speed[(kind == 0) & (speed > 0)]
        if tuning.size:
            self.pace = int(np.bincount(tuning).argmax())
        # Our old position can show through even in the same lane.
        lane, x = self.trail
        seen = (kind > 0) & ((row != lane) | (left != x))
        if seen.any():
            error = 16 * abs(row - self.y) + abs(left - self.x)
            i = np.where(seen, error, 1000).argmin()
            self.y, self.x = int(row[i]), int(left[i])

        projected = self.places + 4 * self.pace * _WAY
        hidden = np.zeros(8, bool)
        light = gray[_ROWS].sum(axis=1)
        for lane, x in [(self.y, self.x), self.trail]:
            light[lane, x * 84 // 160 : (x + 9) * 84 // 160 + 1] = 0
            hidden[lane] |= abs(projected[lane] - x) <= 9 + self.pace
        # As the lane wraps you can see two lyres. Keep the one coming in.
        wraps = light[:, :10].any(axis=1) & light[:, -11:].any(axis=1)
        light[wraps & (_WAY > 0), 55:] = 0
        light[wraps & (_WAY < 0), :29] = 0
        mass = light.sum(axis=1)
        x_at = light @ _COLS / np.maximum(mass, 1) - 4 + _WAY * self.pace / 2
        # Static pictures are receipts for prizes we've already collected.
        moving = abs(x_at - projected) < 2.5
        entering = np.where(_WAY > 0, x_at - 5, 144 - x_at) < 4 * self.pace + 1
        # If we actually missed, we'll see it move away from here.
        receipt = abs(x_at - self.receipts) <= 8
        loot = (mass > 60) & (entering | moving) & ~receipt
        self.receipts[loot] = -100

        lyre = (kind == 0) & (left >= 5) & (left <= 144)
        lyre &= ~wraps[row] | np.where(_WAY[row] > 0, left < 80, left > 80)
        # On a near miss our own afterimage can cover the lyre.
        danger = self.lyres & hidden
        x_at[danger] = projected[danger]
        danger[row[lyre]] = True
        x_at[row[lyre]] = left[lyre]
        self.places = x_at
        self.lyres = danger
        return loot & ~danger, danger

    def _cross(self, beat: int, loot: np.ndarray, danger: np.ndarray) -> int:
        # One bit per native frame. A horizontal path meets a prize if
        # we're close at the same time as the vertical path is in its lane.
        pace = self.pace
        x = _across(self.x, pace)
        pulse = (beat + _TIMES - 1) % 127 % 4 == 0
        y, visits = _lanes(self.y, pulse.tobytes())
        way = _WAY[:, None]
        start = np.rint(self.places).astype(np.int16)
        # We may already be on top of a prize in the current picture.
        lane = self.y
        if loot[lane] and abs(self.x - start[lane]) <= _TOUCH:
            self.receipts[lane] = start[lane]
            loot[lane] = False
        passes = start[:, None] + way * pace * _TIMES
        miss = abs(x - passes[:, None])
        catch = (miss <= _REACH) @ _TICKS
        touch = visits[:, :, None] & (catch * loot[:, None])[:, None, :]
        bags = np.packbits(touch != 0, axis=0, bitorder="little")[0]

        # Allow for a fresh lyre as soon as a lane empties.
        remains = np.where(_WAY > 0, 144 - start, start - 5)
        delay = np.where(loot | danger, remains.clip(0), 0)
        edge = np.where(way[:, None] < 0, 144 - x, x - 5)
        limit = pace * _TIMES - delay[:, None] + _MARGIN
        fresh_lyre = (edge <= limit[:, None]) @ _TICKS

        def overlaps(times: np.ndarray) -> np.ndarray:
            pairs = visits[:, :, None] & times[:, None, :]
            return np.bitwise_or.reduce(pairs, axis=0)

        close = (miss <= _MARGIN) @ _TICKS
        hurt = overlaps(close * danger[:, None])

        expires = np.where(_WAY > 0, 130 - start, start - 22)
        last = (expires + _REACH) // pace
        prizes = [
            (j, int(start[j]), int(_WAY[j] * pace), int(last[j]))
            for j in np.flatnonzero(loot & (last >= _FRAMES)).tolist()
        ]
        # Break ties in favor of bringing more prizes within easy reach.
        wait = np.clip(last - _FRAMES, 0, _SOON)
        ends = start + _WAY * pace * (_FRAMES + wait)
        finish_x, finish_y = x[:, -1], y[:, -1]
        turn = (
            abs(finish_y - np.arange(8)[:, None]) <= ((wait + 3) // 4)[:, None]
        )
        run = (
            abs(finish_x - ends[:, None]) <= (2 * pace * wait + _REACH)[:, None]
        )
        near = (
            turn[:, :, None]
            & run[:, None, :]
            & (loot & (wait > 0))[:, None, None]
        )
        nearby = np.packbits(near, axis=0, bitorder="little")[0]

        def count(deadline: int) -> np.ndarray:
            return _reachable(
                prizes, beat, pace, deadline, finish_x, finish_y, bags
            )

        costs = (
            (hurt & 15) > 0,
            hurt > 0,
            overlaps(fresh_lyre) > 0,
            -count(int(last.max())),
            -count(_FRAMES + _SOON),
            -_COUNT[bags],
            -_COUNT[bags | nearby],
        )
        best = np.lexsort([cost.ravel() for cost in reversed(costs)])[0]
        v, h = divmod(int(best), len(x))
        for t, lane in enumerate(y[v, :4]):
            if loot[lane] and miss[lane, h, t] <= _TOUCH:
                self.receipts[lane] = passes[lane, t]
        self.trail = int(y[v, 2]), int(x[h, 2])
        self.y, self.x = int(y[v, 3]), int(x[h, 3])
        moves = _gestures()
        return direction(moves[h, 0], moves[v, 0])

    def move(self, obs: np.ndarray, step: int) -> int:
        """Time lane changes from the first cauldron to enter."""
        gray = obs[-1]
        beat = self.beat
        if beat is None:
            stripe = gray[10:14].sum(axis=0)
            if not (light := stripe.sum()):
                return NOOP
            beat = round(float(stripe @ _COLS / light) - 11)
        banner = bool(gray[15, 21] == 0)
        if banner and not self.banner:
            # OBELIX WAVE holds the screen for 256 frames.
            beat -= 256
            self.lyres.fill(False)
            self.receipts.fill(-100)
        self.banner = banner
        self.beat = (beat + 4) % 127
        return NOOP if banner else self._cross(beat, *self._observe(gray))
