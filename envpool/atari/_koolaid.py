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

"""Koolaid. Cut across the yard and tag each Thirstie that has a straw out."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from envpool.atari._controller import DL, EIGHT_WAY, NOOP, Atari, direction
from envpool.atari._vision import window_reduce

_HOME = (80.0, 100.0)
type _Drink = tuple[int, float, float, float]
_X = (np.arange(5, 79) + 0.5) * 160 / 84
_LAG = 0.675  # steps since the position in the image
_Y = np.arange(40, 141, 20)
_CONTRAST = (214 - np.array([124, 131, 129, 115, 107, 96], np.float32))[:, None]
_ROUND = np.array(
    [-0.25, -0.50, 0.1, 0.9, 1, 0.9, 0.1, -0.5, -0.25], np.float32
)

# The pitcher changes color and can cross any of the six lanes.
# These vertical filters, fitted to gameplay images, suppress the
# silhouettes of Thirsties and their straws.
_VERTICAL = (
    np.array(
        [
            [2, -1, 5, 14, 1, -11, -9, 0],
            [2, -2, 12, -5, -3, 9, -12, -2],
            [4, -16, 4, -4, 6, -4, 4, 7],
        ],
        np.float32,
    )
    / 20
)
_FILTER = _VERTICAL.T @ _VERTICAL


def _pitcher(
    tray: np.ndarray, x: float, y: float
) -> tuple[float, float, float]:
    mask = np.maximum((_FILTER @ tray).reshape(48, 74) - 4, 0)
    i, j = round(x * 0.525) - 5, round(y * 0.4) - 12
    mask[max(0, j - 6) : max(0, j + 7), max(0, i - 5) : max(0, i + 6)] *= 4
    vals = window_reduce(np.pad(mask, ((3, 3), (2, 2))), 8, 2, np.add)
    total = vals[:, :-4] + vals[:, 2:-2] + vals[:, 4:]
    j, i = divmod(int(total.argmax()), total.shape[1])
    r, c = max(0, j - 6), max(0, i - 5)
    spot = mask[r : j + 8, c : i + 8]
    mass = spot.sum()
    if not mass:
        return x, y, 0
    row, col = spot.sum(1), spot.sum(0)
    axis = np.arange(len(col)) + c + 5.5
    u = float(axis @ col / mass)
    v = float((np.arange(len(row)) + r + 12.5) @ row / mass)
    return u * 160 / 84, v * 2.5, float((axis - u) ** 2 @ col / mass)


def _lanes(
    f: np.ndarray, tray: np.ndarray, x: float, y: float
) -> tuple[np.ndarray, ...]:
    # A Thirstie's body is round. When it stops to drink the
    # straw sticks out well below its body.
    torso = (
        tray[:, 4:6].mean(1) - 0.6 * tray[:, 0] - 0.4 * tray[:, -1]
    ) / _CONTRAST
    shape = (
        sliding_window_view(np.pad(torso, ((0, 0), (4, 4))), 9, axis=1) @ _ROUND
    )
    shape[(abs(_X - x) < 9) & (abs(_Y[:, None] - y) < 15)] *= 0.35
    below = 214 - f[20:61:8, 5:79].astype(np.float32)
    below[-1, :4] = below[-1, -4:] = 0
    stroke = np.pad((below - tray[:, 0]) / _CONTRAST, ((0, 0), (1, 1)))
    drink = np.minimum(1.25, stroke[:, :-2] + stroke[:, 1:-1] + stroke[:, 2:])
    i, j = np.arange(6), (shape + 0.15 * drink).argmax(1)
    return _X[j], drink[i, j] > 0.55, shape[i, j]


def _near(p: float, goal: float, margin: float) -> float:
    return min(max(p, goal - margin), goal + margin)


def _serve(
    x: float, y: float, big: bool, now: list[_Drink], soon: list[_Drink]
) -> tuple[float, float]:
    w, h = (10.5, 12.5) if big else (5.8, 7.5)
    best = (np.inf, *_HOME)
    # We can't tell which of the moving Thirsties will be next
    # to put its straw in. Touch a straw on the side facing the
    # other likely drinks, favoring those we could reach soonest.
    queue = [*now, *soon, (-1, *_HOME, 0.0)]
    for row, a, b, wait in now or soon:
        first = max(wait, (abs(x - a) - w) * 2, abs(y - b) - h, 0.0)
        u = 0.5 * _near(x, a, 0.35 * w)
        v = 0.5 * _near(y, b, 0.35 * h)
        weights = continuation = 0.0
        for k, r, s, ready in queue:
            if k == row:
                continue
            px, py = _near(r, a, w), _near(s, b, h)
            through_x = _near(px, x, first / 2)
            through_y = _near(py, y, first)
            more = max(
                2 * (abs(r - through_x) - w),
                abs(s - through_y) - h,
                ready - first,
                0.0,
            )
            chance = 0.12 if k < 0 else 0.55 if ready else 1.0
            weight = chance / (1 + more / 36) ** 3
            weights += weight
            continuation += weight * more
            u += weight * px
            v += weight * py
        cost = (
            first
            + 0.7 * continuation / weights
            + 0.45 * max(2 * abs(x - a), abs(y - b))
        )
        if cost < best[0]:
            best = cost, u / (0.5 + weights), v / (0.5 + weights)
    return best[1:]


class Koolaid(Atari):
    """Tag stopped Thirsties. Finish low enough to dive into the pool."""

    task = "Koolaid-v5"
    actions = (NOOP, *EIGHT_WAY)

    def _reset(self) -> None:
        self._x, self._y = 16.0, 42.0
        self._rows = [-1.0] * 6
        self._speeds = [0.0] * 6
        self._dx = self._dy = 0
        self._panel = -1

    def _music(self, f: np.ndarray, tray: np.ndarray, step: int) -> int:
        if f[5, 18] != self._panel:
            self._panel = int(f[5, 18])
            self._quiet = [0] * 6
            self._before = self._score = b""
            self._drinks = self._depth = 0
            self._corner = 0.0
            self._since = -1
            self._urgent = self._offset = self._prefer = 0
            self._dive = False

        # Count stable changes. In the max-pooled HUD adjacent
        # scores sometimes look the same.
        mark = f[1:4, 38:45].tobytes()
        if self._before == mark != self._score:
            self._drinks += bool(self._score)
            self._score = mark
        self._before = mark

        # The music lasts about 50 decisions per refill. Look for
        # the pool rising, or, if it's already full at the start,
        # the big pitcher extending across the gap between lanes.
        pool = (214 - f[63:78, 25:66:8].astype(np.int16)).sum(0)
        depth = round(float(np.median(pool)) / 37.2)
        start = self._since < 0
        refilled = self._depth < min(36, depth)
        self._depth = depth
        if start:
            left = tray.reshape(48, 74)[:18, :12]
            ink = (
                float(left[[0, 7, 8, 15, 16]].sum())
                if 1200 <= left.sum() < 3600
                else 0.0
            )
            refilled = min(self._corner, ink) > 0 and self._corner + ink >= 620
            self._corner = ink

        if refilled:
            self._since = step - start
            self._dive = (
                not start and self._drinks >= 15 and max(self._quiet) > 30
            )
            # Early on, clear space in the top lanes, where we
            # catch refills. Finish near the water as the yard empties.
            if start or self._drinks < 8:
                self._prefer, self._urgent, self._offset = (
                    1,
                    45,
                    9 if start else 20,
                )
            elif self._drinks < 15:
                self._prefer, self._urgent, self._offset = 0, 40, 0
            else:
                self._prefer, self._urgent, self._offset = -1, 29, 9
        return step - self._since + 1 if self._since >= 0 else -1

    def _aim(
        self,
        x: float,
        y: float,
        big: bool,
        now: list[_Drink],
        soon: list[_Drink],
        music: int,
    ) -> tuple[float, float]:
        if self._dive:
            guests = [q for q in now if q[0] != 4]
            ready = [q for q in soon if q[0] not in (4, 5)]
            queue = (
                guests
                or (ready if music <= 30 else [])
                or now
                or ready
                or [q for q in soon if q[0] == 4]
            )
            if queue:
                q = min(
                    queue,
                    key=lambda d: max(d[3], 2 * abs(x - d[1]), abs(y - d[2])),
                )
                row, u, v, _ = q
                if row == 4:
                    # Go round and touch him from below, before
                    # the music ends and the pitcher drifts away.
                    dx = 0 if y - v >= 16 else (14 if x > u else -14)
                    return u + dx, v + 16
                a, b = _serve(x, y, big, [q], [])
                for j, r, s, _ in now:
                    if j == 4 and abs(a - r) < 14 and abs(b - s) < 16:
                        b = min(b, s - 16)
                return a, b
        elif music <= 3 and len(now) >= 2 and now[0][0] <= 1:
            # As we come out of the corner, clear a refill lane
            # first. Touch the side facing the next straw.
            (_, u, v, _), (_, a, _, _) = now[:2]
            return _near(a, u, 4), v + 4
        elif 0 < music <= 52 and (now or soon):
            if music >= self._urgent:
                # When he shrinks he drifts up and left. Line up
                # one more straw along that diagonal.
                c = self._offset
                if self._prefer == 1 and len(now) >= 2:
                    p, q = now[:2]
                    # Two straws fit in a slide if their
                    # cross sections along the diagonal overlap.
                    if abs((p[1] - p[2]) - (q[1] - q[2])) > 30:
                        c = 20
                _, u, v, _ = min(
                    now or soon,
                    key=lambda q: 2 * abs(q[1] + c - x) + abs(q[2] + c - y),
                )
                return min(145, u + c), min(153, v + c)
            if self._prefer < 0 or self._prefer > 0 and music >= 28:
                now = [
                    q for q in now if (q[0] <= 1) == (self._prefer > 0)
                ] or now
                soon = [
                    q for q in soon if (q[0] <= 1) == (self._prefer > 0)
                ] or soon
        return _serve(x, y, big, now, soon)

    def move(self, obs: np.ndarray, step: int) -> int:
        """Follow a straw or intercept an approaching Thirstie."""
        f = obs[-1]
        if not f[5, 18] or np.count_nonzero(f[24:54:7, 26:68:9] == 214) < 10:
            return DL
        tray = (214 - f[12:60, 5:79].astype(np.float32)).reshape(6, 8, 74)
        music = self._music(f, tray, step)
        self._x, self._y, span = _pitcher(tray, self._x, self._y)
        pos, stem, mass = _lanes(f, tray, self._x, self._y)
        now: list[_Drink] = []
        soon: list[_Drink] = []
        for j, (u, v, held, size) in enumerate(
            zip(
                pos.tolist(),
                _Y.tolist(),
                stem.tolist(),
                mass.tolist(),
                strict=True,
            )
        ):
            self._quiet[j] = 0 if size >= 1.2 else self._quiet[j] + 1
            if size < 1.65:
                self._rows[j] = -1
                continue
            delta = u - self._rows[j]
            if self._rows[j] >= 0 and abs(delta) < 7:
                self._speeds[j] = 0.5 * (self._speeds[j] + delta)
            du = self._speeds[j]
            self._rows[j] = u
            if held:
                now.append((j, u, v, 0.0))
            elif du < -1 and u > 62 or du > 1 and u < 98:
                t = max(3, ((99 if du < 0 else 61) - u) / du)
                soon.append((j, _near(u + t * du, 79.5, 27.5), v, t * 6))
        x, y = (
            self._x + 3 * _LAG * self._dx,
            self._y + 6 * _LAG * self._dy,
        )
        a, b = self._aim(x, y, span > 2.3, now, soon, music)
        self._dx = int(x < a - 1) - int(x > a + 1)
        self._dy = int(y < b - 2) - int(y > b + 2)
        return direction(self._dx, self._dy)
