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

"""Steal from banks and escape the police in Bank Heist."""

import numpy as np

from envpool.atari._controller import (
    DOWN,
    LEFT,
    NOOP,
    RIGHT,
    UP,
    Atari,
    with_fire,
)
from envpool.atari._paths import Links, distances
from envpool.atari._vision import boxes, coverage, print_glyphs

# A car covers four blocks, each four screen pixels square.
_COLS = 12 + 4 * np.arange(34)
_ROWS = 45 + 4 * np.arange(32)
_CX = (_COLS + 2) * 84 // 160
_CY = (_ROWS + 2) * 84 // 210
_WX = coverage(_COLS, 4, 160)
_WY = coverage(_ROWS, 4, 210)
_X, _Y = (v.ravel() for v in np.meshgrid(_COLS[:-1] + 4, _ROWS[:-1] + 4))
_BY, _BX, _INK = print_glyphs(bytes.fromhex("003c7e5a5a5a5aff"), _X - 4, _Y - 4)
_BANK = 142.0 * _INK[:, 0]
_DRIVE = {RIGHT: (1, 0), DOWN: (0, 1), LEFT: (-1, 0), UP: (0, -1)}
_ENTRY = 8 * 33
_EXIT = _ENTRY + 32
_YELLOW = 148
_GREEN = 127


def _banks(frame: np.ndarray) -> list[int]:
    # A bank and the dollar amount left behind by a robbery are
    # about the same size. Require the outline of the building.
    return np.flatnonzero(
        (abs(frame[_BY, _BX] - _BANK) < 2).all((1, 2))
    ).tolist()


class _Streets:
    def __init__(self, frame: np.ndarray, banks: list[int]) -> None:
        self.hue = int(frame[17, 32])
        # Choose a route on arrival. In later towns we hurry to refuel
        # unless we have a fourth car (second row by the fuel gauge).
        self.hurry = self.hue not in (_YELLOW, _GREEN) and not np.any(
            frame[6:9, 46:51] > int(frame[6, 43]) + 12
        )
        cells = frame[_CY[:, None], _CX]
        walls = (cells >= 0.77 * self.hue) & (cells <= self.hue + 1)
        for pos in [*banks, _ENTRY]:
            y, x = divmod(pos, 33)
            walls[y : y + 2, x : x + 2] = False
        self.backdrop = np.rint((_WY.T @ walls @ _WX) * self.hue)[18:69, 6:78]
        street = ~(
            walls[1:, 1:] | walls[1:, :-1] | walls[:-1, 1:] | walls[:-1, :-1]
        )
        self.roads = dict.fromkeys(np.flatnonzero(street).tolist())
        self.map = np.pad(street, 1)
        # At the top passage, leaving to the right takes us out of town.
        # Count it as a shortcut only in the open, yellow layout, where
        # approaching the exit helps shake off pursuers.
        rows = np.flatnonzero(street[:, 0] & street[:, -1])
        west = (rows + 1) * self.map.shape[1] + 1
        back = west if self.hue == _YELLOW else west[rows != 8]
        self.passages = Links(np.r_[west, back + 32], np.r_[west + 32, back])
        self.costs: dict[int, list[int]] = {}

    def distance(self, goal: int) -> list[int]:
        if goal not in self.costs:
            end = np.zeros_like(self.map)
            y, x = divmod(goal, 33)
            end[y + 1, x + 1] = True
            steps = distances(self.map, end, self.passages, diagonal=False)
            self.costs[goal] = steps[1:-1, 1:-1].ravel().tolist()
        return self.costs[goal]

    def turns(self, here: int) -> dict[int, int]:
        y, x = divmod(here, 33)
        options = {}
        for button, (dx, dy) in _DRIVE.items():
            at = (y + dy) * 33 + (x + dx) % 33
            if at in self.roads:
                options[button] = at
        return options


class BankHeist(Atari):
    """Rob nine banks for a full tank and a spare car at the exit."""

    task = "BankHeist-v5"

    def _reset(self) -> None:
        self.offset = 0
        self.city: _Streets | None = None
        self.changed = -2
        self.steer = RIGHT
        self.previous = 0
        self.notes: dict[int, int] = {}
        self.visits: dict[int, int] = {}

    def _track(
        self, f: np.ndarray, step: int, city: _Streets
    ) -> tuple[float, float, list[tuple[float, float]]] | None:
        sprites = f[18:69, 6:78] - city.backdrop
        police = []
        cars = []
        likely = []
        for left, top, w, h in boxes(sprites > 13):
            if w < 2 or h < 2:
                continue
            shape = sprites[top : top + h, left : left + w]
            x = (left + 6 + w / 2) / 0.525
            y = (top + 18 + h / 2) / 0.4
            peak = shape.max()
            if peak < 52:
                police.append((x, y))
                continue
            mass = shape.sum()
            if peak <= 80 and (city.hue != _YELLOW or mass <= 500):
                continue
            if mass <= 1050 and any(
                abs(x - _X[i]) < 3 and abs(y - _Y[i]) < 3 for i in self.banks
            ):
                continue
            if (
                city.hue != _YELLOW
                and 80 < peak < 130
                and (w >= 6 or h >= 5)
                and any(
                    step < until and abs(_X[i] - x) + abs(_Y[i] - y) < 16
                    for i, until in self.notes.items()
                )
            ):
                # Read just the car while it's still touching the value banner.
                bright_y, bright_x = np.nonzero(shape > 78)
                x = (left + 6 + 0.5 + float(bright_x.mean())) / 0.525
                y = (top + 18 + 0.5 + float(bright_y.mean())) / 0.4
            cars.append((x, y))
            if mass > 950 or not any(
                step < until and abs(_X[i] - x) + abs(_Y[i] - y) < 5
                for i, until in self.notes.items()
            ):
                likely.append((x, y))
        if not cars:
            return None

        def moved(pos: tuple[float, float]) -> float:
            dx = abs(pos[0] - self.x)
            return min(dx, abs(dx - 130)) + abs(pos[1] - self.y)

        self.x, self.y = x, y = min(likely or cars, key=moved)
        # The amount overlaps the car as we leave a bank. While
        # separating, the car is ahead of their combined centre.
        for i, until in self.notes.items():
            dx, dy = x - _X[i], y - _Y[i]
            if step >= until or abs(dx) + abs(dy) >= 8:
                continue
            if step < until - 37:
                x, y = float(_X[i]), float(_Y[i])
            else:
                if abs(dx) > 1.5:
                    x += 2 * np.sign(dx)
                if abs(dy) > 1.5:
                    y += 2 * np.sign(dy)
        return x, y, police

    def move(self, obs: np.ndarray, step: int) -> int:
        """Plan at street junctions and dodge cars closing in on us."""
        f = obs[-1]
        # Start on the same phase of the wheels, before the first corner.
        if step == 0 and f[32, 8] > 108:
            self.offset = 1
            return NOOP
        step -= self.offset
        flash = f[25, 4] != 0
        if self.city is None or f[17, 32] != self.city.hue:
            self.banks = _banks(f)
            if len(self.banks) < 2:
                return self.steer
            self.city = _Streets(f, self.banks)
            self.x, self.y = 16.0, 81.0
            self.goal = -1
            self.robbed = 0
            self.leaving = False
            self.flanked = False
            self.steer = RIGHT
            self.stuck = 0
            self.notes.clear()
            self.patrol = -1
            self.visits.clear()
            self.last_turn = step
            self.ready = 0
        elif not flash and (step % 4 == 0 or self.goal < 0):
            self.banks = _banks(f)
        city = self.city
        # Each bank turns into a cop. When all three are in pursuit
        # loop farther from the last target, so we can drop a charge
        # and escape before the next bank appears.
        if city.hue == _GREEN:
            pursuit = 31, 26, 19, 17.0, 6, -11, 20
        elif city.hue != _YELLOW:
            margin, weight = (21, 8.5) if city.hurry else (19, 17.0)
            pursuit = 24, 28, margin, weight, 6, -11, 15
        elif self.robbed < 3 or self.flanked and self.robbed < 6:
            pursuit = 36, 36, 16, 35, 7, 3, 20
        elif self.flanked:
            pursuit = 44, 22, 32, 49, 10, -8, 40
        else:
            pursuit = 33, 22 if self.robbed >= 6 else 20, 19, 22, 7, 10, 36
        delay, fuse, danger, fear, look, side, roam = pursuit
        if not flash:
            sighting = self._track(f, step, city)
        else:
            # Dynamite lights up the whole road. Estimate the car's
            # position until we can see the sprites again.
            dx, dy = _DRIVE[self.steer]
            self.x += 2 * dx
            self.y += 2 * dy
            sighting = (self.x, self.y, [])
        if sighting is None or not city.roads:
            return self.steer
        x, y, police = sighting
        # Another cop coming down the central road can cut us off
        # at the bottom turn. Keep the dynamite until it's closer.
        if (
            self.robbed == 3
            and not self.flanked
            and y > 160
            and x > 108
            and any(abs(a - 80) < 3 and b >= 161 for a, b in police)
        ):
            self.flanked = True
            self.ready += 3
        here = 33 * round((y - 49) / 4) + round((x - 16) / 4)
        if here not in city.roads:
            here = min(
                city.roads, key=lambda i: abs(_X[i] - x) + abs(_Y[i] - y)
            )
        self.stuck = self.stuck + 1 if here == self.previous else 0
        self.previous = here
        options = city.turns(here)
        if not options:
            return self.steer
        if (
            self.goal >= 0
            and self.goal != _EXIT
            and self.goal not in self.banks
        ):
            if abs(x - _X[self.goal]) + abs(y - _Y[self.goal]) < 14:
                self.robbed += 1
                self.notes[self.goal] = step + 42
            self.goal = -1

        if not self.banks or self.goal == here:
            self.goal = -1
        # The bank can be obscured as we approach. Use the needle
        # beside the tank to see if we really have all nine.
        if int(f[4, 27]) >= 19 or int(f[5, 27]) >= 26:
            self.leaving = True
        if self.leaving:
            self.goal = _EXIT
            if here == _EXIT:
                return RIGHT
        if self.goal < 0 and self.banks:
            # Leave the northern banks for later on the narrow maps.
            detour = (
                (28 if city.hue == _GREEN else 32)
                if city.hue != _YELLOW and self.robbed < 2
                else 0
            )

            def trip(i: int) -> float:
                cost = city.distance(i)[here] + (detour if _Y[i] < 72 else 0)
                if len(self.banks) < 2 or not city.hurry:
                    return cost
                # Consider the drive to the next bank, leaving one near
                # the exit till later if we can.
                onward = min(city.distance(k)[i] for k in self.banks if k != i)
                return cost + 1.5 * onward - 0.25 * city.distance(_EXIT)[i]

            self.goal = min(self.banks, key=trip)
        if self.goal < 0:
            # With no open bank, pick a distant unvisited turn.
            if (
                here == self.patrol
                or self.patrol < 0
                or step - self.last_turn >= roam * 4
                or self.stuck > 5
            ):
                self.patrol = min(
                    city.roads,
                    key=lambda i: (
                        abs(city.distance(here)[i] - roam)
                        + max(0.0, 8 - (step - self.visits.get(i, -100)) * 0.1)
                        + 0.01 * abs(_X[i] - 80)
                    ),
                )
                self.last_turn = step
            target = self.patrol
        else:
            target = self.goal
        self.visits[here] = step
        costs = city.distance(target)
        nearby = [
            (a - x, c - y) for a, c in police if abs(a - x) + abs(c - y) < 65
        ]

        hazards = nearby.copy()
        # A cop comes out of a robbed bank after about 40 steps.
        # Keep clear as it opens, even if no car is visible yet.
        if city.hue != _YELLOW:
            hazards.extend(
                (_X[i] - x, _Y[i] - y)
                for i, until in self.notes.items()
                if 0 < until - step <= 16
            )

        def expense(button: int) -> float:
            dx, dy = _DRIVE[button]
            risk = sum(
                max(0.0, danger - abs(a - dx * look) - abs(b - dy * look))
                for a, b in hazards
            )
            repeat = (
                (9.75 if self.stuck > 7 else -0.25)
                if button == self.steer
                else 0.0
            )
            u = options[button]
            return (
                costs[u]
                + fear * risk / 16
                + repeat
                + max(0, 3 - (step - self.visits.get(u, -100)))
            )

        directions = [b for b in options if here != _EXIT or b != RIGHT]
        cmd = min(directions, key=expense, default=self.steer)
        if cmd != self.steer and (step - self.changed >= 2 or here == _EXIT):
            self.steer = cmd
            self.changed = step
        if step >= self.ready:
            dx, dy = _DRIVE[self.steer]
            if any(
                8 <= abs(a) + abs(b) <= fuse and a * dx + b * dy < side
                for a, b in nearby
            ):
                self.ready = step + delay
                return with_fire(self.steer)
        return self.steer
