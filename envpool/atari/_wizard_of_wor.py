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

"""Hunt in the Wizard's dungeons using the radar scanner."""

import numpy as np

from envpool.atari._controller import (
    DF,
    DOWN,
    FIRE,
    FOUR_WAY,
    LEFT,
    LF,
    NOOP,
    RF,
    RIGHT,
    UF,
    UP,
    Atari,
    with_fire,
)

# Eleven corridors across and six deep. At each crossing compare the
# nearest radar echo with the open lines of fire.
_X = (20 + 12 * np.arange(11)) * 84 // 160
_Y = (32 + 20 * np.arange(6)) * 84 // 210
_RX = (62 + 4 * np.arange(11)) * 84 // 160
_RY = (167 + 4 * np.arange(6)) * 84 // 210
_V = (26 + 12 * np.arange(10)) * 84 // 160
_H = np.arange(5) * 8 + 16


class _Dungeon:
    def __init__(self, f: np.ndarray) -> None:
        # A solid wall across the middle of a passage blocks both
        # movement and the shots we could take down that passage.
        across = f[_Y[:, None], _V] < 50
        vertical = f[_H[:, None], _X] < 50
        self.links: list[dict[int, int]] = [{} for _ in range(66)]
        cost = np.full((66, 66), 74, np.int16)
        np.fill_diagonal(cost, 0)

        def add(i: int, j: int, a: int, b: int) -> None:
            self.links[i][a] = j
            self.links[j][b] = i
            cost[i, j] = cost[j, i] = 1

        for y, x in zip(*across.nonzero(), strict=False):
            i = 11 * int(y) + int(x)
            add(i, i + 1, RIGHT, LEFT)
        for y, x in zip(*vertical.nonzero(), strict=False):
            i = 11 * int(y) + int(x)
            add(i, i + 11, DOWN, UP)
        # All-pairs distances for chasing targets around corners.
        for i in range(66):
            np.minimum(cost, cost[:, i, None] + cost[i], out=cost)
        self.dist = cost.tolist()
        self.aim: list[dict[int, int]] = []
        for links in self.links:
            shot = {}
            for button, cell in links.items():
                while True:
                    shot[cell] = button
                    if button not in self.links[cell]:
                        break
                    cell = self.links[cell][button]
            self.aim.append(shot)


class WizardOfWor(Atari):
    """Chase echoes on the radar and fire down open passages."""

    task = "WizardOfWor-v5"
    actions = (NOOP, FIRE, *FOUR_WAY, UF, RF, LF, DF)

    def _reset(self) -> None:
        self.maze: _Dungeon | None = None
        self.cell = -1
        self.heading = UP
        self.turned_at = 0
        self.crossed_at = 0
        self.previous = -1
        self.entered_at: int | None = None
        self.join: int | None = None

    def move(self, obs: np.ndarray, step: int) -> int:
        """Enter on a radar sweep, then line up a shot at each junction."""
        f = obs[-1]
        if self.join is None:
            if not f[66:75, 32:52].any():
                return NOOP
            # Let the first group spread out past our corner.
            self.join = step + 16
        if step < self.join:
            return NOOP
        # The gold player is brighter than the walls and the monsters.
        y, x = np.nonzero(f[9:56] > 150)
        if len(x) < 4:
            self.cell = -1
            self.heading = UP
            self.entered_at = None
            return UF
        x0 = (float(np.median(x)) + 0.5) * (160 / 84)
        y0 = (float(np.median(y)) + 9.5) * 2.5
        col = min(10, max(0, round((x0 - 20) / 12)))
        row = min(5, max(0, round((y0 - 32) / 20)))
        cell = 11 * row + col
        if self.cell != cell:
            self.previous = self.cell
            self.cell = cell
            self.crossed_at = step
        if self.entered_at is None:
            self.entered_at = step
            self.turned_at = step
        # Refresh a few decisions into a new dungeon, when the
        # observation stack can no longer contain the old one.
        if self.maze is None or step - self.entered_at == 13:
            self.maze = _Dungeon(obs.min(0))
        maze = self.maze
        if step - self.entered_at < 15:
            return UF
        # Blips blink even when their owners vanish from the dungeon.
        blink = obs[-3:, _RY[:, None], _RX]
        echoes = np.flatnonzero((blink > 28).any(0)).tolist()
        links = maze.links[cell]
        if not links or not echoes:
            return UF
        cost = maze.dist[cell]
        if cell in echoes:
            echoes.remove(cell)
        if not echoes:
            return with_fire(self.heading)
        stuck = step - self.crossed_at > 11
        if step - self.turned_at >= 5 or stuck:

            def evaluate(k: int) -> float:
                u = links[k]
                towards = maze.dist[u]
                # Favour a new firing angle, without turning back.
                score = float(
                    -7 * (k == self.heading) - 8 * (u == self.previous)
                )
                if stuck and k == self.heading:
                    score -= 25
                score -= 10 * min(towards[t] for t in echoes)
                for t in echoes:
                    d = cost[t]
                    if maze.aim[cell].get(t) == k:
                        score += 240 / (1 + d)
                    elif towards[t] < d and d <= 3:
                        score += 4 - d
                    elif towards[t] > d and d <= 2:
                        score += 3 - d
                return score

            button = max(links, key=evaluate)
            if self.heading != button:
                self.heading = button
                self.turned_at = step
        return (
            self.heading
            if (step - self.entered_at) % 2 == 0
            else with_fire(self.heading)
        )
