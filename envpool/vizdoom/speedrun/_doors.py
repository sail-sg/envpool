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

"""Remember doors and which side we came through."""

from typing import NamedTuple

import numpy as np

from . import _navigation as nav
from ._goals import Target
from ._movement import Motion, drive, in_reach, use_switch
from ._sight import AXES, View, panels


class Door(NamedTuple):
    name: str
    pos: complex
    facing: complex
    elevated: float
    step: int
    width: int


def read(cols: np.ndarray, v: View, t: int) -> list[Door]:
    b = panels()
    found = b.photos.panels(cols, float(np.angle(v.heading)))
    result: list[Door] = []
    hit = v.points[v.measured]
    angles = v.normal[v.measured]
    for i, a, c, x, y, z, score, _ in sorted(
        found, key=lambda panel: -panel[6]
    ):
        if x <= 0 or x > 1200:
            continue

        pos = v.pos + v.heading * complex(x, y)
        if any(abs(p.pos - pos) < 32 for p in result):
            continue
        w = int(b.sizes[i, 1])
        face = v.heading * complex(c, -a)
        d = pos - v.pos
        near = (abs(hit - d) < w * 0.47) & ((angles / face).real > 0.91)
        support = np.count_nonzero(near)
        weight = score
        if support >= 3:
            # Project the centre of the panel back onto the actual
            # surface. A good reading of its face tells us both how
            # far away it is and from which side to try it.
            axis = AXES[
                (int(round(np.angle(angles[near].mean()) * 4 / np.pi))) % 8
            ]
            ranges = (hit[near] / axis).real
            perp = np.median(ranges)
            old = (d / axis).real
            spread = np.ptp((hit[near] / axis).imag)
            if (
                np.count_nonzero(abs(ranges - perp) < 3) >= 3
                and spread > min(32, w * 0.23)
                and old > 0
            ):
                if abs(perp - old) < 25:
                    pos = v.pos + d * (perp / old)
                    face = axis
                    weight += 8
        if weight < 8.5 and (b.names[i] not in BUTTONS or weight < 4.5):
            continue
        result.append(Door(str(b.names[i]), pos, face, z, t, w))
    return result


BUTTONS = {"lever", "terminal", "keypad"}
EXIT = {"lever", "EXITDOOR"}


WOOD = {"BIGDOOR5", "BIGDOOR6", "BIGDOOR7"}


def has_frame(q: Door, v: View) -> np.ndarray | None:
    """At each end, do we see a jamb sticking out, or more of the same wall?"""
    half = q.width * 0.5
    wall = (v.pos - q.pos + v.points[v.measured]) / q.facing
    normals = v.normal[v.measured] / q.facing
    parallel = normals.real > 0.91
    face = parallel & (abs(wall.imag) < half * 0.65) & (abs(wall.real) < 14)
    if face.sum() < 3:
        return None
    forward = np.median(wall[face].real) - wall.real
    section = parallel & (abs(forward) < 2.5)
    inset = (forward >= 5) & (forward <= 86)
    reads = []
    for hand in (-1, 1):
        x = wall.imag * hand
        edge = (parallel & (x >= 0.74 * half) & (x < half + 60)) | (
            (normals.imag * hand > 0.91) & (x >= 18) & (x < half + 12)
        )
        jamb = np.count_nonzero(inset & edge) >= 2
        extended = (x > half + 56) & (x < half + 120) & section
        continued = np.count_nonzero(extended) >= 3 and not np.any(
            (x > half * 0.65) & (x < half + 56) & inset
        )
        reads.append(1 if jamb else -1 if continued else 0)
    return np.asarray(reads)


class Gate:
    def __init__(self, q: Door) -> None:
        self.panel = q
        self.sign = q.name in EXIT
        self.button = q.name in BUTTONS
        self.enough = 0

        self.pressed = -999
        self.raised = -999
        self.looked = 0.0
        self.behind = False
        self.rebuffs = 0

        self.trying = 0.0
        self.fail = 0
        self.frame = np.zeros(2)
        self.opened = 0
        self.read(q)

    def read(self, q: Door, reverse: bool = False) -> None:
        dt = q.step - self.panel.step
        moved = (
            not self.button
            and 0 < dt < 4
            and abs(q.facing - self.panel.facing) < 0.1
            and q.elevated < self.panel.elevated - 5 * dt
        )
        if moved:
            self.raised = q.step
            if 0 < q.step - self.pressed <= 6:
                self.opened += 1
        deep = 0 if self.button else 8
        self.p = q.pos + deep * q.facing
        self.n = q.facing * (-1 if reverse else 1)
        if dt > 0:
            self.enough = (
                self.enough + dt
                if abs(self.panel.elevated - q.elevated) < 4 and dt < 4
                else 0
            )
        self.panel = q

    def feature(
        self, i: int, motivation: float, t: int, v: View, cupboard: float
    ) -> Target:
        f = v.heading / self.n
        d = (v.pos - self.p) / self.n
        seen = (self.p - v.pos) / v.heading
        if self.fail >= 7 and t - self.raised > 14:
            self.rebuffs = max(self.rebuffs, self.fail - 6)
        if not self.button and seen.real > 14 and abs(seen) < 240:
            col = int(64 + 48 * seen.imag / seen.real)
            if 6 <= col < 121:
                centre = slice(col - 4, col + 5)
                through = (v.free[centre] > seen.real + 40) & v.measured[centre]
                if through.sum() >= 4:
                    self.raised = t
                    self.enough = 0
                    if self.looked > 0.6:
                        self.fail = 0
                        self.rebuffs = 0
                    self.looked += max(0.01, abs(f.real) - 0.65)

        worth = 14 if self.sign else 2 if self.button else motivation
        if self.panel.name == "DOOR3" and abs(self.p) > 112:
            # We've often found gear behind these red-striped doors.
            worth *= cupboard
        worth /= 1 + (self.fail * 0.07) ** 2 + (self.trying * 0.021) ** 2
        if 36 < d.real < 148 and abs(d.imag) < 52:
            self.behind = True
        used = self.behind
        if not self.button:
            if used and (not self.sign or self.looked > 1.5):
                worth = 0
            elif not self.sign or used:
                worth *= 1 / (1 + self.looked)
        # Extra running time to wait for a closed door.
        cost = (
            0.1
            if t - self.raised < 15
            else (2 if used else 3) + self.fail * 0.08
        )
        if not self.sign and self.rebuffs:
            cost += self.rebuffs * 0.75
            worth /= 1 + 0.12 * self.rebuffs**2
        if self.panel.name in WOOD and self.opened < 3 and not self.sign:
            if (
                abs(seen) < 610
                and seen.real > 8
                and (v.heading / self.panel.facing).real > 0
            ):
                read = has_frame(self.panel, v)
                if read is not None:
                    self.frame = np.clip(self.frame + read, -5, 6)
            reliable = self.frame >= 1.5
            if not reliable.all():
                belief = 0.24 if reliable.any() else 0.07
                if self.frame.min() < -1:
                    belief *= 0.1
                worth *= belief
                # It might be worth a look. Don't plan on walking through it.
                cost = max(10.1, cost)
        return Target(
            nav.BUTTON if self.button else nav.DOOR,
            i,
            self.p,
            self.n,
            self.panel.width,
            worth,
            cost,
        )

    def use(self, due: Motion, t: int, backwards: bool) -> np.ndarray:
        _, z, _ = due
        p = self.p
        n = -self.n if backwards else self.n
        q = (p - z) / n
        x, y = q.real, q.imag
        margin = max(6, min(35, self.panel.width / 2 - 22))
        obstructed = self.panel.step == t and self.enough >= 2
        recent = not obstructed and t - self.raised < 10
        if self.button:
            a = use_switch(due, p, n, t - self.pressed >= 2)
        else:
            to = p - n * 36 if abs(y) > margin and x > 0 else p + n * 192
            gaze = p + n * 128 if x < 20 or recent else p
            a = drive(due, to, gaze)
            ready = t - self.pressed >= (4 if obstructed else 12) and not recent
            a[1] = ready and in_reach(
                due, p, n, max(12, self.panel.width * 0.43)
            )
        if a[1]:
            self.pressed = t
        self.trying += 1
        if abs(q) < 72 and not recent:
            self.fail += 1
        return a


class Passages:
    def __init__(self) -> None:
        self.gates: list[Gate] = []

    def remember(self, observations: list[Door]) -> None:
        for q in observations:
            i = min(
                range(len(self.gates)),
                key=lambda j: abs(self.gates[j].p - q.pos),
                default=None,
            )
            if i is not None:
                g = self.gates[i]
                same = (g.n / q.facing).real
                if abs(g.p - q.pos) < 62 and g.button == (q.name in BUTTONS):
                    g.read(q, same < 0)
                    continue
            self.gates.append(Gate(q))

    def features(
        self, motivation: float, v: View, t: int, cupboard: float
    ) -> list[Target]:
        return [
            g.feature(i, motivation, t, v, cupboard)
            for i, g in enumerate(self.gates)
        ]
