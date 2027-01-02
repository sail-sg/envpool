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

"""Keep our bearings when the camera turns and the body keeps sliding.

Match nearby walls for precision, then check the result against older
landmarks (including the floor). On respawn keep those landmarks but
start at rest at the origin.
"""

import numpy as np

from . import _doors, _floor
from . import _navigation as nav
from ._movement import (
    Motion,
    check_heading,
    check_motion,
    check_position,
    motor,
)
from ._sight import RAYS, View, palette


def register(current: View, views: list[View]) -> complex:
    """Use only the displacement perpendicular to a matched wall.

    Along a featureless corridor we leave the tangential speed at the
    motor prediction instead of snapping to some arbitrary brick.
    """
    z0 = current.points
    plane = np.stack([v.normal for v in views])
    walls = np.stack([v.pos + v.points for v in views])
    observers = np.array([v.pos for v in views])[:, None]
    to_local = np.conj([v.heading for v in views])[:, None]
    lines = np.array([v.measured for v in views])
    rows = np.arange(len(views))[:, None]
    offset = 0j
    for outer in range(4):
        now = current.pos + offset + z0
        relative = (now - observers) * to_local
        proj = (relative.imag / np.maximum(relative.real, 4.0)) * 48 + 64
        ix = np.clip(proj.astype(int), 0, len(RAYS) - 1)
        normals = plane[rows, ix]
        error = np.real((walls[rows, ix] - now) * normals.conj())
        ok = (
            (relative.real > 0)
            & (proj >= 0)
            & (proj < 128)
            & lines[rows, ix]
            & current.measured
        )
        ok &= np.abs(np.imag(current.normal * normals.conj())) < 0.3
        # Several views can each contribute, provided they still overlap.
        weights = (ok & (abs(error) < 85)) / (
            1 + (error / (25 if outer == 0 else 5)) ** 2
        )
        # Solve a regularized 2x2 weighted least squares system.
        x, y = normals.real, normals.imag
        a = (weights * x * x).sum() + 1.6
        b = (weights * x * y).sum()
        d = (weights * y * y).sum() + 1.6
        vx = (weights * x * error).sum() - 0.7 * offset.real
        vy = (weights * y * error).sum() - 0.7 * offset.imag
        adjust = complex(d * vx - b * vy, a * vy - b * vx) / (a * d - b * b)
        offset += adjust
        if abs(adjust) < 0.1:
            break
    return offset


class Tracker:
    def __init__(
        self, surveyor: nav.Surveyor, memory: list[_floor.Surface]
    ) -> None:
        self.surveyor = surveyor
        self.memory = memory
        self.views: list[View] = []
        self.last_panels: list[_doors.Door] = []
        self.pos = self.prev = self.v = self.moved = 0j
        self.heading = 1 + 0j
        self.pending = np.zeros(9, np.float32)

    def faces(self, cols: np.ndarray) -> list[_floor.Flat]:
        floor = _floor.find(cols, self.heading, False)
        if not floor or floor[0].quality < 0.072:
            floor.extend(_floor.find(cols, self.heading, True))
        return sorted(floor, key=lambda f: -f.quality)[:3]

    def observe(self, full: np.ndarray, rgb: np.ndarray, step: int) -> View:
        check_motion((self.v, self.pos, self.heading))
        self.columns = nav.encode(rgb, palette())
        # Match the practice photographs at doors and sprites; sample the
        # other side of each 3x3 patch when registering horizontal surfaces.
        pixel = full[:, 1::3, 2::3]
        view = View(full, self.pos, self.heading)
        self.heading = view.heading
        check_heading(self.heading)
        flats = self.faces(nav.encode(np.ascontiguousarray(pixel), palette()))
        for f in flats:
            r = abs(f.yaw - self.heading)
            if r < 0.003:
                break
            if view.scene.confidence < 0.21 and f.quality > (
                0.012 if r < 0.03 else 0.027 if r < 0.18 else 0.065
            ):
                check_heading(f.yaw)
                view.points *= f.yaw / self.heading
                self.heading = view.heading = f.yaw
                break
        if (
            view.points.shape != RAYS.shape
            or not np.isfinite(view.points).all()
        ):
            raise ValueError("Expected one finite wall estimate per ray")
        self.anchor(view, step)
        check_position(view.pos)
        if self.views and view.measured.sum() > 3:
            use = [
                self.views[-1],
                *[v for v in self.views[:-1] if abs(v.pos - self.pos) < 650][
                    -4:
                ],
            ]
            slip = register(view, use)
        else:
            slip = 0j
        rough = self.pos + slip
        check_position(rough)
        observation = rough
        locks = []

        for f in flats:
            if f.quality < 0.01 or abs(f.yaw - self.heading) > 0.04:
                continue
            match, surface, point = _floor.compare(f, rough, self.memory, step)
            locks.append((match, f, surface, point))
        if locks:
            match, _, _, q = max(
                locks, key=lambda item: item[0] * min(1, item[1].quality / 0.04)
            )
            if match > 0.18 or (match > 0.095 and abs(q - rough) < 6):
                check_position(q)
                observation = q
        recent, global_slip = self.surveyor.match(
            view.scene, view.points, view.pos, observation, self.prev
        )
        observation = self.pos + global_slip
        self.v += recent
        check_motion((self.v, observation, self.heading))
        if locks:
            for corr, tex, surface, fix in locks[:2]:
                if surface is not None and corr > 0.105:
                    if abs(observation - fix) < 2.5:
                        surface.add(tex, observation, step)
                elif tex.quality > 0.025:
                    if len(self.memory) >= 40:
                        self.memory.remove(
                            min(
                                self.memory,
                                key=lambda p: p.visited + 240 * p.best,
                            )
                        )
                    self.memory.append(_floor.Surface(tex, observation, step))
        self.pos = view.pos = observation
        self.moved = self.pos - self.prev
        self.prev = self.pos
        if len(self.views) >= 2:
            check = self.views[-2]
            if (
                abs(check.pos - self.pos) < 32
                and abs(check.heading - self.heading) < 0.45
            ):
                self.views.pop()
        self.views = [*self.views[-11:], view]
        self.publish(step)
        # The old buttons are still held for the two tics before we react.
        self.due = self.advance((self.v, self.pos, self.heading), self.pending)
        return view

    def anchor(self, v: View, t: int) -> None:
        self.panels = _doors.read(self.columns, v, t)
        candidates = []
        for q in self.panels:
            if q.name in _doors.WOOD:
                continue
            for d in self.last_panels:
                if d.name != q.name or abs(q.facing - d.facing) > 0.15:
                    continue
                slip = d.pos - q.pos
                # We can't have been thrust through a doorway that's
                # still in front of us. See what actually moved.
                if abs(slip) > 128 or abs(self.pos + slip - self.prev) > 102:
                    continue
                reach = abs(q.pos - v.pos)
                if reach < 200:
                    candidates.append((
                        reach + abs(slip) + 24 * (t - 1 - d.step),
                        slip,
                    ))
        self.expected = self.pos
        if candidates:
            delta = min(candidates, key=lambda x: x[0])[1]
            self.pos += delta
            v.pos = self.pos
            self.v += delta

    def publish(self, t: int) -> None:
        # Express door measurements in our corrected coordinates.
        final = self.pos - self.expected
        self.panels = [q._replace(pos=q.pos + final) for q in self.panels]
        self.last_panels = self.panels + [
            p for p in self.last_panels if t - p.step < 3
        ]

    def clip(
        self, v: complex, initial: complex, goal: complex
    ) -> tuple[complex, complex]:
        """Slide along a visible wall if our forecast crosses it."""
        old = self.views[-1]
        if abs(goal - initial) < 0.01:
            return v, goal
        p = old.points[old.measured]
        n = old.normal[old.measured]
        w = np.full_like(p.real, 4.0)
        front = [d for d in self.panels if d.elevated > -80]
        if front:
            p = np.r_[p, [d.pos - old.pos for d in front]]
            n = np.r_[n, [d.facing for d in front]]
            w = np.r_[w, [d.width * 0.5 - 4 for d in front]]
        to = (p + old.pos - initial) * n.conj()
        progress = (goal - initial) * n.conj()
        rim = 16 * np.maximum(1.0, np.abs(n.real) + np.abs(n.imag))
        time = (to.real - rim) / np.maximum(1.0e-6, progress.real)
        within = abs(to.imag - progress.imag * time.clip(0, 1)) < w + 14
        through = (
            within & (to.real > rim - 3) & (progress.real > 2) & (time < 1)
        )
        if np.any(through):
            i = np.where(through, time, 1e6).argmin()
            goal -= n[i] * (1 - time[i]) * progress[i].real
            v -= n[i] * max(0, (v / n[i]).real)
        return v, goal

    def advance(self, motion: Motion, action: np.ndarray) -> Motion:
        speed, start, heading = motion
        velocity, distance, face = motor(speed, heading, action, 2)
        velocity, end = self.clip(velocity, start, start + distance)
        return check_motion((velocity, end, face))

    def move(self, action: np.ndarray) -> None:
        self.v, self.pos, self.heading = self.advance(self.due, action)
        self.pending = action.copy()
