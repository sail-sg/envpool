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

"""Race to the next exit. The only input from the game is its RGB screen."""

from collections import deque

import numpy as np

from . import _hud
from . import _navigation as nav
from ._combat import Combat, Stores, ready
from ._doors import Passages
from ._exits import Signs
from ._floor import Surface, lighting
from ._goals import Turn
from ._movement import drive, in_reach, motor, use_switch
from ._sight import HOSTILE, Thing, View, associate, palette, panels, visible
from ._tracking import Tracker

_BERTH = {
    "spider": 135,
    "arachnotron": 75,
    "cyberdemon": 74,
    "mancubus": 70,
    "cacodemon": 55,
}


def _threat(t: int, foe: Thing) -> tuple[complex, complex, float, float]:
    age = t - foe.step
    velocity = foe.motion / (1 + 0.24 * age)
    return (
        foe.z + velocity * (age + 0.65),
        velocity,
        _BERTH.get(foe.name, 43),
        1 / (1 + 0.014 * age**2),
    )


def _green_flash(image: np.ndarray) -> bool:
    r, g, b = image[:, ::19, ::20].astype(int)
    return bool(np.count_nonzero((g > 170) & (g - r > 50) & (g - b > 50)) > 25)


class CIG2018:
    """Run unfamiliar levels, including new lives on the same clock.

    Use one instance per match. Pass the (3, 1080, 1920) framebuffer
    and the zero-based decision number. Keep counting through deaths.
    The 17 outputs are in contestant.cfg order.
    """

    def __init__(self) -> None:
        """Index the practice photos before joining a real-time match."""
        panels()
        palette()
        lighting()
        _hud.instruments()
        self.surveyor = nav.Surveyor()
        self.rooms: list[Surface] = []
        self.redraw_after = 45
        self._new_sketch(0)
        self.signs = Signs()
        self.supplies = Stores()
        self.passages = Passages()
        self._respawn(0)

    def _new_sketch(self, step: int) -> None:
        self.drew = step
        self.route = nav.Atlas(490, 3.9, 0.17, 0.81)

    def _respawn(self, t: int) -> None:
        self.odom = Tracker(self.surveyor, self.rooms)
        # A passage we've already crossed is a good place to go back to.
        for clue in self.signs.clues:
            if clue.kind == "passage" and clue.past:
                clue.past = clue.time = 0
        self.started = t
        self.combat = Combat()
        self.tracks: list[Thing] = []
        self.dead = False
        self.aim = 0j
        self.use = -99
        self.stalled = 0
        self.footsteps: deque[tuple[int, complex]] = deque(maxlen=32)
        self.until = t - 1
        self.patient = t + 9

    def _step_back(self, t: int, v: View, opening: bool) -> np.ndarray | None:
        # When we've stopped making headway, take another look from a few
        # steps away. Try where we actually walked to get here.
        self.footsteps.append((t, v.pos))
        how_far = max(
            (abs(v.pos - p) for time, p in self.footsteps if t - time < 12),
            default=0.0,
        )
        if opening:
            self.patient = t
        if how_far < 49 and t > self.patient + 11 and t > self.until:
            spots = [p for _, p in self.footsteps if abs(v.pos - p) > 110]
            if spots:
                self.out = spots[-1]
            else:
                self.out = v.pos - v.heading * 150
            self.until = t + 8
            self.patient = t + 6
        if t > self.until:
            return None
        if abs(self.out - v.pos) < 32:
            self.until = t
        # If even that route is blocked, look for room to move.
        if self.stalled > 2:
            rays = v.free.reshape(8, 16)
            i = rays.mean(1).argmax()
            gap = v.heading * (1 + 1j * (i - 3.5) / 3.0)
            self.out = v.pos + 150 * (
                gap if rays[i].mean() > 136 else 1j * v.heading
            )
        return drive(self.odom.due, self.out, self.out)

    def _following_sign(self, target: int, clues: int) -> bool:
        if target < 0:
            return False
        gates = self.passages.gates
        if target < len(gates):
            return gates[target].sign
        return target < len(gates) + clues

    def _act(
        self,
        t: int,
        v: View,
        image: np.ndarray,
        full: np.ndarray,
        hud: _hud.HUD,
    ) -> np.ndarray:
        odom = self.odom
        cols = odom.columns
        self.tracks = associate(v, t, visible(cols, v, t), self.tracks)
        enemies = [q for q in self.tracks if q.name in HOSTILE]
        other = [q for q in self.tracks if q.name not in HOSTILE]

        self.passages.remember(odom.panels)
        clues = self.signs.read(image, full, v, enemies, self.passages.gates)
        self.signs.mark(self.passages.gates)
        # Early on, an unopened cupboard might have a much better gun.
        armed = ready(hud)[3:].any()
        gates = self.passages.features(
            1.6 if armed else 2.56, v, t, 0.16 if armed else 0.86
        )
        pickups = self.supplies.features(v, hud, t, other)
        options = gates + clues + pickups
        bump = 0j
        if abs(self.aim) > 11 and (odom.moved / self.aim).real < 0.24:
            lost = self.aim - odom.moved
            n = lost / abs(lost)
            supported = (
                v.measured
                & (abs(v.points - 22 * n) < 36)
                & ((n * v.normal.conj()).real > 0.55)
            )
            if np.any(supported):
                nearest = np.where(
                    supported, abs(v.points - 22 * n), 1e6
                ).argmin()
                n = v.normal[nearest]
            bump = n * (18 * (abs(n.real) + abs(n.imag)))
        self.stalled = self.stalled + 1 if bump else 0

        scene = (
            t,
            v.scene,
            v.pos,
            v.heading,
            odom.due,
            options,
            bump,
            [_threat(t, e) for e in enemies],
        )
        plan = Turn(*self.route.plan(*scene))
        age = (t - self.drew) * 4
        if age >= self.redraw_after * 35:
            # After 45 seconds, do we still have a route to an EXIT
            # clue? If so, give ourselves longer between redraws.
            if (
                age < 90 * 35
                and self.drew == 0
                and self._following_sign(plan.target, len(clues))
            ):
                self.redraw_after = 90
            else:
                self._new_sketch(t)
                plan = Turn(*self.route.plan(*scene))
        a = drive(odom.due, plan.point, plan.look)
        busy = finish = False
        door = plan.door
        if plan.target >= 0:
            kind, i, point, n, _, _, _ = options[plan.target]
            close = abs(point - odom.due[1])
            if plan.target < len(gates):
                g = self.passages.gates[i]
                if door < 0:
                    g.trying += 0.5
                    if close < 100 and (
                        g.button or ((point - v.pos) / g.n).real >= 0
                    ):
                        door = i
            elif kind == nav.LOOT:
                drop = self.supplies.drops[i]
                drop.trips += 1
            else:
                clue = self.signs.clues[i]
                clue.time += 1
                key = clue.kind not in ("read", "passage")
                if key and close < 154:
                    a = use_switch(odom.due, point, n, t - self.use >= 2)
                    busy = finish = True

        opening = False
        if door >= 0:
            g = self.passages.gates[door]
            a = g.use(odom.due, t, plan.reverse)
            busy = abs(v.pos - g.p) < 118
            finish = g.sign and busy
            opening = t - g.raised < 3 and t - g.pressed < 9 and g.trying < 24
        elif not finish and self.stalled > 0:
            a[1] = t - self.use >= 7 and v.free[64] < 72

        reverse = self._step_back(t, v, opening)
        if reverse is not None and not finish:
            a = reverse
            busy = False
        a, w = self.combat.overlay(
            v, t, a, enemies, odom.due, odom.moved, hud, busy, finish
        )
        yaw = float(a[7])
        if not -180 <= yaw <= 180:
            raise ValueError(f"Invalid turn ({yaw!r} degrees per tic)")
        if door < 0 and not finish and reverse is None:
            a[2:7] = self.route.stride(yaw, 1.6)
        # If the exit is within arm's reach, we can finish even on
        # the way to another goal.
        if door < 0 and not a[1] and t - self.use >= 2:
            a[1] = any(
                in_reach(odom.due, g.p, g.n, 24)
                for g in self.passages.gates
                if g.sign and g.button and g.panel.step == t
            )
        if a[1]:
            self.use = t
        self.aim = motor(odom.due[0], odom.due[2], a)[0]
        action = np.zeros(17, np.float32)
        action[:9] = a
        if w:
            action[9 + w] = 1
        action[9] = (
            self.stalled > 1 and t % 7 == 0 and (not busy or t - self.use > 16)
        )
        odom.move(a)
        return action

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        """Choose the buttons to hold for four tics."""
        if (
            not isinstance(step, (int, np.integer))
            or not 0 <= step <= 2**31 - 1
        ):
            raise ValueError(
                f"Expected a nonnegative int32 decision number, got {step!r}"
            )
        # uint8 guarantees finite samples in [0, 255].
        if (
            not isinstance(obs, np.ndarray)
            or obs.dtype != np.uint8
            or obs.shape != (3, 1080, 1920)
        ):
            raise ValueError(
                f"Expected a (3, 1080, 1920) uint8 RGB screen at decision {step}"
            )
        rgb = obs[:, 2::3, ::3].copy()
        rgb[:, 302:] = obs[:, 908::3, 1::3]
        hud = _hud.read(rgb)
        if hud.health <= 0:
            self.dead = True
            action = np.zeros(17, np.float32)
            action[1] = step % 2
            return action
        if self.dead:
            self._respawn(step)
        age = step - self.started
        # Once we can see where we're going, keep tracking every move.
        if not self.odom.views and age < 10 and _green_flash(rgb):
            action = np.zeros(17, np.float32)
            action[1] = age in (1, 6)
            action[3] = 1
            return action
        full = np.ascontiguousarray(obs)
        view = self.odom.observe(full, rgb, step)
        return self._act(step, view, rgb, full, hud)
