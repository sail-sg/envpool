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

"""Pick up a useful weapon or clear a blocked path without giving up the race."""

from dataclasses import dataclass

import numpy as np

from . import _navigation as nav
from ._goals import Target
from ._hud import HUD
from ._movement import Motion, motor, steer
from ._sight import Thing, View

WEAPONS = {
    "shotgun": 3,
    "chain-gun": 4,
    "launcher": 5,
    "plasma": 6,
    "bfg": 7,
    "double-shotgun": 3,
    "saw": 1,
}


def ready(h: HUD) -> np.ndarray:
    slots = np.array([
        0,
        1,
        h.bullets,
        h.shells,
        h.bullets,
        h.rockets,
        h.cells,
        h.cells // 40,
    ])
    return (slots > 0) & h.weapons


def supply(item: str, h: HUD, unarmed: bool) -> float:
    if item in WEAPONS:
        j = WEAPONS[item]
        if not h.weapons[j]:
            return (
                (3.3 if j in (6, 7) else 2.8 if unarmed else 1.4)
                if j != 1
                else 0.3
            )
    if item in ("view", "visor", "stealth"):
        return 0.0
    if item in ("mega", "invulnerability"):
        return 3.9
    if item == "sphere":
        return 3.0 if h.health < 90 else 1.3 if h.health < 180 else 0.0
    if item in ("medikit", "stimpack", "berserk"):
        if h.health >= 100:
            return 0.0
        return min(
            3.0,
            (108 - h.health)
            * (
                0.065
                if item == "berserk"
                else 0.035
                if item == "medikit"
                else 0.016
            ),
        )
    if item in ("green-armor", "blue-armor"):
        return (
            max(0, 1.4 - h.armor * 0.017)
            if item == "green-armor"
            else max(0, 2.3 - h.armor * 0.014)
        )
    if (
        item in ("shells", "shell-box", "shotgun", "double-shotgun")
        and h.weapons[3]
    ):
        return max(0, 1.9 - h.shells * 0.24)
    if item in ("bullet-box", "bullets", "chain-gun") and h.weapons[4]:
        return max(0, 1.5 - h.bullets * 0.04)
    if item in ("plasma", "bfg", "cell", "cell-pack") and h.weapons[6:].any():
        return max(0, 2.2 - h.cells * 0.026)
    if item in ("launcher", "rocket", "rocket-box") and h.weapons[5]:
        return max(0, 2.25 - h.rockets * 0.28)
    if item == "backpack" and unarmed:
        return 1.1
    return 0.0


def unit(q: complex) -> complex:
    return q / max(0.01, abs(q))


class Combat:
    def __init__(self) -> None:
        self.current = 2
        self.pickups: np.ndarray | None = None
        self.was = self.blocked = 0
        self.hurt = self.changed = -999
        self.moving = False

    def weapon_for(self, h: HUD, near: bool, aim: bool, t: int) -> int:
        # Keep our gun raised. Another selection can start another swap.
        loaded = ready(h)
        prefer = [7, 6, 3, 4, 2, 5, 1] if near else [7, 6, 5, 3, 4, 2, 1]
        choice = next(i for i in prefer if loaded[i])
        cooldown = t - self.changed
        if loaded[self.current] and (cooldown < 15 or not aim and choice == 5):
            choice = self.current
        # If we just picked it up, give it a moment to come up by itself.
        new = (
            self.pickups is not None
            and h.weapons[choice]
            and not self.pickups[choice]
        )
        self.pickups = h.weapons
        if new:
            self.current, self.changed = choice, t
            return 0
        ammo = (
            0,
            h.clip,
            h.bullets,
            h.shells,
            h.bullets,
            h.rockets,
            h.cells,
            h.cells,
        )[choice]
        need = self.current != choice or (h.clip != ammo and cooldown > 26)
        if need and cooldown >= 8:
            self.current, self.changed = choice, t
            return choice
        return 0

    def overlay(
        self,
        v: View,
        t: int,
        a: np.ndarray,
        enemies: list[Thing],
        due: Motion,
        moved: complex,
        h: HUD,
        busy: bool,
        near_exit: bool,
    ) -> tuple[np.ndarray, int]:
        if h.health + h.armor < self.was:
            self.hurt = t
        self.was = h.health + h.armor
        if self.moving and abs(moved) < 5:
            self.blocked += 1
        else:
            self.blocked = 0

        vel, z, face = due
        intent, _, look = motor(vel, face, a)
        lane = unit(intent) if abs(intent) > 4 else look

        def bearing(q: Thing) -> complex:
            return q.z + q.motion * min(t - q.step + 0.75, 4) - z

        def obstructs(d: complex) -> bool:
            plan = d / lane
            return (-12 < plan.real < 185 and abs(plan.imag) < 62) or abs(
                d
            ) < 80

        def rank(q: Thing) -> float:
            d = bearing(q)
            shoots = q.name in ("rifleman", "shotgunner", "gunner")
            return (
                abs(d) - 100 * obstructs(d) - 105 * shoots + 18 * (t - q.step)
            )

        foe = min(enemies, key=rank) if enemies else None
        d = bearing(foe) if foe else 1.0e6 + 0j
        priority = foe is not None and (
            obstructs(d)
            or not near_exit
            and rank(foe) < 63.84
            and (not busy or abs(d) < 210)
        )
        under_fire = t - self.hurt < 8
        jam = self.blocked > 2 and (under_fire or self.blocked > 6)
        reaches = abs(d) < 205 if foe else float(np.median(v.free[57:71])) < 150
        weapon = self.weapon_for(h, reaches or jam, priority, t)
        launcher = (
            h.weapons[5]
            and h.clip == h.rockets
            and (h.clip != h.bullets or self.current == 5)
        )
        fire = False
        if priority:
            if not a[1]:
                if jam and obstructs(d) and abs(d) < 82:
                    intent = -36 * unit(d)
                elif (
                    not busy
                    and not near_exit
                    and abs((d / lane).imag) < 56
                    and 0 < (d / lane).real < 147
                ):
                    side = 1 if (d / lane).imag <= 0 else -1
                    if abs((d / lane).imag) < 18 and (lane / face).real > 0.85:
                        side = (
                            1
                            if v.free[88:126].mean() >= v.free[2:40].mean()
                            else -1
                        )
                    urgency = min(0.75, max(0.0, 1 - abs(d) / 160))
                    intent *= 1 - 0.6 * urgency
                    intent += 1j * side * unit(lane) * 57 * urgency
                a = steer(due, intent, z + d)
            where = face * complex(np.exp(1j * np.radians(float(a[7]) * 2)))
            dot = d / where
            fire = dot.real > 0 and abs(dot.imag) < 34 + min(abs(d) * 0.1, 19)
        elif jam and under_fire and v.free[64] > 95:
            # A monster filling the doorway may be too close to recognize.
            fire = True
        if launcher and reaches and ready(h)[2:5].any():
            # Wait for the other gun to come up before squeezing the trigger.
            fire = False
        a[0] = fire
        self.moving = bool(a[3:7].any())
        return a, weapon


@dataclass
class Drop:
    """Remember a pickup, including whether the HUD confirmed collecting it."""

    name: str
    point: complex
    seen: int
    trips: int = 0
    obtained: bool = False
    tested: float = 0.0
    alongside: int = -99
    gone: float = 0.7


class Stores:
    def __init__(self) -> None:
        self.drops: list[Drop] = []
        self.last: HUD | None = None

    def features(
        self, v: View, h: HUD, t: int, promising: list[Thing]
    ) -> list[Target]:
        for q in promising:
            if q.step != t:
                continue
            drop = min(
                (
                    d
                    for d in self.drops
                    if d.name == q.name and abs(d.point - q.z) < 60
                ),
                key=lambda d: abs(d.point - q.z),
                default=None,
            )
            if not drop:
                drop = Drop(q.name, q.z, t)
                self.drops.append(drop)
            drop.point = q.z
            drop.gone *= 0.55
            drop.seen = t

        useful = []
        unarmed = not ready(h)[3:].any()
        for i, d in enumerate(self.drops):
            distance = abs(d.point - v.pos)
            slot = WEAPONS.get(d.name)
            if slot is not None and h.weapons[slot]:
                if distance < 36:
                    d.alongside = t
                if distance < 84 and self.last and not self.last.weapons[slot]:
                    d.obtained = True
                if t - d.alongside < 3 and distance < 55:
                    d.tested += 0.5 if distance > 34 else 2
            if d.seen < t:
                seen = (d.point - v.pos) / v.heading
                if abs(seen) < 37:
                    d.gone += 0.8
                if 48 < seen.real < 190 and abs(seen.imag) < seen.real * 0.9:
                    if (
                        v.free[int(64 + 48 * seen.imag / seen.real)]
                        > seen.real + 16
                    ):
                        d.gone += 0.16
            if d.gone > 4 or d.obtained:
                continue
            points = (
                0.46
                * supply(d.name, h, unarmed)
                / ((1 + d.gone**2) * (1 + 0.0017 * d.trips**2))
            )
            points /= 1 + 0.35 * d.tested
            if slot and slot >= 3 and unarmed:
                # Finding what we're looking for has to be worth more
                # than opening another cupboard that might have it.
                points *= 3.2
            if points > 0.04:
                useful.append(Target(nav.LOOT, i, d.point, 0j, 32, points))
        self.last = h
        return useful
