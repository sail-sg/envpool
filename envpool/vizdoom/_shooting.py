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

"""Play the shooting galleries from the last frame of the default stack."""

import math

import numpy as np

from envpool.heuristic import StatefulHeuristic
from envpool.vizdoom._vision import COL, TURN, bearing


def controls(direction: int, fire: bool) -> np.ndarray:
    """Press left, right and/or attack in a three-button gallery."""
    return np.array((direction < 0, direction > 0, fire), np.float32)


def _sprite(obs: np.ndarray) -> float | None:
    """Find the purple and orange monster, or its dark silhouette in gray."""
    if obs.shape[0] == 4:
        mass = (58.0 - obs[-1, 39:48]).clip(0).sum(axis=0)
    else:
        r, g, b = obs[-3:, 40:48].astype(np.int16)
        purple = (b - g - 5).clip(0).sum(axis=0)
        orange = (r - g - 12).clip(0).sum(axis=0)
        mass = np.minimum(
            np.convolve(purple, (1, 1, 1), "same"),
            np.convolve(orange, (1, 1, 1), "same"),
        )
    if mass.max() < 12:
        return None
    peak = COL[mass.argmax()]
    mass = mass * (abs(COL - peak) < 6)
    return float(mass @ COL / mass.sum())


class OneTarget(StatefulHeuristic):
    """The kill reward can arrive before the last frame."""

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "ended" if terminated else "timeout"


_DRAG = 0.674  # Fraction of sideways speed retained per four-tic decision.


class Basic(OneTarget):
    """Fire as early as the sight can reach the target.

    Measure distance in units of a decision's travel at full speed.
    From a standing start there's a lag. Holding the button for t
    decisions moves the sight by about t − 2.4 (1 − drag**t).
    """

    task = "Basic-v1"
    pixels_per_move = 3.64
    sight = 0.14
    radius = 0.69
    windup = 1
    cooldown = 5

    def _reset(self) -> None:
        self.velocity = 0.0
        self.ready = self.windup - 1
        self.release = -1
        self.move = 0

    def _act_one(self, obs: np.ndarray, step: int) -> np.ndarray:
        fire = False
        if step >= self.release:
            x = _sprite(obs)
            if x is None:
                self.move = 0
            else:
                coast = 2.4 * (1 - _DRAG**self.windup)
                remaining = (
                    x - self.sight
                ) / self.pixels_per_move - coast * self.velocity
                reach = self.windup - coast
                self.move = max(-1, min(1, round(remaining / reach)))
                if (
                    step >= self.ready
                    and abs(remaining - self.move * reach) < self.radius
                ):
                    fire = True
                    self.ready = step + self.cooldown
                    # Keep strafing until the projectile leaves the gun.
                    self.release = step + self.windup
        self.velocity = self.move + (self.velocity - self.move) * _DRAG
        return controls(self.move, fire)


class SimplerBasic(Basic):
    """On this shorter range each move covers more of the picture."""

    task = "SimplerBasic-v1"
    radius = 0.735
    pixels_per_move = 4.42
    sight = -0.26


class RocketBasic(Basic):
    """Start aiming an extra decision ahead with the slower launcher."""

    task = "RocketBasic-v1"
    sight = -0.2
    pixels_per_move = 4.23
    windup = 2
    cooldown = 9


_SWEEP = np.cumsum(TURN)


class PredictPosition(OneTarget):
    """Lead a crossing monster and correct our aim during launch."""

    task = "PredictPosition-v1"
    flight = 9.15
    slowest = 1.59
    drift = 0.19
    shrink = 2.0
    near = -1.5
    far = 12.25
    blend = 0.5
    patience = 315

    def _reset(self) -> None:
        self.track: list[tuple[float, int]] = []
        self.background: np.ndarray | None = None
        self.committed = -1
        self.turns = self.side = 0
        self.velocity = 0.0
        self.area = 0.0

    def _lead(self, x: float, speed: float) -> float:
        # A diagonal shot has farther to fly. The first two decisions
        # are spent raising the launcher regardless of the distance.
        diagonal = math.hypot(1, (x + self.flight * speed) / 42)
        return x + (2 + (self.flight - 2) * diagonal) * speed

    def _last_turn(self) -> int:
        """Return the final tap relative to the direction of travel."""
        # Work in the original view, with positive x along the pass.
        # The three-frame mean is one decision behind the latest frame.
        center = self.side * sum(x for x, _ in self.track[-3:]) / 3
        stride = abs(self.velocity)
        reach = center + stride
        recent = self.side * (self.track[-1][0] - self.track[-4][0]) / 3
        speed = stride + self.blend * (recent - stride)

        if self.turns == 3:
            # A small target already far across the sight needs the full tap.
            if reach >= 14.5 and self.area <= 27:
                return 1
            # Estimate time to the target plane from its apparent size
            # before the camera moved. A diagonal shot takes longer.
            # For launch angle a, 42 sin(a) - reach cos(a) = speed * time.
            time = (self.flight - 2) * (26 / max(self.area, 1)) ** 0.6
            time = min(8.6, max(6.1, time))
            lead = speed * time / math.hypot(42, reach)
            aim = math.atan2(reach, 42) + math.asin(min(1, max(-1, lead)))
            # Small angular corrections fitted to left and slowing passes.
            angle = math.degrees(aim) - _SWEEP[2]
            angle += 0.15 * (1 - self.side) + 0.5 * (stride - recent)
        else:
            # On short turns the target can slow or reverse near the
            # sight. Check its progress again before releasing the rocket.
            if reach <= 3.4:
                if self.area < 18 or stride - recent > 0.5:
                    return -1
                if stride <= 1.95:
                    if reach < 0.8:
                        return -1
                    if self.area < 25:
                        return 0
            elif stride < 1.68:
                return 1
            aim_x = self._lead(center - speed, speed)
            angle = float(bearing(aim_x)) - _SWEEP[1] + 0.05

        # One tic of turning left before release.
        half_tap = TURN[-1] / 8
        return int(angle > half_tap) - int(angle < -half_tap)

    def _launch(self, x: float | None, elapsed: int) -> np.ndarray:
        yaw = self.side * _SWEEP[elapsed - 1]
        # Measure again as we turn. Keep the track in the original view.
        if x is None:
            x = self.track[-1][0] + self.velocity
        else:
            x = 42 * math.tan(math.radians(yaw) + math.atan(x / 42))
        self.track.append((x, 0))

        if elapsed == self.turns:
            return controls(self.side * self._last_turn(), False)
        return controls(self.side, elapsed == self.turns - 2)

    def _act_one(self, obs: np.ndarray, step: int) -> np.ndarray:
        if self.committed >= 0:
            elapsed = step - self.committed
            if elapsed > self.turns:
                return controls(0, False)
            return self._launch(_sprite(obs), elapsed)

        x = _sprite(obs)
        if x is None:
            self.track.clear()
            return controls(0, False)
        scene = obs[-3:, 34:51].astype(np.int16)
        if self.background is None:
            self.background = scene.copy()
        nearby = abs(COL - x) < 5.5
        self.background[..., ~nearby] = scene[..., ~nearby]
        pixels = (np.abs(scene - self.background) > 14).any(axis=0)
        self.track.append((x, int(pixels[:, nearby].sum())))
        if len(self.track) < 8:
            return controls(0, False)

        self.track = self.track[-9:]
        positions, area = np.asarray(self.track).T
        # Average over the three-frame walk cycle. Reject turns and
        # receding targets, and take a riskier shot late in the episode.
        last = float(positions[-3:].mean())
        speed = (last - float(positions[:3].mean())) / (len(self.track) - 3)
        change = abs(speed - (x - positions[-4]) / 3)
        size = area[-3:].mean()
        loss = area[-6:-3].mean() - size
        late = 0.95 * np.clip(
            (step - self.patience) / (460 - self.patience), 0, 1
        )
        side = 1 if speed > 0 else -1
        now = last + speed
        turns = 0
        if (
            len(self.track) == 9
            and abs(speed) >= self.slowest - 0.84 * late
            and change <= min(0.4, self.drift + 0.6 * late)
            # Reject rapid changes of range even when time is running out.
            and size <= 44
            and -5.5 <= loss <= min(3, self.shrink + 6 * late)
            and self.near - 8 * late < side * now < self.far + 9 * late
        ):
            for n in (2, 3):
                aim = self._lead(now + (n - 2) * speed, speed)
                if abs(side * float(bearing(aim)) - _SWEEP[n - 1]) < 3.8 + late:
                    turns = n
                    break

        # Some small targets turn back on the right. Fire before they
        # cross the center, as soon as eight frames show a steady stride.
        # At startup the background still contains the initial sprite.
        if (
            not turns
            and 1.48 < speed < 1.69
            and -4.7 < now < -1.4
            and change < 0.2
            and size < 22.5
            and (step < 10 or (speed >= 1.51 and loss <= 2.5))
        ):
            turns = 2
        if not turns:
            return controls(0, False)
        self.area = float(size)
        self.velocity = speed
        self.committed = step
        self.turns = turns
        self.side = side
        return controls(side, turns == 2)
