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
    drift = 0.2
    patience = 310

    def _reset(self) -> None:
        self.track: list[tuple[float, int]] = []
        self.background: np.ndarray | None = None
        self.committed = -1
        self.turns = self.side = 0
        self.velocity = self.flight = 0.0

    @staticmethod
    def _intercept(x: float, speed: float, flight: float) -> float:
        """Aim in degrees given the monster's projected x at launch."""
        # Scale the monster's forward distance to 42, as in bearing().
        # With flight in decisions to that depth, the intercept satisfies
        # 42 sin(aim) - x cos(aim) = speed * flight.
        sine = speed * flight / math.hypot(42, x)
        lead = math.asin(min(1, max(-1, sine)))
        return float(bearing(x)) + math.degrees(lead)

    def _launch(self, x: float | None, elapsed: int) -> np.ndarray:
        yaw = self.side * _SWEEP[elapsed - 1]
        # Measure again as we turn. Keep the track in the original view.
        if x is None:
            x = self.track[-1][0] + self.velocity
        else:
            x = 42 * math.tan(math.radians(yaw) + math.atan(x / 42))
        self.track.append((x, 0))

        if elapsed == self.turns:
            recent = (x - self.track[-4][0]) / 3
            speed = (self.velocity + recent) / 2
            # The three-frame mean trails the monster by one decision.
            now = sum(p for p, _ in self.track[-3:]) / 3 + self.velocity
            angle = self._intercept(now, speed, self.flight) - yaw
            # There's time to turn for one more tic before release.
            half_tap = TURN[-1] / 8
            turn = int(angle > half_tap) - int(angle < -half_tap)
            return controls(turn, False)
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
        if len(self.track) < 7:
            return controls(0, False)

        self.track = self.track[-9:]
        positions, areas = np.asarray(self.track).T
        area = float(areas[-3:].mean())
        loss = areas[-6:-3].mean() - area
        # Reject rapid changes in range. At startup the initial sprite
        # is still part of our background estimate.
        if area > 40 or (step >= 10 and not -6 <= loss <= 2.5):
            return controls(0, False)

        # Measure stride in pixels per decision over the walk cycle.
        last = float(positions[-3:].mean())
        speed = (last - float(positions[:3].mean())) / (len(self.track) - 3)
        change = abs(speed - (x - positions[-4]) / 3)
        side = 1 if speed > 0 else -1
        now = last + speed
        # For a small monster going right, give the rocket a head start
        # while the monster is still left of the sight.
        early = speed > 0 and area < 22.5 and now < -0.5
        min_speed, min_x = (1.4, -6) if early else (1.59, -1.75)

        # Accept less certain shots as the time limit approaches.
        late = min(0.5, max(0, (step - self.patience) / 300))
        if (
            abs(speed) < min_speed - 0.84 * late
            or change > self.drift + 0.25 * late
            or side * now <= min_x - 8 * late
        ):
            return controls(0, False)

        # Fit both estimates to first shots. A larger silhouette means
        # a shorter flight and a wider margin for aiming.
        flight = 7.9 * 25 / max(25, area)
        tolerance = 0.7 * math.sqrt(area) + late
        for turns in (2, 3):
            aim = self._intercept(now + turns * speed, speed, flight)
            if abs(side * aim - _SWEEP[turns - 1]) < tolerance:
                self.velocity, self.flight = speed, flight
                self.committed = step
                self.turns, self.side = turns, side
                return controls(side, turns == 2)
        return controls(0, False)
