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

"""Use the radar, skyline and gunsight in Robot Tank."""

from math import atan2, pi

import numpy as np

from envpool.atari._controller import DL, DOWN, DR, UL, UP, UR, Atari, with_fire

# Coordinates on the original picture relative to the radar's center
# and the vertical line of the reticle.
_X = (np.arange(34, 51) + 0.5) * 160 / 84 - 80.95
_Y = (np.arange(56, 68) + 0.5) * 2.5 - 156.5
_GROUND = (np.arange(5, 79) + 0.5) * 160 / 84 - 80.5
_RADIUS = 55  # horizontal pixels per radian of turret rotation


def _wrap(x: float) -> float:
    return (x + pi * _RADIUS) % (2 * pi * _RADIUS) - pi * _RADIUS


class Robotank(Atari):
    """Follow the moving dot and use the horizon to refine the aim."""

    task = "Robotank-v5"

    def _reset(self) -> None:
        self._rays = np.full((16, 12, 17), 255, np.int16)
        self._turn = self._away = -1
        self._evade = self._lost = 0
        self._shot: float | None = None
        self._sky: np.ndarray | None = None
        self._x, self._velocity, self._rate = -39.0, 0.0, 8.0

    def _radar(self, frame: np.ndarray, step: int) -> float | None:
        # One sweep takes 16 observations. Learn the stationary part of
        # each reading by retaining only the light common to every sweep.
        area = frame[56:68, 34:51].astype(np.int16)
        if not 90 <= area.sum() - 39 * area.size <= 510:
            return None
        ray = self._rays[step % 16]
        delta = area - ray
        if np.abs(delta).sum() > 65:
            # Interference after a hit can shift the scan to a new phase.
            error = np.abs(area - self._rays).sum((1, 2))
            i = error.argmin()
            if ray[0, 0] == 255 or error[i] > 65:
                ray[:] = area
                return None
            ray = self._rays[i]
            delta = area - ray
        np.minimum(ray, area, out=ray)
        dot = np.maximum(delta, 0)
        mass = dot.sum()
        if not 6 <= mass <= 38:
            return None
        return (
            atan2(dot.sum(0) @ _X / mass, -(dot.sum(1) @ _Y / mass)) * _RADIUS
        )

    def _pan(self, frame: np.ndarray) -> float:
        # Measure the motion of the mountains when turning. Rain, snow
        # and damaged treads can all change the apparent turn rate.
        pan = -self._turn * self._rate
        skyline = np.diff(frame[20:31, 6:78].sum(0, dtype=np.int16)).astype(
            float
        )
        if self._sky is not None and self._turn:
            scores = np.correlate(skyline, self._sky[10:-10])
            i = int(scores.argmax())
            if 4 <= i <= 16 and (i - 10) * self._turn < 0:
                a, b, c = scores[i - 1 : i + 2]
                curve = 2 * b - a - c
                offset = 0.5 * (c - a) / curve if curve > 0 else 0
                pan = (i - 10 + float(offset)) * 160 / 84
                self._rate = 0.8 * self._rate + 0.2 * min(9, abs(pan))
        self._sky = skyline
        return pan

    def move(self, obs: np.ndarray, step: int) -> int:
        """Turn toward an interception point or away from a growing rocket."""
        frame = obs[-1]
        pan = self._pan(frame)
        self._x = _wrap(self._x + pan + self._velocity)
        self._lost += 1
        gain = 0.6
        error = None
        position = self._radar(frame, step)
        if position is not None:
            error = _wrap(position - self._x)
            self._lost = 0
            if abs(error) > 24:
                self._x = position
                error = self._velocity = 0.0

        # A rocket makes a solid vertical streak. The tank is wider
        # and has a darker silhouette near the horizon in daylight.
        field = frame[35:51, 5:79].astype(np.int16)
        contrast = np.partition(field[:, ::17], 2, axis=1)[:, 2:3] - field
        solid = np.logical_and.accumulate(field[2:] == field[2], axis=0)
        height = solid.sum(0)
        rocket = (height >= 4) & ((abs(contrast[2:]) * solid).sum(0) >= 8)
        if abs(self._x) < 80 or self._lost > 10:
            shadow = np.maximum(0, contrast[:6] - 5).sum(0)
            shadow[35:39] = 0  # reticle
            shadow[rocket] = 0
            mass = np.convolve(shadow, np.ones(4), "same")
            if self._lost < 10:
                mass /= 1 + ((_GROUND - self._x) / 19) ** 2
            j = int(mass.argmax())
            if mass[j] > 55:
                window = slice(max(0, j - 4), j + 5)
                crop = shadow[window]
                x = float(_GROUND[window] @ crop / crop.sum())
                if self._lost > 10:
                    self._x, self._velocity = x, 0.0
                if abs(x - self._x) < 16:
                    self._lost = 0
                    error = x - self._x
                    gain = 0.8

        if error is not None:
            self._x = _wrap(self._x + gain * error)
            self._velocity = min(
                6.0, max(-6.0, 0.95 * self._velocity + 0.12 * error)
            )
        if self._lost >= 7:
            self._velocity *= 0.5
        aim = _wrap(self._x + 1.25 * self._velocity)
        limit = 0.75 * self._rate
        turn = int(aim > limit) - int(aim < -limit)
        if self._lost > 11:
            turn = self._turn or -1

        if rocket.any():
            j = int((height * rocket).argmax())
            near = rocket & (abs(_GROUND - _GROUND[j]) < 11)
            x = float(_GROUND[near].mean())
            drift = (
                0.0
                if self._shot is None
                else min(8.0, max(-8.0, x - self._shot - pan))
            )
            self._shot = x
            projected = x + max(0.0, (10 - height[j]) * 0.3) * drift
            if height[j] > 5.5 + (abs(projected) - 36) / 12:
                self._away = -1 if projected >= 0 else 1
                self._evade = 6
        else:
            self._shot = None
        retreat = frame[25, 15] < 40 and frame[37, 8] < 40 and abs(self._x) > 50
        if self._evade:
            self._evade -= 1
            turn, retreat = self._away, False
        self._turn = turn
        command = ((DL, DOWN, DR) if retreat else (UL, UP, UR))[turn + 1]
        if abs(self._x) < 100 or (
            self._lost < 3 and abs(self._x + 6 * self._velocity) < 100
        ):
            return with_fire(command)
        return command
