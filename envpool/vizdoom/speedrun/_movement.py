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

"""Steer the body and turn the camera independently.

Choose buttons in the order in contestant.cfg. Predict how far we'll slide
while already facing the next corner. Units, turn and drag were measured
from successive views of the same walls.
"""

import math

import numpy as np

type Motion = tuple[complex, complex, complex]  # velocity, position, heading
DRAG, FORWARD, SIDE = 0.674, 66.63, 53.29
_KEYS = np.array([
    (s, x, y) for s in (0, 1) for x in (-1, 0, 1) for y in (-1, 0, 1)
])
_ACCEL = (_KEYS[:, 1] * FORWARD + 1j * _KEYS[:, 2] * SIDE) * (
    0.5 + 0.5 * _KEYS[:, 0]
)


_VECTOR = (complex, np.complexfloating)


def check_position(z: complex) -> None:
    # Allow room for the planner to look ahead at the edge of the drawing.
    if not (
        isinstance(z, _VECTOR) and abs(z.real) <= 5500 and abs(z.imag) <= 5500
    ):
        raise ValueError(
            f"Expected a finite position inside the drawing, got {z!r}"
        )


def check_heading(z: complex) -> None:
    if not (isinstance(z, _VECTOR) and math.isclose(abs(z), 1, rel_tol=1e-6)):
        raise ValueError(f"Expected a unit heading, got {z!r}")


def check_motion(estimate: Motion) -> Motion:
    if not isinstance(estimate, tuple) or len(estimate) != 3:
        raise ValueError("Expected velocity, position and heading")
    v, p, h = estimate
    # The planner's input range, in distance units per four-tic interval.
    if not (isinstance(v, _VECTOR) and abs(v) < 30000):
        raise ValueError(f"Velocity outside the planner's range ({v!r})")
    check_position(p)
    check_heading(h)
    return estimate


def motor(
    v: complex, rotation: complex, a: np.ndarray, ticks: int = 4
) -> Motion:
    """Predict a short run from measured acceleration and drag."""
    twist = np.exp(1j * math.radians(a[7]))
    thrust = complex((a[3] - a[4]) * FORWARD, (a[5] - a[6]) * SIDE)
    if not a[2]:
        thrust *= 0.5
    drag = DRAG**0.25
    distance = 0j
    for _ in range(ticks):
        rotation *= twist
        v = drag * v + (1 - drag) * thrust * rotation
        distance += v / 4
    return v, distance, rotation


def drive(due: Motion, point: complex, look: complex) -> np.ndarray:
    pos = due[1]
    vector = point - pos
    target = vector * min(74 / (abs(vector) + 0.1), 0.46)
    return steer(due, target, look)


def steer(due: Motion, target: complex, look: complex) -> np.ndarray:
    v, pos, yaw = due
    angle = np.clip(np.angle((look - pos) / yaw), -1.75, 1.75)
    axis = yaw * np.exp(0.62j * angle)
    predicted = v * DRAG + (1 - DRAG) * _ACCEL * axis
    i = abs(predicted - target).argmin()
    s, forward, side = _KEYS[i]
    return np.array(
        [
            0,
            0,
            s,
            forward > 0,
            forward < 0,
            side > 0,
            side < 0,
            math.degrees(angle) / 4,
            0,
        ],
        np.float32,
    )


def in_reach(
    due: Motion, point: complex, normal: complex, half_width: float
) -> bool:
    _, hand, facing = due
    delta = (point - hand) / normal
    sight = facing / normal
    arm = delta.real / max(0.05, sight.real)
    across = delta.imag - arm * sight.imag
    return sight.real > 0.2 and 0 < arm < 67 and abs(across) < half_width


def use_switch(
    due: Motion, point: complex, normal: complex, ready: bool
) -> np.ndarray:
    # If we've slid up to a wall, don't turn round just because our
    # motion estimate would put us a few units past the switch.
    offset = (point - due[1]) / normal
    target = point + normal * max(0, 17 - offset.real)
    a = drive(due, target - 32 * normal, target)
    a[1] = ready and in_reach(due, target, normal, 24)
    return a
