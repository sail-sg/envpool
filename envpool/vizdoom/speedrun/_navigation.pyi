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

"""CPU kernels shared by the archived SDK example and the EnvPool player."""

from typing import Sequence

import numpy as np

type Motion = tuple[complex, complex, complex]
type Target = tuple[int, int, complex, complex, float, float, float]

class Reference:
    def __init__(
        self,
        shapes: np.ndarray,
        pictures: np.ndarray,
        lighting: np.ndarray,
        verification_points: np.ndarray,
    ) -> None: ...
    def locate(
        self, cols: np.ndarray
    ) -> list[tuple[int, float, float, float, float]]: ...
    def panels(
        self, cols: np.ndarray, yaw: float
    ) -> list[tuple[int, float, float, float, float, float, float, float]]: ...

class Scene:
    def __init__(self, rgb: np.ndarray, prediction: float) -> None: ...
    yaw: float
    confidence: float
    ranges: np.ndarray

class Surveyor:
    def match(
        self,
        scene: Scene,
        points: np.ndarray,
        pos: complex,
        estimate: complex,
        last: complex,
    ) -> tuple[complex, complex]: ...

class Atlas:
    def __init__(
        self, pace: float, depth: float, thorough: float, caution: float
    ) -> None: ...
    def plan(
        self,
        step: int,
        scene: Scene,
        pos: complex,
        gaze: complex,
        expected: Motion,
        targets: Sequence[Target],
        collision: complex,
        threats: Sequence[tuple[complex, complex, float, float]],
    ) -> tuple[complex, complex, int, int, int, bool]: ...
    def stride(self, turn: float, caution: float) -> list[int]: ...

def encode(rgb: np.ndarray, palette: np.ndarray) -> np.ndarray: ...
def planes(columns: np.ndarray, ceiling: bool) -> np.ndarray: ...
def texture(
    columns: np.ndarray,
    affinity: np.ndarray,
    brightness: np.ndarray,
    ceiling: bool,
    basis: complex,
    phase: complex,
) -> tuple[complex, float, np.ndarray]: ...

HINT: int
DOOR: int
BUTTON: int
LOOT: int
LOOK: int
