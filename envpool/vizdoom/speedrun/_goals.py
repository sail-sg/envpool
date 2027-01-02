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

"""Landmarks and the next turn on the route to one."""

from typing import NamedTuple


class Target(NamedTuple):
    """Offer the planner a destination; cost is extra time (e.g. opening a door)."""

    kind: int
    identifier: int
    point: complex
    normal: complex
    width: float
    value: float
    cost: float = 0.0


class Turn(NamedTuple):
    """Look toward the next corner while running to the current corner."""

    point: complex
    look: complex
    kind: int
    target: int
    door: int
    reverse: bool
