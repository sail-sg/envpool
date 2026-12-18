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

"""Plan short walks on Atari boards."""

import numpy as np


def first_visits(tiles: np.ndarray) -> np.ndarray:
    """Count each dot or cube only once along each path."""
    same = tiles[:, :, None] == tiles[:, None, :]
    return np.logical_not(np.tril(same, k=-1).any(axis=2))


def walks(neighbors: np.ndarray, start: list[int], length: int) -> np.ndarray:
    """Enumerate paths from any starting node, skipping negative links."""
    paths = np.array(start)[:, None]
    for _ in range(length - 1):
        steps = neighbors[paths[:, -1]]
        i, j = np.nonzero(steps >= 0)
        paths = np.column_stack((paths[i], steps[i, j]))
    return paths
