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

"""Camera and turning estimates measured by following landmarks in the image."""

import numpy as np

# One, two and three or more consecutive turning actions. Reversing
# direction without releasing the button doesn't restart the acceleration.
TURN = (7.03125, 12.3046875, 14.0625)
COL = np.arange(84) - 41.5


def bearing(x: np.ndarray | float) -> np.ndarray:
    """Convert horizontal offset in the 84-pixel image to degrees."""
    return np.degrees(np.arctan(np.asarray(x) / 42))
