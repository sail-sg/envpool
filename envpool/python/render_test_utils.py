# Copyright 2026 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Common checks for EnvPool's batched RGB renderer."""

from collections.abc import Callable
from typing import Any

import numpy as np


def render_array(env: Any, env_ids: Any = None) -> np.ndarray:
    """Render the selected slots as a batch of RGB frames."""
    frames = env.render(env_ids=env_ids)
    assert isinstance(frames, np.ndarray)
    return frames


def zero_action(space: Any, num_envs: int) -> np.ndarray:
    """Batch zero controls for a Box or Discrete space without sampling it."""
    return np.zeros((num_envs, *space.shape), dtype=space.dtype)


def check_render_batch(
    env: Any,
    height: int,
    width: int,
    *,
    action: np.ndarray | None = None,
    compare: Callable[
        [np.ndarray, np.ndarray], None
    ] = np.testing.assert_array_equal,
) -> None:
    """Check individual and batched RGB frames at reset and after two steps."""
    env.reset()
    if action is None:
        action = zero_action(env.action_space, 2)
    for step in range(3):
        if step:
            env.step(action)
        first = render_array(env)
        second = render_array(env, 1)
        batch = render_array(env, [0, 1])
        for frames, count in ((first, 1), (second, 1), (batch, 2)):
            np.testing.assert_equal(frames.shape, (count, height, width, 3))
            np.testing.assert_equal(frames.dtype, np.uint8)
        assert np.ptp(first) > 0
        compare(first[0], batch[0])
        compare(second[0], batch[1])
        compare(first, render_array(env))
