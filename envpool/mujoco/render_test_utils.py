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

"""Shared RGB comparison for native and oracle render tests."""

import os
import tempfile

import numpy as np


def replay_schedule() -> tuple[int, tuple[int, ...]]:
    """Replay through two auto-resets, with shorter episodes in release-test1."""
    if os.environ.get("ENVPOOL_WHEEL_TEST") == "1":
        limit, frames = 16, (0, 8)
    else:
        limit, frames = 96, (0, 1, 32, 97)
    return limit, (*frames, 2 * (limit + 1))


def assert_rgb_images(
    actual: np.ndarray | None,
    expected: np.ndarray | None,
    context: str = "",
    *,
    record_mismatch: bool = True,
    max_mean_error: float = 0.1,
) -> None:
    """Compare RGB frames without requiring identical CGL rounding."""
    assert actual is not None and expected is not None, context
    np.testing.assert_equal(actual.shape, expected.shape)
    np.testing.assert_equal(actual.dtype, np.uint8)
    np.testing.assert_equal(expected.dtype, np.uint8)
    if np.array_equal(actual, expected):
        return
    # Identical scenes can produce sparse CGL/Metal shadow differences:
    # measured frame means include 0.0614 in forage cameras and 0.0197 in
    # Cartpole worker replay. Use one 0.1/255 budget for the same phenomenon.
    # Bound error over each complete frame, rather than rejecting an isolated
    # pixel or redrawing a scene until its largest residual disappears.
    delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    try:
        np.testing.assert_allclose(
            delta.mean(axis=(-3, -2, -1)),
            0,
            rtol=0,
            atol=max_mean_error,
            err_msg=context,
        )
    except AssertionError:
        if not record_mismatch:
            raise
        print(
            f"{context}: RGB error sum={delta.sum(axis=(-3, -2, -1))}, "
            f"changed pixels={np.count_nonzero(np.any(delta, axis=-1), axis=(-2, -1))}"
        )
        output_dir = os.environ.get(
            "TEST_UNDECLARED_OUTPUTS_DIR"
        ) or os.environ.get("ENVPOOL_TEST_OUTPUT_DIR")
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix="render-mismatch-",
                suffix=".npz",
                delete=False,
            ) as output:
                np.savez_compressed(
                    output, actual=actual, expected=expected, context=context
                )
            print(f"Saved RGB mismatch: {output.name}")
        raise
