# Copyright 2022 Garena Online Private Limited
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
"""xla template on python side."""

import sys
from collections import namedtuple
from typing import Any, Callable

import numpy as np
from jax import ShapeDtypeStruct, dtypes, enable_x64, ffi


def _layout(spec: ShapeDtypeStruct) -> tuple[int, ...]:
    return tuple(range(len(spec.shape)))


def _make_xla_function(
    obj: Any,
    handle: bytes,
    name: str,
    specs: tuple[tuple[Any, ...], tuple[Any, ...]],
    capsules: tuple[Any, Any],
) -> Callable:
    in_specs, out_specs = (
        tuple(ShapeDtypeStruct(shape, dtype) for dtype, shape in buffers)
        for buffers in specs
    )
    cpu_capsule, gpu_capsule = capsules
    call_target_name = f"{type(obj).__name__}_{id(obj)}_{name}"
    ffi.register_ffi_target(
        call_target_name,
        cpu_capsule,
        platform="cpu",
        api_version=1,
    )
    if gpu_capsule is not None:
        ffi.register_ffi_target(
            call_target_name,
            gpu_capsule,
            platform="gpu",
            api_version=1,
        )
    xla_func = ffi.ffi_call(
        call_target_name,
        out_specs,
        has_side_effect=True,
        input_layouts=tuple(_layout(spec) for spec in in_specs),
        output_layouts=tuple(_layout(spec) for spec in out_specs),
        input_output_aliases={0: 0},
    )
    handle_value = int.from_bytes(handle, byteorder=sys.byteorder, signed=False)

    def call(*args: Any) -> Any:
        # The native callbacks copy fixed-size buffers. Preserve their widths
        # even when the surrounding JAX program uses 32-bit values.
        with enable_x64(True):
            inputs = []
            for arg, spec in zip(args, in_specs, strict=True):
                if arg.shape != spec.shape:
                    raise ValueError(
                        f"XLA {name} expected shape {spec.shape}, got {arg.shape}"
                    )
                inputs.append(
                    arg if arg.dtype == spec.dtype else arg.astype(spec.dtype)
                )
            result = xla_func(*inputs, handle=handle_value)
        if len(out_specs) == 1:  # send returns just the handle
            return result[0]
        return tuple(
            v.astype(dtypes.canonicalize_dtype(v.dtype)) for v in result
        )

    return call


def make_xla(obj: Any) -> Any:
    """Return callables that can be jitted in a namedtuple.

    Args:
      obj: The object that has a `_xla` function.
        All instances of envpool has a `_xla` function that returns
        the necessary information for creating jittable send/recv functions.

    Returns:
      XlaFunctions: A namedtuple, the first element is a handle
        representing `obj`. The rest of the elements are jittable functions.
    """
    xla_native = obj._xla()
    method_names = []
    methods = []
    for name, (handle, specs, capsules) in xla_native:
        method_names.append(name)
        methods.append(_make_xla_function(obj, handle, name, specs, capsules))
    XlaFunctions = namedtuple(  # type: ignore
        "XlaFunctions", ["handle", *method_names]
    )
    return XlaFunctions(  # type: ignore
        np.frombuffer(handle, dtype=np.uint8), *methods
    )
