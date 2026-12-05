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
"""Shared Box2D oracle setup, walker terrain and LunarLander inputs."""

import importlib.machinery
import importlib.util
import re
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

_BOX2D_SWIGCONSTANT_RE = re.compile(r"_Box2D\.(\w+_swigconstant)\(")


def _patch_box2d_swigconstant_shims(module: Any, pathname: str) -> None:
    wrapper_path = Path(pathname).with_name("Box2D.py")
    try:
        names = set(_BOX2D_SWIGCONSTANT_RE.findall(wrapper_path.read_text()))
    except OSError:
        return
    for attr in names:
        if not hasattr(module, attr):
            # Box2D 2.3.2 ships a stale Python wrapper on Linux arm64, while
            # the source build regenerates only the C extension with modern
            # SWIG. The newer extension already exposes the constants
            # directly, so the legacy *_swigconstant hooks can be harmless
            # no-ops.
            setattr(module, attr, lambda _target, _attr=attr: None)


def prepare_box2d_import() -> None:
    """Support older SWIG wrappers on Python 3.12 and later."""
    try:
        import imp  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    compat_imp: Any = types.ModuleType("imp")
    compat_imp.C_EXTENSION = 3

    def find_module(
        name: str, path: Any = None
    ) -> tuple[Any, str, tuple[str, str, int]]:
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.origin is None:
            raise ImportError(name)
        return (
            open(spec.origin, "rb"),
            spec.origin,
            ("", "rb", compat_imp.C_EXTENSION),
        )

    def load_module(
        name: str, file: Any, pathname: str, description: Any
    ) -> Any:
        del file, description
        module = sys.modules.get(name)
        if module is not None:
            return module
        spec = importlib.util.spec_from_file_location(name, pathname)
        if spec is None or spec.loader is None:
            raise ImportError(pathname)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if name == "_Box2D":
            _patch_box2d_swigconstant_shims(module, pathname)
        return module

    compat_imp.find_module = find_module
    compat_imp.load_module = load_module
    sys.modules["imp"] = compat_imp


@contextmanager
def lunar_draws(
    env: Any, info: dict[str, Any], *, reset: bool = False
) -> Iterator[None]:
    """Let Gymnasium build the terrain, advance the bodies and compute shaping."""
    draws = info["last_dispersion"][0].tolist()
    if reset:
        # Gymnasium overwrites the central heights and takes one idle step.
        draws = [
            info["terrain_heights"][0].copy(),
            *info["initial_force"][0].tolist(),
            *draws,
        ]
    with patch.object(env.unwrapped, "_np_random") as rng:
        rng.uniform.side_effect = draws
        yield
        assert rng.uniform.call_count == len(draws)


def set_walker_terrain(base: Any, edges: Any, clouds: Any) -> None:
    """Install the native ground profile and clouds before creating walkers."""
    from Box2D.b2 import edgeShape, fixtureDef

    base.terrain_poly = []
    for idx, edge in enumerate(edges):
        p1 = tuple(float(v) for v in edge[0])
        p2 = tuple(float(v) for v in edge[1])
        body = base.world.CreateStaticBody(
            fixtures=fixtureDef(
                shape=edgeShape(vertices=[p1, p2]),
                friction=2.5,
                categoryBits=0x0001,
            )
        )
        color = (76, 255 if idx % 2 == 0 else 204, 76)
        body.color1 = color
        body.color2 = color
        base.terrain.append(body)
        base.terrain_poly.append((
            [p1, p2, (p2[0], 0.0), (p1[0], 0.0)],
            (102, 153, 76),
        ))
    base.terrain.reverse()
    base.cloud_poly = [
        (
            [tuple(float(v) for v in point) for point in poly],
            float(poly[:, 0].min()),
            float(poly[:, 0].max()),
        )
        for poly in clouds
    ]
