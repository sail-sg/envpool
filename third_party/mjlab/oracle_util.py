# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cache bootstrap for the build-time exporter and isolated official oracle."""

import os
import sys
from io import TextIOWrapper
from pathlib import Path
from typing import Any


def configure_training(env: Any, task: str) -> None:
    """Supply the curriculum horizon normally set by WujiOnPolicyRunner."""
    if task.startswith("WujiHand"):
        from mjlab.tasks.registry import load_rl_cfg

        cfg = load_rl_cfg(task)
        env.max_common_steps = cfg.max_iterations * cfg.num_steps_per_env


def configure_cache(path: Path) -> None:
    """Use explicit caches and compiler-compatible physical paths in Bazel."""
    # Bazel's Windows action environment has no profile directory. MJLab
    # imports Parso/IPython through mediapy, even without a viewer or notebook.
    if sys.platform == "win32":
        # MJLab prints arrows for stacked observations. Preserve the pipe's
        # encoding and escape glyphs that a Windows code page cannot encode.
        if isinstance(sys.stdout, TextIOWrapper):
            sys.stdout.reconfigure(errors="backslashreplace")
        os.environ.setdefault("USERPROFILE", str(path))
        os.environ.setdefault("LOCALAPPDATA", str(path))
        # Prefer short physical import roots. Extended paths are useful for
        # deeply vendored W&B modules, but disable the ".." in MJCF mesh
        # directories and prevent Warp's Clang from resolving nested includes.
        import_roots = {}
        manifest = os.environ.get("RUNFILES_MANIFEST_FILE")
        if not manifest:
            for variable in ("RUNFILES_DIR", "TEST_SRCDIR"):
                if root := os.environ.get(variable):
                    candidate = Path(root) / "MANIFEST"
                    if candidate.is_file():
                        manifest = str(candidate)
                        break
        if manifest:
            for line in Path(manifest).read_text(encoding="utf-8").splitlines():
                logical, _, physical = line.partition(" ")
                prefix, separator, suffix = logical.partition("/site-packages/")
                if not separator:
                    prefix, separator, suffix = logical.partition("/src/")
                normalized = physical.replace("\\", "/")
                if separator and normalized.endswith("/" + suffix):
                    import_roots[prefix + separator[:-1]] = normalized[
                        : -len(suffix) - 1
                    ]

        def extended(value: str) -> str:
            absolute = os.path.abspath(value)
            normalized = absolute.replace("\\", "/")
            for logical, physical in import_roots.items():
                if normalized.endswith("/" + logical):
                    return physical
            if normalized.endswith("/src") or absolute.startswith("\\\\?\\"):
                return absolute
            if absolute.startswith("\\\\"):
                return "\\\\?\\UNC\\" + absolute[2:]
            return "\\\\?\\" + absolute

        sys.path[:] = [extended(value) for value in sys.path]
    os.environ.setdefault("MPLCONFIGDIR", str(path / "matplotlib"))
