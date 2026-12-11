# Copyright 2023 Garena Online Private Limited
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
"""Procgen env Init."""

import os
import re
import sys

from envpool.python.api import py_env

_WINDOWS_DLL_DIR_HANDLES: list[object] = []
__all__ = [
    "ProcgenEnvSpec",
    "ProcgenDMEnvPool",
    "ProcgenGymnasiumEnvPool",
]
_PROCGEN_IMPORT_ERROR: ImportError | None = None


def _qt_hint(message: str) -> str | None:
    if sys.platform == "darwin":
        tag = re.search(
            r"Symbol not found: _qt_version_tag_(\d+)_(\d+)", message
        )
        if tag or re.search(
            r"Library not loaded: [^\n]*Qt(?:Core|Gui)\.framework/", message
        ):
            version = f"{tag[1]}.{tag[2]} or later" if tag else "6"
            return (
                f"EnvPool Procgen requires Homebrew Qt {version} on macOS. "
                "Run `brew install qtbase` or `brew upgrade qtbase`."
            )
    if sys.platform.startswith("linux"):
        lib = re.search(r"libQt([56])(?:Core|Gui)\.so", message)
        if lib:
            apt_package = "qt6-base-dev" if lib[1] == "6" else "qtbase5-dev"
            return (
                "EnvPool Procgen requires the system Qt runtime on Linux. "
                f"Run `apt install {apt_package}` or `dnf install qt{lib[1]}-qtbase`."
            )
    return None


if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    # Procgen links against Qt on Windows, so register the Qt bin dir before
    # importing the extension module.
    for env_var in ("QT_ROOT_DIR", "BAZEL_RULES_QT_DIR"):
        qt_root = os.environ.get(env_var)
        if not qt_root:
            continue
        qt_bin = os.path.join(qt_root, "bin")
        if os.path.isdir(qt_bin):
            _WINDOWS_DLL_DIR_HANDLES.append(os.add_dll_directory(qt_bin))
            break

try:
    from .procgen_envpool import (
        _ProcgenEnvPool,
        _ProcgenEnvSpec,
    )
except ImportError as exc:
    _hint = _qt_hint(str(exc))
    if _hint is None:
        raise
    _PROCGEN_IMPORT_ERROR = exc
else:
    (
        ProcgenEnvSpec,
        ProcgenDMEnvPool,
        ProcgenGymnasiumEnvPool,
    ) = py_env(_ProcgenEnvSpec, _ProcgenEnvPool)


def __getattr__(name: str) -> object:
    if name in __all__ and _PROCGEN_IMPORT_ERROR is not None:
        raise ImportError(_hint) from _PROCGEN_IMPORT_ERROR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
