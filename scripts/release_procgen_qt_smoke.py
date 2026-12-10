#!/usr/bin/env python3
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
"""Release smoke tests for Procgen's Qt runtime dependencies."""

import argparse
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path


def _run_child(name: str, code: str) -> None:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(prefix="envpool-procgen-qt-") as tmpdir:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            cwd=tmpdir,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
    if result.returncode == 0:
        print(f"{name}: ok")
        print(result.stdout, end="")
        print(result.stderr, file=sys.stderr, end="")
        return
    print(f"{name}: failed", file=sys.stderr)
    print(result.stdout, file=sys.stderr, end="")
    print(result.stderr, file=sys.stderr, end="")
    raise SystemExit(result.returncode)


def _present_smoke() -> None:
    # Exercise the installed bindings without requiring the Bazel-only oracle.
    for filename, tests in (
        (
            "procgen_test.py",
            [
                "_ProcgenEnvPoolTest.test_deterministic",
                "_ProcgenEnvPoolTest.test_time_limit",
            ],
        ),
        ("procgen_render_test.py", []),
    ):
        test_path = (
            Path(__file__).resolve().parents[1] / "envpool/procgen" / filename
        )
        _run_child(
            f"qt-present {filename}",
            f"""
            import runpy
            import sys

            sys.argv = {[str(test_path), *tests]!r}
            runpy.run_path({str(test_path)!r}, run_name="__main__")
            """,
        )


def _bundled_smoke() -> None:
    _run_child(
        "qt-bundled library origins",
        """
        from pathlib import Path
        import envpool
        from envpool.procgen.procgen_envpool import _qt_version

        assert _qt_version.startswith("6."), _qt_version
        library_dir = Path(envpool.__file__).resolve().parent.parent / "envpool.libs"
        loaded = {
            Path(line.split()[-1]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/libQt" in line
        }
        for module in ("Core", "Gui"):
            paths = {p for p in loaded if p.name.startswith(f"libQt6{module}")}
            assert paths, f"Qt6{module} was not loaded: {loaded}"
            assert all(p.parent == library_dir for p in paths), paths
        print(f"Qt {_qt_version} loaded from {library_dir}")
        """,
    )


def _absent_smoke(simulate_old_qt: bool = False) -> None:
    # CI normally builds and tests with the same Qt. Reproduce the dyld
    # error from loading that wheel on an older Homebrew installation.
    _run_child(
        "unavailable Qt",
        f"""
        from contextlib import closing
        import sys

        import numpy as np

        if {simulate_old_qt!r}:
            class OlderQt:
                def find_spec(self, name, *_):
                    if name == "envpool.procgen.procgen_envpool":
                        raise ImportError("Symbol not found: _qt_version_tag_6_12")

            sys.meta_path.insert(0, OlderQt())

        import envpool

        assert "CoinrunEasy-v0" in envpool.list_all_envs()
        with closing(envpool.make_gymnasium("CartPole-v1")) as pool:
            pool.reset()
            _, reward, *_ = pool.step(np.zeros(1, dtype=np.int32))
            assert reward[0] == 1

        try:
            envpool.make_gymnasium("CoinrunEasy-v0")
        except ImportError as exc:
            hint = "brew" if sys.platform == "darwin" else "apt install"
            assert hint in str(exc) and exc.__cause__ is not None, exc
            if {simulate_old_qt!r}:
                assert "6.12" in str(exc), exc
        else:
            raise AssertionError("Procgen unexpectedly worked without Qt")
        """,
    )


def main() -> None:
    """Run the selected Procgen Qt release smoke test."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--qt-runtime",
        choices=("present", "absent", "bundled"),
        required=True,
        help="Expected Qt runtime; bundled also checks Linux library origins.",
    )
    args = parser.parse_args()

    if args.qt_runtime in ("present", "bundled"):
        if args.qt_runtime == "bundled" and not sys.platform.startswith(
            "linux"
        ):
            raise SystemExit("--qt-runtime=bundled is only valid on Linux")
        _present_smoke()
        if sys.platform == "darwin":
            _absent_smoke(simulate_old_qt=True)
        if args.qt_runtime == "bundled":
            _bundled_smoke()
    else:
        _absent_smoke()


if __name__ == "__main__":
    main()
