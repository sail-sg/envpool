# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom repository rule for ViZDoom patching."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "maybe", "patch", "workspace_and_buildfile")

VIZDOOM_VERSION = "1.3.3"

_VIZDOOM_PATCH_TARGETS = [
    "src/c_console.cpp",
    "src/doomtype.h",
    "src/fragglescript/t_func.cpp",
    "src/g_level.cpp",
    "src/m_specialpaths.cpp",
    "src/r_data/r_translate.cpp",
    "src/s_sound.h",
    "src/viz_message_queue.cpp",
    "src/viz_shared_memory.cpp",
    "src/win32/i_main.cpp",
    "src/win32/i_system.cpp",
    "src/win32/i_system.h",
]

def _normalize_line_endings(ctx):
    python = ctx.which("python3") or ctx.which("python")
    if not python:
        fail("python is required to normalize ViZDoom line endings before patching")

    script = """
from pathlib import Path

for rel in {paths}:
    path = Path(rel)
    path.write_bytes(path.read_bytes().replace(b"\\r\\n", b"\\n"))
""".format(paths = repr(_VIZDOOM_PATCH_TARGETS))
    result = ctx.execute([str(python), "-c", script])
    if result.return_code:
        fail("Error normalizing ViZDoom line endings:\\n{}{}".format(result.stderr, result.stdout))

def _vizdoom_archive_impl(ctx):
    ctx.download_and_extract(
        ctx.attr.urls,
        "",
        ctx.attr.sha256,
        ctx.attr.type,
        ctx.attr.strip_prefix,
    )
    workspace_and_buildfile(ctx)
    _normalize_line_endings(ctx)
    patch(ctx)

vizdoom_archive = repository_rule(
    implementation = _vizdoom_archive_impl,
    attrs = {
        "build_file": attr.label(allow_single_file = True),
        "build_file_content": attr.string(),
        "patch_args": attr.string_list(default = []),
        "patch_cmds": attr.string_list(default = []),
        "patch_cmds_win": attr.string_list(default = []),
        "patch_strip": attr.int(default = 0),
        "patch_tool": attr.string(default = ""),
        "patches": attr.label_list(default = []),
        "sha256": attr.string(mandatory = True),
        "strip_prefix": attr.string(default = ""),
        "type": attr.string(default = ""),
        "urls": attr.string_list(mandatory = True),
    },
)

def vizdoom_repositories():
    """Use the same upstream source for the engine, controller and scenarios."""
    urls = ["https://github.com/Farama-Foundation/ViZDoom/archive/refs/tags/" + VIZDOOM_VERSION + ".tar.gz"]
    checksum = "785bcd8b06688e7b08c5afa57322a7ab5a0dfc2c0a1e0099ea8b9172a46e71ae"
    root = "ViZDoom-" + VIZDOOM_VERSION
    maybe(
        vizdoom_archive,
        name = "vizdoom",
        patch_args = [
            "-p0",
            "-l",
        ],
        patch_tool = "patch",
        sha256 = checksum,
        strip_prefix = root + "/src/vizdoom",
        urls = urls,
        build_file = "//third_party/vizdoom:vizdoom.BUILD",
        patches = [
            "//third_party/vizdoom:sdl_thread.patch",
            "//third_party/vizdoom:windows_msvc_compat.patch",
            "//third_party/vizdoom:concurrent_runtime_directory.patch",
            "//third_party/vizdoom:macos_registration_sections.patch",
        ],
    )

    maybe(
        http_archive,
        name = "vizdoom_lib",
        patch_args = [
            "-p0",
            "-l",
        ],
        patches = [
            "//third_party/vizdoom_lib:windows_create_process.patch",
            "//third_party/vizdoom_lib:unique_instance_ids.patch",
        ],
        sha256 = checksum,
        strip_prefix = root,
        urls = urls,
        build_file = "//third_party/vizdoom_lib:vizdoom_lib.BUILD",
    )
