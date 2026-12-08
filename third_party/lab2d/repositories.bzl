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

"""Native DeepMind Lab2D engine and Melting Pot game definitions."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def lab2d_repositories():
    """Use the same sources for the C API and the upstream Python test driver."""
    http_archive(
        name = "lab2d",
        type = "tar.gz",
        sha256 = "c4a2bd2a4a5a695d9e8b9bf591024df7c88d250a2e87ccb5f6c8df7c9c53ce0e",
        strip_prefix = "lab2d-release_v1.0.2",
        urls = ["https://codeload.github.com/google-deepmind/lab2d/tar.gz/refs/tags/release_v1.0.2"],
        build_file = "//third_party/lab2d:lab2d.BUILD",
        # MSVC needs a pointer template argument to bind static Lua callbacks.
        patches = ["//third_party/lab2d:bind.patch"],
        patch_args = ["-p1"],
        patch_cmds = ["find dmlab2d third_party -name BUILD -delete"],
    )
    http_archive(
        name = "lua",
        sha256 = "2640fc56a795f29d28ef15e13c34a47e223960b0240e8cb0a82d9b0738695333",
        strip_prefix = "lua-5.1.5",
        urls = [
            "https://mirror.bazel.build/www.lua.org/ftp/lua-5.1.5.tar.gz",
            "https://www.lua.org/ftp/lua-5.1.5.tar.gz",
        ],
        build_file = "//third_party/lab2d:lua.BUILD",
    )

    # The sdist contains all game scripts and configuration, without the docs
    # or the separate SavedModel download performed by upstream setup.py.
    http_archive(
        name = "meltingpot",
        sha256 = "572e3512b089ced24e3e4fe17857d54029d5937d3d8c0c0b5e32229d02f609f7",
        strip_prefix = "dm-meltingpot-2.4.1",
        urls = ["https://files.pythonhosted.org/packages/46/63/60ebbd136ca858995a00f78d4c1adb84a78a4d97ae61ce55960f825d2857/dm_meltingpot-2.4.1.tar.gz"],
        build_file = "//third_party/lab2d:meltingpot.BUILD",
        patches = [
            # Import the oracle's observation permissions without TensorFlow.
            "//third_party/lab2d:lazy_bot.patch",
            # Avoid formatting disabled logs and printing per-player debug data.
            "//third_party/lab2d:log_level.patch",
            # The hopper declares a waitState, but its Receiver passes nil to
            # setState on the first successful delivery and aborts the process.
            "//third_party/lab2d:receiver.patch",
        ],
        patch_args = ["-p1"],
    )
