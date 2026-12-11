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
"""Pinned PettingZoo task definitions and their native simulators."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def pettingzoo_repositories():
    """Fetch only the sources used by PettingZoo's native games and tests."""
    http_archive(
        name = "pettingzoo_upstream",
        type = "tar.gz",
        sha256 = "ad6245842385017c7fc6858481214a7b2291dc6ddc2a1224855262b6d05a579f",
        strip_prefix = "PettingZoo-1.28.0",
        urls = ["https://codeload.github.com/Farama-Foundation/PettingZoo/tar.gz/refs/tags/1.28.0"],
        build_file = "//third_party/pettingzoo:pettingzoo.BUILD",
    )
    http_archive(
        name = "multi_agent_ale",
        sha256 = "4198102669333788cad3c749f208dd941d52b3a39e5c6e16caeec10b0c9c53aa",
        strip_prefix = "multi_agent_ale_py-0.1.12",
        urls = ["https://files.pythonhosted.org/packages/4e/29/db08a20df0fa91bf05ad62060da7a77f650527f7cfe08afc9b299bda7349/multi_agent_ale_py-0.1.12.tar.gz"],
        build_file = "//third_party/pettingzoo:multi_agent_ale.BUILD",
        # Return control to the host process if a user-supplied ROM is invalid.
        patches = ["//third_party/pettingzoo:rom_errors.patch"],
        patch_args = ["-p1"],
    )
    http_archive(
        name = "hanabi",
        sha256 = "6f520dfe499b9e5e1e3a31cf77bf071abb02b98104789e7698021922a064e856",
        strip_prefix = "open_spiel-2.0.2",
        urls = ["https://files.pythonhosted.org/packages/bb/3b/9d56d511eff27e26714aa232c945bb00335f792bc1959637ee0d2639a018/open_spiel-2.0.2.tar.gz"],
        build_file = "//third_party/pettingzoo:hanabi.BUILD",
        # Use the existing Abseil and pybind11 targets for OpenSpiel's headers.
        patch_cmds = [
            "sed -i.bak -e 's|open_spiel/abseil-cpp/absl/|absl/|g' -e 's|pybind11/include/pybind11/|pybind11/|g' open_spiel/*.cc open_spiel/*.h open_spiel/utils/*.h open_spiel/python/pybind11/pybind11.h",
        ],
    )
    http_archive(
        name = "munk2d",
        sha256 = "55cae33c60523e9120ac9004a074ea472af36f7a0be72bc4f4b93b25787c5689",
        strip_prefix = "pymunk-7.4.0/Munk2D",
        urls = ["https://files.pythonhosted.org/packages/35/39/8df79e80833da962f841c0025896367c7c558b06329b8ad9b7f3fc456906/pymunk-7.4.0.tar.gz"],
        build_file = "//third_party/pettingzoo:munk2d.BUILD",
    )
