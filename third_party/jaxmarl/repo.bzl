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

"""JaxMARL 0.2.0 source for alignment tests and preset generation."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "maybe")

def jaxmarl_repositories():
    maybe(
        http_archive,
        name = "jaxmarl_upstream",
        urls = ["https://codeload.github.com/bold-lab-ai/JaxMARL/tar.gz/refs/tags/v0.2.0"],
        type = "tar.gz",
        sha256 = "6491cdee42d57d12ba26d20af0135c16b2675a25bf0dcdc52a3426fb4ace7119",
        strip_prefix = "JaxMARL-0.2.0",
        build_file = "//third_party/jaxmarl:jaxmarl.BUILD",
    )
