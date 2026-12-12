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

"""Pinned Craftax source, oracle and texture assets."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def craftax_archive():
    """Fetch the complete official v1.7.0 source without runtime Python deps."""
    http_archive(
        name = "craftax_upstream",
        build_file = "//third_party/craftax:craftax.BUILD",
        sha256 = "8306a173c069db984d298c2a6826ecb9ffcb97a3c37e28729c1873de6a9f6e19",
        strip_prefix = "Craftax-d8499d3da008f21c8b67404aae72551c9b1d636a",
        type = "tar.gz",
        urls = ["https://codeload.github.com/MichaelTMatthews/Craftax/tar.gz/d8499d3da008f21c8b67404aae72551c9b1d636a"],
    )
