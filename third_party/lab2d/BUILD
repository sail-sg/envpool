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

load("@rules_python//python:defs.bzl", "py_binary")
load("//envpool:requirements.bzl", "requirement")

package(default_visibility = ["//visibility:public"])

exports_files(glob([
    "*.BUILD",
    "*.patch",
]))

# Leave the oracle's sprite registration intact for frame-by-frame comparison.
genrule(
    name = "sprite_factory",
    srcs = [
        "sprites.patch",
        "@meltingpot//:meltingpot/lua/modules/api_factory.lua",
    ],
    outs = ["meltingpot/lua/modules/api_factory.lua"],
    cmd = """
cp "$(execpath @meltingpot//:meltingpot/lua/modules/api_factory.lua)" "$@"
tr -d '\\r' < "$(execpath sprites.patch)" | git apply --directory="$(@D)"
""",
)

py_binary(
    name = "presets",
    srcs = ["presets.py"],
    deps = [
        "@meltingpot//:config",
        requirement("dm-env"),
        requirement("immutabledict"),
        requirement("ml-collections"),
        requirement("networkx"),
    ],
)
