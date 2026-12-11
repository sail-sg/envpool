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

load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library")
load("@rules_python//python:defs.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

filegroup(
    name = "procgen_assets",
    srcs = [
        "procgen/data/assets/kenney",
        "procgen/data/assets/misc_assets",
        "procgen/data/assets/platform_backgrounds",
        "procgen/data/assets/platform_backgrounds_2",
        "procgen/data/assets/platformer",
        "procgen/data/assets/space_backgrounds",
        "procgen/data/assets/topdown_backgrounds",
        "procgen/data/assets/water_backgrounds",
    ],
)

cc_library(
    name = "procgen",
    srcs = glob(["procgen/src/**/*.cpp"]) + glob(["procgen/src/*.h"]),
    hdrs = glob(["procgen/src/*.h"]),
    copts = select({
        "@envpool//:windows": [],
        "//conditions:default": [
            "-fpic",
        ],
    }),
    strip_include_prefix = "procgen/src",
    deps = [
        "@gym3_libenv//:gym3_libenv_header",
        "@qt//:qt_core",
        "@qt//:qt_gui",
    ],
    alwayslink = True,
)

# Place the pinned vector engine where ProcgenGym3Env expects its prebuilt library.
cc_binary(
    name = "procgen/data/prebuilt/env",
    testonly = True,
    linkshared = True,
    deps = [":procgen"],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = [
        "procgen/builder.py",
        "procgen/env.py",
    ],
    data = [":procgen/data/prebuilt/env"],
    imports = ["."],
    deps = ["@gym3_libenv//:gym3"],
)
