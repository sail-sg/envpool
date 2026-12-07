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
load("@bazel_skylib//rules:copy_file.bzl", "copy_file")
load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")
load("//third_party:common.bzl", "copy_to_directory")

package(default_visibility = ["//visibility:public"])

genrule(
    name = "presets",
    srcs = ["@meltingpot//:meltingpot/scenario.py"],
    outs = ["presets.zip"],
    cmd = "$(execpath //third_party/lab2d:presets) $@ $(execpath @meltingpot//:meltingpot/scenario.py)",
    tools = ["//third_party/lab2d:presets"],
)

_LICENSES = {
    "LAB2D_LICENSE": "@lab2d//:LICENSE",
    "LUA_LICENSE": "@lua//:COPYRIGHT",
    "MELTINGPOT_LICENSE": "@meltingpot//:LICENSE",
    "RL_API_LICENSE": "@lab2d//:third_party/rl_api/LICENSE",
    "LIBPNG_LICENSE": "@libpng//:LICENSE",
    "EIGEN_LICENSE": "@eigen//:COPYING.MPL2",
    "EIGEN_BSD_LICENSE": "@eigen//:COPYING.BSD",
}

[copy_file(
    name = name.lower(),
    src = label,
    out = name,
) for name, label in _LICENSES.items()]

copy_to_directory(
    name = "lab2d_scripts",
    srcs = ["@lab2d//:scripts"],
    out = "dmlab2d/lib/game_scripts",
    strip_prefix = "dmlab2d/lib/game_scripts/",
)

copy_to_directory(
    name = "meltingpot_scripts",
    srcs = [
        "//third_party/lab2d:sprite_factory",
        "@meltingpot//:scripts",
    ],
    out = "meltingpot/lua",
    strip_prefix = "meltingpot/lua/",
)

pybind_extension(
    name = "lab2d_envpool",
    srcs = ["lab2d.cc"],
    deps = [
        "//envpool/core:async_envpool",
        "//envpool/core:env",
        "//envpool/core:py_envpool",
        "//envpool/utils:resize_nearest",
        "@lab2d",
    ],
)

py_library(
    name = "registration",
    srcs = [
        "__init__.py",
        "registration.py",
    ],
    data = [":presets"],
    imports = ["../.."],
    deps = [
        "//envpool:registration",
        "//envpool/python:api",
    ],
)

py_library(
    name = "lab2d",
    srcs = ["policies.py"],
    data = [
        ":lab2d_envpool",
        ":lab2d_scripts",
        ":meltingpot_scripts",
    ] + _LICENSES.keys(),
    deps = [":registration"],
)

py_test(
    name = "lab2d_test",
    size = "large",
    srcs = ["lab2d_test.py"],
    imports = ["../.."],
    shard_count = 8,
    deps = [
        ":lab2d",
        "//envpool/python:seed_test_utils",
        "@meltingpot//:oracle",
        requirement("absl-py"),
        requirement("chex"),
        requirement("immutabledict"),
        requirement("ml-collections"),
        requirement("networkx"),
        requirement("reactivex"),
    ],
)
