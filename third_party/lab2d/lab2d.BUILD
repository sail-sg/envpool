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

load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

exports_files([
    "LICENSE",
    "third_party/rl_api/LICENSE",
])

filegroup(
    name = "scripts",
    srcs = glob(
        [
            "dmlab2d/lib/game_scripts/**/*.lua",
            "dmlab2d/lib/game_scripts/levels/clean_up/images/environment/*.png",
        ],
        exclude = [
            "**/*_test.lua",
            "**/testing/**",
            "**/examples/**",
        ],
    ) + ["dmlab2d/lib/game_scripts/levels/clean_up/images/entities/apple.png"],
)

cc_library(
    name = "lab2d",
    srcs = glob(
        ["dmlab2d/lib/**/*.cc"],
        exclude = [
            "**/*test*.cc",
            "**/*_benchmark.cc",
            "**/command_line_interface/**",
            "**/python/**",
            "**/testing/**",
            "dmlab2d/lib/util/files.cc",
        ],
    ),
    hdrs = glob(["dmlab2d/lib/**/*.h"]) + [
        "third_party/rl_api/env_c_api.h",
        "third_party/rl_api/env_c_api_bind.h",
    ],
    # Keep both Python extensions' Lua bindings local to their own VM.
    copts = select({
        "@platforms//os:windows": [],
        "//conditions:default": ["-fvisibility=hidden"],
    }),
    local_defines = ["EIGEN_MPL2_ONLY"],
    deps = [
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:node_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:optional",
        "@com_google_absl//absl/types:span",
        "@com_google_absl//absl/types:variant",
        "@eigen",
        "@libpng//:png",
        "@lua",
    ],
)

pybind_extension(
    name = "dmlab2d/dmlab2d_pybind",
    srcs = ["dmlab2d/dmlab2d_pybind.cc"],
    deps = [":lab2d"],
)

py_library(
    name = "oracle",
    srcs = [
        "dmlab2d/__init__.py",
        "dmlab2d/runfiles_helper.py",
        "dmlab2d/settings_helper.py",
    ],
    data = [
        ":dmlab2d/dmlab2d_pybind",
        ":scripts",
    ],
    imports = ["."],
)
