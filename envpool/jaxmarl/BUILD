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
load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")

package(default_visibility = ["//visibility:public"])

copy_file(
    name = "license",
    src = "@jaxmarl_upstream//:LICENSE",
    out = "LICENSE",
)

cc_library(
    name = "matches",
    srcs = [
        "games.cc",
        "jaxnav.cc",
        "overcooked.cc",
        "smax.cc",
        "storm.cc",
    ],
    hdrs = [
        "match.h",
        "tiles.h",
    ],
    deps = [
        "//envpool/core:async_envpool",
        "//envpool/core:py_envpool",
        "//envpool/utils:random",
        "//third_party/jaxmarl:presets",
        "@opencv",
    ],
)

pybind_extension(
    name = "jaxmarl_envpool",
    srcs = ["jaxmarl.cc"],
    deps = [":matches"],
)

py_library(
    name = "jaxmarl",
    srcs = ["__init__.py"],
    data = [
        ":jaxmarl_envpool",
        ":license",
    ],
    imports = ["../.."],
    deps = ["//envpool/python:api"],
)

py_library(
    name = "registration",
    srcs = ["registration.py"],
    imports = ["../.."],
    deps = [
        ":jaxmarl",
        "//envpool:registration",
        "//envpool/mpe2",
    ],
)

[
    py_test(
        name = name,
        size = "large",
        srcs = [name + ".py"],
        env = {
            "MPLBACKEND": "Agg",
            "MPL_IGNORE_SYSTEM_FONTS": "1",
        },
        deps = [
            ":registration",
            "//envpool/python:render_test_utils",
            "@jaxmarl_upstream//:oracle",
            requirement("absl-py"),
        ] + deps,
    )
    for name, deps in {
        "cooking_test": [],
        "games_test": [],
        "jaxmarl_test": [
            "//envpool/mpe2:registration",
            "//envpool/python:seed_test_utils",
        ],
        "jaxnav_test": [],
        "shared_test": [
            "//envpool/mpe2:oracle",
            "//envpool/mpe2:registration",
            "//envpool/pettingzoo:registration",
        ],
        "smax_test": [],
        "storm_test": [],
    }.items()
]
