# Copyright 2022 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "box2d_env",
    srcs = [
        "bipedal_walker_env.cc",
        "car_dynamics.cc",
        "car_racing_env.cc",
        "lunar_lander_env.cc",
        "utils.cc",
    ],
    hdrs = [
        "bipedal_walker.h",
        "bipedal_walker_env.h",
        "car_dynamics.h",
        "car_racing.h",
        "car_racing_env.h",
        "lunar_lander.h",
        "lunar_lander_env.h",
        "utils.h",
    ],
    deps = [
        "//envpool/core:async_envpool",
        "@box2d",
        "@opencv",
    ],
)

pybind_extension(
    name = "box2d_envpool",
    srcs = ["box2d_envpool.cc"],
    deps = [
        ":box2d_env",
        "//envpool/core:py_envpool",
    ],
)

py_library(
    name = "box2d",
    srcs = ["__init__.py"],
    data = [":box2d_envpool"],
    imports = ["../.."],
    deps = ["//envpool/python:api"],
)

py_library(
    name = "box2d_registration",
    srcs = ["registration.py"],
    imports = ["../.."],
    deps = [
        "//envpool:registration",
    ],
)

py_library(
    name = "heuristic",
    srcs = ["heuristic.py"],
    deps = [
        "//envpool:heuristic",
        requirement("numpy"),
    ],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = ["oracle.py"],
    imports = ["../.."],
)

py_test(
    name = "box2d_align_test",
    size = "enormous",
    srcs = ["box2d_align_test.py"],
    imports = ["../.."],
    deps = [
        ":box2d",
        ":box2d_registration",
        ":heuristic",
        ":oracle",
        "//envpool:heuristic_test_utils",
        "//envpool/python:protocol",
        "//envpool/python:render_test_utils",
        requirement("absl-py"),
        requirement("box2d"),
        requirement("gymnasium"),
        requirement("numpy"),
        requirement("pygame-ce"),
    ],
)

py_test(
    name = "box2d_deterministic_test",
    size = "enormous",
    srcs = ["box2d_deterministic_test.py"],
    imports = ["../.."],
    deps = [
        ":box2d",
        ":box2d_registration",
        "//envpool/python:seed_test_utils",
        requirement("absl-py"),
        requirement("numpy"),
    ],
)

py_test(
    name = "box2d_render_test",
    size = "enormous",
    srcs = ["box2d_render_test.py"],
    imports = ["../.."],
    deps = [
        ":box2d",
        ":box2d_registration",
        ":oracle",
        "//envpool/python:render_test_utils",
        requirement("absl-py"),
        requirement("box2d"),
        requirement("gymnasium"),
        requirement("numpy"),
        requirement("pygame-ce"),
    ],
)

py_test(
    name = "box2d_correctness_test",
    size = "enormous",
    srcs = ["box2d_correctness_test.py"],
    imports = ["../.."],
    deps = [
        ":box2d",
        ":box2d_registration",
        requirement("absl-py"),
        requirement("numpy"),
    ],
)
