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
    name = "classic_control_env",
    srcs = ["render_utils.cc"],
    hdrs = [
        "acrobot.h",
        "cartpole.h",
        "mountain_car.h",
        "pendulum.h",
        "render_utils.h",
    ],
    deps = [
        "//envpool/core:async_envpool",
        "@opencv",
    ],
)

pybind_extension(
    name = "classic_control_envpool",
    srcs = ["classic_control.cc"],
    deps = [
        ":classic_control_env",
        "//envpool/core:py_envpool",
    ],
)

py_library(
    name = "classic_control",
    srcs = ["__init__.py"],
    data = [":classic_control_envpool"],
    imports = ["../.."],
    deps = ["//envpool/python:api"],
)

py_library(
    name = "classic_control_registration",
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

py_test(
    name = "classic_control_test",
    size = "enormous",
    srcs = ["classic_control_test.py"],
    imports = ["../.."],
    deps = [
        ":classic_control",
        ":classic_control_registration",
        ":heuristic",
        "//envpool:heuristic_test_utils",
        "//envpool/python:protocol",
        "//envpool/python:seed_test_utils",
        requirement("absl-py"),
        requirement("dm_env"),
        requirement("gymnasium"),
        requirement("numpy"),
        requirement("pygame-ce"),
    ],
)

py_test(
    name = "classic_control_render_test",
    size = "enormous",
    srcs = ["classic_control_render_test.py"],
    imports = ["../.."],
    deps = [
        ":classic_control",
        ":classic_control_registration",
        "//envpool/python:render_test_utils",
        requirement("absl-py"),
        requirement("gymnasium"),
        requirement("numpy"),
        requirement("pygame-ce"),
    ],
)
