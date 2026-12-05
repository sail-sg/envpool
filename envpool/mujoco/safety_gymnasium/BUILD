# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")
load("//third_party/safety_gymnasium:defs.bzl", "safety_scenes")

package(default_visibility = ["//visibility:public"])

safety_scenes(
    name = "export",
    registry = "registry.json",
)

filegroup(
    name = "assets",
    srcs = [":export"],
    output_group = "assets",
)

filegroup(
    name = "catalog",
    srcs = [":export"],
    output_group = "catalog",
)

cc_library(
    name = "simulation",
    srcs = [
        "observations.cc",
        "scene.cc",
        "task.cc",
    ],
    hdrs = [
        "navigation.h",
        "scene.h",
        "velocity.h",
    ],
    data = [":assets"],
    textual_hdrs = [":catalog"],
    deps = [
        "//envpool/core:async_envpool",
        "//envpool/mujoco:mujoco_gym_env",
        "@mujoco//:mujoco_lib",
        "@mujoco//:mujoco_obj_decoder_plugin_lib",
        "@mujoco//:mujoco_stl_decoder_plugin_lib",
    ],
)

pybind_extension(
    name = "safety_gymnasium_envpool",
    srcs = ["safety_gymnasium_envpool.cc"],
    deps = [
        ":simulation",
        "//envpool/core:py_envpool",
    ],
)

py_library(
    name = "safety_gymnasium",
    srcs = ["__init__.py"],
    data = [
        "registry.json",
        ":assets",
        ":safety_gymnasium_envpool",
        "//envpool/mujoco:gen_mujoco_gym_xml",
    ],
    imports = ["../../.."],
    deps = [
        "//envpool/python:api",
        "//envpool/python:data",
        "//envpool/python:glfw_context",
        "//envpool/python:protocol",
        requirement("dm-env"),
        requirement("gymnasium"),
        requirement("numpy"),
    ],
)

py_library(
    name = "registration",
    srcs = ["registration.py"],
    imports = ["../../.."],
    deps = [
        ":safety_gymnasium",
        "//envpool:registration",
    ],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = ["oracle.py"],
    data = ["@mujoco//:mujoco_shared_lib"],
    deps = [
        ":registration",
        "//envpool/mujoco:mujoco_oracle",
        "//envpool/mujoco:mujoco_render_oracle",
        "//third_party/safety_gymnasium:oracle",
    ],
)

py_test(
    name = "safety_gymnasium_align_test",
    size = "enormous",
    srcs = ["safety_gymnasium_align_test.py"],
    deps = [
        ":oracle",
        "//envpool/mujoco:render_test_utils",
        requirement("absl-py"),
    ],
)

py_test(
    name = "safety_gymnasium_test",
    size = "large",
    srcs = ["safety_gymnasium_test.py"],
    deps = [
        ":oracle",
        "//envpool/mujoco:render_test_utils",
        requirement("absl-py"),
    ],
)
