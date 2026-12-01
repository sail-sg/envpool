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
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")

package(default_visibility = ["//visibility:public"])

genrule(
    name = "catalog",
    srcs = [
        "@mo_gymnasium_upstream//:LICENSE",
        "@mo_gymnasium_upstream//:sources",
    ],
    outs = [
        "catalog.py",
        "data.inc",
        "font.inc",
        "sprites.inc",
    ],
    cmd = "$(execpath //third_party/mo_gymnasium:generate) $(execpath @mo_gymnasium_upstream//:LICENSE) $(@D)",
    tools = ["//third_party/mo_gymnasium:generate"],
)

[copy_file(
    name = "copy_" + dest,
    src = source,
    out = dest,
) for dest, source in {
    "LICENSE": "@mo_gymnasium_upstream//:LICENSE",
    "NES_LICENSE": "@nes_py//:LICENSE",
    "mo_reacher.xml": "@mo_gymnasium_upstream//:mo_gymnasium/envs/mujoco/assets/mo_reacher.xml",
}.items()]

cc_library(
    name = "tasks",
    srcs = [
        "mario.cc",
        "minecart.cc",
        "render.cc",
        "tasks.cc",
    ],
    hdrs = [
        "mario.h",
        "minecart.h",
        "tasks.h",
    ],
    textual_hdrs = [
        "data.inc",
        "font.inc",
        "sprites.inc",
    ],
    deps = [
        "//envpool/core:async_envpool",
        "//envpool/utils:font",
        "@lodepng",
        "@nes_py//:nes",
        "@opencv",
        "@zlib",
    ],
)

pybind_extension(
    name = "mo_gymnasium_envpool",
    srcs = ["bindings.cc"],
    deps = [
        ":tasks",
        "//envpool/core:py_envpool",
    ],
)

py_library(
    name = "mo_gymnasium",
    srcs = [
        "__init__.py",
        "catalog.py",
    ],
    data = [
        "LICENSE",
        "NES_LICENSE",
        "mo_reacher.xml",
        ":mo_gymnasium_envpool",
    ],
    imports = ["../.."],
    deps = [
        "//envpool/mujoco:mujoco_gym",
        "//envpool/python:api",
        "//envpool/python:glfw_context",
        requirement("gymnasium"),
    ],
)

py_library(
    name = "registration",
    srcs = ["registration.py"],
    imports = ["../.."],
    deps = [
        ":mo_gymnasium",
        "//envpool:registration",
        "//envpool/box2d:box2d_registration",
        "//envpool/classic_control:classic_control_registration",
        "//envpool/highway:highway_registration",
        "//envpool/mujoco:mujoco_gym_registration",
    ],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = [
        "oracle.py",
        "//envpool/box2d:box2d_align_test.py",
        "//envpool/highway:highway_align_test.py",
        "//envpool/highway:highway_oracle_util.py",
    ],
    data = ["@mujoco//:mujoco_shared_lib"],
    deps = [
        ":registration",
        "//envpool/box2d",
        "//envpool/classic_control",
        "//envpool/highway",
        "//envpool/mujoco:mujoco_oracle",
        "//envpool/mujoco:mujoco_render_oracle",
        "@mo_gymnasium_upstream//:oracle",
        "@nes_py//:oracle",
        "@smb_oracle//:oracle",
        requirement("absl-py"),
        requirement("box2d"),
        requirement("gymnasium"),
        requirement("highway-env"),
        requirement("imageio"),
        requirement("mujoco"),
        requirement("numpy"),
        requirement("pygame-ce"),
        requirement("scipy"),
    ],
)

py_test(
    name = "mo_gymnasium_test",
    size = "enormous",
    srcs = ["mo_gymnasium_test.py"],
    deps = [
        ":oracle",
        "//envpool/mujoco:render_test_utils",
        requirement("pillow"),
    ] + select({
        "//:linux": [requirement("jax")],
        "//conditions:default": [],
    }),
)
