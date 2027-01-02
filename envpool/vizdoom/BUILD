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

load("@pybind11_bazel//:build_defs.bzl", "pybind_extension", "pybind_library")
load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")
load("//third_party:common.bzl", "copy_to_directory")

package(default_visibility = ["//visibility:public"])

copy_to_directory(
    name = "gen_vizdoom_maps",
    srcs = [
        "@vizdoom_extra_maps//:vizdoom_maps",
        "@vizdoom_lib//:vizdoom_maps",
    ],
    out = "maps",
    flatten = True,
    strip_prefix = "",
)

cc_library(
    name = "utils",
    hdrs = ["utils.h"],
    deps = ["@vizdoom_lib"],
)

cc_library(
    name = "vizdoom_env",
    hdrs = ["vizdoom_env.h"],
    deps = [
        ":utils",
        "//envpool/core:async_envpool",
        "//envpool/utils:image_process",
    ],
)

pybind_extension(
    name = "vizdoom_envpool",
    srcs = ["vizdoom_envpool.cc"],
    linkopts = select({
        "//:windows": [],
        "//conditions:default": [
            "-ldl",
        ],
    }),
    deps = [
        ":vizdoom_env",
        "//envpool/core:py_envpool",
    ],
)

py_library(
    name = "vizdoom",
    srcs = ["__init__.py"],
    data = [
        ":gen_vizdoom_maps",
        ":vizdoom_envpool",
        "//envpool/vizdoom/bin:freedoom",
        "//envpool/vizdoom/bin:vizdoom_bin",
        "//envpool/vizdoom/bin:vizdoom_pk3",
    ],
    imports = ["../.."],
    deps = ["//envpool/python:api"],
)

py_library(
    name = "vizdoom_registration",
    srcs = ["registration.py"],
    imports = ["../.."],
    deps = ["//envpool:registration"],
)

pybind_library(
    name = "navigation",
    hdrs = glob(["vision/*.h"]),
    srcs = glob(["vision/*.cc"], exclude = ["vision/bindings.cc"]),
    deps = ["//third_party/numpy:fft"],
)

pybind_extension(
    name = "speedrun/_navigation",
    srcs = ["vision/bindings.cc"],
    deps = [":navigation"],
)

py_library(
    name = "speedrun",
    srcs = glob(["speedrun/*.py"]),
    data = glob([
        "speedrun/*.npz",
        "speedrun/*.pyi",
    ]) + [
        ":speedrun/_navigation",
        "speedrun/contestant.cfg",
        "speedrun/Freedoom-LICENSE.txt",
    ],
    deps = [requirement("numpy")],
)

py_library(
    name = "heuristic",
    srcs = ["heuristic.py"] + glob(["_*.py"], exclude = ["__init__.py"]),
    deps = [
        ":speedrun",
        "//envpool:heuristic",
        requirement("numpy"),
    ],
)

py_test(
    name = "vizdoom_render_test",
    size = "small",
    srcs = ["vizdoom_render_test.py"],
    imports = ["../.."],
    tags = ["exclusive"],
    deps = [
        ":vizdoom",
        ":vizdoom_registration",
        "//envpool/python:render_test_utils",
        requirement("numpy"),
        requirement("absl-py"),
    ],
)

py_test(
    name = "vizdoom_test",
    # All-scenario seed replays take about 300s per shard on hosted macOS.
    size = "large",
    srcs = ["vizdoom_test.py"],
    data = [
        "testdata/choose.wad",
        "testdata/on_the_way_out.npz",
    ],
    imports = ["../.."],
    shard_count = 4,
    tags = ["exclusive"],
    deps = [
        ":heuristic",
        ":speedrun",
        ":vizdoom",
        ":vizdoom_registration",
        "//envpool:heuristic",
        "//envpool:heuristic_test_utils",
        "//envpool/python:protocol",
        "//envpool/python:seed_test_utils",
        requirement("numpy"),
        requirement("absl-py"),
    ],
)

py_test(
    name = "vizdoom_pretrain_test",
    size = "large",
    srcs = ["vizdoom_pretrain_test.py"],
    # NumPy and OpenCV OpenBLAS fork hooks race while Doom starts in parallel.
    env = select({
        "//:linux": {"OPENBLAS_NUM_THREADS": "1"},
        "//conditions:default": {},
    }),
    imports = ["../.."],
    tags = ["exclusive"],
    deps = [
        ":vizdoom",
        ":vizdoom_registration",
        requirement("numpy"),
        requirement("absl-py"),
        requirement("opencv-python-headless"),
    ],
)
