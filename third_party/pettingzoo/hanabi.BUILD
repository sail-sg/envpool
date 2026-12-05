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
load("@envpool//third_party:common.bzl", "force_include")
load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library")

_HLE = "open_spiel/games/hanabi/hanabi-learning-environment/hanabi_learning_environment"

cc_library(
    name = "hanabi",
    srcs = glob([_HLE + "/hanabi_lib/*.cc"]),
    hdrs = glob([_HLE + "/hanabi_lib/*.h"]),
    copts = force_include("numeric"),
    includes = [_HLE],
    visibility = ["//visibility:public"],
)

# The Windows OpenSpiel wheel omits Hanabi. Build the official game and
# only the pyspiel surface used by Shimmy on every platform.
pybind_extension(
    name = "pyspiel",
    testonly = True,
    srcs = [
        "open_spiel/game_parameters.cc",
        "open_spiel/games/hanabi/hanabi.cc",
        "open_spiel/games/hanabi/hanabi.h",
        "open_spiel/observer.cc",
        "open_spiel/python/pybind11/pybind11.h",
        "open_spiel/spiel.cc",
        "open_spiel/spiel_utils.cc",
        "open_spiel/utils/status.cc",
        "open_spiel/utils/usage_logging.cc",
        "@envpool//third_party/pettingzoo:pyspiel.cc",
    ] + glob([
        "open_spiel/*.h",
        "open_spiel/json/include/**/*.hpp",
        "open_spiel/utils/*.h",
    ]),
    copts = force_include("numeric"),
    includes = [
        ".",
        "open_spiel/json/include",
    ],
    deps = [
        ":hanabi",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/random:bit_gen_ref",
        "@com_google_absl//absl/random:distributions",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

py_library(
    name = "oracle",
    testonly = True,
    data = [":pyspiel"],
    imports = ["."],
    visibility = ["//visibility:public"],
)
