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

load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library")
load("@rules_python//python:defs.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

exports_files(["LICENSE"])

cc_library(
    name = "nes",
    srcs = glob(
        ["nes_py/nes/src/**/*.cpp"],
        exclude = ["nes_py/nes/src/lib_nes_env.cpp"],
    ),
    hdrs = glob(["nes_py/nes/include/**/*.hpp"]),
    includes = ["nes_py/nes/include"],
)

cc_binary(
    name = "nes_py/lib_nes_env.so",
    testonly = True,
    srcs = ["nes_py/nes/src/lib_nes_env.cpp"],
    linkshared = True,
    deps = [":nes"],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = glob(["nes_py/*.py"]),
    data = [":nes_py/lib_nes_env.so"],
    imports = ["."],
)
