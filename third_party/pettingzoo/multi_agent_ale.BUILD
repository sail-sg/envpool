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
load("@envpool//third_party:common.bzl", "template_rule")
load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library")
load("@rules_python//python:defs.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

exports_files(["LICENSE.md"])

template_rule(
    name = "ale_version",
    src = "src/version.hpp.in",
    out = "version.hpp",
    substitutions = {
        "@PROJECT_VERSION@": "0.1.12",
        "@GIT_SHA@": "sdist",
    },
)

cc_library(
    name = "multi_agent_ale",
    srcs = glob(
        [
            "src/**/*.cpp",
            "src/**/*.cxx",
        ],
        exclude = [
            "src/test_main.cpp",
            "src/os_dependent/*",
        ],
    ) + select({
        "@envpool//:windows": glob(["src/os_dependent/*Win32.cxx"]),
        "//conditions:default": glob([
            "src/os_dependent/*UNIX.cxx",
            "src/os_dependent/*POSIX.cxx",
        ]),
    }),
    hdrs = glob([
        "src/**/*.h",
        "src/**/*.hpp",
        "src/**/*.hxx",
        "src/**/*.def",
        "src/**/*.ins",
    ]) + [":ale_version"],
    copts = select({
        "@envpool//:windows": ["/FIcstdint"],
        "//conditions:default": [
            "-include",
            "cstdint",
        ],
    }),
    defines = select({
        "@envpool//:windows": [
            "WIN32",
            "NOMINMAX",
        ],
        "//conditions:default": [],
    }),
    includes = [
        "src",
        "src/common",
        "src/emucore",
        "src/emucore/m6502/src",
        "src/emucore/m6502/src/bspf/src",
        "src/environment",
        "src/games",
        "src/os_dependent",
    ],
    deps = ["@zlib"],
)

# Build the upstream ctypes oracle from the same sdist on all platforms.
# PyPI only provides macOS arm64 and Linux x86_64 wheels.
cc_binary(
    name = "multi_agent_ale_py/ale_c",
    testonly = True,
    srcs = glob(["multi_agent_ale_py/ale_c_wrapper.*"]),
    linkshared = True,
    deps = [":multi_agent_ale"],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = glob(["multi_agent_ale_py/*.py"]),
    data = [":multi_agent_ale_py/ale_c"],
    imports = ["."],
)
