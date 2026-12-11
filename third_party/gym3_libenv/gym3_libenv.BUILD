# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library")

cc_library(
    name = "gym3_libenv_header",
    hdrs = ["gym3/libenv.h"],
    strip_include_prefix = "gym3",
    visibility = ["//visibility:public"],
)

py_library(
    name = "gym3",
    testonly = True,
    srcs = glob(
        [
            "gym3/*.py",
            "gym3/internal/*.py",
        ],
        exclude = ["gym3/*_test.py"],
    ),
    data = ["gym3/libenv.h"],
    imports = ["."],
    visibility = ["//visibility:public"],
)
