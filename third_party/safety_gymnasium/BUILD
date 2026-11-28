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

load("@python_versions//3.12:defs.bzl", "py_binary")
load("@rules_python//python:defs.bzl", "py_library")
load("//envpool:requirements.bzl", "requirement")

package(default_visibility = ["//visibility:public"])

exports_files([
    "compat.patch",
    "safety_gymnasium.BUILD",
])

py_library(
    name = "oracle",
    deps = [
        "@safety_gymnasium_source//:python",
        requirement("gymnasium"),
        requirement("imageio"),
        requirement("mujoco"),
        requirement("packaging"),
        requirement("pyyaml"),
        requirement("xmltodict"),
    ],
)

py_binary(
    name = "export",
    srcs = ["export.py"],
    deps = [
        ":oracle",
        requirement("pillow"),
    ],
)
