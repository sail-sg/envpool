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

load("@rules_python//python:defs.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

py_library(
    name = "python",
    srcs = glob(["src/wuji_mjlab/**/*.py"]),
    data = [
        "src/wuji_mjlab/assets/robots/wuji-description/hand/body-with-soft/mjcf/right_simplified.xml",
    ] + glob(
        [
            "src/wuji_mjlab/assets/objects/**",
            "src/wuji_mjlab/assets/robots/wuji-description/hand/body-with-soft/meshes/right/*.STL",
            "src/wuji_mjlab/tasks/pen_spin/data/**",
        ],
        exclude = ["**/*.py"],
    ),
    imports = ["src"],
)

filegroup(
    name = "licenses",
    # Both robot description releases carry the same MIT license and notice.
    srcs = [
        "LICENSE",
        "NOTICE",
        "src/wuji_mjlab/assets/robots/wuji-description/LICENSE",
    ],
)
