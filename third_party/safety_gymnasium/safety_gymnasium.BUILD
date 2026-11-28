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

# Only the public single-agent registry, its task implementations and assets.
py_library(
    name = "python",
    srcs = glob(
        ["safety_gymnasium/**/*.py"],
        exclude = [
            "safety_gymnasium/tasks/safe_issac_gym/**",
            "safety_gymnasium/tasks/safe_multi_agent/**",
            "safety_gymnasium/vector/**",
            "safety_gymnasium/wrappers/**",
        ],
    ),
    data = ["LICENSE"] + glob([
        "safety_gymnasium/assets/meshes/*",
        "safety_gymnasium/assets/textures/*",
        "safety_gymnasium/assets/xmls/*.xml",
        "safety_gymnasium/configs/*.yaml",
    ]),
    imports = ["."],
)
