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

load("@envpool//envpool:requirements.bzl", "requirement")
load("@rules_python//python:defs.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

_FACTORY = "meltingpot/lua/modules/api_factory.lua"

exports_files([
    _FACTORY,
    "LICENSE",
    "meltingpot/scenario.py",
])

filegroup(
    name = "scripts",
    srcs = glob(
        ["meltingpot/lua/**/*.lua"],
        exclude = [
            "**/*_test.lua",
            _FACTORY,
        ],
    ),
)

# The package initializer also imports the TensorFlow bot population. The
# level builder and substrate wrappers work independently of those policies.
py_library(
    name = "config",
    srcs = glob(
        [
            "meltingpot/configs/scenarios/*.py",
            "meltingpot/configs/substrates/*.py",
            "meltingpot/utils/substrates/**/*.py",
        ],
        exclude = ["**/*_test.py"],
    ),
    imports = ["."],
    deps = [
        "@lab2d//:oracle",
        requirement("dm-tree"),
    ],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = [
        "meltingpot/scenario.py",
        "meltingpot/substrate.py",
        "meltingpot/utils/policies/policy.py",
        "meltingpot/utils/policies/policy_factory.py",
        "meltingpot/utils/scenarios/population.py",
        "meltingpot/utils/scenarios/scenario.py",
        "meltingpot/utils/scenarios/scenario_factory.py",
    ],
    data = [
        ":scripts",
        _FACTORY,
    ],
    deps = [":config"],
)
