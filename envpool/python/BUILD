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

load("@rules_python//python:defs.bzl", "py_library")
load("//envpool:requirements.bzl", "requirement")

package(default_visibility = ["//visibility:public"])

py_library(
    name = "runfile_path",
    testonly = True,
    srcs = ["runfile_path.py"],
    deps = ["@rules_python//python/runfiles"],
)

py_library(
    name = "render_test_utils",
    testonly = True,
    srcs = ["render_test_utils.py"],
    imports = ["../.."],
    deps = [requirement("numpy")],
)

py_library(
    name = "seed_test_utils",
    srcs = ["seed_test_utils.py"],
    imports = ["../.."],
    deps = [
        "//envpool:registration",
        requirement("numpy"),
    ],
)

py_library(
    name = "protocol",
    srcs = ["protocol.py"],
    imports = ["../.."],
    deps = [
        requirement("dm-env"),
        requirement("gymnasium"),
        requirement("numpy"),
    ],
)

py_library(
    name = "utils",
    srcs = ["utils.py"],
    imports = ["../.."],
    deps = [
        requirement("numpy"),
    ],
)

py_library(
    name = "data",
    srcs = ["data.py"],
    imports = ["../.."],
    deps = [
        requirement("optree"),
        requirement("dm-env"),
        requirement("gymnasium"),
        requirement("numpy"),
        ":protocol",
    ],
)

py_library(
    name = "env_spec",
    srcs = ["env_spec.py"],
    imports = ["../.."],
    deps = [
        requirement("dm-env"),
        requirement("gymnasium"),
        ":data",
        ":protocol",
        ":utils",
    ],
)

py_library(
    name = "glfw_context",
    srcs = ["glfw_context.py"],
    imports = ["../.."],
    deps = [
        requirement("glfw"),
    ],
)

py_library(
    name = "envpool",
    srcs = ["envpool.py"],
    imports = ["../.."],
    deps = [
        ":glfw_context",
        requirement("optree"),
        requirement("dm-env"),
        requirement("numpy"),
        requirement("packaging"),
        ":protocol",
    ],
)

py_library(
    name = "xla_template",
    srcs = ["xla_template.py"],
    imports = ["../.."],
    deps = [
        requirement("jax"),
    ],
)

py_library(
    name = "lax",
    srcs = ["lax.py"],
    imports = ["../.."],
    deps = [
        requirement("jax"),
        requirement("dm-env"),
        requirement("numpy"),
        requirement("absl-py"),
        ":protocol",
        ":xla_template",
    ],
)

py_library(
    name = "dm_envpool",
    srcs = ["dm_envpool.py"],
    data = [
        "lax.py",
        "xla_template.py",
    ],
    imports = ["../.."],
    deps = [
        requirement("optree"),
        requirement("dm-env"),
        requirement("numpy"),
        ":data",
        ":envpool",
        ":utils",
    ],
)

py_library(
    name = "gymnasium_envpool",
    srcs = ["gymnasium_envpool.py"],
    data = [
        "lax.py",
        "xla_template.py",
    ],
    imports = ["../.."],
    deps = [
        requirement("optree"),
        requirement("dm-env"),
        requirement("gymnasium"),
        requirement("numpy"),
        ":data",
        ":envpool",
        ":utils",
    ],
)

py_library(
    name = "api",
    srcs = ["api.py"],
    imports = ["../.."],
    deps = [
        ":dm_envpool",
        ":env_spec",
        ":gymnasium_envpool",
        ":protocol",
    ],
)

py_library(
    name = "python",
    srcs = ["__init__.py"],
    imports = ["../.."],
    deps = [
        ":api",
        ":seed_test_utils",  # Installed-wheel checks reuse these assertions.
    ],
)
