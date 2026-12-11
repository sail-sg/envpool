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

load("@bazel_skylib//rules:copy_file.bzl", "copy_file")
load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")
load("@rules_python//python:defs.bzl", "py_binary", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")
load("//third_party/craftax:oracle_requirements.bzl", "craftax_oracle_requirement")

package(default_visibility = ["//visibility:public"])

genrule(
    name = "crafter_metadata",
    srcs = [
        "@crafter_upstream//:crafter/__init__.py",
        "@crafter_upstream//:crafter/data.yaml",
    ],
    outs = [
        "crafter_catalog.py",
        "crafter_info.h",
    ],
    cmd = "$(execpath //third_party/crafter:generate) $(SRCS) $(@D)",
    tools = ["//third_party/crafter:generate"],
)

copy_file(
    name = "copy_crafter_license",
    src = "@crafter_upstream//:LICENSE",
    out = "CRAFTER_LICENSE",
)

cc_library(
    name = "game",
    srcs = [
        "classic.cc",
        "crafter_game.cc",
        "full.cc",
        "full_actions.cc",
        "full_mobs.cc",
        "game.cc",
        "observation.cc",
        "renderer.cc",
        "world.cc",
        "world_full.cc",
        "//third_party/craftax:embedded_textures",
    ],
    hdrs = [
        "crafter_game.h",
        "game.h",
        "noise.h",
        "renderer.h",
        "state_io.h",
    ],
    copts = select({
        "//:windows": ["/fp:strict"],
        "//conditions:default": ["-ffp-contract=off"],
    }),
    deps = [
        "//envpool/utils:random",
        "//third_party/craftax:constants",
        "@lodepng",
        "@opensimplex",
    ],
)

cc_library(
    name = "craftax_env",
    hdrs = [
        "craftax.h",
        "crafter.h",
        "crafter_info.h",
    ],
    deps = [
        ":game",
        "//envpool/core:env",
    ],
)

pybind_extension(
    name = "craftax_envpool",
    srcs = ["craftax.cc"],
    deps = [
        ":craftax_env",
        "//envpool/core:async_envpool",
        "//envpool/core:py_envpool",
    ],
)

pybind_extension(
    name = "craftax_debug",
    testonly = True,
    srcs = ["craftax_debug.cc"],
    deps = [":game"],
)

py_library(
    name = "crafter",
    srcs = ["__init__.py"],
    data = [
        "CRAFTER_LICENSE",
        "LICENSE",
        ":craftax_envpool",
    ],
    imports = ["../.."],
    deps = ["//envpool/python:api"],
)

py_library(
    name = "registration",
    srcs = [
        "_registry.py",
        "crafter_catalog.py",
        "registration.py",
    ],
    imports = ["../.."],
    deps = ["//envpool:registration"],
)

py_test(
    name = "craftax_test",
    timeout = "long",
    srcs = ["craftax_test.py"],
    imports = ["../.."],
    deps = [
        ":crafter",
        ":registration",
        "//envpool/python:seed_test_utils",
        requirement("absl-py"),
        requirement("gymnasium"),
        requirement("numpy"),
    ],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = ["oracle.py"],
    data = [
        ":craftax_debug",
        ":oracle_textures",
    ],
    deps = [
        ":crafter",
        "@craftax_upstream//:oracle",
        craftax_oracle_requirement("flax"),
        craftax_oracle_requirement("imageio"),
        craftax_oracle_requirement("jax"),
        craftax_oracle_requirement("jaxlib"),
        craftax_oracle_requirement("matplotlib"),
        craftax_oracle_requirement("numpy"),
        craftax_oracle_requirement("pillow"),
    ],
)

py_binary(
    name = "generate_oracle_cache",
    testonly = True,
    srcs = ["generate_oracle_cache.py"],
    deps = [
        "@craftax_upstream//:oracle",
        craftax_oracle_requirement("jax"),
        craftax_oracle_requirement("flax"),
        craftax_oracle_requirement("imageio"),
        craftax_oracle_requirement("matplotlib"),
        craftax_oracle_requirement("pillow"),
    ],
)

genrule(
    name = "oracle_textures",
    testonly = True,
    outs = [
        "oracle_textures/classic.bz2",
        "oracle_textures/full.bz2",
    ],
    cmd = "$(execpath :generate_oracle_cache) --classic $(execpath oracle_textures/classic.bz2) --full $(execpath oracle_textures/full.bz2)",
    tools = [":generate_oracle_cache"],
)

py_test(
    name = "craftax_align_test",
    size = "enormous",
    timeout = "long",
    srcs = ["craftax_align_test.py"],
    env = {"MPL_IGNORE_SYSTEM_FONTS": "1"},
    imports = ["../.."],
    shard_count = 2,
    deps = [
        ":oracle",
        ":registration",
        requirement("absl-py"),
    ],
)

py_test(
    name = "craftax_behavior_test",
    size = "enormous",
    timeout = "long",
    srcs = ["craftax_behavior_test.py"],
    env = {"MPL_IGNORE_SYSTEM_FONTS": "1"},
    imports = ["../.."],
    shard_count = 2,
    deps = [
        ":oracle",
        requirement("absl-py"),
    ],
)

py_library(
    name = "crafter_oracle",
    testonly = True,
    srcs = ["crafter_oracle.py"],
    deps = [
        "@crafter_upstream//:oracle",
        requirement("numpy"),
    ],
)

cc_test(
    name = "crafter_game_test",
    srcs = ["crafter_game_test.cc"],
    deps = [
        ":game",
        "@com_google_googletest//:gtest_main",
    ],
)

py_test(
    name = "crafter_align_test",
    srcs = ["crafter_align_test.py"],
    imports = ["../.."],
    deps = [
        ":crafter",
        ":crafter_oracle",
        ":registration",
        "//envpool/python:seed_test_utils",
        "@crafter_upstream//:oracle",
        requirement("absl-py"),
        requirement("numpy"),
    ],
)
