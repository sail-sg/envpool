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
load("@bazel_skylib//rules:copy_file.bzl", "copy_file")
load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:defs.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")
load("//third_party:common.bzl", "copy_to_directory")

package(default_visibility = ["//visibility:public"])

genrule(
    name = "catalog",
    srcs = [
        "@pettingzoo_upstream//:atari",
        "@pettingzoo_upstream//:pettingzoo/env_registry/__init__.py",
        "@pettingzoo_upstream//:sprites",
    ],
    outs = [
        "catalog.py",
        "font.inc",
        "sprites.inc",
    ],
    cmd = "$(execpath //third_party/pettingzoo:generate) $(execpath @pettingzoo_upstream//:pettingzoo/env_registry/__init__.py) $(@D)",
    tools = ["//third_party/pettingzoo:generate"],
)

copy_file(
    name = "license",
    src = "@pettingzoo_upstream//:LICENSE",
    out = "LICENSE",
)

copy_file(
    name = "ale_license",
    src = "@multi_agent_ale//:LICENSE.md",
    out = "MULTI_AGENT_ALE_LICENSE",
)

copy_file(
    name = "munk2d_license",
    src = "@munk2d//:LICENSE.txt",
    out = "MUNK2D_LICENSE",
)

copy_to_directory(
    name = "multiplayer_roms",
    srcs = ["@atari_roms//:multiplayer_only"],
    out = "roms",
    flatten = True,
    strip_prefix = "ROM/",
)

cc_library(
    name = "games",
    srcs = [
        "boards.cc",
        "classic.cc",
        "cooperative_pong.cc",
        "hanabi.cc",
        "knights_archers_zombies.cc",
        "multiwalker.cc",
        "pistonball.cc",
        "poker.cc",
        "pursuit.cc",
        "render.cc",
    ],
    hdrs = [
        "atari.h",
        "boards.h",
        "classic.h",
        "cooperative_pong.h",
        "game.h",
        "hanabi.h",
        "knights_archers_zombies.h",
        "multiwalker.h",
        "pettingzoo.h",
        "pistonball.h",
        "poker.h",
        "pursuit.h",
        "render.h",
    ],
    textual_hdrs = [
        "font.inc",
        "sprites.inc",
    ],
    deps = [
        "//envpool/box2d:box2d_env",
        "//envpool/core:async_envpool",
        "//envpool/core:env",
        "//envpool/pgx:pgx_env",
        "//envpool/utils:font",
        "//envpool/utils:random",
        "//envpool/utils:sprite",
        "@hanabi",
        "@multi_agent_ale",
        "@munk2d",
        "@opencv",
    ],
)

pybind_extension(
    name = "pettingzoo_envpool",
    srcs = [
        "bindings.h",
        "butterfly_bindings.cc",
        "classic_bindings.cc",
        "pettingzoo.cc",
    ],
    deps = [
        ":games",
        "//envpool/core:py_envpool",
    ],
)

py_library(
    name = "pettingzoo",
    srcs = [
        "__init__.py",
        "catalog.py",
    ],
    data = [
        "LICENSE",
        "MULTI_AGENT_ALE_LICENSE",
        "MUNK2D_LICENSE",
        ":multiplayer_roms",
        ":pettingzoo_envpool",
        "//envpool/atari:gen_atari_roms",
    ],
    imports = ["../.."],
    deps = [
        "//envpool:registration",
        "//envpool/python:api",
    ],
)

py_library(
    name = "registration",
    srcs = ["registration.py"],
    imports = ["../.."],
    deps = [
        ":pettingzoo",
        "//envpool:registration",
    ],
)

py_library(
    name = "oracle",
    testonly = True,
    srcs = ["oracle.py"],
    deps = [
        ":registration",
        "//envpool/box2d:oracle",
        requirement("box2d"),
        "@multi_agent_ale//:oracle",
        requirement("chess"),
        requirement("open-spiel"),
        requirement("rlcard"),
        requirement("shimmy"),
        requirement("numpy"),
        requirement("pettingzoo"),
        requirement("pygame-ce"),
        requirement("pymunk"),
    ],
)

[py_test(
    name = test,
    size = "large",
    srcs = [test + ".py"],
    env = {"SDL_VIDEODRIVER": "dummy"},
    imports = ["../.."],
    deps = [
        ":oracle",
        ":pettingzoo",
        "//envpool/python:seed_test_utils",
        requirement("absl-py"),
        requirement("numpy"),
    ],
) for test in [
    "atari_test",
    "butterfly_test",
    "classic_test",
    "pettingzoo_test",
    "sisl_test",
]]
