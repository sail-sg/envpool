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

load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//envpool:requirements.bzl", "requirement")

package(default_visibility = ["//visibility:public"])

exports_files([
    "workspace0.bzl",
])

py_library(
    name = "registration",
    srcs = ["registration.py"],
    imports = [".."],
)

py_library(
    name = "heuristic",
    srcs = ["heuristic.py"],
    deps = [
        ":registration",
        "//envpool/python:protocol",
        requirement("numpy"),
    ],
)

py_library(
    name = "heuristic_test_utils",
    testonly = True,
    srcs = ["heuristic_test_utils.py"],
    deps = [
        ":heuristic",
        ":registration",
        "//envpool/python:protocol",
        "//envpool/python:render_test_utils",
        requirement("gymnasium"),
        requirement("numpy"),
    ],
)

py_library(
    name = "entry",
    srcs = ["entry.py"],
    imports = [".."],
    deps = [
        "//envpool/atari:atari_registration",
        "//envpool/box2d:box2d_registration",
        "//envpool/classic_control:classic_control_registration",
        "//envpool/crafter:registration",
        "//envpool/gfootball:gfootball_registration",
        "//envpool/gymnax:registration",
        "//envpool/highway:highway_registration",
        "//envpool/jaxmarl:registration",
        "//envpool/jumanji:jumanji_registration",
        "//envpool/lab2d:registration",
        "//envpool/marlgrid:marlgrid_registration",
        "//envpool/minigrid:minigrid_registration",
        "//envpool/mo_gymnasium:registration",
        "//envpool/mpe2:registration",
        "//envpool/mujoco:metaworld_registration",
        "//envpool/mujoco:mujoco_dmc_registration",
        "//envpool/mujoco:mujoco_gym_registration",
        "//envpool/mujoco:myosuite_registration",
        "//envpool/mujoco:playground_registration",
        "//envpool/mujoco:robotics_registration",
        "//envpool/mujoco/locomotion:registration",
        "//envpool/mujoco/mjlab:registration",
        "//envpool/mujoco/safety_gymnasium:registration",
        "//envpool/pettingzoo:registration",
        "//envpool/pgx:pgx_registration",
        "//envpool/procgen:procgen_registration",
        "//envpool/toy_text:toy_text_registration",
        "//envpool/vizdoom:vizdoom_registration",
        "//envpool/xminigrid:registration",
    ],
)

py_library(
    name = "envpool",
    srcs = ["__init__.py"],
    data = ["py.typed"],
    imports = [".."],
    deps = [
        ":entry",
        ":registration",
        "//envpool/atari",
        "//envpool/atari:heuristic",
        "//envpool/box2d",
        "//envpool/box2d:heuristic",
        "//envpool/classic_control",
        "//envpool/classic_control:heuristic",
        "//envpool/crafter",
        "//envpool/gfootball",
        "//envpool/gymnax",
        "//envpool/highway",
        "//envpool/jaxmarl",
        "//envpool/jumanji",
        "//envpool/lab2d",
        "//envpool/marlgrid",
        "//envpool/minigrid",
        "//envpool/mo_gymnasium",
        "//envpool/mpe2",
        "//envpool/mujoco",
        "//envpool/mujoco:mujoco_gym_heuristic",
        "//envpool/pettingzoo",
        "//envpool/pgx",
        "//envpool/procgen",
        "//envpool/python",
        "//envpool/toy_text",
        "//envpool/toy_text:heuristic",
        "//envpool/vizdoom",
        "//envpool/vizdoom:heuristic",
        "//envpool/xminigrid",
    ],
)

py_test(
    name = "make_test",
    timeout = "long",
    srcs = ["make_test.py"],
    data = [
        "//:setup_cfg",
        "//third_party/mo_gymnasium:testdata",
    ],
    imports = [".."],
    shard_count = 4,
    deps = [
        ":envpool",
        "//envpool/python:seed_test_utils",
        requirement("absl-py"),
    ],
)
