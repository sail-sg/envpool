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

load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "resize_nearest",
    hdrs = ["resize_nearest.h"],
)

cc_library(
    name = "font",
    hdrs = ["font.h"],
    deps = ["@freetype"],
)

cc_library(
    name = "sprite",
    hdrs = ["sprite.h"],
    deps = [
        "@lodepng",
        "@opencv",
    ],
)

cc_library(
    name = "grid_render",
    hdrs = ["grid_render.h"],
    deps = ["@opencv"],
)

cc_library(
    name = "image_process",
    hdrs = ["image_process.h"],
    deps = [
        "//envpool/core:array",
        "@opencv",
    ],
)

cc_test(
    name = "image_process_test",
    srcs = ["image_process_test.cc"],
    deps = [
        ":image_process",
        "//envpool/core:logging",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "random",
    hdrs = ["random.h"],
)

cc_library(
    name = "colored_noise",
    hdrs = ["colored_noise.h"],
    deps = [
        ":random",
        "//third_party/numpy:fft",
    ],
)
