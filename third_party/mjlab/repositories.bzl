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

"""Pinned MJLab oracle and native Warp core."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "maybe")

def _wuji_impl(ctx):
    version = "2026.12.8"
    ctx.download_and_extract(
        "https://codeload.github.com/wuji-technology/wuji-mjlab/tar.gz/refs/tags/v" + version,
        "",
        "baa98258243e58aff417bd689f3d954597ccc8c89bf90db83346f3d89b7d5c3c",
        "tar.gz",
        "wuji-mjlab-" + version,
    )

    # Restore the hand submodule and just the default reference clip group
    # where the upstream task loaders expect them. Clips are test inputs only.
    commit = "4feaeb69bac8e06325b090abfbb3d784a5a9194a"
    ctx.download_and_extract(
        "https://codeload.github.com/wuji-technology/wuji-description/tar.gz/" + commit,
        "src/wuji_mjlab/assets/robots/wuji-description",
        "2487047dd03dff970381742708eefedf98c83054ffb72515086ae8cd815adffb",
        "tar.gz",
        "wuji-description-" + commit,
    )
    bundle = "wuji-mjlab-v" + version + "-assets"
    clips = "pen_spin/data/rawdata/clips/03_continuous_multi_axis"
    ctx.download_and_extract(
        "https://github.com/wuji-technology/wuji-mjlab/releases/download/v" + version + "/" + bundle + ".zip",
        "src/wuji_mjlab/tasks/" + clips,
        "f12729e7b02d002c886eea4d2ca4ee6648eafaba0eddb51cf31ea3cbdebc452c",
        "zip",
        bundle + "/" + clips,
    )
    ctx.file("BUILD.bazel", ctx.read(Label("//third_party/mjlab:wuji.BUILD")))

_wuji = repository_rule(implementation = _wuji_impl)

def mjlab_repositories():
    maybe(_wuji, name = "wuji_mjlab")
    for name, repo, commit, checksum, build, patches in [
        (
            "mjlab_source",
            "mujocolab/mjlab",
            "11ffee9816e1d0644e538854bfb8dd8acb82ebba",
            "3bda0443d20d2cec99efd997b3bc4148e0a6a9ecd981c90b656861b06a4e39c0",
            "mjlab.BUILD",
            [],
        ),
        (
            "mjlab_warp",
            "NVIDIA/warp",
            "b943176fbe3ab70e90708e74d2c48e6f50557145",
            "2ae42982c08f32ea3a2797bd13fb192b87b3de4396754caafe3c28073f7f0e08",
            "warp.BUILD",
            ["//third_party/mjlab:warp_native.patch"],
        ),
    ]:
        maybe(
            http_archive,
            name = name,
            urls = ["https://codeload.github.com/" + repo + "/tar.gz/" + commit],
            sha256 = checksum,
            type = "tar.gz",
            strip_prefix = repo.split("/")[-1] + "-" + commit,
            build_file = "//third_party/mjlab:" + build,
            patches = patches,
            patch_args = ["-p1"],
        )
