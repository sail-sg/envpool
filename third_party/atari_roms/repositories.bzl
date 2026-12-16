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

"""Expose an optional local Atari ROM directory to Bazel."""

def _local_atari_roms_impl(ctx):
    rom_dir = ctx.getenv("ENVPOOL_ATARI_ROM_DIR")
    if rom_dir:
        path = ctx.path(rom_dir)
        if not path.is_dir:
            fail("ENVPOOL_ATARI_ROM_DIR must point to a local ROM directory")
        ctx.watch_tree(path)
        ctx.symlink(path, "ROM")
    ctx.symlink(ctx.attr._build_file, "BUILD.bazel")

local_atari_roms = repository_rule(
    implementation = _local_atari_roms_impl,
    attrs = {
        "_build_file": attr.label(default = Label("//third_party/atari_roms:atari_roms.BUILD")),
    },
    local = True,
)
