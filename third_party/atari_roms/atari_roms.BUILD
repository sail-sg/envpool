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

_MULTIPLAYER_ONLY = [
    "ROM/combat/combat.bin",
    "ROM/joust/joust.bin",
    "ROM/maze_craze/maze_craze.bin",
    "ROM/warlords/warlords.bin",
]

filegroup(
    name = "roms",
    srcs = glob(
        ["ROM/*/*.bin"],
        exclude = _MULTIPLAYER_ONLY,
        allow_empty = True,
    ),
    visibility = ["//visibility:public"],
)

filegroup(
    name = "multiplayer_only",
    srcs = glob(_MULTIPLAYER_ONLY, allow_empty = True),
    visibility = ["//visibility:public"],
)
