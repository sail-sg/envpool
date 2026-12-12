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

load("@python_versions//3.12:defs.bzl", "py_binary")
load("//envpool:requirements.bzl", "requirement")
load("//third_party:common.bzl", "template_rule")

package(default_visibility = ["//visibility:public"])

exports_files(glob([
    "*.BUILD",
    "*.patch",
]))

# Leave the oracle's sprite registration intact for frame-by-frame comparison.
template_rule(
    name = "sprite_factory",
    src = "@meltingpot//:meltingpot/lua/modules/api_factory.lua",
    out = "meltingpot/lua/modules/api_factory.lua",
    substitutions = {
        "    self.simulation:addSprites(tileSet)": """\
    -- Each named write overwrites the same set of tiles. Keep the last
    -- definition of each sprite in order, including per-direction overrides.
    local order, last = {}, {}
    local function collect(add)
      return function(_, name, ...)
        order[#order + 1] = name
        last[name] = {index = #order, add = add, ...}
      end
    end
    self.simulation:addSprites{
        addColor = collect(tileSet.addColor),
        addShape = collect(tileSet.addShape),
    }
    for i, name in ipairs(order) do
      local sprite = last[name]
      if sprite.index == i then
        sprite.add(tileSet, name, unpack(sprite))
      end
    end""",
    },
)

py_binary(
    name = "presets",
    srcs = ["presets.py"],
    deps = [
        "@meltingpot//:config",
        requirement("dm-env"),
        requirement("immutabledict"),
        requirement("ml-collections"),
        requirement("networkx"),
    ],
)
