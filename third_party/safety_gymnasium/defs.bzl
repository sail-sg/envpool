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

"""Generate the native task catalog and portable MuJoCo scenes together."""

def _scenes_impl(ctx):
    assets = ctx.actions.declare_directory("scenes")
    catalog = ctx.actions.declare_file("catalog.inc")
    registry = ctx.outputs.registry
    ctx.actions.run(
        executable = ctx.executable._export,
        outputs = [assets, catalog, registry],
        arguments = [assets.path, catalog.path, registry.path],
        mnemonic = "ExportSafetyGymnasium",
        use_default_shell_env = True,
    )
    return [
        DefaultInfo(files = depset([assets, catalog, registry])),
        OutputGroupInfo(assets = depset([assets]), catalog = depset([catalog])),
    ]

safety_scenes = rule(
    implementation = _scenes_impl,
    attrs = {
        "registry": attr.output(mandatory = True),
        "_export": attr.label(
            default = Label("//third_party/safety_gymnasium:export"),
            executable = True,
            cfg = "exec",
        ),
    },
)
