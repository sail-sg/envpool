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

"""Named JaxMARL scenarios. Equivalent MPE2 tasks keep their existing IDs."""

from typing import Any

from envpool.registration import register

from . import native


def _register(name: str, pool: str, **kwargs: Any) -> None:
    register(
        task_id="JaxMARL/" + name,
        import_path="envpool.mpe2" if pool == "MPE2" else "envpool.jaxmarl",
        spec_cls=pool + "EnvSpec",
        dm_cls=pool + "DMEnvPool",
        gymnasium_cls=pool + "GymnasiumEnvPool",
        **kwargs,
    )


for name in ("SMAX", "HeuristicEnemySMAX"):
    for scenario in ("", *native.SMAX_MAPS):
        _register(
            f"{name}/{scenario}" if scenario else name,
            "Smax",
            scenario=scenario,
            heuristic=name == "HeuristicEnemySMAX",
            # The oracle checks the previous step against max_steps=100.
            max_episode_steps=101,
        )

_register(
    "MPE_simple_crypto_v3", "MPE2", task="jaxmarl_crypto", max_episode_steps=26
)
_register("switch_riddle", "Switch")
_register("coin_game", "Coins")
_register("storm", "Storm")
_register("storm_2p", "StormPair")
_register("storm_np", "StormMatrix")
_register("jaxnav", "Nav", max_episode_steps=500)
for course in native.JAXNAV_MAPS:
    _register(
        f"jaxnav/{course}",
        "Nav",
        scenario=course,
        rew_lambda=0.0,
        max_episode_steps=500,
    )
for base, cls, layouts in (
    ("overcooked", "Overcooked", native.OVERCOOKED_LAYOUTS),
    ("overcooked_v2", "OvercookedV2", native.OVERCOOKED_V2_LAYOUTS),
):
    for layout in layouts:
        _register(
            f"{base}/{layout}",
            cls,
            layout=layout,
            max_episode_steps=400,
            aliases=(f"JaxMARL/{base}",) if layout == "cramped_room" else (),
        )
for prey in (0, 1, 2, 3):
    size = f"_{3 * prey}a" if prey else ""
    count = prey or 1
    _register(
        f"MPE_simple_facmac{size}_v1",
        "MPE2",
        task="facmac_min" if prey else "facmac_sum",
        num_good=count,
        num_adversaries=3 * count,
        num_obstacles=2 * count,
        landmark_range=1.0,
        continuous_actions=True,
        max_episode_steps=26,
    )
