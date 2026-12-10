# Copyright 2021 Garena Online Private Limited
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
"""Entry point for all envs' registration."""

import envpool.atari.registration  # noqa: F401
import envpool.box2d.registration  # noqa: F401
import envpool.classic_control.registration  # noqa: F401
import envpool.crafter.registration  # noqa: F401
import envpool.gfootball.registration  # noqa: F401
import envpool.gymnax.registration  # noqa: F401
import envpool.highway.registration  # noqa: F401
import envpool.jaxmarl.registration  # noqa: F401
import envpool.jumanji.registration  # noqa: F401
import envpool.lab2d.registration  # noqa: F401
import envpool.marlgrid.registration  # noqa: F401
import envpool.minigrid.registration  # noqa: F401
import envpool.mo_gymnasium.registration  # noqa: F401
import envpool.mpe2.registration  # noqa: F401
import envpool.mujoco.dmc.registration  # noqa: F401
import envpool.mujoco.gym.registration  # noqa: F401
import envpool.mujoco.locomotion.registration  # noqa: F401
import envpool.mujoco.metaworld.registration  # noqa: F401
import envpool.mujoco.mjlab.registration  # noqa: F401
import envpool.mujoco.myosuite.registration  # noqa: F401
import envpool.mujoco.playground.registration  # noqa: F401
import envpool.mujoco.robotics.registration  # noqa: F401
import envpool.mujoco.safety_gymnasium.registration  # noqa: F401
import envpool.pettingzoo.registration  # noqa: F401
import envpool.pgx.registration  # noqa: F401
import envpool.procgen.registration  # noqa: F401
import envpool.toy_text.registration  # noqa: F401
import envpool.vizdoom.registration  # noqa: F401
import envpool.xminigrid.registration  # noqa: F401
