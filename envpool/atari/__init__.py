#!/usr/bin/env python3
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
"""Atari env in EnvPool."""

from envpool.python.api import action_modes, py_env

from .atari_envpool import (
    _AtariContinuousEnvPool,
    _AtariContinuousEnvSpec,
    _AtariEnvPool,
    _AtariEnvSpec,
)

AtariEnvSpec, AtariDMEnvPool, AtariGymnasiumEnvPool = action_modes(
    "continuous",
    {
        False: py_env(_AtariEnvSpec, _AtariEnvPool),
        True: py_env(_AtariContinuousEnvSpec, _AtariContinuousEnvPool),
    },
)

__all__ = [
    "AtariEnvSpec",
    "AtariDMEnvPool",
    "AtariGymnasiumEnvPool",
]
