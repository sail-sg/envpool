# Copyright 2026 Garena Online Private Limited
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
"""Highway driving environments in EnvPool."""

from functools import partial

from envpool.python.api import py_env as _py_env
from envpool.python.envpool import debug_states

from .highway_envpool import (
    _HighwayDebugState,
    _HighwayEnvPool,
    _HighwayEnvSpec,
    _HighwayVehicleDebugState,
    _PyNativeAttributesEnvPool,
    _PyNativeAttributesEnvSpec,
    _PyNativeGoalEnvPool,
    _PyNativeGoalEnvSpec,
    _PyNativeKinematics5EnvPool,
    _PyNativeKinematics5EnvSpec,
    _PyNativeKinematics7Action3EnvPool,
    _PyNativeKinematics7Action3EnvSpec,
    _PyNativeKinematics7Action5EnvPool,
    _PyNativeKinematics7Action5EnvSpec,
    _PyNativeKinematics8ContinuousEnvPool,
    _PyNativeKinematics8ContinuousEnvSpec,
    _PyNativeMultiAgentEnvPool,
    _PyNativeMultiAgentEnvSpec,
    _PyNativeOccupancyEnvPool,
    _PyNativeOccupancyEnvSpec,
    _PyNativeTTC5EnvPool,
    _PyNativeTTC5EnvSpec,
    _PyNativeTTC16EnvPool,
    _PyNativeTTC16EnvSpec,
    _PyRandomRoadEnvPool,
    _PyRandomRoadEnvSpec,
)

py_env = partial(_py_env, pool_attrs={"debug_states": debug_states})

(
    HighwayEnvSpec,
    HighwayDMEnvPool,
    HighwayGymnasiumEnvPool,
) = py_env(_HighwayEnvSpec, _HighwayEnvPool)

(
    NativeKinematics5EnvSpec,
    NativeKinematics5DMEnvPool,
    NativeKinematics5GymnasiumEnvPool,
) = py_env(_PyNativeKinematics5EnvSpec, _PyNativeKinematics5EnvPool)

(
    NativeKinematics7Action5EnvSpec,
    NativeKinematics7Action5DMEnvPool,
    NativeKinematics7Action5GymnasiumEnvPool,
) = py_env(
    _PyNativeKinematics7Action5EnvSpec,
    _PyNativeKinematics7Action5EnvPool,
)

(
    NativeKinematics7Action3EnvSpec,
    NativeKinematics7Action3DMEnvPool,
    NativeKinematics7Action3GymnasiumEnvPool,
) = py_env(
    _PyNativeKinematics7Action3EnvSpec,
    _PyNativeKinematics7Action3EnvPool,
)

(
    NativeKinematics8ContinuousEnvSpec,
    NativeKinematics8ContinuousDMEnvPool,
    NativeKinematics8ContinuousGymnasiumEnvPool,
) = py_env(
    _PyNativeKinematics8ContinuousEnvSpec,
    _PyNativeKinematics8ContinuousEnvPool,
)

(
    NativeTTC5EnvSpec,
    NativeTTC5DMEnvPool,
    NativeTTC5GymnasiumEnvPool,
) = py_env(_PyNativeTTC5EnvSpec, _PyNativeTTC5EnvPool)

(
    NativeTTC16EnvSpec,
    NativeTTC16DMEnvPool,
    NativeTTC16GymnasiumEnvPool,
) = py_env(_PyNativeTTC16EnvSpec, _PyNativeTTC16EnvPool)

(
    NativeGoalEnvSpec,
    NativeGoalDMEnvPool,
    NativeGoalGymnasiumEnvPool,
) = py_env(_PyNativeGoalEnvSpec, _PyNativeGoalEnvPool)

(
    NativeAttributesEnvSpec,
    NativeAttributesDMEnvPool,
    NativeAttributesGymnasiumEnvPool,
) = py_env(_PyNativeAttributesEnvSpec, _PyNativeAttributesEnvPool)

(
    NativeOccupancyEnvSpec,
    NativeOccupancyDMEnvPool,
    NativeOccupancyGymnasiumEnvPool,
) = py_env(_PyNativeOccupancyEnvSpec, _PyNativeOccupancyEnvPool)

(
    NativeMultiAgentEnvSpec,
    NativeMultiAgentDMEnvPool,
    NativeMultiAgentGymnasiumEnvPool,
) = py_env(_PyNativeMultiAgentEnvSpec, _PyNativeMultiAgentEnvPool)

(
    RandomRoadEnvSpec,
    RandomRoadDMEnvPool,
    RandomRoadGymnasiumEnvPool,
) = py_env(_PyRandomRoadEnvSpec, _PyRandomRoadEnvPool)

__all__ = [
    "RandomRoadEnvSpec",
    "RandomRoadDMEnvPool",
    "RandomRoadGymnasiumEnvPool",
    "HighwayEnvSpec",
    "HighwayDMEnvPool",
    "HighwayGymnasiumEnvPool",
    "NativeAttributesEnvSpec",
    "NativeAttributesDMEnvPool",
    "NativeAttributesGymnasiumEnvPool",
    "NativeGoalEnvSpec",
    "NativeGoalDMEnvPool",
    "NativeGoalGymnasiumEnvPool",
    "NativeKinematics5EnvSpec",
    "NativeKinematics5DMEnvPool",
    "NativeKinematics5GymnasiumEnvPool",
    "NativeKinematics7Action3EnvSpec",
    "NativeKinematics7Action3DMEnvPool",
    "NativeKinematics7Action3GymnasiumEnvPool",
    "NativeKinematics7Action5EnvSpec",
    "NativeKinematics7Action5DMEnvPool",
    "NativeKinematics7Action5GymnasiumEnvPool",
    "NativeKinematics8ContinuousEnvSpec",
    "NativeKinematics8ContinuousDMEnvPool",
    "NativeKinematics8ContinuousGymnasiumEnvPool",
    "NativeMultiAgentEnvSpec",
    "NativeMultiAgentDMEnvPool",
    "NativeMultiAgentGymnasiumEnvPool",
    "NativeOccupancyEnvSpec",
    "NativeOccupancyDMEnvPool",
    "NativeOccupancyGymnasiumEnvPool",
    "NativeTTC5EnvSpec",
    "NativeTTC5DMEnvPool",
    "NativeTTC5GymnasiumEnvPool",
    "NativeTTC16EnvSpec",
    "NativeTTC16DMEnvPool",
    "NativeTTC16GymnasiumEnvPool",
    "_HighwayDebugState",
    "_HighwayVehicleDebugState",
]
