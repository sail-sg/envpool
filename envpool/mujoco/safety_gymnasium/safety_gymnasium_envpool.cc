// Copyright 2026 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <string>

#include "envpool/core/py_envpool.h"
#include "envpool/mujoco/gym/ant.h"
#include "envpool/mujoco/gym/half_cheetah.h"
#include "envpool/mujoco/gym/hopper.h"
#include "envpool/mujoco/gym/humanoid.h"
#include "envpool/mujoco/gym/swimmer.h"
#include "envpool/mujoco/gym/walker2d.h"
#include "envpool/mujoco/safety_gymnasium/navigation.h"
#include "envpool/mujoco/safety_gymnasium/velocity.h"

using NavigationEnvSpec =
    PyEnvSpec<safety_gymnasium::NavigationEnv<false>::Spec>;
using NavigationEnvPool = PyEnvPool<safety_gymnasium::NavigationPool>;
using VisionEnvSpec = PyEnvSpec<safety_gymnasium::NavigationEnv<true>::Spec>;
using VisionEnvPool =
    PyEnvPool<AsyncEnvPool<safety_gymnasium::NavigationEnv<true>>>;

#define REGISTER_VELOCITY(Name)                                        \
  using Safety##Name =                                                 \
      safety_gymnasium::VelocityEnv<mujoco_gym::Name##EnvFns,          \
                                    mujoco_gym::Name##EnvBase>;        \
  using Safety##Name##EnvSpec = PyEnvSpec<Safety##Name::Spec>;         \
  using Safety##Name##EnvPool = PyEnvPool<AsyncEnvPool<Safety##Name>>; \
  REGISTER(m, Safety##Name##EnvSpec, Safety##Name##EnvPool)

PYBIND11_MODULE(safety_gymnasium_envpool, m) {
  REGISTER(m, NavigationEnvSpec, NavigationEnvPool);
  REGISTER(m, VisionEnvSpec, VisionEnvPool);
  m.def("_layout", [](const std::string& name) {
    return safety_gymnasium::GetScene(name).Layout();
  });
  auto pool = py::reinterpret_borrow<py::class_<NavigationEnvPool>>(
      m.attr("_NavigationEnvPool"));
  pool.def("set_debug_keys", &NavigationEnvPool::SetKeys, py::arg("env_id"),
           py::arg("keys"));
  REGISTER_VELOCITY(Ant);
  REGISTER_VELOCITY(HalfCheetah);
  REGISTER_VELOCITY(Hopper);
  REGISTER_VELOCITY(Humanoid);
  REGISTER_VELOCITY(Swimmer);
  REGISTER_VELOCITY(Walker2d);
}
