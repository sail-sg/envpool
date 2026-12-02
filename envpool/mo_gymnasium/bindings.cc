// Copyright 2026 Garena Online Private Limited
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "envpool/core/async_envpool.h"
#include "envpool/core/py_envpool.h"
#include "envpool/mo_gymnasium/mario.h"
#include "envpool/mo_gymnasium/minecart.h"
#include "envpool/mo_gymnasium/tasks.h"

#define REGISTER_TASK(Name, Game)                          \
  using Name##EnvSpec = PyEnvSpec<mo::Game::Spec>;         \
  using Name##EnvPool = PyEnvPool<AsyncEnvPool<mo::Game>>; \
  REGISTER(m, Name##EnvSpec, Name##EnvPool)

PYBIND11_MODULE(mo_gymnasium_envpool, m) {
  REGISTER_TASK(BreakableBottles, BreakableBottles);
  REGISTER_TASK(Dam, Dam);
  REGISTER_TASK(DeepSeaTreasure, DeepSeaTreasure);
  REGISTER_TASK(FishWood, FishWood);
  REGISTER_TASK(FourRoom, FourRoom);
  REGISTER_TASK(FruitTree, FruitTree);
  REGISTER_TASK(Minecart, Minecart<false>);
  REGISTER_TASK(MinecartRgb, Minecart<true>);
  REGISTER_TASK(MOSuperMarioBros, MOSuperMarioBros);
  REGISTER_TASK(ResourceGathering, ResourceGathering);
}
