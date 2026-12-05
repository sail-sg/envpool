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

#include "envpool/pettingzoo/pettingzoo.h"

#include "envpool/pettingzoo/atari.h"
#include "envpool/pettingzoo/bindings.h"
#include "envpool/pettingzoo/multiwalker.h"
#include "envpool/pettingzoo/pursuit.h"

PYBIND11_MODULE(pettingzoo_envpool, m) {
  ale::Logger::setMode(ale::Logger::Error);
  REGISTER_GAME(Atari, pettingzoo::Atari)
  pettingzoo::RegisterClassic(m);
  pettingzoo::RegisterButterfly(m);
  REGISTER_GAME(Pursuit, pettingzoo::Pursuit)
  REGISTER_GAME(Multiwalker, pettingzoo::Multiwalker)
}
