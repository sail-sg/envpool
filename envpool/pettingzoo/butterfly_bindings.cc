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

#include "envpool/pettingzoo/bindings.h"
#include "envpool/pettingzoo/cooperative_pong.h"
#include "envpool/pettingzoo/knights_archers_zombies.h"
#include "envpool/pettingzoo/pistonball.h"

void pettingzoo::RegisterButterfly(pybind11::module_& m) {
  REGISTER_GAME(CooperativePong, pettingzoo::CooperativePong)
  REGISTER_GAME(Pistonball, pettingzoo::Pistonball<true>)
  REGISTER_GAME(DiscretePistonball, pettingzoo::Pistonball<false>)
  REGISTER_GAME(KnightsArchersZombies, pettingzoo::KnightsArchersZombies<false>)
  REGISTER_GAME(ImageKnightsArchersZombies,
                pettingzoo::KnightsArchersZombies<true>)
}
