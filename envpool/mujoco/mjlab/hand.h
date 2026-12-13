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

#ifndef ENVPOOL_MUJOCO_MJLAB_HAND_H_
#define ENVPOOL_MUJOCO_MJLAB_HAND_H_

#include <string>
#include <vector>

#include "envpool/mujoco/mjlab/simulation.h"

namespace mjlab {

// Both WUJI tasks drive the same kind of position actuators. The sampled
// model belongs to one world, just like its training progress and RNG.
class Hand : public Task {
 public:
  explicit Hand(Simulation* sim);
  bool Event(const std::string& fn, const Json& p) override;

 protected:
  float Ramp(const Json& params, const char* full) const;
  bool InvalidPhysics() const;
  Vec3 ObjectVelocity() const;
  const Entity& robot_;
  const Entity& object_;
  const Json& action_cfg_;
  const Json& command_cfg_;
  std::vector<float> processed_;
};

}  // namespace mjlab

#endif  // ENVPOOL_MUJOCO_MJLAB_HAND_H_
