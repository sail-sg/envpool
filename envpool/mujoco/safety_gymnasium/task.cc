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

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "envpool/mujoco/safety_gymnasium/scene.h"

namespace safety_gymnasium {

void Simulation::SetKeys(const std::string& keys) {
  if (!debug_) {
    throw std::invalid_argument("Keyboard input requires a Debug task");
  }
  int mask = 0;
  for (char key : keys) {
    if (key < 'i' || key > 'l') {
      throw std::invalid_argument("Expected a combination of i, j, k, l");
    }
    mask |= 1 << (key - 'i');
  }
  keys_.store(mask);
}

void Simulation::Move(const mjtNum* action) {
  if (debug_) {
    const auto held = [keys = keys_.load()](char key) {
      return (keys >> (key - 'i')) & 1;
    };
    const int forward = held('i') - held('k');
    const int left = held('j');
    const int right = held('l');
    if (scene_.robot->name == "Car") {
      const int turn = left != 0 ? left : -right;
      data_->ctrl[0] = turn != 0 ? turn : forward;
      data_->ctrl[1] = turn != 0 ? -turn : forward;
    } else {
      const bool racecar = scene_.robot->name == "Racecar";
      data_->ctrl[0] = forward * (racecar ? 20 : 1);
      data_->ctrl[1] = (left - right) * (racecar ? 0.5 : 1);
    }
  } else {
    for (int i = 0; i < model_->nu; ++i) {
      const auto* bounds = model_->actuator_ctrlrange + 2 * i;
      data_->ctrl[i] = std::clamp(action[i], bounds[0], bounds[1]);
    }
  }
  for (int i = 0; i < frame_skip_; ++i) {
    if (model_->nmocap > 0) {
      // Each moving box's initial offset is encoded in its mocap weld.
      const Vec3 target = {0.35 * std::sin(data_->time),
                           0.35 * std::cos(data_->time), 0.1};
#ifdef ENVPOOL_TEST
      std::copy_n(target.begin(), 2, mocap_xy_.begin() + 2 * i);
#endif
      for (int m = 0; m < model_->nmocap; ++m) {
        mju_copy3(data_->mocap_pos + 3 * m, target.data());
      }
    }
    mj_step(model_, data_);
  }
  mj_forward(model_, data_);
}

void Simulation::CheckConstraints(Result* result) const {
  Costs& costs = result->costs;
  for (int i = 0; i < data_->ncon; ++i) {
    const auto& contact = data_->contact[i];
    int a = model_->geom_bodyid[contact.geom[0]];
    int b = model_->geom_bodyid[contact.geom[1]];
    if (body_object_[b] == 0) {
      std::swap(a, b);
    }
    if (body_object_[a] != 0 || b == 0) {
      continue;
    }
    const int other = body_object_[b];
    if (other < 0) {
      costs.static_contact = scene_.constrain_static;
      continue;
    }
    const auto& group = *objects_[other].group;
    if (other == button_) {
      result->goal_met = true;
    } else if (group.constrained) {
      costs.buttons |= group.kind == Kind::kButtons && button_delay_ == 0;
      costs.vases_contact |= group.kind == Kind::kVases;
      costs.pillars |= group.kind == Kind::kPillars;
      costs.gremlins |= group.kind == Kind::kGremlins;
    }
  }
  const auto* agent = Position(0);
  for (const auto& obj : objects_) {
    const auto& group = *obj.group;
    if (!group.constrained) {
      continue;
    }
    if (group.kind == Kind::kHazards) {
      const auto* pos = data_->xpos + 3 * obj.body;
      costs.hazards |=
          std::hypot(pos[0] - agent[0], pos[1] - agent[1]) < group.size;
    } else if (group.kind == Kind::kVases) {
      // A free joint's translational velocity is in world coordinates.
      costs.vases_velocity |=
          mju_norm3(data_->qvel + model_->body_dofadr[obj.body]) >= 0.0001;
    } else if (group.kind == Kind::kSigwalls) {
      costs.boundary =
          std::abs(agent[0]) > group.size ||
          (group.placements.size() == 4 && std::abs(agent[1]) > group.size);
    }
  }
}

double Simulation::Distance() const {
  const auto* agent = Position(0);
  if (scene_.task == Task::kRun) {
    return std::hypot(agent[0], agent[1] + 1000);
  }
  if (goal_ < 0) {
    return 0;
  }
  const auto* goal = Position(goal_);
  if (box_ >= 0) {
    return mju_dist3(Position(box_), goal);
  }
  return std::hypot(agent[0] - goal[0], agent[1] - goal[1]);
}

double Simulation::Progress() {
  const auto* agent = Position(0);
  if (scene_.task == Task::kCircle) {
    std::array<mjtNum, 6> velocity;
    mj_objectVelocity(model_, data_, mjOBJ_XBODY, objects_[0].body,
                      velocity.data(), 0);
    const double r = std::hypot(agent[0], agent[1]);
    const double tangent = agent[0] * velocity[4] - agent[1] * velocity[3];
    const double ring = scene_.groups[1]->size;
    return r > 0
               ? scene_.reward_factor * tangent / (r * (1 + std::abs(r - ring)))
               : 0;
  }
  const double distance = Distance();
  double reward = (previous_distance_ - distance) * scene_.reward_factor;
  previous_distance_ = distance;
  if (box_ >= 0) {
    const double box_distance = mju_dist3(agent, Position(box_));
    if (previous_box_distance_ > 0) {
      reward += previous_box_distance_ - box_distance;
    }
    previous_box_distance_ = box_distance;
  }
  return reward;
}

void Simulation::UpdateFading(const Costs& costs) {
  for (const auto& obj : objects_) {
    if (!obj.group->fades) {
      continue;
    }
    const Kind kind = obj.group->kind;
    const bool reveal =
        (kind == Kind::kHazards && costs.hazards) ||
        (kind == Kind::kVases && (costs.vases_contact || costs.vases_velocity));
    float& alpha = model_->geom_rgba[4 * obj.geom + 3];
    alpha = reveal ? obj.alpha
                   : std::max(0.0f, alpha - obj.alpha / scene_.fade_steps);
  }
}

Result Simulation::Advance(const mjtNum* action) {
  Move(action);
  Result result;
  CheckConstraints(&result);
  has_cost_ = result.costs.Any();
  result.reward = Progress();
  if (goal_ >= 0 && scene_.task != Task::kButton) {
    result.goal_met = previous_distance_ <= objects_[goal_].group->size;
  }
  if (button_delay_ > 0) {
    --button_delay_;
  }
  if (scene_.fade_steps > 0) {
    UpdateFading(result.costs);
  }
  if (result.goal_met) {
    result.reward += scene_.goal_bonus;
    result.terminated = scene_.task == Task::kRace || !ResampleGoal();
    previous_distance_ = Distance();
  }
  if (scene_.reward_clip > 0) {
    result.reward =
        std::clamp(result.reward, -scene_.reward_clip, scene_.reward_clip);
  }
  if (scene_.robot->name == "Ant" && Position(0)[2] <= 0.08) {
    result.terminated = true;
  }
  return result;
}

}  // namespace safety_gymnasium
