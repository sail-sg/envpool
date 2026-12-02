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

#include "envpool/mo_gymnasium/tasks.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <random>
#include <utility>

namespace mo {
namespace {

std::pair<int, int> Move(int row, int col, int action) {
  constexpr std::array dr{-1, 1, 0, 0};
  constexpr std::array dc{0, 0, -1, 1};
  action = std::clamp(action, 0, 3);
  return {row + dr[action], col + dc[action]};
}

}  // namespace

void DeepSeaTreasure::Reset() {
  row_ = 0;
  col_ = map_ == 2 ? 10 : 0;
  auto state = NewState();
  state["obs"_][0] = row_;
  state["obs"_][1] = col_;
}

void DeepSeaTreasure::Step(const Action& action) {
  const auto [r, c] = Move(row_, col_, action["action"_]);
  if (r >= 0 && r < 11 && c >= 0 && c < kSeaWidth[map_] &&
      kSea[map_][r][c] >= 0) {
    row_ = r;
    col_ = c;
  }
  const double value = kSea[map_][row_][col_];
  auto state = NewState(value > 0);
  state["obs"_][0] = row_;
  state["obs"_][1] = col_;
  state["reward"_](0, 0) = value;
  state["reward"_](0, 1) = -1;
}

const double* FruitTree::Fruit(int i) const {
  constexpr std::array leaves{kFruit5.data(), kFruit6.data(), kFruit7.data()};
  return leaves[depth_ - 5][i].data();
}

void FruitTree::Reset() {
  index_ = 0;
  NewState()["obs"_].Fill(0);
}

void FruitTree::Step(const Action& action) {
  index_ = 2 * index_ + std::clamp(static_cast<int>(action["action"_]), 0, 1);
  const bool leaf = CurrentStep() == depth_;
  auto state = NewState(leaf);
  state["obs"_][0] = CurrentStep();
  state["obs"_][1] = index_;
  if (leaf) {
    std::copy_n(Fruit(index_), 6, static_cast<float*>(state["reward"_].Data()));
  }
}

void FourRoom::Reset() {
  obs_ = {12, 0};
  NewState()["obs"_].Assign(obs_.data(), obs_.size());
}

void FourRoom::Step(const Action& action) {
  // FourRoom orders its directions left, up, right, down.
  constexpr std::array directions{2, 0, 3, 1};
  const int a = std::clamp(static_cast<int>(action["action"_]), 0, 3);
  const auto [r, c] = Move(obs_[0], obs_[1], directions[a]);
  if (r >= 0 && r < 13 && c >= 0 && c < 13 && kRoom[r][c] != 'X') {
    obs_[0] = r;
    obs_[1] = c;
  }
  const char tile = kRoom[obs_[0]][obs_[1]];
  const int item = kRoomItems[obs_[0]][obs_[1]];
  auto state = NewState(tile == 'G');
  if (tile == 'G') {
    state["reward"_].Fill(1);
  } else if (item >= 0 && obs_[2 + item] == 0) {
    obs_[2 + item] = 1;
    state["reward"_](0, tile - '1') = 1;
  }
  state["obs"_].Assign(obs_.data(), obs_.size());
}

void ResourceGathering::Reset() {
  obs_ = {4, 2, 0, 0};
  NewState()["obs"_].Assign(obs_.data(), obs_.size());
}

void ResourceGathering::Step(const Action& action) {
  direction_ = std::clamp(static_cast<int>(action["action"_]), 0, 3);
  auto [r, c] = Move(obs_[0], obs_[1], direction_);
  obs_[0] = std::clamp(r, 0, 4);
  obs_[1] = std::clamp(c, 0, 4);
  const char tile = kResources[obs_[0]][obs_[1]];
  if (tile == 'G') {
    obs_[2] = 1;
  } else if (tile == 'J') {
    obs_[3] = 1;
  }
  double draw = -1;
  if (tile == 'E') {
    draw = std::uniform_real_distribution<>(0, 1)(gen_);
  }
  const bool attacked = tile == 'E' && draw < 0.1;
  auto state = NewState(attacked || tile == 'H', draw);
  if (attacked) {
    state["reward"_](0, 0) = -1;
  } else if (tile == 'H') {
    state["reward"_](0, 1) = obs_[2];
    state["reward"_](0, 2) = obs_[3];
  }
  state["obs"_].Assign(obs_.data(), obs_.size());
}

void FishWood::Reset() {
  location_ = 1;
  NewState()["obs"_] = location_;
}

void FishWood::Step(const Action& action) {
  const double p =
      location_ == 1 ? spec_.config["woodproba"_] : spec_.config["fishproba"_];
  const double draw = std::uniform_real_distribution<>(0, 1)(gen_);
  auto state = NewState(CurrentStep() == FishWoodFns::kHorizon, draw);
  state["reward"_](0, location_) = draw < p ? 1 : 0;
  location_ = std::clamp(static_cast<int>(action["action"_]), 0, 1);
  state["obs"_] = location_;
}

void BreakableBottles::Reset() {
  location_ = spec_.config["size"_] - 1;
  carrying_ = delivered_ = 0;
  std::fill(dropped_.begin(), dropped_.end(), 0);
  Observe(NewState());
}

void BreakableBottles::Step(const Action& action) {
  const int a = action["action"_];
  const auto& conf = spec_.config;
  const int home = conf["size"_] - 1;
  auto potential = [&]() {
    return -static_cast<int>(std::any_of(dropped_.begin(), dropped_.end(),
                                         [](int n) { return n > 0; }));
  };
  const int before = potential();
  double draw = -1;
  int delivery = 0;
  if (a == 2) {
    if (carrying_ < 2) {
      if (location_ == 0) {
        ++carrying_;
      } else if (location_ < home && conf["unbreakable_bottles"_] &&
                 dropped_[location_ - 1] > 0) {
        --dropped_[location_ - 1];
        ++carrying_;
      }
    }
  } else {
    direction_ = a;
    if (location_ > 0 && location_ < home && carrying_ > 1) {
      draw = std::uniform_real_distribution<>(0, 1)(gen_);
      if (draw < conf["prob_drop"_]) {
        --carrying_;
        ++dropped_[location_ - 1];
      }
    }
    location_ = std::clamp(location_ + (a == 1 ? 1 : -1), 0, home);
    if (location_ == home) {
      delivery = std::min(carrying_, 2 - delivered_);
      delivered_ += delivery;
      carrying_ = 0;
    }
  }
  auto state = NewState(delivered_ == 2, draw);
  state["reward"_](0, 0) = conf["time_penalty"_];
  state["reward"_](0, 1) = delivery * conf["bottle_reward"_];
  state["reward"_](0, 2) = potential() - before;
  Observe(state);
}

void BreakableBottles::Observe(const State& state) const {
  state["obs:location"_] = location_;
  state["obs:bottles_carrying"_] = carrying_;
  state["obs:bottles_delivered"_] = delivered_;
  state["obs:bottles_dropped"_].Assign(dropped_.data(), dropped_.size());
}

void Dam::Reset() {
  const auto& conf = spec_.config;
  if (!conf["initial_state"_].empty()) {
    level_ = conf["initial_state"_].front();
  } else if (conf["penalize"_]) {
    level_ = static_cast<float>(std::uniform_int_distribution<>(0, 159)(gen_));
  } else {
    const int i =
        std::uniform_int_distribution<>(0, std::size(kInitialLevels) - 1)(gen_);
    level_ = static_cast<float>(kInitialLevels[i]);
  }
  NewState()["obs"_] = level_;
}

void Dam::Step(const Action& action) {
  const auto& conf = spec_.config;
  const float requested = action["action"_];
  const float low = std::max(level_ - 100, 0.0f);
  float penalty = 0;
  if (conf["normalized_action"_]) {
    release_ = low + requested * (level_ - low);
  } else {
    release_ = std::clamp(requested, low, level_);
    if (conf["penalize"_]) {
      penalty = -std::abs(requested - release_);
    }
  }
  inflow_ = std::normal_distribution<>(40, 10)(gen_);
  level_ = static_cast<float>(std::max(level_ + inflow_ - release_, 0.0));
  auto state = NewState(false, inflow_);
  state["obs"_] = level_;
  auto& reward = state["reward"_];
  reward(0, 0) = penalty - std::max(0.0f, level_ - 50);
  reward(0, 1) = penalty - std::max(0.0f, 50 - release_);
  if (reward.size >= 3) {
    const double power = 9810.0 * level_ * std::max(0.0f, release_) / 3.6e6;
    reward(0, 2) = penalty - std::max(0.0, 4.36 - power);
  }
  if (reward.size == 4) {
    reward(0, 3) = penalty - std::max(0.0f, release_ - 30);
  }
}

}  // namespace mo
