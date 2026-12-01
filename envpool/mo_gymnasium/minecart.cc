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

#include "envpool/mo_gymnasium/minecart.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <utility>

namespace mo {

Cart::Cart(int skip, bool incremental, bool deterministic, std::mt19937& gen)
    : Canvas(480, 480),
      skip_(skip),
      incremental_(incremental),
      deterministic_(deterministic) {
  for (auto& angle : rotations_) {
    angle = std::uniform_int_distribution<>(0, 359)(gen);
  }
#ifdef ENVPOOL_TEST
  noise_.resize(static_cast<std::size_t>(skip) * 2);
#endif
}

void Cart::ResetCart() {
  departed_ = false;
  x_ = y_ = speed_ = 0;
  angle_ = 45;
  ore_.fill(0);
#ifdef ENVPOOL_TEST
  std::fill(noise_.begin(), noise_.end(), 0);
#endif
}

void Cart::Move() {
  if (speed_ < 0.001) {
    return;
  }
  const double theta = angle_ * M_PI / 180;
  const double vx = speed_ * std::cos(theta);
  const double vy = speed_ * std::sin(theta);
  // Slide along a wall, turning toward the direction of travel.
  if (y_ > 0 && y_ < 1 && std::abs(vy) > 0.001) {
    if (x_ == 1 && vx > 0) {
      angle_ += std::copysign(10.0, vy);
    } else if (x_ == 0 && vx < 0) {
      angle_ -= std::copysign(10.0, vy);
    }
  }
  if (x_ > 0 && x_ < 1 && std::abs(vx) > 0.001) {
    if (y_ == 1 && vy > 0) {
      angle_ -= std::copysign(10.0, vx);
    } else if (y_ == 0 && vy < 0) {
      angle_ += std::copysign(10.0, vx);
    }
  }
  const double x = std::clamp(x_ + vx, 0.0, 1.0);
  const double y = std::clamp(y_ + vy, 0.0, 1.0);
  speed_ = std::hypot(x - x_, y - y_);
  x_ = x;
  y_ = y;
}

void Cart::Mine(std::mt19937& gen, int substep) {
  if (speed_ >= 0.001) {
    return;
  }
  // The five fixed mining regions do not overlap.
  for (const auto& mine : kMines) {
    if (std::hypot(x_ - mine[0], y_ - mine[1]) > 0.14) {
      continue;
    }
    std::normal_distribution<> normal;
    std::array<double, 2> mined;
    for (int i = 0; i < 2; ++i) {
      const double z = deterministic_ ? 0 : normal(gen);
#ifdef ENVPOOL_TEST
      noise_[2 * substep + i] = z;
#endif
      mined[i] = std::max(0.0, mine[2 + 2 * i] + mine[3 + 2 * i] * z);
    }
    const double free = std::max(0.0, kCapacity - ore_[0] - ore_[1]);
    const double total = mined[0] + mined[1];
    const double scale = total > free ? free / total : 1;
    for (int i = 0; i < 2; ++i) {
      ore_[i] += scale * mined[i];
    }
    return;
  }
}

std::pair<bool, std::array<float, 3>> Cart::Advance(int a, std::mt19937& gen) {
  double fuel = -0.005;
  if (a == 0) {
    fuel -= 0.05;
  } else if (a == 3) {
    fuel -= 0.025;
  }
  std::array<float, 3> reward{0, 0, static_cast<float>(skip_ * fuel)};
  bool terminal = false;
#ifdef ENVPOOL_TEST
  std::fill(noise_.begin(), noise_.end(), 0);
#endif
  const int block = incremental_ ? 1 : skip_;
  for (int i = 0; i < skip_; i += block) {
    if (a == 0) {
      for (int j = 0; j < block; ++j) {
        Mine(gen, i + j);
      }
    } else if (a == 1 || a == 2) {
      angle_ = std::fmod(angle_ + (a == 1 ? -10.0 : 10.0) * block, 360);
      if (angle_ < 0) {
        angle_ += 360;
      }
    } else if (a == 3) {
      speed_ = std::min(1.0, speed_ + 0.0075 * block);
    } else if (a == 4) {
      speed_ = 0;
    }
    // Upstream applies the last control before testing for a completed sale.
    if (terminal) {
      break;
    }
    for (int j = 0; j < block; ++j) {
      Move();
    }
    if (std::hypot(x_, y_) >= 0.15) {
      departed_ = true;
    } else if (departed_) {
      terminal = true;
      reward[0] = static_cast<float>(ore_[0]);
      reward[1] = static_cast<float>(ore_[1]);
      ore_.fill(0);
    }
  }
  return {terminal, reward};
}

void Cart::Observe(const TArray<float>& obs) const {
  obs[0] = x_;
  obs[1] = y_;
  obs[2] = speed_;
  obs[3] = std::sin(angle_ * M_PI / 180);
  obs[4] = std::cos(angle_ * M_PI / 180);
  obs[5] = ore_[0] / kCapacity;
  obs[6] = ore_[1] / kCapacity;
}

}  // namespace mo
