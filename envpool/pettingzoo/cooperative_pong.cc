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

#include "envpool/pettingzoo/cooperative_pong.h"

#include <algorithm>
#include <cmath>

namespace pettingzoo {

void CooperativePong::Reset() {
  ball_.x = size.width / 2 - ball_.width / 2;
  ball_.y = size.height / 2 - ball_.height / 2;
  for (auto& paddle : paddles_) {
    for (auto& part : paddle) {
      part.y = size.height / 2 - part.height / 2;
    }
  }
  // Four equally likely quadrants, excluding near-axis trajectories.
  double angle = rng_.Uniform(10, 65) * CV_PI / 180;
  velocity_ = {speed_ * std::cos(angle) * (rng_.Integer(2) != 0 ? 1 : -1),
               speed_ * std::sin(angle) * (rng_.Integer(2) != 0 ? 1 : -1)};
}

void CooperativePong::Bounce() {
  bool left = ball_.x + ball_.width / 2 < size.width / 2;
  const auto& paddle = paddles_[left ? 0 : 1];
  for (auto it = paddle.rbegin(); it != paddle.rend(); ++it) {
    if ((ball_ & *it).empty()) {
      continue;
    }
    ball_.x = left ? it->br().x : it->x - ball_.width;
    velocity_.x = (left ? 1 : -1) * std::abs(velocity_.x);
    if (velocity_.y > 0 && ball_.y - velocity_.y < it->y) {
      ball_.y = it->y - ball_.height;
      velocity_.y = -velocity_.y;
    } else if (velocity_.y < 0 && ball_.br().y - velocity_.y > it->br().y) {
      ball_.y = it->br().y - 1;
      velocity_.y = -velocity_.y;
    }
    if (random_bounce_) {
      double angle =
          std::atan2(velocity_.y, velocity_.x) + rng_.Uniform(-0.01, 0.01);
      velocity_ = {speed_ * std::cos(angle), speed_ * std::sin(angle)};
    }
    break;
  }
}

void CooperativePong::Step(const int* actions) {
  for (int p = 0; p < players; ++p) {
    int dy =
        actions[p] == 0 ? 0 : (actions[p] == 1 ? -1 : 1) * paddle_speed_[p];
    auto& paddle = paddles_[p];
    if (paddle.front().y + dy >= 0 &&
        paddle.front().br().y + dy <= size.height) {
      for (auto& part : paddle) {
        part.y += dy;
      }
    }
  }
  ball_.x = static_cast<int>(ball_.x + velocity_.x);
  ball_.y = static_cast<int>(ball_.y + velocity_.y);
  if (ball_.y < 0 || ball_.br().y > size.height) {
    ball_.y = std::clamp(ball_.y, 0, size.height - ball_.height);
    velocity_.y = -velocity_.y;
  }
  if (ball_.x < 0 || ball_.br().x > size.width) {
    Finish();
  } else {
    Bounce();
  }
  std::fill(rewards.begin(), rewards.end(), terminated[0] ? penalty_ : reward_);
}

cv::Mat CooperativePong::Draw() const {
  cv::Mat frame(size, CV_8UC3, cv::Scalar());
  for (const auto& paddle : paddles_) {
    for (auto rect : paddle) {
      frame(rect).setTo(cv::Scalar::all(255));
    }
  }
  frame(ball_ & cv::Rect({}, size)).setTo(cv::Scalar::all(255));
  return frame;
}

void CooperativePong::Observe(Obs* out) const {
  auto frame = Draw();
  for (int p = 0; p < players; ++p) {
    out = std::copy_n(frame.data, frame.total() * 3, out);
  }
}

}  // namespace pettingzoo
