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

#ifndef ENVPOOL_PETTINGZOO_COOPERATIVE_PONG_H_
#define ENVPOOL_PETTINGZOO_COOPERATIVE_PONG_H_

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "envpool/pettingzoo/game.h"
#include "envpool/utils/random.h"

namespace pettingzoo {

class CooperativePong : public Game {
 public:
  using Obs = std::uint8_t;
  static constexpr bool kSnapshot = true;
  // Missing the ball does not count as a completed cycle.
  bool OnTimeLimit() override { return !terminated[0]; }

  static auto DefaultConfig() {
    return MakeDict("ball_speed"_.Bind(9.0), "left_paddle_speed"_.Bind(12.0),
                    "right_paddle_speed"_.Bind(12.0), "cake_paddle"_.Bind(true),
                    "bounce_randomness"_.Bind(false), "max_reward"_.Bind(100.0),
                    "off_screen_penalty"_.Bind(-10.0), "render_ratio"_.Bind(2));
  }
  template <class C>
  static int Configure(const C& c) {
    if (c["render_ratio"_] < 1 || c["render_ratio"_] > 20 ||
        c["max_episode_steps"_] < 1) {
      throw std::invalid_argument(
          "Invalid Cooperative Pong dimensions or cycle count");
    }
    return 2;
  }
  template <class C>
  static int Actions(const C&) {
    return 3;
  }
  template <class C>
  static int SnapshotSize(const C&) {
    return 2;
  }
  template <class C>
  static auto Observation(const C& c) {
    int ratio = c["render_ratio"_];
    return Spec<Obs>({-1, 560 / ratio, 960 / ratio, 3}, {0, 255});
  }

  template <class C>
  CooperativePong(const C& c, int seed)
      : Game(2, {960 / c["render_ratio"_], 560 / c["render_ratio"_]}),
        rng_(seed),
        speed_(c["ball_speed"_]),
        paddle_speed_{static_cast<int>(c["left_paddle_speed"_]),
                      static_cast<int>(c["right_paddle_speed"_])},
        random_bounce_(c["bounce_randomness"_]),
        reward_(c["max_reward"_] / c["max_episode_steps"_]),
        penalty_(c["off_screen_penalty"_]) {
    int scale = c["render_ratio"_];
    ball_ = {0, 0, 20 / scale, 20 / scale};
    paddles_[0].emplace_back(0, 0, 20 / scale, 80 / scale);
    auto& right = paddles_[1];
    if (c["cake_paddle"_]) {
      int w = 30 / scale;
      int h = 120 / scale;
      for (int height : {h, 2 * h / 3, h / 3, h / 12}) {
        right.emplace_back(
            size.width - (static_cast<int>(right.size()) + 1) * w, 0, w,
            height);
      }
    } else {
      right.emplace_back(size.width - 20 / scale, 0, 20 / scale, 100 / scale);
    }
  }

  void Reset();
  void Step(const int* actions);
  cv::Mat Draw() const;
  void Observe(Obs* out) const;
  void Snapshot(double* out) const {
    out[0] = velocity_.x;
    out[1] = velocity_.y;
  }

 private:
  void Bounce();
  envpool::Random rng_;
  double speed_;
  std::array<int, 2> paddle_speed_;
  bool random_bounce_;
  float reward_, penalty_;
  std::array<std::vector<cv::Rect>, 2> paddles_;
  cv::Rect ball_;
  cv::Point2d velocity_;
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_COOPERATIVE_PONG_H_
