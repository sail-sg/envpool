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

#ifndef ENVPOOL_PETTINGZOO_PURSUIT_H_
#define ENVPOOL_PETTINGZOO_PURSUIT_H_

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "envpool/pettingzoo/game.h"
#include "envpool/utils/random.h"

namespace pettingzoo {

class Pursuit : public Game {
 public:
  using Obs = float;
  using BoxSize = std::optional<std::pair<int, int>>;
  static constexpr bool kSnapshot = true;
  bool OnTimeLimit() override {
    std::fill(terminated.begin(), terminated.end(), false);
    return true;
  }

  static auto DefaultConfig() {
    return MakeDict(
        "x_size"_.Bind(16), "y_size"_.Bind(16), "shared_reward"_.Bind(true),
        "n_evaders"_.Bind(30), "n_pursuers"_.Bind(8), "obs_range"_.Bind(7),
        "n_catch"_.Bind(2), "freeze_evaders"_.Bind(false),
        "tag_reward"_.Bind(0.01), "catch_reward"_.Bind(5.0),
        "urgency_reward"_.Bind(-0.1), "surround"_.Bind(true),
        "constraint_window"_.Bind(1.0), "center_box_size"_.Bind(BoxSize{}));
  }

  template <class C>
  static int Configure(const C& c) {
    int n = c["n_pursuers"_];
    int m = c["n_evaders"_];
    int w = c["x_size"_];
    int h = c["y_size"_];
    double ratio = c["constraint_window"_];
    if (w < 2 || h < 2 || m <= 0 || n <= 0 || c["obs_range"_] < 1 ||
        c["n_catch"_] < 1 || ratio <= 0 || ratio > 1) {
      throw std::invalid_argument("Invalid Pursuit configuration");
    }
    const auto& size = c["center_box_size"_];
    if (size && (size->first < 0 || size->first > w || size->second < 0 ||
                 size->second > h)) {
      throw std::invalid_argument("Invalid Pursuit center_box_size");
    }
    auto building = Building(w, h, size);
    int x = static_cast<int>(w * ratio);
    int y = static_cast<int>(h * ratio);
    int free =
        x * y - std::min(x, building.width) * std::min(y, building.height);
    if ((free + 1) / 2 < std::max(n, m)) {
      throw std::invalid_argument(
          "Insufficient space for non-adjacent Pursuit starts");
    }
    return n;
  }

  template <class C>
  static int SnapshotSize(const C& c) {
    return 2 * c["n_pursuers"_] + 3 * c["n_evaders"_];
  }
  template <class C>
  static int Actions(const C&) {
    return 5;
  }
  template <class C>
  static auto Observation(const C& c) {
    int side = c["obs_range"_];
    float high = std::max(c["n_evaders"_], c["n_pursuers"_]);
    return Spec<Obs>({-1, side, side, 3}, {0, high});
  }

  template <class C>
  Pursuit(const C& c, int seed)
      : Game(c["n_pursuers"_], {30 * c["x_size"_], 30 * c["y_size"_]}),
        rng_(seed),
        bounds_(0, 0, c["x_size"_], c["y_size"_]),
        building_(
            Building(bounds_.width, bounds_.height, c["center_box_size"_])),
        count_(c["n_evaders"_]),
        side_(c["obs_range"_]),
        needed_(c["n_catch"_]),
        freeze_(c["freeze_evaders"_]),
        share_(c["shared_reward"_]),
        surround_(c["surround"_]),
        squares_(c["task"_] != "sisl/pursuit-v5"),
        window_(c["constraint_window"_]),
        tag_(c["tag_reward"_]),
        capture_(c["catch_reward"_]),
        urgency_(c["urgency_reward"_]),
        cells_(bounds_.area()) {}

  void Reset();
  void Step(const int* actions);
  void Observe(Obs* out) const;
  void Snapshot(double* out) const;
  cv::Mat Draw() const;

 private:
  static cv::Rect Building(int w, int h, const BoxSize& box);
  int Index(cv::Point p) const { return p.y * bounds_.width + p.x; }
  bool Open(cv::Point p) const {
    return bounds_.contains(p) && !building_.contains(p);
  }
  void Place(std::vector<cv::Point>& team, int n, int layer, cv::Rect window);
  void Move(cv::Point& p, int action, int layer);
  int Neighbors(cv::Point p) const;
  bool Caught(cv::Point p) const;

  envpool::Random rng_;
  cv::Rect bounds_, building_;
  int count_, side_, needed_;
  bool freeze_, share_, surround_, squares_;
  double window_, tag_, capture_, urgency_;
  std::vector<cv::Vec2i> cells_;
  std::vector<cv::Point> pursuers_, evaders_;
#ifdef ENVPOOL_TEST
  std::vector<int> moves_;
#endif
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_PURSUIT_H_
