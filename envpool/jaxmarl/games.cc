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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "envpool/jaxmarl/match.h"
#include "opencv2/imgproc.hpp"

namespace jaxmarl {
namespace {

struct SwitchFns {
  static auto DefaultConfig() {
    return MakeDict("num_agents"_.Bind(3), "initial_bulb_state"_.Bind(false),
                    "reward_all_die"_.Bind(-1.0f),
                    "reward_all_live"_.Bind(1.0f));
  }
  template <class C>
  static int Configure(C& c) {
    int n = c["num_agents"_];
    if (n < 3 || n > std::numeric_limits<int>::max() / 4) {
      throw std::invalid_argument(
          "Switch Riddle requires at least three agents");
    }
    c["max_episode_steps"_] = std::min(c["max_episode_steps"_], 4 * n - 6);
    return n;
  }
  template <class C>
  static auto StateSpec(const C& c) {
    return ConcatDict(
        PlayerInfo(c),
        MakeDict("obs"_.Bind(MarkDiscrete(Spec<int>({-1, 2}, {0, 1})))));
  }
  template <class C>
  static auto ActionSpec(const C&) {
    return MakeDict("players.action"_.Bind(Spec<int>({-1}, {0, 2})));
  }
};

class Switch : public Match<SwitchFns> {
 public:
  using Match::Match;
  void Reset() override {
    visited_.assign(kPlayers, false);
    on_ = spec_.config["initial_bulb_state"_];
    Visit(false);
  }
  void Step(const Action& action) override {
    visited_[occupant_] = true;
    int a = action["players.action"_][occupant_];
    if (a == 1) {
      on_ = !on_;
    }
    Visit(a == 2);
  }

 private:
  bool on_ = false;
  int occupant_ = 0;
  std::vector<bool> visited_;
  void Visit(bool tell) {
    auto state = Transition(tell);
    occupant_ = rng_.Integer(kPlayers);
    state["obs"_].Zero();
    state["obs"_](occupant_, 0) = 1;
    state["obs"_](occupant_, 1) = on_;
    float reward = 0;
    if (tell) {
      bool all = std::all_of(visited_.begin(), visited_.end(),
                             [](bool seen) { return seen; });
      reward = all ? spec_.config["reward_all_live"_]
                   : spec_.config["reward_all_die"_];
    }
    state["reward"_].Fill(reward);
  }
};

struct CoinFns {
  static auto DefaultConfig() {
    return MakeDict("num_inner_steps"_.Bind(10), "num_outer_steps"_.Bind(10),
                    "cnn"_.Bind(false), "egocentric"_.Bind(false),
                    "shared_rewards"_.Bind(false),
                    "payoff_matrix"_.Bind(std::vector<std::vector<float>>{
                        {1, 1, -2}, {1, 1, -2}}));
  }
  template <class C>
  static int Configure(C& c) {
    auto& payoff = c["payoff_matrix"_];
    if (payoff.size() != 2 || payoff[0].size() != 3 || payoff[1].size() != 3) {
      throw std::invalid_argument("Coin Game requires a 2 by 3 payoff matrix");
    }
    LimitRounds(c);
    return 2;
  }
  template <class C>
  static auto StateSpec(const C& c) {
    std::vector<int> shape =
        c["cnn"_] ? std::vector<int>{-1, 3, 3, 4} : std::vector<int>{-1, 36};
    return ConcatDict(PlayerInfo(c),
                      MakeDict("info:inner_episode_done"_.Bind(Spec<bool>({})),
                               "obs"_.Bind(Spec<std::int8_t>(shape, {0, 1}))));
  }
  template <class C>
  static auto ActionSpec(const C&) {
    return MakeDict("players.action"_.Bind(Spec<int>({-1}, {0, 4})));
  }
};

class Coins : public Match<CoinFns>, public RenderableEnv {
 public:
  using Match::Match;
  void Reset() override {
    for (int& cell : cells_) {
      cell = rng_.Integer(9);
    }
    Write({0, 0}, CurrentStep() > 0);
  }
  void Step(const Action& action) override {
    const auto& c = spec_.config;
    if (CurrentStep() % c["num_inner_steps"_] == 0) {
      // An inner boundary returns the next board and zero reward.
      Reset();
      return;
    }
    std::array<float, 2> rewards{};
    for (int p = 0; p < 2; ++p) {
      int a = action["players.action"_][p];
      constexpr std::array dx{0, 0, 1, -1, 0};
      constexpr std::array dy{1, -1, 0, 0, 0};
      cells_[p] = Offset(cells_[p], dx[a], dy[a]);
    }
    for (int coin = 0; coin < 2; ++coin) {
      bool taken = false;
      for (int p = 0; p < 2; ++p) {
        if (cells_[p] == cells_[2 + coin]) {
          taken = true;
          rewards[p] += c["payoff_matrix"_][p][coin];
          if (p != coin) {
            rewards[coin] += c["payoff_matrix"_][coin][2];
          }
        }
      }
      if (taken) {
        cells_[2 + coin] = rng_.Integer(9);
      }
    }
    if (c["shared_rewards"_]) {
      rewards.fill(rewards[0] + rewards[1]);
    }
    Write(rewards, false);
  }
  std::pair<int, int> RenderSize(int w, int h) const override {
    return {w > 0 ? w : 360, h > 0 ? h : 360};
  }
  void Render(int w, int h, int, unsigned char* rgb) override {
    cv::Mat image(h, w, CV_8UC3, rgb);
    image.setTo(cv::Scalar::all(255));
    for (int i = 1; i < 3; ++i) {
      cv::line(image, {w * i / 3, 0}, {w * i / 3, h}, cv::Scalar::all(180));
      cv::line(image, {0, h * i / 3}, {w, h * i / 3}, cv::Scalar::all(180));
    }
    constexpr std::array labels = {"R", "B", "Rc", "Bc"};
    for (int i = 0; i < 4; ++i) {
      int cell = cells_[i];
      // Use separate corners so coinciding players and coins remain visible.
      int column = cell / 3;
      int row = i / 2;
      cv::Point at((column + 0.11 + 0.45 * (i % 2)) * w / 3,
                   (2 - cell % 3 + 0.42 + 0.38 * row) * h / 3);
      cv::putText(
          image, labels[i], at, cv::FONT_HERSHEY_SIMPLEX, std::min(w, h) / 380.,
          ((i % 2) != 0) ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 0, 0),
          std::max(1, std::min(w, h) / 180), cv::LINE_AA);
    }
  }

 private:
  std::array<int, 4> cells_{};

  static int Offset(int cell, int dx, int dy) {
    return 3 * ((cell / 3 + dx + 3) % 3) + (cell % 3 + dy + 3) % 3;
  }
  void Write(std::array<float, 2> rewards, bool boundary) {
    auto state = Transition(false);
    state["info:inner_episode_done"_] = boundary;
    state["obs"_].Zero();
    for (int p = 0; p < 2; ++p) {
      auto* obs = static_cast<std::int8_t*>(state["obs"_][p].Data());
      for (int j = 0; j < 4; ++j) {
        int cell = cells_[j ^ p];
        if (spec_.config["egocentric"_]) {
          cell = Offset(cell, 1 - cells_[p] / 3, 1 - cells_[p] % 3);
        }
        obs[4 * cell + j] = 1;
      }
      state["reward"_][p] = rewards[p];
    }
  }
};

}  // namespace

void RegisterGames(py::module_& m) {
  REGISTER_MATCH(Switch, Switch)
  REGISTER_MATCH(Coins, Coins)
}

}  // namespace jaxmarl
