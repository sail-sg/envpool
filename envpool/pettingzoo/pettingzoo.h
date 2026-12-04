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

#ifndef ENVPOOL_PETTINGZOO_PETTINGZOO_H_
#define ENVPOOL_PETTINGZOO_PETTINGZOO_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/pettingzoo/game.h"
#include "opencv2/imgproc.hpp"

namespace pettingzoo {

template <class G>
struct EnvFns {
  static auto DefaultConfig() {
    return ConcatDict(MakeDict("task"_.Bind(std::string())),
                      G::DefaultConfig());
  }

  template <class Config>
  static auto Players(const Config& c) {
    auto common = MakeDict("obs"_.Bind(G::Observation(c)), TerminationSpec(c),
                           "info:players.id"_.Bind(Spec<int>({-1})),
                           "info:players.terminated"_.Bind(Spec<bool>({-1})),
                           "info:players.truncated"_.Bind(Spec<bool>({-1})));
    if constexpr (G::kTurnBased) {
      return ConcatDict(
          common, MakeDict("info:current_player"_.Bind(Spec<int>({})),
                           "info:players.action_mask"_.Bind(Spec<std::int8_t>(
                               {-1, G::Actions(c)}, {0, 1}))));
    } else {
      return common;
    }
  }

  template <class Config>
  static auto StateSpec(const Config& c) {
#ifdef ENVPOOL_TEST
    if constexpr (G::kSnapshot) {
      return ConcatDict(
          Players(c),
          MakeDict("info:snapshot"_.Bind(Spec<double>({G::SnapshotSize(c)}))));
    } else {
      return Players(c);
    }
#else
    return Players(c);
#endif
  }

  template <class Config>
  static auto ActionSpec(const Config& c) {
    int n = G::Actions(c);
    if constexpr (G::kTurnBased) {
      return MakeDict("action"_.Bind(Spec<int>({}, {0, n - 1})));
    } else if constexpr (G::kContinuous) {
      return MakeDict("players.action"_.Bind(Spec<float>({-1, n}, {-1, 1})));
    } else {
      return MakeDict("players.action"_.Bind(Spec<int>({-1}, {0, n - 1})));
    }
  }
};

template <class G>
class GameSpec : public EnvSpec<EnvFns<G>> {
  using Base = EnvSpec<EnvFns<G>>;
  using Values = typename Base::ConfigValues;

  template <typename T>
  static void CheckFinite(const T& value) {
    if constexpr (std::is_floating_point_v<T>) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("PettingZoo parameters must be finite");
      }
    }
  }

  static std::pair<Values, int> Normalize(const Values& values) {
    std::apply([](const auto&... v) { (CheckFinite(v), ...); }, values);
    typename Base::Config c(values);
    int players = G::Configure(c);
    if (players < 1 ||
        (c["max_num_players"_] != 1 && c["max_num_players"_] < players)) {
      throw std::invalid_argument("Invalid PettingZoo player count");
    }
    c["max_num_players"_] = std::max(c["max_num_players"_], players);
    return {c.AllValues(), players};
  }

  explicit GameSpec(const std::pair<Values, int>& config)
      : Base(config.first, config.second) {}

 public:
  explicit GameSpec(const Values& values) : GameSpec(Normalize(values)) {}
};

template <class G>
class GameEnv : public Env<GameSpec<G>>, public RenderableEnv {
  using Base = Env<GameSpec<G>>;

 public:
  using typename Base::Action;
  using typename Base::Spec;

  GameEnv(const Spec& spec, int env_id)
      : Base(spec, env_id), game_(spec.config, this->seed_) {}

  bool IsDone() override { return done_; }

  bool IsValidAction(const std::vector<Array>& batch, int index,
                     const std::vector<int>& rows) const override {
    if (done_) {
      return true;  // The next step only resets the match.
    }
    const auto& a = batch.back();
    if constexpr (G::kTurnBased) {
      int move = static_cast<const int*>(a.Data())[index];
      return static_cast<std::size_t>(move) < game_.legal.size();
    } else {
      for (int p = 0; p < game_.players; ++p) {
        if (game_.terminated[p]) {
          continue;
        }
        if constexpr (G::kContinuous) {
          // As in ClipOutOfBoundsWrapper, finite controls are clipped by
          // the game, but a NaN must never reach the physics solver.
          const auto* row =
              static_cast<const float*>(a.Data()) + rows[p] * a.Shape(1);
          if (std::any_of(row, row + a.Shape(1),
                          [](float v) { return std::isnan(v); })) {
            return false;
          }
        } else {
          int move = static_cast<const int*>(a.Data())[rows[p]];
          const auto& bounds =
              this->spec_.action_spec["players.action"_].bounds;
          if (move < 0 || move > std::get<1>(bounds)) {
            return false;
          }
        }
      }
      return true;
    }
  }

  void Reset() override {
    std::fill(game_.rewards.begin(), game_.rewards.end(), 0);
    std::fill(game_.terminated.begin(), game_.terminated.end(), false);
    game_.Reset();
    Write();
  }

  void Step(const Action& action) override {
    std::fill(game_.rewards.begin(), game_.rewards.end(), 0);
    // Players removed on a previous cycle keep their original end flags.
    // A player eliminated on the last cycle can have both flags set.
    const bool limit = this->CurrentStep() >= this->CurrentMaxEpisodeSteps();
    std::vector<bool> retired;
    if (limit) {
      retired = game_.terminated;
    }
    if constexpr (G::kTurnBased) {
      int move = action["action"_];
      if (move < 0 || move >= static_cast<int>(game_.legal.size()) ||
          !game_.legal[move]) {
        // PettingZoo's TerminateIllegalWrapper penalizes only the offender.
        game_.rewards[game_.current] = -1;
        game_.Finish();
        game_.current = 0;
        Write(true);
        return;
      }
      game_.Step(move);
    } else {
      const auto& actions = action["players.action"_];
      if constexpr (G::kContinuous) {
        game_.Step(static_cast<const float*>(actions.Data()));
      } else {
        game_.Step(static_cast<const int*>(actions.Data()));
      }
    }
    Write(limit && game_.OnTimeLimit(), retired);
  }

  std::pair<int, int> RenderSize(int width, int height) const override {
    return {width > 0 ? width : game_.size.width,
            height > 0 ? height : game_.size.height};
  }

  void Render(int width, int height, int, unsigned char* rgb) override {
    if (this->CurrentStep() < 0) {
      throw std::runtime_error("reset before rendering");
    }
    auto [w, h] = RenderSize(width, height);
    cv::Mat dst(h, w, CV_8UC3, rgb);
    cv::Mat frame = game_.Draw();
    if (frame.size() == dst.size()) {
      frame.copyTo(dst);
    } else {
      cv::resize(frame, dst, dst.size(), 0, 0, cv::INTER_AREA);
    }
  }

 private:
  G game_;
  bool done_ = true;

  void Write(bool timeout = false, const std::vector<bool>& retired = {}) {
    bool terminal =
        std::all_of(game_.terminated.begin(), game_.terminated.end(),
                    [](bool t) { return t; });
    done_ = terminal || timeout;
    auto state = this->Allocate(game_.players);
    state["terminated"_] = terminal;
    state["trunc"_] = timeout;
    for (int i = 0; i < game_.players; ++i) {
      state["info:players.id"_][i] = i;
      state["info:players.terminated"_][i] = game_.terminated[i];
      state["info:players.truncated"_][i] =
          timeout && (retired.empty() || !retired[i]);
      state["reward"_][i] = game_.rewards[i];
      state["discount"_][i] = game_.terminated[i] ? 0.0F : 1.0F;
    }
    if constexpr (G::kTurnBased) {
      state["info:current_player"_] = game_.current;
      game_.WriteMask(
          static_cast<std::int8_t*>(state["info:players.action_mask"_].Data()));
    }
    game_.Observe(static_cast<typename G::Obs*>(state["obs"_].Data()));
#ifdef ENVPOOL_TEST
    if constexpr (G::kSnapshot) {
      game_.Snapshot(static_cast<double*>(state["info:snapshot"_].Data()));
    }
#endif
  }
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_PETTINGZOO_H_
