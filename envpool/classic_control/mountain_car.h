/*
 * Copyright 2021 Garena Online Private Limited
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ENVPOOL_CLASSIC_CONTROL_MOUNTAIN_CAR_H_
#define ENVPOOL_CLASSIC_CONTROL_MOUNTAIN_CAR_H_

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

#include "envpool/classic_control/render_utils.h"
#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"

namespace classic_control {

template <bool kContinuous>
struct MountainCarFns {
  static auto DefaultConfig() {
    auto conf =
        MakeDict("reward_threshold"_.Bind(kContinuous ? 90.0 : -110.0),
                 "multi_objective"_.Bind(false), "goal_velocity"_.Bind(0.0));
    if constexpr (kContinuous) {
      return ConcatDict(conf, MakeDict("stop_at_left_wall"_.Bind(true)));
    } else {
      return ConcatDict(conf, MakeDict("add_speed_objective"_.Bind(false),
                                       "remove_move_penalty"_.Bind(false),
                                       "merge_move_penalty"_.Bind(false)));
    }
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    return MakeDict(
        TerminationSpec(conf),
#ifdef ENVPOOL_TEST
        "info:position"_.Bind(Spec<double>({})),
#endif
        "obs"_.Bind(Spec<float>({2}, {{-1.2, -0.07}, {0.6, 0.07}})));
  }

  template <typename Config>
  static auto ActionSpec(const Config&) {
    if constexpr (kContinuous) {
      return MakeDict("action"_.Bind(Spec<float>({-1, 1}, {-1.0, 1.0})));
    } else {
      return MakeDict("action"_.Bind(Spec<int>({-1}, {0, 2})));
    }
  }

  template <typename Config>
  static Spec<float> RewardSpec(const Config& conf) {
    if (!conf["multi_objective"_]) {
      return common_state_spec["reward"_];
    }
    if constexpr (kContinuous) {
      return Spec<float>({-1, 2}, {-1, 0});
    } else {
      int n = 1;
      if (!conf["remove_move_penalty"_]) {
        n += conf["merge_move_penalty"_] ? 1 : 2;
      }
      std::vector<float> low(n, -1);
      std::vector<float> high(n, 0);
      if (conf["add_speed_objective"_]) {
        low.push_back(0);
        high.push_back(1.1f);
        ++n;
      }
      return Spec<float>({-1, n}, {low, high});
    }
  }
};

template <bool kContinuous>
class MountainCar : public TimeLimitEnv<EnvSpec<MountainCarFns<kContinuous>>>,
                    public RenderableEnv {
  using Base = TimeLimitEnv<EnvSpec<MountainCarFns<kContinuous>>>;
  static constexpr double kGoalPos = kContinuous ? 0.45 : 0.5;
  double pos_{0}, vel_{0};

 public:
  using Base::Base;

  std::pair<int, int> RenderSize(int width, int height) const override {
    return {width > 0 ? width : 600, height > 0 ? height : 400};
  }

  void Reset() override {
    pos_ = std::uniform_real_distribution<>(-0.6, -0.4)(this->gen_);
    vel_ = 0;
    auto state = this->Transition(0, false);
    state["reward"_].Fill(0);
    WriteObservation(state);
  }

  void Step(const typename Base::Action& action) override {
    const auto& conf = this->spec_.config;
    const double act = action["action"_];
    const double force =
        kContinuous ? std::clamp(act, -1.0, 1.0) * 0.0015 : (act - 1) * 0.001;
    vel_ += force - std::cos(3 * pos_) * 0.0025;
    vel_ = std::clamp(vel_, -0.07, 0.07);
    pos_ = std::clamp(pos_ + vel_, -1.2, 0.6);
    bool stop_at_wall = true;
    if constexpr (kContinuous) {
      stop_at_wall = conf["stop_at_left_wall"_];
    }
    if (stop_at_wall && pos_ == -1.2 && vel_ < 0) {
      vel_ = 0;
    }
    const bool success = pos_ >= kGoalPos && vel_ >= conf["goal_velocity"_];
    double scalar = -1;
    if constexpr (kContinuous) {
      scalar = (success ? 100 : 0) - 0.1 * act * act;
    }
    auto state = this->Transition(static_cast<float>(scalar), success);
    if (conf["multi_objective"_]) {
      auto* r = static_cast<float*>(state["reward"_].Data());
      r[0] = success ? 0 : -1;
      if constexpr (kContinuous) {
        r[1] = static_cast<float>(-act * act);
        // Continuous MO-MountainCar stores its next state in float32.
        pos_ = static_cast<float>(pos_);
        vel_ = static_cast<float>(vel_);
      } else {
        if (!conf["remove_move_penalty"_]) {
          if (conf["merge_move_penalty"_]) {
            r[1] = act == 1 ? 0 : -1;
          } else {
            r[1] = act == 0 ? -1 : 0;
            r[2] = act == 2 ? -1 : 0;
          }
        }
        if (conf["add_speed_objective"_]) {
          r[state["reward"_].size - 1] =
              static_cast<float>(15 * std::abs(vel_));
        }
      }
    }
    WriteObservation(state);
  }

  void Render(int width, int height, int /*camera_id*/,
              unsigned char* rgb) override {
    rendering::RenderMountainCar(pos_, kGoalPos, width, height, rgb);
  }

 private:
  void WriteObservation(const typename Base::State& state) const {
#ifdef ENVPOOL_TEST
    state["info:position"_] = pos_;
#endif
    state["obs"_][0] = static_cast<float>(pos_);
    state["obs"_][1] = static_cast<float>(vel_);
  }
};

using MountainCarEnv = MountainCar<false>;
using MountainCarEnvSpec = MountainCarEnv::Spec;
using MountainCarEnvPool = AsyncEnvPool<MountainCarEnv>;
using MountainCarContinuousEnv = MountainCar<true>;
using MountainCarContinuousEnvSpec = MountainCarContinuousEnv::Spec;
using MountainCarContinuousEnvPool = AsyncEnvPool<MountainCarContinuousEnv>;

}  // namespace classic_control

#endif  // ENVPOOL_CLASSIC_CONTROL_MOUNTAIN_CAR_H_
