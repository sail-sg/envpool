/*
 * Copyright 2022 Garena Online Private Limited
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

#ifndef ENVPOOL_BOX2D_LUNAR_LANDER_H_
#define ENVPOOL_BOX2D_LUNAR_LANDER_H_

#include <algorithm>
#include <array>
#include <limits>

#include "envpool/box2d/lunar_lander_env.h"
#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"

namespace box2d {

template <bool kContinuous>
struct LunarLanderFns {
  static auto DefaultConfig() {
    return MakeDict("reward_threshold"_.Bind(200.0),
                    "multi_objective"_.Bind(false));
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    constexpr auto angle = static_cast<float>(2 * M_PI);
    return MakeDict(
        TerminationSpec(conf),
        "obs"_.Bind(Spec<float>({8}, {{-2.5, -2.5, -10, -10, -angle, -10, 0, 0},
                                      {2.5, 2.5, 10, 10, angle, 10, 1, 1}})),
#ifdef ENVPOOL_TEST
        "info:sky_polys"_.Bind(Spec<float>({10, 4, 2})),
        "info:lander_state"_.Bind(Spec<float>({7})),
        "info:leg_states"_.Bind(Spec<float>({2, 7})),
        "info:ground_contact"_.Bind(Spec<float>({2})),
        "info:prev_shaping"_.Bind(Spec<double>({-1})),
        "info:game_over"_.Bind(Spec<float>({-1})),
        "info:last_dispersion"_.Bind(Spec<double>({2})),
        "info:initial_force"_.Bind(Spec<float>({2})),
#endif
        "info:original_reward"_.Bind(Spec<double>({})));
  }

  template <typename Config>
  static auto ActionSpec(const Config&) {
    if constexpr (kContinuous) {
      return MakeDict("action"_.Bind(Spec<float>({2}, {-1.0, 1.0})));
    } else {
      return MakeDict("action"_.Bind(Spec<int>({-1}, {0, 3})));
    }
  }

  template <typename Config>
  static Spec<float> RewardSpec(const Config& conf) {
    if (!conf["multi_objective"_]) {
      return common_state_spec["reward"_];
    }
    const float inf = std::numeric_limits<float>::infinity();
    return Spec<float>({-1, 4}, {{-100, -inf, -1, -1}, {100, inf, 0, 0}});
  }
};

template <bool kContinuous>
class LunarLander : public TimeLimitEnv<EnvSpec<LunarLanderFns<kContinuous>>>,
                    public LunarLanderBox2dEnv {
  using Base = TimeLimitEnv<EnvSpec<LunarLanderFns<kContinuous>>>;

 public:
  LunarLander(const typename Base::Spec& spec, int env_id)
      : Base(spec, env_id), LunarLanderBox2dEnv(kContinuous) {}

  void Reset() override {
    LunarLanderReset(&this->gen_);
    WriteState();
  }

  void Step(const typename Base::Action& action) override {
    if constexpr (kContinuous) {
      LunarLanderStep(&this->gen_, 0, action["action"_][0],
                      action["action"_][1]);
    } else {
      LunarLanderStep(&this->gen_, action["action"_], 0, 0);
    }
    WriteState();
  }

 private:
  void WriteState() {
    auto state = this->Transition(static_cast<float>(reward_), terminated_);
    state["info:original_reward"_] = reward_;
    if (this->spec_.config["multi_objective"_]) {
      state["reward"_].Assign(objectives_.data(), objectives_.size());
    }
    state["obs"_].Assign(obs_.data(), obs_.size());
#ifdef ENVPOOL_TEST
    auto sky_poly = SkyPolyState();
    state["info:sky_polys"_].Assign(sky_poly.data(), sky_poly.size());
    auto lander_state = BodyState(lander_);
    state["info:lander_state"_].Assign(lander_state.data(),
                                       lander_state.size());
    std::array<float, 14> leg_states;
    for (int i = 0; i < 2; ++i) {
      auto leg_state = BodyState(legs_[i]);
      std::copy(leg_state.begin(), leg_state.end(),
                leg_states.begin() + i * leg_state.size());
    }
    state["info:leg_states"_].Assign(leg_states.data(), leg_states.size());
    state["info:ground_contact"_].Assign(ground_contact_.data(),
                                         ground_contact_.size());
    state["info:prev_shaping"_] = prev_shaping_;
    state["info:game_over"_] = terminated_ ? 1.0f : 0.0f;
    state["info:last_dispersion"_].Assign(last_dispersion_.data(),
                                          last_dispersion_.size());
    state["info:initial_force"_].Assign(initial_force_.data(),
                                        initial_force_.size());
#endif
  }
};

using LunarLanderDiscreteEnv = LunarLander<false>;
using LunarLanderDiscreteEnvSpec = LunarLanderDiscreteEnv::Spec;
using LunarLanderDiscreteEnvPool = AsyncEnvPool<LunarLanderDiscreteEnv>;
using LunarLanderContinuousEnv = LunarLander<true>;
using LunarLanderContinuousEnvSpec = LunarLanderContinuousEnv::Spec;
using LunarLanderContinuousEnvPool = AsyncEnvPool<LunarLanderContinuousEnv>;

}  // namespace box2d

#endif  // ENVPOOL_BOX2D_LUNAR_LANDER_H_
