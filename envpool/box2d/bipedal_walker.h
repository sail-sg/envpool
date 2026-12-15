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

#ifndef ENVPOOL_BOX2D_BIPEDAL_WALKER_H_
#define ENVPOOL_BOX2D_BIPEDAL_WALKER_H_

#include <cmath>
#include <memory>
#include <vector>

#include "envpool/box2d/bipedal_walker_env.h"
#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"

namespace box2d {

class BipedalWalkerEnvFns {
 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict("reward_threshold"_.Bind(300.0), "hardcore"_.Bind(false));
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    // Hull motion and two legs, followed by ten lidar readings.
    constexpr auto pi = static_cast<float>(M_PI);
    std::vector<float> high{pi, 5, 5, 5, pi, 5, pi, 5, 5, pi, 5, pi, 5, 5};
    high.resize(24, 1);
    auto low = high;
    for (auto& bound : low) {
      bound = -bound;
    }
    low[8] = low[13] = 0;  // leg contacts
    auto obs = "obs"_.Bind(Spec<float>({24}, {low, high}));
#ifdef ENVPOOL_TEST
    return MakeDict(TerminationSpec(conf), obs,
                    "info:terrain_edges"_.Bind(Spec<float>({199, 2, 2})),
                    "info:obstacles"_.Bind(
                        Spec<Container<float>>({-1}, Spec<float>({-1, 4, 2}))),
                    "info:cloud_poly"_.Bind(Spec<float>({10, 5, 2})),
                    "info:game_over"_.Bind(Spec<float>({-1})),
                    "info:initial_force"_.Bind(Spec<float>({-1})));
#else
    return MakeDict(TerminationSpec(conf), obs);
#endif
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(Spec<float>({4}, {-1.0, 1.0})));
  }
};

using BipedalWalkerEnvSpec = EnvSpec<BipedalWalkerEnvFns>;

class BipedalWalkerEnv : public TimeLimitEnv<BipedalWalkerEnvSpec>,
                         public BipedalWalkerBox2dEnv {
 public:
  BipedalWalkerEnv(const Spec& spec, int env_id)
      : TimeLimitEnv<BipedalWalkerEnvSpec>(spec, env_id),
        BipedalWalkerBox2dEnv(spec.config["hardcore"_]) {}

  void Reset() override {
    BipedalWalkerReset(&gen_);
    WriteState(false);
  }

  void Step(const Action& action) override {
    const auto* motors = static_cast<const float*>(action["action"_].Data());
    WriteState(BipedalWalkerStep(motors));
  }

 private:
  void WriteState(bool terminated) {
    auto state = Transition(reward_, terminated);
    state["obs"_].Assign(obs_.data(), obs_.size());
#ifdef ENVPOOL_TEST
    state["info:terrain_edges"_].Assign(terrain_edges_.data(),
                                        terrain_edges_.size());
    state["info:cloud_poly"_].Assign(clouds_.data(), clouds_.size());
    state["info:game_over"_] = game_over_ ? 1.0f : 0.0f;
    state["info:initial_force"_] = initial_force_;

    Container<float>& polygons = state["info:obstacles"_];
    polygons = std::make_unique<TArray<float>>(::Spec<float>(
        std::vector<int>{static_cast<int>(obstacles_.size() / 8), 4, 2}));
    if (!obstacles_.empty()) {
      polygons->Assign(obstacles_.data(), obstacles_.size());
    }
#endif
  }
};

using BipedalWalkerEnvPool = AsyncEnvPool<BipedalWalkerEnv>;

}  // namespace box2d

#endif  // ENVPOOL_BOX2D_BIPEDAL_WALKER_H_
