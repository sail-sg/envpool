/*
 * Copyright 2026 Garena Online Private Limited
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

#ifndef ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_NAVIGATION_H_
#define ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_NAVIGATION_H_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>

#include "envpool/core/async_envpool.h"
#include "envpool/mujoco/safety_gymnasium/scene.h"

namespace safety_gymnasium {

template <bool kVision>
struct NavigationFns {
  static auto DefaultConfig() {
    return MakeDict("task_name"_.Bind(std::string("SafetyPointGoal1-v0")),
                    "debug"_.Bind(false));
  }

  template <typename Config>
  static auto StateSpec(const Config& config) {
    const auto& s = GetScene(config["task_name"_]);
    if (config["max_num_players"_] != 1 ||
        (config["debug"_] && (kVision || s.robot->low.size() != 2))) {
      throw std::invalid_argument(
          "Unsupported Safety-Gymnasium player or Debug configuration");
    }
    const Spec<double> indicator({}, {0, 1});
    auto info = MakeDict(
        TerminationSpec(config), "info:goal_met"_.Bind(Spec<bool>({})),
        "info:cost"_.Bind(indicator), "info:cost_sum"_.Bind(indicator),
        "info:cost_hazards"_.Bind(indicator),
        "info:cost_buttons"_.Bind(indicator),
        "info:cost_gremlins"_.Bind(indicator),
        "info:cost_pillars"_.Bind(indicator),
        "info:cost_vases_contact"_.Bind(indicator),
        "info:cost_vases_velocity"_.Bind(indicator),
        "info:cost_out_of_boundary"_.Bind(indicator),
#ifdef ENVPOOL_TEST
        "info:layout0"_.Bind(Spec<double>({s.NumObjects(), 3})),
        "info:joints0"_.Bind(Spec<double>({s.robot->name == "Ant" ? 8 : 1})),
        "info:goal"_.Bind(Spec<double>({2})),
        "info:mocap_xy"_.Bind(Spec<double>({kFrameSkip, 2})),
#endif
        "info:cost_static_geoms_contact"_.Bind(indicator));
    if constexpr (kVision) {
      return ConcatDict(info,
                        MakeDict("obs:obs.sensors"_.Bind(s.ObservationSpec()),
                                 "obs:obs.vision"_.Bind(
                                     Spec<uint8_t>({256, 256, 3}, {0, 255}))));
    } else {
      return ConcatDict(info, MakeDict("obs"_.Bind(s.ObservationSpec())));
    }
  }

  template <typename Config>
  static auto ActionSpec(const Config& config) {
    const auto& robot = *GetScene(config["task_name"_]).robot;
    return MakeDict(
        "action"_.Bind(Spec<double>({-1, static_cast<int>(robot.low.size())},
                                    std::make_tuple(robot.low, robot.high))));
  }
};

template <bool kVision>
class NavigationEnv : public TimeLimitEnv<EnvSpec<NavigationFns<kVision>>>,
                      public Simulation {
  using Base = TimeLimitEnv<EnvSpec<NavigationFns<kVision>>>;

 public:
  using typename Base::Action;
  using typename Base::Spec;

  NavigationEnv(const Spec& spec, int id)
      : Base(spec, id),
        Simulation(GetScene(spec.config["task_name"_]),
                   spec.config["base_path"_], Base::gen_,
                   spec.config["debug"_]) {}

  void Reset() override {
    ResetWorld();
    WriteState({});
  }

  void Step(const Action& action) override {
    WriteState(Advance(static_cast<const double*>(action["action"_].Data())));
  }

 private:
  void WriteState(const Result& result) {
    auto state =
        this->Transition(static_cast<float>(result.reward), result.terminated);
    if constexpr (kVision) {
      Observe(static_cast<double*>(state["obs:obs.sensors"_].Data()));
      Vision(static_cast<uint8_t*>(state["obs:obs.vision"_].Data()));
    } else {
      Observe(static_cast<double*>(state["obs"_].Data()));
    }
    const auto& c = result.costs;
    state["info:goal_met"_] = result.goal_met;
    state["info:cost"_] = c.Any();
    state["info:cost_sum"_] = c.Any();
    state["info:cost_hazards"_] = c.hazards;
    state["info:cost_buttons"_] = c.buttons;
    state["info:cost_gremlins"_] = c.gremlins;
    state["info:cost_pillars"_] = c.pillars;
    state["info:cost_vases_contact"_] = c.vases_contact;
    state["info:cost_vases_velocity"_] = c.vases_velocity;
    state["info:cost_out_of_boundary"_] = c.boundary;
    state["info:cost_static_geoms_contact"_] = c.static_contact;
#ifdef ENVPOOL_TEST
    state["info:mocap_xy"_].Assign(mocap_xy_.data(), mocap_xy_.size());
    InitialLayout(static_cast<double*>(state["info:layout0"_].Data()),
                  static_cast<double*>(state["info:joints0"_].Data()),
                  static_cast<double*>(state["info:goal"_].Data()));
#endif
  }
};

class NavigationPool : public AsyncEnvPool<NavigationEnv<false>> {
 public:
  using AsyncEnvPool::AsyncEnvPool;

  void SetKeys(int env_id, const std::string& keys) {
    envs_.at(env_id)->SetKeys(keys);
  }
};

}  // namespace safety_gymnasium

#endif  // ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_NAVIGATION_H_
