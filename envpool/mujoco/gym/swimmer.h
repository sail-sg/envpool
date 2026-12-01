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

#ifndef ENVPOOL_MUJOCO_GYM_SWIMMER_H_
#define ENVPOOL_MUJOCO_GYM_SWIMMER_H_

#include <algorithm>
#include <limits>
#include <memory>
#include <string>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/mujoco/gym/mujoco_env.h"

namespace mujoco_gym {

class SwimmerEnvFns : public LocomotionFns {
 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict("reward_threshold"_.Bind(360.0), "frame_skip"_.Bind(4),
                    "frame_stack"_.Bind(1), "multi_objective"_.Bind(false),
                    "gymnasium_version"_.Bind(4), "post_constraint"_.Bind(true),
                    "exclude_current_positions_from_observation"_.Bind(true),
                    "xml_file"_.Bind(std::string("swimmer.xml")),
                    "gymnasium_v5_render_camera"_.Bind(false),
                    "forward_reward_weight"_.Bind(1.0),
                    "ctrl_cost_weight"_.Bind(1e-4),
                    "reset_noise_scale"_.Bind(0.1));
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    mjtNum inf = std::numeric_limits<mjtNum>::infinity();
    bool no_pos = conf["exclude_current_positions_from_observation"_];
    return MakeDict(
        TerminationSpec(conf),
        "obs"_.Bind(StackSpec(Spec<mjtNum>({no_pos ? 8 : 10}, {-inf, inf}),
                              conf["frame_stack"_])),
#ifdef ENVPOOL_TEST
        "info:qpos0"_.Bind(Spec<mjtNum>({5})),
        "info:qvel0"_.Bind(Spec<mjtNum>({5})),
#endif
        "info:reward_fwd"_.Bind(Spec<mjtNum>({-1})),
        "info:reward_ctrl"_.Bind(Spec<mjtNum>({-1})),
        "info:x_position"_.Bind(Spec<mjtNum>({-1})),
        "info:y_position"_.Bind(Spec<mjtNum>({-1})),
        "info:distance_from_origin"_.Bind(Spec<mjtNum>({-1})),
        "info:x_velocity"_.Bind(Spec<mjtNum>({-1})),
        "info:y_velocity"_.Bind(Spec<mjtNum>({-1})));
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(Spec<mjtNum>({-1, 2}, {-1.0, 1.0})));
  }
};

using SwimmerEnvSpec = EnvSpec<SwimmerEnvFns>;
using SwimmerPixelEnvFns = PixelObservationEnvFns<SwimmerEnvFns>;
using SwimmerPixelEnvSpec = EnvSpec<SwimmerPixelEnvFns>;

template <typename EnvSpecT, bool kFromPixels>
class SwimmerEnvBase : public LocomotionEnv<EnvSpecT>, public MujocoEnv {
 protected:
  using Base = LocomotionEnv<EnvSpecT>;
  using Base::gen_;
  using Base::spec_;

  bool no_pos_;
  mjtNum ctrl_cost_weight_, forward_reward_weight_;
  std::uniform_real_distribution<> dist_;

 public:
  using Spec = EnvSpecT;
  using Action = typename Base::Action;

  SwimmerEnvBase(const Spec& spec, int env_id)
      : LocomotionEnv<EnvSpecT>(spec, env_id),
        MujocoEnv(
            std::string(spec.config["base_path"_]) + "/mujoco/assets_gym/" +
                std::string(spec.config["xml_file"_]),
            spec.config["frame_skip"_], spec.config["post_constraint"_],
            spec.config["max_episode_steps"_], spec.config["frame_stack"_],
            RenderWidthOrDefault<kFromPixels>(spec.config),
            RenderHeightOrDefault<kFromPixels>(spec.config),
            RenderCameraIdOrDefault<kFromPixels>(spec.config)),
        no_pos_(spec.config["exclude_current_positions_from_observation"_]),
        ctrl_cost_weight_(spec.config["ctrl_cost_weight"_]),
        forward_reward_weight_(spec.config["forward_reward_weight"_]),
        dist_(-spec.config["reset_noise_scale"_],
              spec.config["reset_noise_scale"_]) {}

  void MujocoResetModel() override {
    for (int i = 0; i < model_->nq; ++i) {
      data_->qpos[i] = init_qpos_[i] + dist_(gen_);
    }
    for (int i = 0; i < model_->nv; ++i) {
      data_->qvel[i] = init_qvel_[i] + dist_(gen_);
    }
#ifdef ENVPOOL_TEST
    std::memcpy(qpos0_, data_->qpos, sizeof(mjtNum) * model_->nq);
    std::memcpy(qvel0_, data_->qvel, sizeof(mjtNum) * model_->nv);
#endif
  }

  void Reset() override {
    MujocoReset();
    WriteState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true);
  }

  void Step(const Action& action) override {
    // step
    mjtNum x_before = data_->qpos[0];
    mjtNum y_before = data_->qpos[1];
    const mjtNum energy = MujocoStep(action["action"_], 1.0);
    const mjtNum ctrl_cost = ctrl_cost_weight_ * energy;
    mjtNum x_after = data_->qpos[0];
    mjtNum y_after = data_->qpos[1];

    // xv and yv
    mjtNum dt = frame_skip_ * model_->opt.timestep;
    mjtNum xv = (x_after - x_before) / dt;
    mjtNum yv = (y_after - y_before) / dt;

    // reward and done
    auto reward = static_cast<float>(xv * forward_reward_weight_ - ctrl_cost);
    WriteState(reward, xv, yv, energy, x_after, y_after, false);
  }

 private:
  void WriteState(float reward, mjtNum xv, mjtNum yv, mjtNum energy,
                  mjtNum x_after, mjtNum y_after, bool reset) {
    auto state = this->VelocityTransition(reward, false, xv, yv);
    const mjtNum ctrl_cost = ctrl_cost_weight_ * energy;
    if (state["reward"_].size > 1) {
      state["reward"_](0, 0) = xv;
      state["reward"_](0, 1) = -energy;
    }
    // obs
    if constexpr (kFromPixels) {
      auto obs_pixels = state["obs:pixels"_];
      AssignPixelObservation(&obs_pixels, reset);
    } else {
      auto obs_state = state["obs"_];
      mjtNum* obs = PrepareObservation(&obs_state);
      for (int i = no_pos_ ? 2 : 0; i < model_->nq; ++i) {
        *(obs++) = data_->qpos[i];
      }
      for (int i = 0; i < model_->nv; ++i) {
        *(obs++) = data_->qvel[i];
      }
      CommitObservation(&obs_state, reset);
    }
    state["info:reward_fwd"_] = xv * forward_reward_weight_;
    state["info:reward_ctrl"_] = -ctrl_cost;
    this->WritePosition(state, data_, x_after, y_after);
#ifdef ENVPOOL_TEST
    state["info:qpos0"_].Assign(qpos0_, model_->nq);
    state["info:qvel0"_].Assign(qvel0_, model_->nv);
#endif
  }
};

using SwimmerEnv = SwimmerEnvBase<SwimmerEnvSpec, false>;
using SwimmerPixelEnv = SwimmerEnvBase<SwimmerPixelEnvSpec, true>;
using SwimmerEnvPool = AsyncEnvPool<SwimmerEnv>;
using SwimmerPixelEnvPool = AsyncEnvPool<SwimmerPixelEnv>;

}  // namespace mujoco_gym

#endif  // ENVPOOL_MUJOCO_GYM_SWIMMER_H_
