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

#ifndef ENVPOOL_MUJOCO_GYM_WALKER2D_H_
#define ENVPOOL_MUJOCO_GYM_WALKER2D_H_

#include <algorithm>
#include <limits>
#include <memory>
#include <string>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/mujoco/gym/mujoco_env.h"

namespace mujoco_gym {

class Walker2dEnvFns : public LocomotionFns {
 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict(
        "frame_skip"_.Bind(4), "frame_stack"_.Bind(1),
        "multi_objective"_.Bind(false), "post_constraint"_.Bind(true),
        "ctrl_cost_weight"_.Bind(0.001), "terminate_when_unhealthy"_.Bind(true),
        "exclude_current_positions_from_observation"_.Bind(true),
        "legacy_healthy_reward"_.Bind(true),
        "xml_file"_.Bind(std::string("walker2d.xml")),
        "gymnasium_v5_render_camera"_.Bind(false),
        "forward_reward_weight"_.Bind(1.0), "healthy_reward"_.Bind(1.0),
        "healthy_z_min"_.Bind(0.8), "healthy_z_max"_.Bind(2.0),
        "healthy_angle_min"_.Bind(-1.0), "healthy_angle_max"_.Bind(1.0),
        "velocity_min"_.Bind(-10.0), "velocity_max"_.Bind(10.0),
        "reset_noise_scale"_.Bind(0.005));
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    mjtNum inf = std::numeric_limits<mjtNum>::infinity();
    bool no_pos = conf["exclude_current_positions_from_observation"_];
    return MakeDict(
        TerminationSpec(conf),
        "obs"_.Bind(StackSpec(Spec<mjtNum>({no_pos ? 17 : 18}, {-inf, inf}),
                              conf["frame_stack"_])),
#ifdef ENVPOOL_TEST
        "info:qpos0"_.Bind(Spec<mjtNum>({9})),
        "info:qvel0"_.Bind(Spec<mjtNum>({9})),
#endif
        "info:x_position"_.Bind(Spec<mjtNum>({-1})),
        "info:x_velocity"_.Bind(Spec<mjtNum>({-1})));
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(Spec<mjtNum>({-1, 6}, {-1.0, 1.0})));
  }
};

using Walker2dEnvSpec = EnvSpec<Walker2dEnvFns>;
using Walker2dPixelEnvFns = PixelObservationEnvFns<Walker2dEnvFns>;
using Walker2dPixelEnvSpec = EnvSpec<Walker2dPixelEnvFns>;

template <typename EnvSpecT, bool kFromPixels>
class Walker2dEnvBase : public LocomotionEnv<EnvSpecT>, public MujocoEnv {
 protected:
  using Base = LocomotionEnv<EnvSpecT>;
  using Base::gen_;
  using Base::spec_;

  bool terminate_when_unhealthy_, no_pos_;
  bool legacy_healthy_reward_;
  bool gymnasium_v5_render_camera_;
  mjtNum ctrl_cost_weight_, forward_reward_weight_;
  mjtNum healthy_reward_, healthy_z_min_, healthy_z_max_;
  mjtNum healthy_angle_min_, healthy_angle_max_;
  mjtNum velocity_min_, velocity_max_;
  std::uniform_real_distribution<> dist_;

 public:
  using Spec = EnvSpecT;
  using Action = typename Base::Action;

  Walker2dEnvBase(const Spec& spec, int env_id)
      : LocomotionEnv<EnvSpecT>(spec, env_id),
        MujocoEnv(
            std::string(spec.config["base_path"_]) + "/mujoco/assets_gym/" +
                std::string(spec.config["xml_file"_]),
            spec.config["frame_skip"_], spec.config["post_constraint"_],
            spec.config["max_episode_steps"_], spec.config["frame_stack"_],
            RenderWidthOrDefault<kFromPixels>(spec.config),
            RenderHeightOrDefault<kFromPixels>(spec.config),
            RenderCameraIdOrDefault<kFromPixels>(spec.config)),
        terminate_when_unhealthy_(spec.config["terminate_when_unhealthy"_]),
        no_pos_(spec.config["exclude_current_positions_from_observation"_]),
        legacy_healthy_reward_(spec.config["legacy_healthy_reward"_]),
        gymnasium_v5_render_camera_(spec.config["gymnasium_v5_render_camera"_]),
        ctrl_cost_weight_(spec.config["ctrl_cost_weight"_]),
        forward_reward_weight_(spec.config["forward_reward_weight"_]),
        healthy_reward_(spec.config["healthy_reward"_]),
        healthy_z_min_(spec.config["healthy_z_min"_]),
        healthy_z_max_(spec.config["healthy_z_max"_]),
        healthy_angle_min_(spec.config["healthy_angle_min"_]),
        healthy_angle_max_(spec.config["healthy_angle_max"_]),
        velocity_min_(spec.config["velocity_min"_]),
        velocity_max_(spec.config["velocity_max"_]),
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

  bool RenderCamera(mjvCamera* camera) override {
    if (!gymnasium_v5_render_camera_) {
      return false;
    }
    camera->trackbodyid = 2;
    camera->distance = 4.0;
    camera->lookat[0] = 0.0;
    camera->lookat[1] = 0.0;
    camera->lookat[2] = 1.15;
    camera->elevation = -20.0;
    ApplyGymnasiumDefaultCameraId(camera);
    return true;
  }

  void Reset() override {
    MujocoReset();
    WriteState(0, 0, 0, 0, 0, false);
  }

  void Step(const Action& action) override {
    // step
    mjtNum x_before = data_->qpos[0];
    const mjtNum energy = MujocoStep(action["action"_], 1.0);
    const mjtNum ctrl_cost = ctrl_cost_weight_ * energy;
    mjtNum x_after = data_->qpos[0];

    // xv
    mjtNum dt = frame_skip_ * model_->opt.timestep;
    mjtNum xv = (x_after - x_before) / dt;
    // reward and done
    bool is_healthy = IsHealthy();
    bool give_healthy_reward = is_healthy;
    if (legacy_healthy_reward_) {
      give_healthy_reward = terminate_when_unhealthy_ || is_healthy;
    }
    mjtNum healthy_reward = give_healthy_reward ? healthy_reward_ : 0.0;
    auto reward = static_cast<float>(xv * forward_reward_weight_ +
                                     healthy_reward - ctrl_cost);
    const bool terminated = terminate_when_unhealthy_ && !is_healthy;
    WriteState(reward, xv, x_after, energy, healthy_reward, terminated);
  }

 private:
  bool IsHealthy() {
    if (data_->qpos[1] < healthy_z_min_ || data_->qpos[1] > healthy_z_max_) {
      return false;
    }
    if (data_->qpos[2] < healthy_angle_min_ ||
        data_->qpos[2] > healthy_angle_max_) {
      return false;
    }
    return true;
  }

  void WriteState(float reward, mjtNum xv, mjtNum x_after, mjtNum energy,
                  mjtNum healthy_reward, bool terminated) {
    const bool reset = this->CurrentStep() == 0;
    auto state = this->VelocityTransition(reward, terminated, xv, 0);
    if (state["reward"_].size > 1) {
      state["reward"_](0, 0) = xv + healthy_reward;
      state["reward"_](0, 1) = -energy + healthy_reward;
    }
    // obs
    if constexpr (kFromPixels) {
      auto obs_pixels = state["obs:pixels"_];
      AssignPixelObservation(&obs_pixels, reset);
    } else {
      auto obs_state = state["obs"_];
      mjtNum* obs = PrepareObservation(&obs_state);
      for (int i = no_pos_ ? 1 : 0; i < model_->nq; ++i) {
        *(obs++) = data_->qpos[i];
      }
      for (int i = 0; i < model_->nv; ++i) {
        mjtNum x = data_->qvel[i];
        x = std::min(velocity_max_, x);
        x = std::max(velocity_min_, x);
        *(obs++) = x;
      }
      CommitObservation(&obs_state, reset);
    }
    state["info:x_position"_] = x_after;
#ifdef ENVPOOL_TEST
    state["info:qpos0"_].Assign(qpos0_, model_->nq);
    state["info:qvel0"_].Assign(qvel0_, model_->nv);
#endif
  }
};

using Walker2dEnv = Walker2dEnvBase<Walker2dEnvSpec, false>;
using Walker2dPixelEnv = Walker2dEnvBase<Walker2dPixelEnvSpec, true>;
using Walker2dEnvPool = AsyncEnvPool<Walker2dEnv>;
using Walker2dPixelEnvPool = AsyncEnvPool<Walker2dPixelEnv>;

}  // namespace mujoco_gym

#endif  // ENVPOOL_MUJOCO_GYM_WALKER2D_H_
