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

#ifndef ENVPOOL_MUJOCO_GYM_ANT_H_
#define ENVPOOL_MUJOCO_GYM_ANT_H_

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/mujoco/gym/mujoco_env.h"

namespace mujoco_gym {

class AntEnvFns : public LocomotionFns {
 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict(
        "reward_threshold"_.Bind(6000.0), "frame_skip"_.Bind(5),
        "frame_stack"_.Bind(1), "multi_objective"_.Bind(false),
        "gymnasium_version"_.Bind(4), "cost_objective"_.Bind(true),
        "post_constraint"_.Bind(true), "use_contact_force"_.Bind(false),
        "legacy_healthy_reward"_.Bind(true),
        "exclude_worldbody_contact_forces"_.Bind(false),
        "terminate_when_unhealthy"_.Bind(true),
        "exclude_current_positions_from_observation"_.Bind(true),
        "xml_file"_.Bind(std::string("ant.xml")),
        "gymnasium_v5_render_camera"_.Bind(false),
        "forward_reward_weight"_.Bind(1.0), "ctrl_cost_weight"_.Bind(0.5),
        "contact_cost_weight"_.Bind(5e-4), "healthy_reward"_.Bind(1.0),
        "healthy_z_min"_.Bind(0.2), "healthy_z_max"_.Bind(1.0),
        "contact_force_min"_.Bind(-1.0), "contact_force_max"_.Bind(1.0),
        "reset_noise_scale"_.Bind(0.1));
  }

  // Gymnasium v4 overwrites reward_ctrl with the contact penalty when
  // contact forces are enabled. MO-Ant uses that field for both variants.
  template <typename Config>
  static bool ContactAsControl(const Config& conf) {
    return conf["multi_objective"_] && conf["gymnasium_version"_] == 4 &&
           conf["use_contact_force"_];
  }

  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    if (!(conf["contact_force_min"_] <= conf["contact_force_max"_])) {
      throw std::invalid_argument("Invalid Ant contact force range");
    }
    if (ContactAsControl(conf) && conf["cost_objective"_] &&
        conf["ctrl_cost_weight"_] == 0) {
      throw std::invalid_argument(
          "MO-Ant v4 cannot unscale contact cost with ctrl_cost_weight=0");
    }
    mjtNum inf = std::numeric_limits<mjtNum>::infinity();
    int obs_n = conf["exclude_current_positions_from_observation"_] ? 27 : 29;
    if (conf["use_contact_force"_]) {
      obs_n += conf["exclude_worldbody_contact_forces"_] ? 13 * 6 : 14 * 6;
    }
    return MakeDict(TerminationSpec(conf),
                    "obs"_.Bind(StackSpec(Spec<mjtNum>({obs_n}, {-inf, inf}),
                                          conf["frame_stack"_])),
#ifdef ENVPOOL_TEST
                    "info:qpos0"_.Bind(Spec<mjtNum>({15})),
                    "info:qvel0"_.Bind(Spec<mjtNum>({14})),
#endif
                    "info:reward_forward"_.Bind(Spec<mjtNum>({-1})),
                    "info:reward_ctrl"_.Bind(Spec<mjtNum>({-1})),
                    "info:reward_contact"_.Bind(Spec<mjtNum>({-1})),
                    "info:reward_survive"_.Bind(Spec<mjtNum>({-1})),
                    "info:x_position"_.Bind(Spec<mjtNum>({-1})),
                    "info:y_position"_.Bind(Spec<mjtNum>({-1})),
                    "info:distance_from_origin"_.Bind(Spec<mjtNum>({-1})),
                    "info:x_velocity"_.Bind(Spec<mjtNum>({-1})),
                    "info:y_velocity"_.Bind(Spec<mjtNum>({-1})));
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(Spec<mjtNum>({-1, 8}, {-1.0, 1.0})));
  }
};

using AntEnvSpec = EnvSpec<AntEnvFns>;
using AntPixelEnvFns = PixelObservationEnvFns<AntEnvFns>;
using AntPixelEnvSpec = EnvSpec<AntPixelEnvFns>;

template <typename EnvSpecT, bool kFromPixels>
class AntEnvBase : public LocomotionEnv<EnvSpecT>, public MujocoEnv {
 protected:
  using Base = LocomotionEnv<EnvSpecT>;
  using Base::gen_;
  using Base::spec_;

  int id_torso_;
  bool no_pos_, use_contact_force_;
  int contact_offset_;
  bool gymnasium_v5_render_camera_;
  mjtNum contact_cost_weight_;
  mjtNum healthy_z_min_, healthy_z_max_;
  mjtNum contact_force_min_, contact_force_max_;
  std::uniform_real_distribution<> dist_qpos_;
  std::normal_distribution<> dist_qvel_;

 public:
  using Spec = EnvSpecT;
  using Action = typename Base::Action;

  AntEnvBase(const Spec& spec, int env_id)
      : LocomotionEnv<EnvSpecT>(spec, env_id),
        MujocoEnv(
            std::string(spec.config["base_path"_]) + "/mujoco/assets_gym/" +
                std::string(spec.config["xml_file"_]),
            spec.config["frame_skip"_], spec.config["post_constraint"_],
            spec.config["max_episode_steps"_], spec.config["frame_stack"_],
            RenderWidthOrDefault<kFromPixels>(spec.config),
            RenderHeightOrDefault<kFromPixels>(spec.config),
            RenderCameraIdOrDefault<kFromPixels>(spec.config)),
        id_torso_(mj_name2id(model_, mjOBJ_XBODY, "torso")),
        no_pos_(spec.config["exclude_current_positions_from_observation"_]),
        use_contact_force_(spec.config["use_contact_force"_]),
        contact_offset_(6 * spec.config["exclude_worldbody_contact_forces"_]),
        gymnasium_v5_render_camera_(spec.config["gymnasium_v5_render_camera"_]),
        // MO-Ant v5 charges for contacts even when hidden from observations.
        contact_cost_weight_(use_contact_force_ ||
                                     (spec.config["multi_objective"_] &&
                                      spec.config["gymnasium_version"_] == 5)
                                 ? spec.config["contact_cost_weight"_]
                                 : 0),
        healthy_z_min_(spec.config["healthy_z_min"_]),
        healthy_z_max_(spec.config["healthy_z_max"_]),
        contact_force_min_(spec.config["contact_force_min"_]),
        contact_force_max_(spec.config["contact_force_max"_]),
        dist_qpos_(-spec.config["reset_noise_scale"_],
                   spec.config["reset_noise_scale"_]),
        dist_qvel_(0, spec.config["reset_noise_scale"_]) {}

  void MujocoResetModel() override {
    for (int i = 0; i < model_->nq; ++i) {
      data_->qpos[i] = init_qpos_[i] + dist_qpos_(gen_);
    }
    for (int i = 0; i < model_->nv; ++i) {
      data_->qvel[i] = init_qvel_[i] + dist_qvel_(gen_);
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
    camera->distance = 4.0;
    ApplyGymnasiumDefaultCameraId(camera);
    return true;
  }

  void Reset() override {
    MujocoReset();
    WriteState(0, 0, 0, 0, 0, false);
  }

  void Step(const Action& action) override {
    // step
    mjtNum x_before = data_->xpos[id_torso_ * 3];
    mjtNum y_before = data_->xpos[id_torso_ * 3 + 1];
    const mjtNum energy = MujocoStep(action["action"_], 1.0);
    mjtNum x_after = data_->xpos[id_torso_ * 3];
    mjtNum y_after = data_->xpos[id_torso_ * 3 + 1];

    // xv and yv
    mjtNum dt = frame_skip_ * model_->opt.timestep;
    mjtNum xv = (x_after - x_before) / dt;
    mjtNum yv = (y_after - y_before) / dt;
    // contact cost
    mjtNum contact_cost = 0.0;
    if (contact_cost_weight_ != 0) {
      const int start = spec_.config["multi_objective"_] ? 0 : contact_offset_;
      for (int i = start; i < 6 * model_->nbody; ++i) {
        const mjtNum x = ContactForce(i);
        contact_cost += contact_cost_weight_ * x * x;
      }
    }
    const auto [healthy_reward, terminated] = this->Survival(IsHealthy());
    WriteState(xv, yv, energy, contact_cost, healthy_reward, terminated);
  }

 private:
  mjtNum ContactForce(int i) const {
    return std::clamp(data_->cfrc_ext[i], contact_force_min_,
                      contact_force_max_);
  }

  bool IsHealthy() {
    if (data_->qpos[2] < healthy_z_min_ || data_->qpos[2] > healthy_z_max_) {
      return false;
    }
    for (int i = 0; i < model_->nq; ++i) {
      if (!std::isfinite(data_->qpos[i])) {
        return false;
      }
    }
    for (int i = 0; i < model_->nv; ++i) {
      if (!std::isfinite(data_->qvel[i])) {
        return false;
      }
    }
    return true;
  }

  void WriteState(mjtNum xv, mjtNum yv, mjtNum energy, mjtNum contact_cost,
                  mjtNum healthy_reward, bool terminated) {
    const bool reset = this->CurrentStep() == 0;
    const auto reward =
        this->ComputeReward(xv, energy, healthy_reward, contact_cost);
    auto state = this->VelocityTransition(reward.total, terminated, xv, yv);
    const bool legacy = spec_.config["gymnasium_version"_] < 5;
    mjtNum ctrl_cost = reward.ctrl_cost;
    if (AntEnvFns::ContactAsControl(spec_.config)) {
      ctrl_cost = contact_cost;
      if (state["reward"_].size == 3) {
        energy = ctrl_cost / spec_.config["ctrl_cost_weight"_];
      }
    }
    WriteCostObjectives(state["reward"_], xv, yv, energy, ctrl_cost,
                        healthy_reward - (legacy ? 0 : contact_cost));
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
      if (use_contact_force_) {
        for (int i = contact_offset_; i < 6 * model_->nbody; ++i) {
          *(obs++) = ContactForce(i);
        }
      }
      CommitObservation(&obs_state, reset);
    }
    state["info:reward_forward"_] = reward.forward;
    state["info:reward_ctrl"_] = -ctrl_cost;
    state["info:reward_contact"_] = -contact_cost;
    state["info:reward_survive"_] = healthy_reward;
    this->WritePosition(state,
                        legacy ? data_->xpos + 3 * id_torso_ : data_->qpos);
#ifdef ENVPOOL_TEST
    state["info:qpos0"_].Assign(qpos0_, model_->nq);
    state["info:qvel0"_].Assign(qvel0_, model_->nv);
#endif
  }
};

using AntEnv = AntEnvBase<AntEnvSpec, false>;
using AntPixelEnv = AntEnvBase<AntPixelEnvSpec, true>;
using AntEnvPool = AsyncEnvPool<AntEnv>;
using AntPixelEnvPool = AsyncEnvPool<AntPixelEnv>;

}  // namespace mujoco_gym

#endif  // ENVPOOL_MUJOCO_GYM_ANT_H_
