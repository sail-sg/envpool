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

#ifndef ENVPOOL_MUJOCO_GYM_MUJOCO_ENV_H_
#define ENVPOOL_MUJOCO_GYM_MUJOCO_ENV_H_

#include <mjxmacro.h>
#include <mujoco.h>

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "envpool/core/env.h"
#include "envpool/mujoco/frame_stack.h"
#include "envpool/mujoco/offscreen_renderer.h"

namespace mujoco_gym {

using envpool::mujoco::PixelObservationEnvFns;
using envpool::mujoco::RenderCameraIdOrDefault;
using envpool::mujoco::RenderHeightOrDefault;
using envpool::mujoco::RenderWidthOrDefault;
using envpool::mujoco::StackSpec;

struct LocomotionFns {
  template <typename Config>
  static Spec<float> RewardSpec(const Config& conf) {
    if (!conf["multi_objective"_]) {
      return common_state_spec["reward"_];
    }
    int n = 2;
    if constexpr (any_match<decltype("cost_objective"_),
                            typename Config::Keys>::value) {
      n += conf["cost_objective"_];
    }
    const float inf = std::numeric_limits<float>::infinity();
    return Spec<float>({-1, n}, {-inf, inf});
  }
};

// Ant and Hopper either penalize both motion objectives by the weighted
// control cost or return the negative unweighted energy as a third objective.
inline void WriteCostObjectives(const TArray<float>& reward, mjtNum x, mjtNum y,
                                mjtNum energy, mjtNum ctrl_cost, mjtNum bonus) {
  if (reward.size == 1) {
    return;
  }
  if (reward.size == 3) {
    reward(0, 2) = -energy + bonus;
  } else {
    bonus -= ctrl_cost;
  }
  reward(0, 0) = x + bonus;
  reward(0, 1) = y + bonus;
}

// The six locomotion tasks measure velocity in different frames. Publish
// exactly the velocity used for reward, including in speed-limited variants.
template <typename EnvSpecT>
class LocomotionEnv : public TimeLimitEnv<EnvSpecT> {
 public:
  using TimeLimitEnv<EnvSpecT>::TimeLimitEnv;

 protected:
  struct RewardTerms {
    mjtNum forward;
    mjtNum ctrl_cost;
    float total;
  };

  RewardTerms ComputeReward(mjtNum vx, mjtNum energy, mjtNum healthy = 0,
                            mjtNum contact_cost = 0) const {
    const auto& config = this->spec_.config;
    const mjtNum forward = vx * config["forward_reward_weight"_];
    const mjtNum ctrl_cost = energy * config["ctrl_cost_weight"_];
    return {forward, ctrl_cost,
            static_cast<float>(forward + healthy - ctrl_cost - contact_cost)};
  }

  std::pair<mjtNum, bool> Survival(bool healthy) const {
    const auto& config = this->spec_.config;
    const bool terminated = !healthy && config["terminate_when_unhealthy"_];
    const bool bonus =
        healthy || (terminated && config["legacy_healthy_reward"_]);
    return {bonus ? config["healthy_reward"_] : 0.0, terminated};
  }

  // Gymnasium v5 reports the root coordinates even when velocity is
  // measured at the torso or the center of mass.
  void WritePosition(const typename Env<EnvSpecT>::State& state,
                     const mjtNum* position) const {
    state["info:x_position"_] = position[0];
    state["info:y_position"_] = position[1];
    state["info:distance_from_origin"_] = std::hypot(position[0], position[1]);
  }

  virtual typename Env<EnvSpecT>::State VelocityTransition(float reward,
                                                           bool terminated,
                                                           mjtNum vx,
                                                           mjtNum vy) {
    auto state = this->Transition(reward, terminated);
    state["info:x_velocity"_] = vx;
    using Keys = typename EnvSpecT::StateKeys;
    if constexpr (any_match<decltype("info:y_velocity"_), Keys>::value) {
      state["info:y_velocity"_] = vy;
    }
    return state;
  }
};

class MujocoEnv : public RenderableEnv {
 private:
  std::array<char, 1000> error_;
  std::string xml_path_;

  static std::string ResolveXMLPath(const std::string& xml) {
    auto ext = xml.rfind(".xml");
    if (ext == std::string::npos) {
      return xml;
    }
    std::string patched = xml.substr(0, ext) + "_envpool.xml";
    std::ifstream stream(patched);
    return stream.good() ? patched : xml;
  }

 protected:
  mjModel* model_;
  mjData* data_{nullptr};
  mjtNum *init_qpos_{nullptr}, *init_qvel_{nullptr};
#ifdef ENVPOOL_TEST
  mjtNum *qpos0_{nullptr}, *qvel0_{nullptr};  // for align check
#endif
  int frame_skip_;
  int frame_stack_;
  bool post_constraint_;
  int max_episode_steps_, elapsed_step_;
  bool done_{true};
  std::unique_ptr<envpool::mujoco::OffscreenRenderer> renderer_;
  envpool::mujoco::FrameStackBuffer frame_stack_buffer_;
  envpool::mujoco::PixelFrameStackBuffer pixel_frame_stack_buffer_;
  const bool use_gym_camera_;
  std::optional<mjvCamera> gym_camera_;
  int render_width_, render_height_, render_camera_id_;
  std::vector<uint8_t> cached_render_;
  bool has_cached_render_{false};
  int cached_render_width_{0};
  int cached_render_height_{0};
  int cached_render_camera_id_{0};

 public:
  template <typename Config,
            bool kFromPixels = any_match<decltype("render_width"_),
                                         typename Config::Keys>::value>
  explicit MujocoEnv(const Config& config)
      : MujocoEnv(
            config["base_path"_] + "/mujoco/assets_gym/" + config["xml_file"_],
            config["frame_skip"_], config["post_constraint"_],
            config["max_episode_steps"_], config["frame_stack"_],
            config["gymnasium_v5_render_camera"_],
            RenderWidthOrDefault<kFromPixels>(config),
            RenderHeightOrDefault<kFromPixels>(config),
            RenderCameraIdOrDefault<kFromPixels>(config)) {}

  MujocoEnv(const std::string& xml, int frame_skip, bool post_constraint,
            int max_episode_steps, int frame_stack, bool use_gym_camera = false,
            int render_width = 84, int render_height = 84,
            int render_camera_id = -1)
      : xml_path_(ResolveXMLPath(xml)),
        model_(mj_loadXML(xml_path_.c_str(), nullptr, error_.data(), 1000)),
        frame_skip_(frame_skip),
        frame_stack_(frame_stack),
        post_constraint_(post_constraint),
        max_episode_steps_(max_episode_steps),
        elapsed_step_(max_episode_steps + 1),
        frame_stack_buffer_(frame_stack),
        pixel_frame_stack_buffer_(frame_stack),
        use_gym_camera_(use_gym_camera),
        render_width_(render_width),
        render_height_(render_height),
        render_camera_id_(render_camera_id) {
    if (model_ == nullptr) {
      throw std::runtime_error(error_.data());
    }
    if (frame_stack_ < 1) {
      throw std::invalid_argument("frame_stack must be greater than 0");
    }
    data_ = mj_makeData(model_);
    init_qpos_ = new mjtNum[model_->nq];
    init_qvel_ = new mjtNum[model_->nv];
#ifdef ENVPOOL_TEST
    qpos0_ = new mjtNum[model_->nq];
    qvel0_ = new mjtNum[model_->nv];
#endif
    std::memcpy(init_qpos_, data_->qpos, sizeof(mjtNum) * model_->nq);
    std::memcpy(init_qvel_, data_->qvel, sizeof(mjtNum) * model_->nv);
  }

  ~MujocoEnv() override {
    mj_deleteData(data_);
    mj_deleteModel(model_);
    delete[] init_qpos_;
    delete[] init_qvel_;
#ifdef ENVPOOL_TEST
    delete[] qpos0_;
    delete[] qvel0_;
#endif
  }

  void MujocoReset() {
    has_cached_render_ = false;
    mj_resetData(model_, data_);
    MujocoResetModel();
    mj_forward(model_, data_);
  }

  virtual void MujocoResetModel() {
    throw std::runtime_error("reset_model not implemented");
  }

  template <typename T>
  mjtNum MujocoStep(const TArray<T>& action, mjtNum ctrl_cost_weight) {
    const auto* values = static_cast<const T*>(action.Data());
    MujocoStep(values);
    // Penalize the supplied action even if the actuator clamps the control.
    mjtNum cost = 0;
    for (int i = 0; i < model_->nu; ++i) {
      cost += ctrl_cost_weight * values[i] * values[i];
    }
    return cost;
  }

  template <typename T>
  void MujocoStep(const T* action) {
    has_cached_render_ = false;
    for (int i = 0; i < model_->nu; ++i) {
      data_->ctrl[i] = action[i];
    }
    for (int i = 0; i < frame_skip_; ++i) {
      mj_step(model_, data_);
    }
    if (post_constraint_) {
      mj_rnePostConstraint(model_, data_);
    }
  }

  void RenderFresh(
      int width, int height, int camera_id, unsigned char* rgb,
      const mjvOption* options = nullptr,
      const envpool::mujoco::OffscreenRenderer::DecorateScene& decorate = {}) {
    const mjvCamera* camera_override = nullptr;
    if (camera_id == -1 && use_gym_camera_) {
      // Gymnasium 1.4 initializes the free camera at the first render and
      // keeps that view as the model moves.
      if (!gym_camera_) {
        envpool::mujoco::InitializeGymCamera(model_, data_,
                                             &gym_camera_.emplace());
        ConfigureCamera(&*gym_camera_);
      }
      camera_override = &*gym_camera_;
    }
    if (renderer_ == nullptr) {
      // The owned WGL context moves between workers while its window stays
      // on the window thread. Keep the context and model uploads per env.
      renderer_ = std::make_unique<envpool::mujoco::OffscreenRenderer>(
          envpool::mujoco::CameraPolicy::kGymLike,
          /*disable_auxiliary_visuals=*/false, /*share_cgl_context=*/false,
          /*prefer_offline_cgl_context=*/false, /*resize_offscreen=*/true,
          /*borrow_wgl_context=*/false);
    }
    renderer_->Render(model_, data_, width, height, camera_id, rgb,
                      camera_override, options, false, decorate);
  }

  bool CopyCachedRender(int width, int height, int camera_id,
                        unsigned char* rgb) const {
    if (!has_cached_render_ || cached_render_width_ != width ||
        cached_render_height_ != height ||
        cached_render_camera_id_ != camera_id) {
      return false;
    }
    std::memcpy(rgb, cached_render_.data(), cached_render_.size());
    return true;
  }

  void UpdateCachedRender(int width, int height, int camera_id,
                          const unsigned char* rgb) {
    std::size_t render_size = static_cast<std::size_t>(width) * height * 3;
    cached_render_.assign(rgb, rgb + render_size);
    has_cached_render_ = true;
    cached_render_width_ = width;
    cached_render_height_ = height;
    cached_render_camera_id_ = camera_id;
  }

  void Render(int width, int height, int camera_id,
              unsigned char* rgb) override {
    if (CopyCachedRender(width, height, camera_id, rgb)) {
      return;
    }
    RenderFresh(width, height, camera_id, rgb);
  }

  std::pair<int, int> RenderSize(int width, int height) const override {
    return {width > 0 ? width : 480, height > 0 ? height : 480};
  }

 protected:
  virtual void ConfigureCamera(mjvCamera*) const {}

  static void SetBodyCamera(mjvCamera* camera, int body, double distance,
                            double height) {
    camera->trackbodyid = body;
    camera->distance = distance;
    camera->lookat[0] = camera->lookat[1] = 0;
    camera->lookat[2] = height;
    camera->elevation = -20;
  }

  mjtNum* PrepareObservation(Array* target) {
    return frame_stack_buffer_.Prepare("obs", target);
  }

  void CommitObservation(Array* target, bool reset) {
    frame_stack_buffer_.Commit("obs", target, reset);
  }

  void AssignPixelObservation(Array* target, bool reset) {
    uint8_t* scratch = pixel_frame_stack_buffer_.Prepare(
        "obs:pixels", render_width_, render_height_);
    RenderFresh(render_width_, render_height_, render_camera_id_, scratch);
    UpdateCachedRender(render_width_, render_height_, render_camera_id_,
                       scratch);
    pixel_frame_stack_buffer_.Commit("obs:pixels", target, render_width_,
                                     render_height_, reset);
  }
};

}  // namespace mujoco_gym

#endif  // ENVPOOL_MUJOCO_GYM_MUJOCO_ENV_H_
