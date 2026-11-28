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

#ifndef ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_VELOCITY_H_
#define ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_VELOCITY_H_

#include <cmath>
#include <stdexcept>
#include <tuple>

#include "envpool/mujoco/safety_gymnasium/scene.h"

namespace safety_gymnasium {

template <typename GymFns>
struct VelocityFns {
  static auto DefaultConfig() {
    return ConcatDict(GymFns::DefaultConfig(),
                      MakeDict("velocity_threshold"_.Bind(1.0),
                               "planar_velocity"_.Bind(false)));
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    const double limit = conf["velocity_threshold"_];
    if (!std::isfinite(limit) || limit <= 0 || conf["frame_skip"_] <= 0 ||
        conf["max_num_players"_] != 1) {
      throw std::invalid_argument(
          "Invalid Safety-Gymnasium velocity configuration");
    }
    auto spec =
        ConcatDict(GymFns::StateSpec(conf),
                   MakeDict("info:cost"_.Bind(Spec<double>({}, {0, 1}))));
    if constexpr (any_match<decltype("info:y_velocity"_),
                            typename decltype(spec)::Keys>::value) {
      return ConcatDict(
          spec, MakeDict("info:forward_reward"_.Bind(Spec<double>({}))));
    } else {
      return spec;
    }
  }

  template <typename Config>
  static auto ActionSpec(const Config& conf) {
    // Gymnasium v4 advertises float32 controls and uses double precision
    // internally. Keep the existing Gym task's control bounds.
    const auto action = GymFns::ActionSpec(conf)["action"_];
    const auto [low, high] = action.bounds;
    return MakeDict("action"_.Bind(Spec<float>(
        action.shape, {static_cast<float>(low), static_cast<float>(high)})));
  }
};

template <typename GymFns, template <typename, bool> class GymEnv>
class VelocityEnv : public GymEnv<EnvSpec<VelocityFns<GymFns>>, false> {
  using Base = GymEnv<EnvSpec<VelocityFns<GymFns>>, false>;

 public:
  using typename Base::Spec;

  VelocityEnv(const Spec& spec, int id) : Base(spec, id) {
    this->model_->light_castshadow[0] = 0;
  }

  void Render(int width, int height, int camera_id,
              unsigned char* rgb) override {
    this->RenderFresh(
        width, height, camera_id, rgb, nullptr, [&](mjvScene* scene) {
          if (this->CurrentStep() <= 0) {
            return;
          }
          const int torso = mj_name2id(this->model_, mjOBJ_BODY, "torso");
          Vec3 pos;
          mju_copy3(pos.data(), this->data_->xpos + 3 * torso);
          pos[2] += 0.6;
          const double threshold = this->spec_.config["velocity_threshold"_];
          if (speed_ > threshold) {
            Sphere(scene, pos.data(), 0.2, {0.5f, 0, 0, 0.5f});
          } else {
            const auto scale = static_cast<float>(1 - speed_ / threshold);
            Sphere(scene, pos.data(), 0.2,
                   {0.2f * scale, 0.8f * scale, 0.2f * scale, 0.5f * scale});
          }
        });
  }

 private:
  double speed_{0};

  typename Base::State VelocityTransition(float reward, bool terminated,
                                          mjtNum vx, mjtNum vy) override {
    auto state = Base::VelocityTransition(reward, terminated, vx, vy);
    const auto& config = this->spec_.config;
    speed_ = config["planar_velocity"_] ? std::hypot(vx, vy) : vx;
    state["info:cost"_] =
        static_cast<double>(speed_ > config["velocity_threshold"_]);
    if constexpr (any_match<decltype("info:forward_reward"_),
                            typename Spec::StateKeys>::value) {
      state["info:forward_reward"_] = vx * config["forward_reward_weight"_];
    }
    return state;
  }
};

}  // namespace safety_gymnasium

#endif  // ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_VELOCITY_H_
