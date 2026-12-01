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

#ifndef ENVPOOL_MUJOCO_GYM_MO_REACHER_H_
#define ENVPOOL_MUJOCO_GYM_MO_REACHER_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <string>

#include "envpool/core/async_envpool.h"
#include "envpool/mujoco/gym/mujoco_env.h"

namespace mujoco_gym {

struct MOReacherFns {
  static auto DefaultConfig() { return MakeDict("mo_version"_.Bind(5)); }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    if (conf["mo_version"_] != 4 && conf["mo_version"_] != 5) {
      throw std::invalid_argument("MO-Reacher requires v4 or v5");
    }
    const mjtNum inf = std::numeric_limits<mjtNum>::infinity();
    return MakeDict(TerminationSpec(conf),
#ifdef ENVPOOL_TEST
                    "info:qvel0"_.Bind(Spec<mjtNum>({10})),
#endif
                    "obs"_.Bind(Spec<mjtNum>({6}, {-inf, inf})));
  }

  template <typename Config>
  static auto ActionSpec(const Config&) {
    return MakeDict("action"_.Bind(Spec<int>({-1}, {0, 8})));
  }

  template <typename Config>
  static auto RewardSpec(const Config&) {
    return Spec<float>({-1, 4}, {-1, 1});
  }
};

class MOReacher : public TimeLimitEnv<EnvSpec<MOReacherFns>>, public MujocoEnv {
 public:
  MOReacher(const Spec& spec, int id)
      : TimeLimitEnv(spec, id),
        MujocoEnv(spec.config["base_path"_] + "/mo_gymnasium/mo_reacher.xml", 2,
                  true, spec.config["max_episode_steps"_], 1),
        tip_(mj_name2id(model_, mjOBJ_BODY, "fingertip")) {
    for (int i = 0; i < 4; ++i) {
      auto name = "target" + std::to_string(i + 1);
      targets_[i] = mj_name2id(model_, mjOBJ_BODY, name.c_str());
    }
  }

  bool RenderCamera(mjvCamera* camera) override {
    camera->trackbodyid = 0;
    ApplyGymnasiumDefaultCameraId(camera);
    return true;
  }

  void MujocoResetModel() override {
    constexpr std::array<mjtNum, 10> pose{0, 3.1415 / 2, 0.14, 0, -0.14,
                                          0, 0,          0.14, 0, -0.14};
    std::copy(pose.begin(), pose.end(), data_->qpos);
    // v4 only zeroes the last target's velocity. v5 fixes all four targets.
    const int moving = spec_.config["mo_version"_] == 4 ? 8 : 2;
    std::uniform_real_distribution<> noise(-0.005, 0.005);
    for (int i = 0; i < moving; ++i) {
      data_->qvel[i] = noise(gen_);
    }
#ifdef ENVPOOL_TEST
    std::copy_n(data_->qvel, model_->nv, qvel0_);
#endif
  }

  void Reset() override {
    MujocoReset();
    auto state = Transition(0, false);
    state["reward"_].Fill(0);
    Observe(state);
  }

  void Step(const Action& action) override {
    auto state = Transition(0, false);
    const auto* tip = data_->xpos + 3 * tip_;
    for (int i = 0; i < 4; ++i) {
      const auto* target = data_->xpos + 3 * targets_[i];
      state["reward"_](0, i) =
          1 - 4 * std::hypot(tip[0] - target[0], tip[1] - target[1]);
    }
    const int a = action["action"_];
    const std::array torque{a / 3 - 1, a % 3 - 1};
    MujocoStep(torque.data());
    Observe(state);
  }

 private:
  int tip_;
  std::array<int, 4> targets_;

  void Observe(const State& state) const {
    for (int i = 0; i < 2; ++i) {
      state["obs"_][i] = std::cos(data_->qpos[i]);
      state["obs"_][i + 2] = std::sin(data_->qpos[i]);
      state["obs"_][i + 4] = 0.1 * data_->qvel[i];
    }
#ifdef ENVPOOL_TEST
    state["info:qvel0"_].Assign(qvel0_, model_->nv);
#endif
  }
};

}  // namespace mujoco_gym

#endif  // ENVPOOL_MUJOCO_GYM_MO_REACHER_H_
