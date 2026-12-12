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

#ifndef ENVPOOL_PETTINGZOO_MULTIWALKER_H_
#define ENVPOOL_PETTINGZOO_MULTIWALKER_H_

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "envpool/box2d/bipedal_walker_env.h"
#include "envpool/box2d/utils.h"
#include "envpool/pettingzoo/game.h"

namespace pettingzoo {

class Multiwalker : public Game,
                    private box2d::WalkerWorld,
                    private b2ContactListener {
 public:
  using Obs = float;
  static constexpr bool kContinuous = true;
  static constexpr bool kSnapshot = true;
  bool OnTimeLimit() override {
    if (terminate_at_limit_) {
      Finish();
    }
    return !terminate_at_limit_;
  }
  static auto DefaultConfig() {
    return MakeDict(
        "n_walkers"_.Bind(3), "position_noise"_.Bind(0.001),
        "angle_noise"_.Bind(0.001), "forward_reward"_.Bind(1.0),
        "terminate_reward"_.Bind(-100.0), "fall_reward"_.Bind(-10.0),
        "shared_reward"_.Bind(true), "terminate_on_fall"_.Bind(true),
        "remove_on_fall"_.Bind(true), "terrain_length"_.Bind(kTerrainLength));
  }
  template <class C>
  static int Configure(const C& c) {
    if (c["n_walkers"_] < 1 || c["terrain_length"_] < 2 ||
        c["position_noise"_] < 0 || c["angle_noise"_] < 0) {
      throw std::invalid_argument("Invalid Multiwalker configuration");
    }
    return c["n_walkers"_];
  }
  template <class C>
  static int Actions(const C&) {
    return 4;
  }
  template <class C>
  static auto Observation(const C&) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    return Spec<Obs>({-1, 31}, {-inf, inf});
  }
  template <class C>
  static int SnapshotSize(const C& c) {
    int length = c["terrain_length"_];
    return 1 + length + (length / 20) * 10 + 7 * c["n_walkers"_];
  }

  template <class C>
  Multiwalker(const C& c, int seed)
      : Game(c["n_walkers"_], {600, 400}),
        gen_(seed),
        length_(c["terrain_length"_]),
        position_noise_(c["position_noise"_]),
        angle_noise_(c["angle_noise"_]),
        forward_(c["forward_reward"_]),
        terminate_(c["terminate_reward"_]),
        fall_(c["fall_reward"_]),
        shared_(c["shared_reward"_]),
        stop_(c["terminate_on_fall"_]),
        remove_(c["remove_on_fall"_]),
        terminate_at_limit_(c["task"_] == "sisl/multiwalker-v9"),
        package_length_(8 * players / 1.75),
        // PettingZoo recreates all walkers from the same seed on every reset.
        force_(box2d::RandUniform(-kInitialRandom, kInitialRandom)(gen_)),
        walkers_(players),
        fallen_(players),
        shaping_(players),
        obs_(players * 31) {}

  void Reset();
  void Step(const float* actions);
  void Observe(float* out) const { std::copy(obs_.begin(), obs_.end(), out); }
  void Snapshot(double* out) const;
  cv::Mat Draw();

 private:
  void BeginContact(b2Contact* contact) override;
  void EndContact(b2Contact* contact) override;
  void Update(bool reset);

  std::mt19937 gen_;
  std::normal_distribution<double> normal_;
  int length_;
  double position_noise_, angle_noise_, forward_, terminate_, fall_;
  bool shared_, stop_, remove_, terminate_at_limit_;
  double package_length_;
  float force_;
  std::vector<Walker> walkers_;
  std::vector<bool> fallen_;
  std::vector<double> shaping_;
  std::vector<float> obs_;
  b2Body* package_ = nullptr;
  double previous_x_ = 0;
  bool dropped_ = false;
  double scroll_ = 0;
  int scan_ = 0;
#ifdef ENVPOOL_TEST
  std::vector<double> noise_;
#endif
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_MULTIWALKER_H_
