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

#ifndef ENVPOOL_MO_GYMNASIUM_MINECART_H_
#define ENVPOOL_MO_GYMNASIUM_MINECART_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <random>
#include <utility>
#include <vector>

#include "envpool/mo_gymnasium/tasks.h"

namespace mo {

inline float CartFuelReward(int action, int frames) {
  double fuel = -0.005;
  if (action == 0) {
    fuel -= 0.05;
  } else if (action == 3) {
    fuel -= 0.025;
  }
  return static_cast<float>(frames * fuel);
}

template <bool kRgb>
struct MinecartFns : Discrete<6> {
  static auto DefaultConfig() {
    return MakeDict("frame_skip"_.Bind(4), "incremental_frame_skip"_.Bind(true),
                    "deterministic"_.Bind(false));
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    if (conf["frame_skip"_] < 1) {
      throw std::invalid_argument("frame_skip must be positive");
    }
    auto obs = [] {
      if constexpr (kRgb) {
        return Spec<std::uint8_t>({480, 480, 3}, {0, 255});
      } else {
        return Spec<float>({7}, {-1, 1});
      }
    };
    return MakeDict(TerminationSpec(conf),
#ifdef ENVPOOL_TEST
                    "info:rotations"_.Bind(Spec<int>({std::size(kMines)})),
                    "info:noise"_.Bind(Spec<double>({conf["frame_skip"_], 2})),
#endif
                    "obs"_.Bind(obs()));
  }

  template <typename Config>
  static auto RewardSpec(const Config& conf) {
    // Mining consumes the most fuel. At 19+ frames it exceeds the
    // upstream space's one-unit allowance.
    const float low = std::min(-1.0f, CartFuelReward(0, conf["frame_skip"_]));
    return Spec<float>({-1, 3}, {{0, 0, low}, {kCapacity, kCapacity, 0}});
  }
};

class Cart : public Canvas {
 protected:
  Cart(int skip, bool incremental, bool deterministic, std::mt19937& gen);
  void ResetCart();
  std::pair<bool, std::array<float, 3>> Advance(int a, std::mt19937& gen);
  void Observe(const TArray<float>& obs) const;

  std::array<int, std::size(kMines)> rotations_;
#ifdef ENVPOOL_TEST
  std::vector<double> noise_;
#endif

 private:
  void Paint(cv::Mat frame) override;
  void Move();
  void Mine(std::mt19937& gen, int substep);
  cv::Mat background_;
  int skip_;
  bool incremental_, deterministic_, departed_{false};
  double x_{0}, y_{0}, speed_{0}, angle_{45};
  std::array<double, 2> ore_{};
};

template <bool kRgb>
class Minecart : public Task<MinecartFns<kRgb>>, public Cart {
  using Base = Task<MinecartFns<kRgb>>;

 public:
  Minecart(const typename Base::Spec& spec, int id)
      : Base(spec, id),
        Cart(spec.config["frame_skip"_], spec.config["incremental_frame_skip"_],
             spec.config["deterministic"_], this->gen_) {}

  void Reset() override {
    ResetCart();
    Write(this->NewState());
  }

  void Step(const typename Base::Action& action) override {
    const auto [terminal, reward] = Advance(action["action"_], this->gen_);
    auto state = this->NewState(terminal);
    state["reward"_].Assign(reward.data(), reward.size());
    Write(state);
  }

 private:
  void Write(const typename Base::State& state) {
    if constexpr (kRgb) {
      Render(480, 480, -1, static_cast<unsigned char*>(state["obs"_].Data()));
    } else {
      Observe(state["obs"_]);
    }
#ifdef ENVPOOL_TEST
    state["info:rotations"_].Assign(rotations_.data(), rotations_.size());
    state["info:noise"_].Assign(noise_.data(), noise_.size());
#endif
  }
};

}  // namespace mo
#endif  // ENVPOOL_MO_GYMNASIUM_MINECART_H_
