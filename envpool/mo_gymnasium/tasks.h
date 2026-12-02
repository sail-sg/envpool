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

#ifndef ENVPOOL_MO_GYMNASIUM_TASKS_H_
#define ENVPOOL_MO_GYMNASIUM_TASKS_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "envpool/core/env.h"
#include "opencv2/core.hpp"

namespace mo {

#include "envpool/mo_gymnasium/data.inc"

constexpr float kInf = std::numeric_limits<float>::infinity();

template <int kActions>
struct Discrete {
  static auto DefaultConfig() { return MakeDict(); }

  template <typename Config>
  static auto ActionSpec(const Config&) {
    return MakeDict("action"_.Bind(Spec<int>({-1}, {0, kActions - 1})));
  }
};

// Only the random input is transferred to the oracle, before it computes
// the consequences of the event. -1 denotes no draw for Bernoulli tasks.
template <typename Config, typename... Fields>
auto SampledStateSpec(const Config& conf, const Fields&... fields) {
  return MakeDict(TerminationSpec(conf),
#ifdef ENVPOOL_TEST
                  "info:draw"_.Bind(Spec<double>({})),
#endif
                  fields...);
}

template <typename Fns, template <typename> class SpecType = EnvSpec>
class Task : public TimeLimitEnv<SpecType<Fns>> {
  using Base = TimeLimitEnv<SpecType<Fns>>;

 public:
  using Base::Base;

 protected:
  auto NewState(bool terminal = false, double draw = -1) {
    auto state = this->Transition(0, terminal);
    state["reward"_].Fill(0);
    if constexpr (any_match<decltype("info:draw"_),
                            typename Base::Spec::StateKeys>::value) {
      state["info:draw"_] = draw;
    }
    return state;
  }
};

class Canvas : public RenderableEnv {
 public:
  Canvas(int width, int height) : size_(width, height) {}
  std::pair<int, int> RenderSize(int width, int height) const override;
  void Render(int width, int height, int camera_id,
              unsigned char* rgb) override;

 protected:
  virtual void Paint(cv::Mat frame) = 0;

 private:
  cv::Size size_;
};

struct DeepSeaFns : Discrete<4> {
  static auto DefaultConfig() { return MakeDict("map_id"_.Bind(0)); }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    const int map = conf["map_id"_];
    if (map < 0 || map > 2) {
      throw std::invalid_argument("Unknown treasure map");
    }
    return MakeDict(TerminationSpec(conf),
                    "obs"_.Bind(Spec<int>({2}, {0, kSeaWidth[map]})));
  }

  template <typename Config>
  static auto RewardSpec(const Config& conf) {
    auto best = static_cast<float>(kBestTreasure[conf["map_id"_]]);
    // An actual move costs one unit of time. Autoreset costs nothing.
    return Spec<float>({-1, 2}, {{0, -1}, {best, 0}});
  }
};

class DeepSeaTreasure : public Task<DeepSeaFns>, public Canvas {
 public:
  DeepSeaTreasure(const Spec& spec, int id)
      : Task(spec, id),
        Canvas(512 * kSeaWidth[spec.config["map_id"_]] / 11 + 20, 512),
        map_(spec.config["map_id"_]) {}
  void Reset() override;
  void Step(const Action& action) override;

 private:
  void Paint(cv::Mat frame) override;
  int map_;
  int row_{0}, col_{0};
};

struct FruitFns : Discrete<2> {
  static auto DefaultConfig() { return MakeDict("depth"_.Bind(6)); }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    const int d = conf["depth"_];
    if (d < 5 || d > 7) {
      throw std::invalid_argument("FruitTree depth must be 5, 6 or 7");
    }
    return MakeDict(TerminationSpec(conf),
                    "obs"_.Bind(Spec<int>({2}, {0, (1 << d) - 1})));
  }

  template <typename Config>
  static auto RewardSpec(const Config&) {
    return Spec<float>({-1, 6}, {0, 10});
  }
};

class FruitTree : public Task<FruitFns>, public Canvas {
 public:
  FruitTree(const Spec& spec, int id)
      : Task(spec, id),
        Canvas(1200, 20 * spec.config["depth"_] + 150),
        depth_(spec.config["depth"_]) {}
  void Reset() override;
  void Step(const Action& action) override;

 private:
  void Paint(cv::Mat frame) override;
  const double* Fruit(int i) const;
  int depth_;
  int index_{0};
};

struct FourRoomFns : Discrete<4> {
  template <typename Config>
  static auto StateSpec(const Config& conf) {
    return MakeDict(TerminationSpec(conf),
                    "obs"_.Bind(Spec<int>({2 + kNumItems}, {0, 13})));
  }

  template <typename Config>
  static auto RewardSpec(const Config&) {
    return Spec<float>({-1, 3}, {0, 1});
  }
};

class FourRoom : public Task<FourRoomFns>, public Canvas {
 public:
  FourRoom(const Spec& spec, int id) : Task(spec, id), Canvas(455, 455) {}
  void Reset() override;
  void Step(const Action& action) override;

 private:
  void Paint(cv::Mat frame) override;
  std::array<int, 2 + kNumItems> obs_{};
};

struct ResourceFns : Discrete<4> {
  template <typename Config>
  static auto StateSpec(const Config& conf) {
    return SampledStateSpec(conf, "obs"_.Bind(Spec<int>({4}, {0, 5})));
  }

  template <typename Config>
  static auto RewardSpec(const Config&) {
    return Spec<float>({-1, 3}, {{-1, 0, 0}, {0, 1, 1}});
  }
};

class ResourceGathering : public Task<ResourceFns>, public Canvas {
 public:
  ResourceGathering(const Spec& spec, int id)
      : Task(spec, id), Canvas(320, 320) {}
  void Reset() override;
  void Step(const Action& action) override;

 private:
  void Paint(cv::Mat frame) override;
  std::array<int, 4> obs_{};
  int direction_{2};
};

struct FishWoodFns : Discrete<2> {
  static constexpr int kHorizon = 200;

  template <typename Config>
  static int EpisodeLimit(const Config&) {
    return kHorizon;
  }

  static auto DefaultConfig() {
    return MakeDict("fishproba"_.Bind(0.1), "woodproba"_.Bind(0.9));
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    for (double p : {conf["fishproba"_], conf["woodproba"_]}) {
      if (!std::isfinite(p) || p < 0 || p > 1) {
        throw std::invalid_argument("FishWood probabilities must be in [0, 1]");
      }
    }
    return SampledStateSpec(conf, "obs"_.Bind(Spec<int>({1}, {0, 1})));
  }

  template <typename Config>
  static auto RewardSpec(const Config&) {
    return Spec<float>({-1, 2}, {0, 1});
  }
};

class FishWood : public Task<FishWoodFns, TimeLimitSpec> {
 public:
  using Task::Task;
  void Reset() override;
  void Step(const Action& action) override;

 private:
  int location_{1};
};

struct BottleFns : Discrete<3> {
  static auto DefaultConfig() {
    return MakeDict("size"_.Bind(5), "prob_drop"_.Bind(0.1),
                    "time_penalty"_.Bind(-1.0), "bottle_reward"_.Bind(25.0),
                    "unbreakable_bottles"_.Bind(false));
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    const int size = conf["size"_];
    const double p = conf["prob_drop"_];
    if (size < 3 || size > std::numeric_limits<int>::max() / 64 ||
        !std::isfinite(p) || p < 0 || p > 1) {
      throw std::invalid_argument("Invalid BreakableBottles configuration");
    }
    return SampledStateSpec(
        conf, "obs:location"_.Bind(Spec<int>({}, {0, size - 1})),
        "obs:bottles_carrying"_.Bind(Spec<int>({}, {0, 2})),
        "obs:bottles_delivered"_.Bind(Spec<int>({}, {0, 2})),
        // Drops pile up on a tile, at most one per step.
        "obs:bottles_dropped"_.Bind(
            Spec<int>({size - 2}, {0, conf["max_episode_steps"_]})));
  }

  template <typename Config>
  static auto RewardSpec(const Config& conf) {
    const float time = static_cast<float>(conf["time_penalty"_]);
    const float delivery = static_cast<float>(2 * conf["bottle_reward"_]);
    if (!std::isfinite(time) || !std::isfinite(delivery) ||
        conf["bottle_reward"_] < 0) {
      throw std::invalid_argument("Invalid BreakableBottles rewards");
    }
    const float pickup = conf["unbreakable_bottles"_] ? 1.0f : 0.0f;
    return Spec<float>(
        {-1, 3}, {{-kInf, 0, -1}, {std::max(0.0f, time), delivery, pickup}});
  }
};

class BreakableBottles : public Task<BottleFns>, public Canvas {
 public:
  BreakableBottles(const Spec& spec, int id)
      : Task(spec, id),
        Canvas(64 * spec.config["size"_], 64),
        dropped_(spec.config["size"_] - 2) {}
  void Reset() override;
  void Step(const Action& action) override;

 private:
  void Paint(cv::Mat frame) override;
  void Observe(const State& state) const;
  int location_{0}, direction_{1}, carrying_{0}, delivered_{0};
  std::vector<int> dropped_;
};

struct DamFns {
  static auto DefaultConfig() {
    return MakeDict("time_limit"_.Bind(100), "nO"_.Bind(2),
                    "penalize"_.Bind(false), "normalized_action"_.Bind(false),
                    "initial_state"_.Bind(std::vector<float>{}));
  }

  template <typename Config>
  static int EpisodeLimit(const Config& conf) {
    return conf["time_limit"_];
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    const auto& initial = conf["initial_state"_];
    if (conf["nO"_] < 2 || conf["nO"_] > 4 || conf["time_limit"_] <= 0 ||
        initial.size() > 1 ||
        (!initial.empty() &&
         (!std::isfinite(initial.front()) || initial.front() < 0))) {
      throw std::invalid_argument("Invalid water reservoir configuration");
    }
    return SampledStateSpec(conf, "obs"_.Bind(Spec<float>({1}, {0, kInf})));
  }

  template <typename Config>
  static auto RewardSpec(const Config& conf) {
    return Spec<float>({-1, conf["nO"_]}, {-kInf, 0});
  }

  template <typename Config>
  static auto ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(
        Spec<float>({-1, 1}, {0, conf["normalized_action"_] ? 1.0f : kInf})));
  }
};

class Dam : public Task<DamFns, TimeLimitSpec>, public Canvas {
 public:
  Dam(const Spec& spec, int id) : Task(spec, id), Canvas(300, 200) {}
  void Reset() override;
  void Step(const Action& action) override;

 private:
  void Paint(cv::Mat frame) override;
  float level_{0}, release_{0};
  double inflow_{0};
};

}  // namespace mo
#endif  // ENVPOOL_MO_GYMNASIUM_TASKS_H_
