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

#ifndef ENVPOOL_MPE2_MPE2_H_
#define ENVPOOL_MPE2_MPE2_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/mpe2/model.h"

namespace mpe2 {

inline auto LookupTask(std::string_view name) {
  Variant variant = Variant::kStandard;
  if (name == "jaxmarl_crypto") {
    variant = Variant::kByteCrypto;
    name = "simple_crypto";
  } else if (name == "facmac_sum" || name == "facmac_min") {
    variant = name == "facmac_sum" ? Variant::kFacmacSum : Variant::kFacmacMin;
    name = "simple_tag";
  }
  for (const auto& t : kTasks) {
    if (name == t.id) {
      return std::pair{&t, Variant::kSuccessFirst};
    }
    if (name == t.name) {
      return std::pair{&t, variant};
    }
  }
  throw std::invalid_argument("Unknown MPE2 task: " + std::string(name));
}

template <typename Config>
Options ReadOptions(const Config& c) {
  auto [task, variant] = LookupTask(c["task"_]);
  Options o{task->task,          c["N"_],
            c["num_good"_],      c["num_adversaries"_],
            c["num_obstacles"_], c["num_food"_],
            c["num_forests"_],   c["num_collectors"_],
            c["num_deposits"_],  c["num_treasures"_]};
  o.agent_neighbors = c["num_agent_neighbors"_].value_or(-1);
  o.landmark_neighbors = c["num_landmark_neighbors"_].value_or(-1);
  o.radius = c["radius"_];
  o.masked = c["knn_mode"_] == "masked";
  o.variant = variant;
  o.landmark_range = c["landmark_range"_];
  o.local_ratio = c["local_ratio"_];
  o.continuous = c["continuous_actions"_];
  o.rescaling = c["dynamic_rescaling"_];
  o.curriculum = c["curriculum"_];
  o.terminate_on_success = c["terminate_on_success"_];
  o.benchmark = c["benchmark_data"_];
  return o;
}

template <bool Continuous>
class MPE2EnvFns {
 public:
  static auto DefaultConfig() {
    return MakeDict(
        "task"_.Bind(std::string("simple")), "N"_.Bind(-1),
        "num_good"_.Bind(-1), "num_adversaries"_.Bind(-1),
        "num_obstacles"_.Bind(-1), "num_food"_.Bind(-1),
        "num_forests"_.Bind(-1), "num_collectors"_.Bind(-1),
        "num_deposits"_.Bind(-1), "num_treasures"_.Bind(-1),
        "num_agent_neighbors"_.Bind(std::optional<int>{-1}),
        "num_landmark_neighbors"_.Bind(std::optional<int>{-1}),
        "radius"_.Bind(std::optional<double>{}),
        "knn_mode"_.Bind(std::string("compact")), "landmark_range"_.Bind(0.9),
        "local_ratio"_.Bind(0.5), "continuous_actions"_.Bind(Continuous),
        "dynamic_rescaling"_.Bind(true), "benchmark_data"_.Bind(false),
        "curriculum"_.Bind(false), "terminate_on_success"_.Bind(false));
  }
  template <typename Config>
  static auto StateSpec(const Config& c) {
    // TODO(core): represent heterogeneous per-player spaces directly. Until
    // then, padding and explicit role lengths preserve the upstream contract.
    auto o = ReadOptions(c);
    int full_size = 0;
    for (int p = 0; p < o.Players(); ++p) {
      full_size += o.ObservationSize(p);
    }
    auto common = MakeDict(
        "obs"_.Bind(Spec<float>({-1, o.MaxObservationSize()})),
        "info:state"_.Bind(Spec<float>({full_size})),
        "info:players.id"_.Bind(Spec<int>({-1})),
        "info:players.obs_size"_.Bind(Spec<int>({-1})),
        "info:players.action_size"_.Bind(Spec<int>({-1})),
        "info:players.action_mask"_.Bind(Spec<bool>({-1, o.MaxActionSize()})),
        "info:players.reward"_.Bind(Spec<double>({-1})),
        "info:players.benchmark"_.Bind(
            Spec<double>({-1, std::max(1, o.BenchmarkSize())})),
        "info:players.benchmark_size"_.Bind(Spec<int>({-1})));
#ifdef ENVPOOL_TEST
    return ConcatDict(
        common,
        MakeDict("info:snapshot"_.Bind(Spec<double>(
            {(o.Players() + o.Landmarks()) * (10 + o.Communication()) +
             3 * o.Players() + 2 + (o.Facmac() ? 2 * kCandidates : 0)}))));
#else
    return common;
#endif
  }
  template <typename Config>
  static auto ActionSpec(const Config& c) {
    auto o = ReadOptions(c);
    if constexpr (Continuous) {
      return MakeDict(
          "players.action"_.Bind(Spec<float>({-1, o.MaxActionSize()}, {0, 1})));
    } else {
      return MakeDict(
          "players.action"_.Bind(Spec<int>({-1}, {0, o.MaxActionSize() - 1})));
    }
  }
  template <typename Config>
  static int Configure(Config& c) {
    const auto& defaults = LookupTask(c["task"_]).first->defaults;
    std::array counts{&c["N"_],
                      &c["num_good"_],
                      &c["num_adversaries"_],
                      &c["num_obstacles"_],
                      &c["num_food"_],
                      &c["num_forests"_],
                      &c["num_collectors"_],
                      &c["num_deposits"_],
                      &c["num_treasures"_]};
    for (std::size_t i = 0; i < counts.size(); ++i) {
      if (*counts[i] == -1) {
        *counts[i] = defaults[i];
      }
    }
    Options o = ReadOptions(c);
    o.Validate();
    if (!o.masked && c["knn_mode"_] != "compact") {
      throw std::invalid_argument("knn_mode must be compact or masked");
    }
    if (o.continuous != Continuous) {
      throw std::invalid_argument("Invalid MPE2 action mode");
    }
    return o.Players();
  }
};

template <bool Continuous>
struct MPE2EnvSpec : FixedPlayerSpec<MPE2EnvFns<Continuous>> {
  using FixedPlayerSpec<MPE2EnvFns<Continuous>>::FixedPlayerSpec;
  const Options kOptions = ReadOptions(this->config);
};

template <bool Continuous>
class MPE2Env : public Env<MPE2EnvSpec<Continuous>>, public RenderableEnv {
  using Base = Env<MPE2EnvSpec<Continuous>>;

 public:
  using typename Base::Action;
  using typename Base::Spec;
  MPE2Env(const Spec& spec, int env_id)
      : Base(spec, env_id), model_(spec.kOptions, this->seed_) {}
  bool IsDone() override { return done_; }
  bool IsValidAction(const std::vector<Array>& batch, int,
                     const std::vector<int>& rows) const override {
    const auto& a = batch.back();
    for (int i = 0; i < model_.kOptions.Players(); ++i) {
      int size = model_.kOptions.ActionSize(i);
      if constexpr (Continuous) {
        const auto* row =
            static_cast<const float*>(a.Data()) + rows[i] * a.Shape(1);
        if (std::any_of(row, row + size,
                        [](float v) { return !std::isfinite(v); })) {
          return false;
        }
      } else {
        int move = static_cast<const int*>(a.Data())[rows[i]];
        if (move < 0 || move >= size) {
          return false;
        }
      }
    }
    return true;
  }
  void Reset() override {
    model_.Reset();
    WriteState();
  }
  void Step(const Action& action) override {
    int p = model_.kOptions.Players();
    std::vector<std::vector<double>> actions(p);
    for (int i = 0; i < p; ++i) {
      if constexpr (Continuous) {
        for (int j = 0; j < model_.kOptions.ActionSize(i); ++j) {
          actions[i].push_back(std::clamp(
              static_cast<double>(action["players.action"_](i, j)), 0.0, 1.0));
        }
      } else {
        int a = action["players.action"_][i];
        actions[i].push_back(a);
      }
    }
    model_.Step(actions);
    WriteState();
  }
  std::pair<int, int> RenderSize(int width, int height) const override {
    return {width > 0 ? width : 700, height > 0 ? height : 700};
  }
  void Render(int width, int height, int, unsigned char* rgb) override {
    auto size = RenderSize(width, height);
    mpe2::Render(model_, size.first, size.second, rgb);
  }

 private:
  Model model_;
  bool done_{true};
  void WriteState() {
    const bool reset = this->CurrentStep() == 0;
    const bool timeout = this->CurrentStep() >= this->CurrentMaxEpisodeSteps();
    const bool success =
        !reset && model_.Terminal() &&
        (!timeout || model_.kOptions.variant == Variant::kSuccessFirst);
    done_ = timeout || success;
    auto state = this->Allocate(model_.kOptions.Players());
    if (timeout) {
      state["trunc"_] = !success;
      state["discount"_].Fill(success ? 0.0f : 1.0f);
    }
    state["obs"_].Zero();
    state["info:players.benchmark"_].Zero();
    state["info:players.action_mask"_].Zero();
    int offset = 0;
    for (int i = 0; i < model_.kOptions.Players(); ++i) {
      auto obs = model_.Observation(i);
      auto benchmark = reset ? std::vector<double>{} : model_.Benchmark(i);
      state["info:players.id"_][i] = i;
      state["info:players.obs_size"_][i] = obs.size();
      state["info:players.action_size"_][i] = model_.kOptions.ActionSize(i);
      for (std::size_t j = 0; j < obs.size(); ++j) {
        state["obs"_](i, j) = static_cast<float>(obs[j]);
        state["info:state"_][offset++] = static_cast<float>(obs[j]);
      }
      for (int j = 0; j < model_.kOptions.ActionSize(i); ++j) {
        state["info:players.action_mask"_](i, j) = true;
      }
      state["reward"_][i] = static_cast<float>(model_.rewards[i]);
      state["info:players.reward"_][i] = model_.rewards[i];
      state["info:players.benchmark_size"_][i] = benchmark.size();
      for (std::size_t j = 0; j < benchmark.size(); ++j) {
        state["info:players.benchmark"_](i, j) = benchmark[j];
      }
    }
#ifdef ENVPOOL_TEST
    auto snapshot = model_.Snapshot();
    std::copy(snapshot.begin(), snapshot.end(),
              static_cast<double*>(state["info:snapshot"_].Data()));
#endif
  }
};

}  // namespace mpe2
#endif  // ENVPOOL_MPE2_MPE2_H_
