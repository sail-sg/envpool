/*
 * Copyright 2021 Garena Online Private Limited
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

#ifndef ENVPOOL_CORE_ENV_H_
#define ENVPOOL_CORE_ENV_H_

#include <memory>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "envpool/core/env_spec.h"
#include "envpool/core/state_buffer_queue.h"

class RenderableEnv {
 public:
  virtual ~RenderableEnv() = default;

  virtual std::pair<int, int> RenderSize(int width, int height) const = 0;

  virtual void Render(int width, int height, int camera_id,
                      unsigned char* rgb) = 0;
};

template <typename Dtype>
struct InitializeHelper {
  static void Init(Array* arr) {}
};

template <typename Dtype>
struct InitializeHelper<Container<Dtype>> {
  static void Init(Array* arr) {
    auto* carr = reinterpret_cast<Container<Dtype>*>(arr->Data());
    for (std::size_t i = 0; i < arr->size; ++i) {
      new (carr + i) Container<Dtype>(nullptr);
    }
  }
};

template <typename Spec>
void InplaceInitialize(const Spec& spec, Array* arr) {
  InitializeHelper<typename Spec::dtype>::Init(arr);
}

template <typename SpecTuple>
struct SpecToTArray;

template <typename... Args>
struct SpecToTArray<std::tuple<Args...>> {
  using Type = std::tuple<TArray<typename Args::dtype>...>;
};

/**
 * Single RL environment abstraction.
 */
template <typename EnvSpec>
class Env {
 protected:
  int max_num_players_;
  const EnvSpec& spec_;
  int env_id_, seed_;
  std::mt19937 gen_;
  bool force_reset_{false};

 private:
  StateBufferQueue* sbq_;
  int order_, current_step_{-1};
  StateBuffer::WritableSlice slice_;
  // for parsing single env action from input action batch
  std::shared_ptr<std::vector<Array>> action_batch_;
  std::vector<Array> raw_action_;
  int env_index_;
  std::vector<int> player_rows_;

 public:
  using Spec = EnvSpec;
  // Single-player tasks can reject non-finite continuous controls before
  // dispatch without allocating player groups or locking match state.
  static constexpr bool kCheckFiniteActions = false;
  using State =
      Dict<typename EnvSpec::StateKeys,
           typename SpecToTArray<typename EnvSpec::StateSpec::Values>::Type>;
  using Action =
      Dict<typename EnvSpec::ActionKeys,
           typename SpecToTArray<typename EnvSpec::ActionSpec::Values>::Type>;

  static int ResolveSeed(const EnvSpec& spec, int env_id) {
    const auto& env_seed = spec.config["env_seed"_];
    if (!env_seed.empty()) {
      CHECK_EQ(env_seed.size(),
               static_cast<std::size_t>(spec.config["num_envs"_]))
          << "`env_seed` must contain exactly one seed for each env";
      return env_seed.at(env_id);
    }
    return spec.config["seed"_] + env_id;
  }

  Env(const EnvSpec& spec, int env_id)
      : max_num_players_(spec.config["max_num_players"_]),
        spec_(spec),
        env_id_(env_id),
        seed_(ResolveSeed(spec, env_id)),
        gen_(seed_) {
    slice_.done_write = [] { LOG(INFO) << "Use `Allocate` to write state."; };
  }

  virtual ~Env() = default;

  // Fixed-slot environments can validate controls for live players before
  // any action in the batch reaches a worker.
  virtual bool IsValidAction(const std::vector<Array>&, int,
                             const std::vector<int>&) const {
    return true;
  }

  void SetAction(std::shared_ptr<std::vector<Array>> action_batch,
                 int env_index, std::vector<int> player_rows) {
    action_batch_ = std::move(action_batch);
    env_index_ = env_index;
    player_rows_ = std::move(player_rows);
  }

  void ParseAction() {
    raw_action_.clear();
    // Single-player pools use the environment index directly. Otherwise
    // the sender has already grouped the player rows in input order.
    int start = env_index_;
    int end = start + 1;
    bool contiguous = true;
    if (max_num_players_ > 1 || !player_rows_.empty()) {
      start = player_rows_.empty() ? 0 : player_rows_.front();
      end = player_rows_.empty() ? 0 : player_rows_.back() + 1;
      contiguous = player_rows_.size() == static_cast<std::size_t>(end - start);
    }
    for (std::size_t i = 0; i < action_batch_->size(); ++i) {
      const auto& array = (*action_batch_)[i];
      const auto& spec = spec_.action_shapes[i];
      if (!spec.IsPlayer()) {
        raw_action_.emplace_back(array[env_index_]);
      } else if (contiguous) {
        raw_action_.emplace_back(array.Slice(start, end));
      } else {
        auto shape = spec;
        shape.shape[0] = player_rows_.size();
        Array gathered(shape);
        for (std::size_t j = 0; j < player_rows_.size(); ++j) {
          gathered[j].Assign(array[player_rows_[j]]);
        }
        raw_action_.emplace_back(std::move(gathered));
      }
    }
  }

  void EnvStep(StateBufferQueue* sbq, int order, bool reset, bool force_reset) {
    PreProcess(sbq, order, reset, force_reset);
    if (reset) {
      Reset();
    } else {
      ParseAction();
      Step(Action(std::move(raw_action_)));
      raw_action_.clear();
    }
    PostProcess();
  }

  virtual void Reset() { throw std::runtime_error("reset not implemented"); }
  virtual void Step(const Action& action) {
    throw std::runtime_error("step not implemented");
  }
  virtual bool IsDone() { throw std::runtime_error("is_done not implemented"); }

 protected:
  int CurrentStep() const { return current_step_; }

  // Same-step autoreset implementations publish the terminal transition before
  // restarting this counter for the next external action.
  void ResetStepCount() { current_step_ = 0; }

  virtual int CurrentMaxEpisodeSteps() const {
    return spec_.config["max_episode_steps"_];
  }

  void PreProcess(StateBufferQueue* sbq, int order, bool reset,
                  bool force_reset) {
    sbq_ = sbq;
    order_ = order;
    force_reset_ = force_reset;
    if (reset) {
      current_step_ = 0;
    } else {
      ++current_step_;
    }
  }

  void PostProcess() {
    slice_.done_write();
    // action_batch_.reset();
  }

  State Allocate(int player_num = 1) {
    return Allocate(player_num, current_step_);
  }

  // A life reset restarts step_type but can preserve the game clock.
  State Allocate(int player_num, int elapsed_step) {
    slice_ = sbq_->Allocate(player_num, order_);
    State state(slice_.arr);
    bool done = IsDone();
    int max_episode_steps = CurrentMaxEpisodeSteps();
    state["done"_] = done;
    state["discount"_].Fill(static_cast<float>(!done));
    // dm_env.StepType.FIRST == 0
    // dm_env.StepType.MID == 1
    // dm_env.StepType.LAST == 2
    int step_type = 1;
    if (current_step_ == 0) {
      step_type = 0;
    } else if (done) {
      step_type = 2;
    }
    state["step_type"_] = step_type;
    state["trunc"_] = done && (elapsed_step >= max_episode_steps);
    state["info:env_id"_] = env_id_;
    state["elapsed_step"_] = elapsed_step;
    int* player_env_id(static_cast<int*>(state["info:players.env_id"_].Data()));
    for (int i = 0; i < player_num; ++i) {
      player_env_id[i] = env_id_;
    }
    // Inplace initialize all container fields
    int i = 0;
    std::apply(
        [&](auto&&... spec) {
          (InplaceInitialize(spec, &slice_.arr[i++]), ...);
        },
        spec_.state_spec.AllValues());
    return state;
  }
};

// TimeLimitEnv tasks can terminate and reach the step limit on the same step.
template <typename Config>
auto TerminationSpec(const Config& conf, bool automatic_limit = false) {
  if (conf["max_episode_steps"_] < (automatic_limit ? 0 : 1)) {
    throw std::invalid_argument("max_episode_steps must be positive");
  }
  return "terminated"_.Bind(Spec<bool>({}));
}

// Tasks with a shared episode limit and TerminationSpec in their StateSpec.
template <typename Spec>
class TimeLimitEnv : public Env<Spec> {
 public:
  using Env<Spec>::Env;
  bool IsDone() override { return done_; }

 protected:
  auto Transition(float reward, bool terminated, int players = 1) {
    return TransitionAtStep(this->CurrentStep(), reward, terminated, players);
  }

  auto TransitionAtStep(int elapsed_step, float reward, bool terminated,
                        int players = 1) {
    done_ = terminated || elapsed_step >= this->CurrentMaxEpisodeSteps();
    auto state = this->Allocate(players, elapsed_step);
    state["reward"_].Fill(reward);
    state["terminated"_] = terminated;
    state["discount"_].Fill(terminated ? 0.0f : 1.0f);
    return state;
  }

 private:
  bool done_{true};
};

#endif  // ENVPOOL_CORE_ENV_H_
