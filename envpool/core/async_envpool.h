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

#ifndef ENVPOOL_CORE_ASYNC_ENVPOOL_H_
#define ENVPOOL_CORE_ASYNC_ENVPOOL_H_

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "ThreadPool.h"
#include "envpool/core/action_buffer_queue.h"
#include "envpool/core/array.h"
#include "envpool/core/env.h"
#include "envpool/core/envpool.h"
#include "envpool/core/spec.h"
#include "envpool/core/state_buffer_queue.h"

// Group once before dispatch. Workers must use the same mapping that was
// checked here, even if the caller reuses the input arrays after Send.
inline std::vector<std::vector<int>> GroupPlayerActions(
    const std::vector<Array>& action, const std::vector<ShapeSpec>& shapes,
    int players, std::size_t num_envs) {
  const auto& env_ids = action[0];
  const auto& player_ids = action[1];
  int rows = 1;
  for (std::size_t i = 2; i < shapes.size(); ++i) {
    const auto& spec = shapes[i];
    const auto& a = action[i];
    bool per_player = spec.IsPlayer();
    if (per_player) {
      rows = players;
    }
    // Dynamic pools may submit a prefix of a preallocated action buffer.
    auto count = per_player ? player_ids.size : env_ids.size;
    if (a.ndim == 0 || a.Shape(0) < count ||
        (players > 0 && a.Shape(0) != count) ||
        !std::equal(a.Shape().begin() + 1, a.Shape().end(),
                    spec.shape.begin() + (per_player ? 1 : 0),
                    spec.shape.end())) {
      throw std::invalid_argument("Invalid action batch shape");
    }
  }
  if (player_ids.ndim != 1 ||
      (players > 0 && player_ids.size != env_ids.size * rows)) {
    throw std::invalid_argument("Invalid number of player actions");
  }
  std::vector<int> index(num_envs, -1);
  const auto* env = static_cast<const int*>(env_ids.Data());
  const auto* player = static_cast<const int*>(player_ids.Data());
  std::vector<std::vector<int>> groups(env_ids.size);
  for (std::size_t i = 0; i < env_ids.size; ++i) {
    index[env[i]] = i;
  }
  for (std::size_t i = 0; i < player_ids.size; ++i) {
    int id = player[i];
    if (static_cast<std::size_t>(id) >= num_envs || index[id] < 0) {
      throw std::invalid_argument("Invalid players.env_id for action batch");
    }
    auto& group = groups[index[id]];
    group.push_back(i);
    if (players > 0 && group.size() > static_cast<std::size_t>(rows)) {
      throw std::invalid_argument("Too many player actions for an environment");
    }
  }
  return groups;
}

/**
 * Async EnvPool
 *
 * batch-action -> action buffer queue -> threadpool -> state buffer queue
 *
 * ThreadPool is tailored with EnvPool, so here we don't use the existing
 * third_party ThreadPool (which is really slow).
 */
template <typename Env>
class AsyncEnvPool : public EnvPool<typename Env::Spec> {
 public:
  using Spec = typename Env::Spec;
  using Action = typename Env::Action;
  using State = typename Env::State;
  using ActionSlice = typename ActionBufferQueue::ActionSlice;

 protected:
  std::size_t num_envs_;
  std::size_t batch_;
  std::size_t max_num_players_;
  std::size_t num_threads_;
  bool is_sync_;
  std::atomic<std::size_t> stepping_env_num_;
  std::vector<std::thread> workers_;
  std::unique_ptr<ActionBufferQueue> action_buffer_queue_;
  std::unique_ptr<StateBufferQueue> state_buffer_queue_;
  std::vector<std::unique_ptr<Env>> envs_;
  std::mutex pending_mu_;
  std::vector<bool> pending_;

  void CheckEnvIds(const Array& ids) const {
    if (ids.ndim != 1 || ids.size == 0) {
      throw std::invalid_argument("env_ids must be a non-empty vector");
    }
    const auto* data = static_cast<const int*>(ids.Data());
    for (std::size_t i = 0; i < ids.size; ++i) {
      if (static_cast<std::size_t>(data[i]) >= num_envs_) {
        throw std::invalid_argument("env_id out of range");
      }
    }
  }

  std::vector<ActionSlice> StartBatch(
      const Array& ids, const std::vector<Array>* batch = nullptr,
      const std::vector<std::vector<int>>& groups = {}) {
    const auto* data = static_cast<const int*>(ids.Data());
    std::vector<ActionSlice> actions(ids.size);
    if (!pending_.empty()) {
      // Reserve and validate the entire batch before assigning any controls
      // or output offsets. Only the worker owns a pending match until Recv.
      std::scoped_lock lock(pending_mu_);
      for (std::size_t i = 0; i < ids.size; ++i) {
        int id = data[i];
        bool busy = pending_[id];
        if (busy || (batch != nullptr &&
                     !envs_[id]->IsValidAction(*batch, i, groups[i]))) {
          for (std::size_t j = 0; j < i; ++j) {
            pending_[data[j]] = false;
          }
          throw std::invalid_argument(
              busy ? "Duplicate or pending env_id"
                   : "Action outside the environment's action space");
        }
        pending_[id] = true;
      }
    }
    std::size_t first = is_sync_ ? stepping_env_num_.fetch_add(ids.size) : 0;
    if (is_sync_ && first + ids.size > batch_) {
      FinishBatch(ids);
      throw std::invalid_argument("Too many pending environments");
    }
    for (std::size_t i = 0; i < ids.size; ++i) {
      actions[i] = {data[i], is_sync_ ? static_cast<int>(first + i) : -1,
                    batch == nullptr};
    }
    return actions;
  }

  void FinishBatch(const Array& env_ids) {
    if (is_sync_) {
      stepping_env_num_ -= env_ids.size;
    }
    if (!pending_.empty()) {
      std::scoped_lock lock(pending_mu_);
      const auto* ids = static_cast<const int*>(env_ids.Data());
      for (std::size_t i = 0; i < env_ids.size; ++i) {
        pending_[ids[i]] = false;
      }
    }
  }

  template <typename V>
  void SendImpl(V&& action) {
    if (action.size() != Action::kSize) {
      throw std::invalid_argument("Wrong number of action arrays");
    }
    CheckEnvIds(action[0]);
    if constexpr (Env::kCheckFiniteActions) {
      const auto& controls = action.back();
      const auto count = action.front().size;
      const auto width =
          static_cast<std::size_t>(this->spec.action_shapes.back().shape.at(0));
      if (controls.ndim != 2 || controls.Shape(0) < count ||
          controls.Shape(1) != width) {
        throw std::invalid_argument("Invalid continuous action batch shape");
      }
      const auto* data = static_cast<const float*>(controls.Data());
      if (std::any_of(data, data + count * width,
                      [](float value) { return !std::isfinite(value); })) {
        throw std::invalid_argument("Continuous actions must be finite");
      }
    }
    std::vector<std::vector<int>> groups;
    if (max_num_players_ > 1 || this->spec.fixed_num_players > 0) {
      groups = GroupPlayerActions(action, this->spec.action_shapes,
                                  this->spec.fixed_num_players, num_envs_);
    }
    auto batch = std::make_shared<std::vector<Array>>(std::forward<V>(action));
    auto actions = StartBatch(batch->front(), batch.get(), groups);
    for (std::size_t i = 0; i < actions.size(); ++i) {
      auto& env = envs_[actions[i].env_id];
      env->SetAction(
          batch, i, groups.empty() ? std::vector<int>{} : std::move(groups[i]));
    }
    action_buffer_queue_->EnqueueBulk(actions);
  }

 public:
  explicit AsyncEnvPool(const Spec& spec)
      : EnvPool<Spec>(spec),
        num_envs_(spec.config["num_envs"_]),
        batch_(spec.config["batch_size"_] <= 0 ? num_envs_
                                               : spec.config["batch_size"_]),
        max_num_players_(spec.config["max_num_players"_]),
        num_threads_(spec.config["num_threads"_]),
        is_sync_(batch_ == num_envs_ &&
                 (max_num_players_ == 1 || spec.fixed_num_players > 0)),
        stepping_env_num_(0),
        action_buffer_queue_(new ActionBufferQueue(num_envs_)),
        state_buffer_queue_(new StateBufferQueue(
            batch_, num_envs_, max_num_players_,
            spec.state_spec.template AllValues<ShapeSpec>())),
        envs_(num_envs_),
        pending_(spec.fixed_num_players > 0 ? num_envs_ : 0) {
    std::size_t processor_count = std::thread::hardware_concurrency();
    ThreadPool init_pool(std::min(processor_count, num_envs_));
    std::vector<std::future<void>> result;
    result.reserve(num_envs_);
    for (std::size_t i = 0; i < num_envs_; ++i) {
      result.emplace_back(init_pool.enqueue(
          [i, this] { envs_[i].reset(new Env(this->spec, i)); }));
    }
    for (auto& f : result) {
      f.get();
    }
    if (num_threads_ == 0) {
      num_threads_ = std::min(batch_, processor_count);
    }
    for (std::size_t i = 0; i < num_threads_; ++i) {
      workers_.emplace_back([this] {
        while (auto action = action_buffer_queue_->Dequeue()) {
          auto& env = envs_[action->env_id];
          bool reset = action->force_reset || env->IsDone();
          env->EnvStep(state_buffer_queue_.get(), action->order, reset,
                       action->force_reset);
        }
      });
    }
    if (spec.config["thread_affinity_offset"_] >= 0) {
      std::size_t thread_affinity_offset =
          spec.config["thread_affinity_offset"_];
#ifdef __linux__
      for (std::size_t tid = 0; tid < num_threads_; ++tid) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        std::size_t cid = (thread_affinity_offset + tid) % processor_count;
        CPU_SET(cid, &cpuset);
        pthread_setaffinity_np(workers_[tid].native_handle(), sizeof(cpu_set_t),
                               &cpuset);
      }
#else
      (void)thread_affinity_offset;
#endif
    }
  }

  ~AsyncEnvPool() override {
    action_buffer_queue_->Stop(workers_.size());
    for (auto& worker : workers_) {
      worker.join();
    }
  }

  void Send(const Action& action) {
    SendImpl(action.template AllValues<Array>());
  }
  void Send(const std::vector<Array>& action) override { SendImpl(action); }
  void Send(std::vector<Array>&& action) override { SendImpl(action); }

  std::vector<Array> Recv() override {
    int additional_wait = 0;
    if (is_sync_ && stepping_env_num_ < batch_) {
      additional_wait = batch_ - stepping_env_num_;
    }
    auto ret = state_buffer_queue_->Wait(additional_wait);
    FinishBatch(ret[0]);
    return ret;
  }

  Array Render(const Array& env_ids, int width, int height,
               int camera_id) override {
    CheckEnvIds(env_ids);
    TArray<int> tenv_ids(env_ids);
    int batch = tenv_ids.Shape(0);
    std::scoped_lock lock(pending_mu_);
    if (!pending_.empty()) {
      for (int i = 0; i < batch; ++i) {
        if (pending_[tenv_ids[i]]) {
          throw std::runtime_error("recv before rendering a pending env_id");
        }
      }
    }
    auto* first_renderable =
        dynamic_cast<RenderableEnv*>(envs_[tenv_ids[0]].get());
    if (first_renderable == nullptr) {
      throw std::runtime_error("render not implemented for this environment");
    }
    auto [render_width, render_height] =
        first_renderable->RenderSize(width, height);
    if (render_width <= 0 || render_height <= 0) {
      throw std::invalid_argument(
          "resolved render width and height must be positive");
    }
    ShapeSpec spec(sizeof(unsigned char),
                   {batch, render_height, render_width, 3});
    Array rendered(spec);
    auto* rgb = static_cast<unsigned char*>(rendered.Data());
    const auto frame_size = static_cast<std::size_t>(render_width) *
                            render_height * 3 * sizeof(unsigned char);
    for (int i = 0; i < batch; ++i) {
      int eid = tenv_ids[i];
      auto* renderable = dynamic_cast<RenderableEnv*>(envs_[eid].get());
      if (renderable == nullptr) {
        throw std::runtime_error("render not implemented for this environment");
      }
      auto [env_width, env_height] = renderable->RenderSize(width, height);
      if (env_width != render_width || env_height != render_height) {
        throw std::runtime_error(
            "render size must be consistent across env_ids");
      }
      renderable->Render(render_width, render_height, camera_id,
                         rgb + static_cast<std::size_t>(i) * frame_size);
    }
    return rendered;
  }

  void Reset(const Array& env_ids) override {
    CheckEnvIds(env_ids);
    auto actions = StartBatch(env_ids);
    action_buffer_queue_->EnqueueBulk(actions);
  }
};

#endif  // ENVPOOL_CORE_ASYNC_ENVPOOL_H_
