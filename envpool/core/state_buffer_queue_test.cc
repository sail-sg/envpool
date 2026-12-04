// Copyright 2021 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "envpool/core/state_buffer_queue.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "ThreadPool.h"
#include "absl/log/check.h"
#include "absl/log/log.h"

TEST(StateBufferQueueTest, Basic) {
  std::vector<ShapeSpec> specs{ShapeSpec(1, {10, 2, 4}),
                               ShapeSpec(4, {1, 2, 2})};
  std::size_t batch = 32;
  std::size_t num_envs = 50;
  std::size_t max_num_players = 10;
  StateBufferQueue queue(batch, num_envs, max_num_players, specs);
  std::size_t size = 0;
  for (std::size_t i = 0; i < batch; ++i) {
    LOG(INFO) << i << " start";
    std::size_t num_players = 1;
    auto slice = queue.Allocate(num_players);
    LOG(INFO) << i << " allocate";
    slice.done_write();
    LOG(INFO) << i << " done_write";
    EXPECT_EQ(slice.arr[0].Shape(0), 10);
    EXPECT_EQ(slice.arr[1].Shape(0), 1);
    size += num_players;
  }
  std::vector<Array> out = queue.Wait();
  LOG(INFO) << "finish wait";
  EXPECT_EQ(out[0].Shape(0), size);
  EXPECT_EQ(out[1].Shape(0), size);
  EXPECT_EQ(batch, size);
}

TEST(StateBufferQueueTest, FixedPlayerSync) {
  constexpr int batch = 256;
  std::mt19937 gen(0);
  std::vector<int> order(batch);
  for (int players : {1, 3}) {
    // The multiplayer pool has spare capacity. Rows are still packed by
    // the actual number of players, including on partial receives.
    int capacity = players == 1 ? 1 : 5;
    StateBufferQueue queue(batch, batch, capacity,
                           {{sizeof(int), {-1}}, {sizeof(int), {}}});
    for (int n = batch + 99; n > 0; --n) {
      int count = std::min(n, batch);
      std::iota(order.begin(), order.begin() + count, 0);
      std::shuffle(order.begin(), order.begin() + count, gen);
      for (int i = 0; i < count; ++i) {
        auto slice = queue.Allocate(players, order[i]);
        for (int p = 0; p < players; ++p) {
          slice.arr[0][p] = i * players + p;
        }
        slice.arr[1] = i;
        slice.done_write();
      }
      auto out = queue.Wait(batch - count);
      ASSERT_EQ(out[0].Shape(0), count * players);
      ASSERT_EQ(out[1].Shape(0), count);
      for (int i = 0; i < count; ++i) {
        EXPECT_EQ(static_cast<int*>(out[1].Data())[order[i]], i);
        for (int p = 0; p < players; ++p) {
          EXPECT_EQ(static_cast<int*>(out[0].Data())[order[i] * players + p],
                    i * players + p);
        }
      }
    }
  }
}

TEST(StateBufferQueueTest, MultipleTimes) {
  std::vector<ShapeSpec> specs{ShapeSpec(1, {-1, 2, 4}),
                               ShapeSpec(4, {1, 2, 2})};
  std::size_t batch = 32;
  std::size_t num_envs = 500;
  std::size_t max_num_players = 10;
  StateBufferQueue queue(batch, num_envs, max_num_players, specs);
  std::mt19937 gen(0);
  std::size_t mul = 10000;
  for (std::size_t m = 0; m < mul; ++m) {
    std::size_t size = 0;
    for (std::size_t i = 0; i < batch; ++i) {
      std::size_t num_players = 1 + gen() % max_num_players;
      auto slice = queue.Allocate(num_players);
      slice.done_write();
      EXPECT_EQ(slice.arr[0].Shape(0), num_players);
      EXPECT_EQ(slice.arr[1].Shape(0), 1);
      size += num_players;
    }
    std::vector<Array> out = queue.Wait();
    EXPECT_EQ(out[0].Shape(0), size);
    EXPECT_EQ(out[1].Shape(0), batch);
  }
}

namespace {
void CheckConcurrent(std::size_t batch, std::size_t num_envs,
                     std::size_t max_num_players, std::size_t total) {
  std::vector<ShapeSpec> specs{ShapeSpec(8, {-1, 2, 4}),
                               ShapeSpec(4, {1, 2, 2})};
  StateBufferQueue queue(batch, num_envs, max_num_players, specs);
  ThreadPool pool(batch);
  std::mt19937 gen(0);
  auto submit = [&](bool reset) {
    auto players = 1 + gen() % max_num_players;
    auto delay = reset ? 0 : 1 + gen() % 1000;
    pool.enqueue([&queue, players, delay] {
      auto slice = queue.Allocate(players);
      if (delay != 0) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(delay));
      }
      slice.done_write();
    });
  };
  for (std::size_t i = 0; i < num_envs; ++i) {
    submit(true);
  }
  for (std::size_t m = 0; m < total; ++m) {
    auto out = queue.Wait();
    EXPECT_EQ(out[1].Shape(0), batch);
    for (std::size_t i = 0; i < batch; ++i) {
      submit(false);
    }
  }
}
}  // namespace

TEST(StateBufferQueueTest, ConcurrentSinglePlayer) {
  CheckConcurrent(31, 100, 1, 10000);
}

TEST(StateBufferQueueTest, ConcurrentMultiPlayer) {
  CheckConcurrent(256, 1000, 10, 1000);
}
