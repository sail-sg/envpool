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

#ifndef ENVPOOL_PETTINGZOO_POKER_H_
#define ENVPOOL_PETTINGZOO_POKER_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "envpool/pettingzoo/game.h"
#include "envpool/utils/random.h"

namespace pettingzoo {

class Poker : public TurnBased {
  enum class Variant : std::uint8_t { kLeduc, kLimit, kNoLimit };
  static constexpr int kStack = 100;

  static int Features(Variant table) {
    if (table == Variant::kLeduc) {
      return 36;
    }
    return table == Variant::kLimit ? 72 : 54;
  }
  static int ActionCount(Variant table) {
    return table == Variant::kNoLimit ? 5 : 4;
  }
  static int DealSize(Variant table, int count) {
    return table == Variant::kLeduc ? 3 : 2 * count + 5;
  }

  template <class C>
  static Variant Table(const C& c) {
    const auto& task = c["task"_];
    if (task.find("leduc_holdem") != std::string::npos) {
      return Variant::kLeduc;
    }
    return task.find("no_limit") != std::string::npos ? Variant::kNoLimit
                                                      : Variant::kLimit;
  }

 public:
  using Obs = float;
  static constexpr bool kSnapshot = true;

  static auto DefaultConfig() {
    return MakeDict("num_players"_.Bind(2), "screen_height"_.Bind(1000));
  }

  template <class C>
  static int Configure(const C& c) {
    int n = c["num_players"_];
    if (n < 2 || n > 23 || (Table(c) == Variant::kLeduc && n != 2) ||
        c["screen_height"_] < 16) {
      throw std::invalid_argument("Invalid poker table configuration");
    }
    return n;
  }
  template <class C>
  static auto Observation(const C& c) {
    auto table = Table(c);
    int size = Features(table);
    if (table == Variant::kNoLimit) {
      std::vector<float> high(size, 1);
      high[52] = high[53] = kStack;
      return Spec<float>({-1, size}, std::make_tuple(std::vector<float>(size),
                                                     std::move(high)));
    }
    return Spec<float>({-1, size}, {0, 1});
  }
  template <class C>
  static int Actions(const C& c) {
    return ActionCount(Table(c));
  }

  template <class C>
  static int SnapshotSize(const C& c) {
    return DealSize(Table(c), c["num_players"_]);
  }

  template <class C>
  Poker(const C& c, int seed)
      : Poker(Table(c), c["num_players"_], c["screen_height"_], seed) {}

  void Reset();
  void Step(int action);
  void Observe(Obs* out) const;
  // RLCardBase shows the current actor's mask to every observer.
  void WriteMask(std::int8_t* out) const override {
    for (int i = 0; i < players; ++i) {
      out = std::copy(legal.begin(), legal.end(), out);
    }
  }
  void Snapshot(double* out) const;
  cv::Mat Draw() const;

 private:
  static cv::Size TableSize(Variant variant, int count, int height) {
    int columns = (count + 1) / 2;
    int width = variant == Variant::kLeduc ? 10 : 12;
    return {height * (1 + columns * width) / 20, height};
  }
  Poker(Variant variant, int count, int height, int seed)
      : TurnBased(count, TableSize(variant, count, height),
                  ActionCount(variant)),
        variant_(variant),
        rng_(seed),
        deck_(Leduc() ? 6 : 52),
        chips_(count),
        bets_(count),
        folded_(count) {}
  bool Leduc() const { return variant_ == Variant::kLeduc; }
  bool NoLimit() const { return variant_ == Variant::kNoLimit; }
  int PublicCount() const;
  int CallAmount() const;
  int Pot() const;
  void UpdateMask();
  void NextRound();
  void Score();

  Variant variant_;
  envpool::Random rng_;
  std::vector<int> deck_, chips_, bets_;
  std::vector<bool> folded_;
  std::array<int, 4> raises_{};
  int small_blind_ = -1;
  int round_ = 0;
  int matched_ = 0;
  int bypass_ = 0;
#ifdef ENVPOOL_TEST
  std::vector<int> odd_chips_;
#endif
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_POKER_H_
