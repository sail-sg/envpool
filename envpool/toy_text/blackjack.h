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
// https://github.com/openai/gym/blob/master/gym/envs/toy_text/blackjack.py

#ifndef ENVPOOL_TOY_TEXT_BLACKJACK_H_
#define ENVPOOL_TOY_TEXT_BLACKJACK_H_

#include <algorithm>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"

namespace toy_text {

class BlackjackEnvFns {
 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict("natural"_.Bind(false), "sab"_.Bind(true));
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    auto obs = "obs"_.Bind(Spec<int>({3}, {{0, 0, 0}, {31, 10, 1}}));
#ifdef ENVPOOL_TEST
    return MakeDict(
        TerminationSpec(conf), obs,
        "info:cards"_.Bind(Spec<Container<int>>({-1}, Spec<int>({-1}))));
#else
    return MakeDict(TerminationSpec(conf), obs);
#endif
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(Spec<int>({-1}, {0, 1})));
  }
};

using BlackjackEnvSpec = EnvSpec<BlackjackEnvFns>;

class BlackjackEnv : public TimeLimitEnv<BlackjackEnvSpec> {
 protected:
  bool natural_, sab_;
  std::vector<int> player_, dealer_;
  std::uniform_int_distribution<> dist_;

 public:
  BlackjackEnv(const Spec& spec, int env_id)
      : TimeLimitEnv<BlackjackEnvSpec>(spec, env_id),
        natural_(spec.config["natural"_]),
        sab_(spec.config["sab"_]),
        dist_(1, 13) {}

  void Reset() override {
    player_.clear();
    player_.push_back(DrawCard());
    player_.push_back(DrawCard());
    dealer_.clear();
    dealer_.push_back(DrawCard());
    dealer_.push_back(DrawCard());
    WriteState(0.0, false);
  }

  void Step(const Action& action) override {
    int act = action["action"_];
    if (act != 0) {
      player_.push_back(DrawCard());
      const bool bust = HandValue(player_).first > 21;
      WriteState(bust ? -1.0f : 0.0f, bust);
      return;
    }
    int dealer = HandValue(dealer_).first;
    while (dealer < 17) {
      dealer_.push_back(DrawCard());
      dealer = HandValue(dealer_).first;
    }
    const int player = HandValue(player_).first;
    float reward = 0.0f;
    if (dealer > 21 || player > dealer) {
      reward = 1.0f;
    } else if (player < dealer) {
      reward = -1.0f;
    }
    if (sab_ && IsNatural(player_) && !IsNatural(dealer_)) {
      reward = 1.0;
    } else if (!sab_ && natural_ && IsNatural(player_) && reward == 1.0) {
      reward = 1.5;
    }
    WriteState(reward, true);
  }

 private:
  void WriteState(float reward, bool terminated) {
    auto state = Transition(reward, terminated);
    auto [total, soft] = HandValue(player_);
    state["obs"_][0] = total;
    state["obs"_][1] = dealer_[0];
    state["obs"_][2] = static_cast<int>(soft);
#ifdef ENVPOOL_TEST
    // Gymnasium deals the dealer's two cards first, then draws for the
    // player until they stick. Replay only those random inputs.
    Container<int>& cards = state["info:cards"_];
    cards = std::make_unique<TArray<int>>(
        ::Spec<int>({static_cast<int>(dealer_.size() + player_.size())}));
    auto* out = static_cast<int*>(cards->Data());
    out = std::copy_n(dealer_.begin(), 2, out);
    out = std::copy(player_.begin(), player_.end(), out);
    std::copy(dealer_.begin() + 2, dealer_.end(), out);
#endif
  }

  int DrawCard() { return std::min(10, dist_(gen_)); }

  static std::pair<int, bool> HandValue(const std::vector<int>& hand) {
    int total = 0;
    bool ace = false;
    for (int card : hand) {
      total += card;
      ace |= card == 1;
    }
    const bool soft = ace && total <= 11;
    return {soft ? total + 10 : total, soft};
  }

  static bool IsNatural(const std::vector<int>& hand) {
    return hand.size() == 2 &&
           ((hand[0] == 1 && hand[1] == 10) || (hand[0] == 10 && hand[1] == 1));
  }
};

using BlackjackEnvPool = AsyncEnvPool<BlackjackEnv>;

}  // namespace toy_text

#endif  // ENVPOOL_TOY_TEXT_BLACKJACK_H_
