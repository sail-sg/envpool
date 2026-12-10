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

#ifndef ENVPOOL_PETTINGZOO_HANABI_H_
#define ENVPOOL_PETTINGZOO_HANABI_H_

#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "envpool/pettingzoo/game.h"
#include "hanabi_lib/canonical_encoders.h"
#include "hanabi_lib/hanabi_state.h"

namespace pettingzoo {

class Hanabi : public TurnBased {
  using Rules = hanabi_learning_env::HanabiGame;

 public:
  using Obs = double;
  static constexpr bool kSnapshot = true;

  static auto DefaultConfig() {
    return MakeDict("colors"_.Bind(5), "ranks"_.Bind(5), "players"_.Bind(2),
                    "hand_size"_.Bind(5), "max_information_tokens"_.Bind(8),
                    "max_life_tokens"_.Bind(3),
                    "observation_type"_.Bind(std::string("card_knowledge")),
                    "random_start_player"_.Bind(false));
  }

  template <class C>
  static int Configure(const C& c) {
    int n = c["players"_];
    int colors = c["colors"_];
    int ranks = c["ranks"_];
    int hand = c["hand_size"_];
    const auto& kind = c["observation_type"_];
    if (n < 2 || n > colors || colors > 5 || ranks < 2 || ranks > 5 ||
        hand < 2 || hand > 5 || n * hand > 2 * colors * ranks ||
        c["max_information_tokens"_] < 0 || c["max_life_tokens"_] < 1 ||
        (kind != "minimal" && kind != "card_knowledge" && kind != "v0_belief" &&
         kind != "seer")) {
      throw std::invalid_argument("Invalid Hanabi configuration");
    }
    return n;
  }

  template <class C>
  static auto Observation(const C& c) {
    auto rules = MakeRules(c, 0);
    constexpr auto inf = std::numeric_limits<Obs>::infinity();
    return Spec<Obs>(
        {-1,
         hanabi_learning_env::CanonicalObservationEncoder(&rules).Shape()[0]},
        {-inf, inf});
  }
  template <class C>
  static int Actions(const C& c) {
    return MakeRules(c, 0).MaxMoves();
  }

  template <class C>
  static int SnapshotSize(const C& c) {
    return c["players"_] * c["hand_size"_];
  }

  template <class C>
  Hanabi(const C& c, int seed)
      : TurnBased(c["players"_], {980, 500 + 192 * c["players"_]}, Actions(c)),
        kBelief(c["observation_type"_] == "v0_belief"),
        rules_(MakeRules(c, seed)),
        encoder_(&rules_),
        state_(&rules_, 0) {}

  void Reset();
  void Step(int action);
  void WriteMask(std::int8_t* out) const override {
    // An illegal move changes AEC selection but leaves the last hand intact.
    WriteMaskFor(out, state_.CurPlayer());
  }
  void Observe(Obs* out) const;
  void Snapshot(double* out) const;
  cv::Mat Draw() const;

 private:
  template <class C>
  static Rules MakeRules(const C& c, int seed) {
    const auto& kind = c["observation_type"_];
    const char* type = kind == "seer" ? "2" : "1";
    return Rules(
        {{"players", std::to_string(c["players"_])},
         {"colors", std::to_string(c["colors"_])},
         {"ranks", std::to_string(c["ranks"_])},
         {"hand_size", std::to_string(c["hand_size"_])},
         {"max_information_tokens",
          std::to_string(c["max_information_tokens"_])},
         {"max_life_tokens", std::to_string(c["max_life_tokens"_])},
         {"observation_type", kind == "minimal" ? "0" : type},
         {"random_start_player", std::to_string(c["random_start_player"_])},
         // HanabiGame reserves -1 for std::random_device.
         {"seed", std::to_string(seed == -1 ? std::numeric_limits<int>::max()
                                            : seed)}});
  }

  void Deal();
  void WeightKnowledge();
  const bool kBelief;
  Rules rules_;
  hanabi_learning_env::CanonicalObservationEncoder encoder_;
  hanabi_learning_env::HanabiState state_;
  std::vector<Obs> observation_;
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_HANABI_H_
