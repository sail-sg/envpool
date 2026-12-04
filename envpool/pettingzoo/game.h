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

#ifndef ENVPOOL_PETTINGZOO_GAME_H_
#define ENVPOOL_PETTINGZOO_GAME_H_

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "envpool/core/env_spec.h"
#include "opencv2/core.hpp"

namespace pettingzoo {

// TODO(core): PettingZoo removes dead agents and consumes AEC None
// actions. EnvPool keeps stable possible_agents slots and reports per-player
// flags.
struct Game {
  static constexpr bool kTurnBased = false;
  static constexpr bool kContinuous = false;
  static constexpr bool kSnapshot = false;

  Game(int count, cv::Size screen)
      : players(count), size(screen), rewards(count), terminated(count) {}

  virtual ~Game() = default;

  int players;
  cv::Size size;
  std::vector<float> rewards;
  std::vector<bool> terminated;

  // Most games truncate on the last cycle even if a terminal event
  // coincides with the limit. A few games resolve that tie differently.
  virtual bool OnTimeLimit() { return true; }
  void Finish() { std::fill(terminated.begin(), terminated.end(), true); }
};

struct TurnBased : Game {
  static constexpr bool kTurnBased = true;

  TurnBased(int count, cv::Size screen, int actions)
      : Game(count, screen), legal(actions) {}

  int current = 0;
  std::vector<bool> legal;

  virtual void WriteMask(std::int8_t* out) const { WriteMaskFor(out, current); }

 protected:
  void WriteMaskFor(std::int8_t* out, int player) const {
    std::fill_n(out, players * legal.size(), 0);
    if (player >= 0) {
      std::copy(legal.begin(), legal.end(), out + player * legal.size());
    }
  }
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_GAME_H_
