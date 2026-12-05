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

#ifndef ENVPOOL_PETTINGZOO_ATARI_H_
#define ENVPOOL_PETTINGZOO_ATARI_H_

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ale_interface.hpp"
#include "envpool/pettingzoo/game.h"

namespace pettingzoo {

// The single-player ALE used by envpool/atari cannot step multiple consoles'
// controllers or report separate rewards. Multi-Agent ALE exposes both.
class Atari : public Game {
 public:
  using Obs = std::uint8_t;

  static auto DefaultConfig() {
    return MakeDict("rom_path"_.Bind(std::string()), "num_players"_.Bind(2),
                    "mode_num"_.Bind(-1),
                    "obs_type"_.Bind(std::string("rgb_image")),
                    "full_action_space"_.Bind(false), "screen_height"_.Bind(0),
                    "screen_width"_.Bind(0), "action_size"_.Bind(0));
  }

  template <class C>
  static int Configure(C& c) {
    const auto& obs = c["obs_type"_];
    if (obs != "ram" && obs != "grayscale_image" && obs != "rgb_image") {
      throw std::invalid_argument("Unknown Atari obs_type: " + obs);
    }
    int n = c["num_players"_];
    ale::ALEInterface ale;
    Load(ale, c["rom_path"_], 1);
    auto modes = ale.getAvailableModes(n);
    int& mode = c["mode_num"_];
    if (mode == -1 && !modes.empty()) {
      mode = modes.front();
    }
    if (std::find(modes.begin(), modes.end(), mode) == modes.end()) {
      throw std::invalid_argument("Unsupported multiplayer Atari mode");
    }
    ale.setMode(mode);
    c["screen_width"_] = ale.getScreen().width();
    c["screen_height"_] = ale.getScreen().height();
    c["action_size"_] =
        c["full_action_space"_] ? 18 : ale.getMinimalActionSet().size();
    return n;
  }

  template <class C>
  static int Actions(const C& c) {
    return c["action_size"_];
  }

  template <class C>
  static auto Observation(const C& c) {
    if (c["obs_type"_] == "ram") {
      return Spec<Obs>({-1, 128}, {0, 255});
    }
    return Spec<Obs>({-1, c["screen_height"_], c["screen_width"_],
                      c["obs_type"_] == "rgb_image" ? 3 : 1},
                     {0, 255});
  }

  template <class C>
  Atari(const C& c, int seed)
      : Game(c["num_players"_], {c["screen_width"_], c["screen_height"_]}),
        obs_(c["obs_type"_]),
        actions_(players) {
    // ALE accepts positive seeds only. Zero uses the wall clock.
    if (seed <= 0) {
      std::mt19937 rng(seed);
      seed = std::uniform_int_distribution<int>(1)(rng);
    }
    Load(ale_, c["rom_path"_], seed);
    ale_.setMode(c["mode_num"_]);
    if (!c["full_action_space"_]) {
      mapping_ = ale_.getMinimalActionSet();
    }
  }

  void Reset() { ale_.reset_game(); }

  void Step(const int* a) {
    for (int i = 0; i < players; ++i) {
      int n = mapping_.empty() ? 18 : static_cast<int>(mapping_.size());
      int index = terminated[i] || a[i] < 0 || a[i] >= n ? 0 : a[i];
      actions_[i] =
          mapping_.empty() ? static_cast<ale::Action>(index) : mapping_[index];
    }
    auto scores = ale_.act(actions_);
    auto lives = ale_.allLives();
    const bool over = ale_.game_over();
    for (int i = 0; i < players; ++i) {
      if (!terminated[i]) {
        rewards[i] = scores[i];
        terminated[i] = over || lives[i] < 0;
      }
    }
  }

  void Observe(Obs* out) {
    const auto& ram = ale_.getRAM();
    if (obs_ == "rgb_image") {
      ale_.getScreenRGB(pixels_);
    } else if (obs_ == "grayscale_image") {
      ale_.getScreenGrayscale(pixels_);
    }
    for (int i = 0; i < players; ++i) {
      if (obs_ == "ram") {
        out = std::copy_n(ram.array(), ram.size(), out);
      } else {
        out = std::copy(pixels_.begin(), pixels_.end(), out);
      }
    }
  }

  cv::Mat Draw() {
    ale_.getScreenRGB(pixels_);
    return {size, CV_8UC3, pixels_.data()};
  }

 private:
  ale::ALEInterface ale_;
  std::string obs_;
  ale::ActionVect actions_, mapping_;
  std::vector<Obs> pixels_;

  static void Load(ale::ALEInterface& ale, const std::string& path, int seed) {
    ale.setFloat("repeat_action_probability", 0);
    ale.setInt("random_seed", seed);
    ale.loadROM(path);
  }
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_ATARI_H_
