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

#ifndef ENVPOOL_PETTINGZOO_KNIGHTS_ARCHERS_ZOMBIES_H_
#define ENVPOOL_PETTINGZOO_KNIGHTS_ARCHERS_ZOMBIES_H_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "envpool/pettingzoo/game.h"
#include "envpool/utils/random.h"

namespace pettingzoo {

class Castle : public Game {
 public:
  static constexpr bool kSnapshot = true;
  static auto DefaultConfig() {
    return MakeDict("spawn_delay"_.Bind(20), "num_archers"_.Bind(2),
                    "num_knights"_.Bind(2), "max_zombies"_.Bind(10),
                    "max_arrows"_.Bind(10), "killable_knights"_.Bind(true),
                    "killable_archers"_.Bind(true), "line_death"_.Bind(false),
                    "obs_method"_.Bind(std::string("vector")));
  }
  template <class C>
  static int Configure(const C& c) {
    const auto& obs = c["obs_method"_];
    if ((obs != "vector" && obs != "image" && obs != "vector-masked" &&
         obs != "vector-sequence") ||
        c["num_archers"_] < 0 || c["num_knights"_] < 0 ||
        c["max_arrows"_] < 0 || c["max_zombies"_] < 0) {
      throw std::invalid_argument(
          "Invalid Knights Archers Zombies configuration");
    }
    return c["num_archers"_] + c["num_knights"_];
  }
  template <class C>
  static int Actions(const C&) {
    return 6;
  }
  template <class C>
  static int SnapshotSize(const C& c) {
    return c["max_zombies"_] + 1;
  }

  template <class C>
  Castle(const C& c, int seed)
      : Game(c["num_archers"_] + c["num_knights"_], {1280, 720}),
        rng_(seed),
        archers_(c["num_archers"_]),
        capacity_(c["max_zombies"_]),
        arrows_(c["max_arrows"_]),
        delay_(c["spawn_delay"_]),
        kill_archers_(c["killable_archers"_]),
        kill_knights_(c["killable_knights"_]),
        line_death_(c["line_death"_]),
        layout_(c),
        sequence_(c["obs_method"_] == "vector-sequence") {}

  void Reset();
  void Step(const int* actions);
  void Observe(double* out) const;
  void Observe(std::uint8_t* out) const;
  cv::Mat Draw() const;
  void Snapshot(double* out) const;

 protected:
  struct VectorLayout {
    template <class C>
    explicit VectorLayout(const C& c)
        : arrows(1 + c["num_archers"_] + 2 * c["num_knights"_]),
          zombies(arrows + c["max_arrows"_]),
          rows(zombies + c["max_zombies"_]),
          mask(c["obs_method"_] == "vector" ? 0 : 6) {}
    int arrows, zombies, rows, mask;
    int Width() const { return mask + 5; }
  };

 private:
  struct Object {
    cv::Rect rect;
    cv::Point2d direction{0, -1};
    int age = 0;
  };
  struct Player : Object {
    bool visible = true;
    bool alive = true;
    int score = 0;
    std::vector<Object> weapons;
  };

  void Act(int i, int action);
  void Kill(int i);
  void Attack(int i);
  void AdvanceZombies();
  int Sample(int low, int high);

  envpool::Random rng_;
  int archers_, capacity_, arrows_, delay_;
  bool kill_archers_, kill_knights_, line_death_;
  VectorLayout layout_;
  bool sequence_;
  std::vector<Player> agents_;
  std::vector<Object> zombies_;
  int spawn_clock_ = 0;
#ifdef ENVPOOL_TEST
  std::vector<int> draws_;
#endif
};

template <bool Image>
class KnightsArchersZombies : public Castle {
 public:
  using Castle::Castle;
  using Obs = std::conditional_t<Image, std::uint8_t, double>;

  template <class C>
  static auto Observation(const C& c) {
    if constexpr (Image) {
      return Spec<Obs>({-1, 512, 512, 3}, {0, 255});
    } else {
      VectorLayout layout(c);
      return Spec<Obs>({-1, layout.rows, layout.Width()}, {-1, 1});
    }
  }
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_KNIGHTS_ARCHERS_ZOMBIES_H_
