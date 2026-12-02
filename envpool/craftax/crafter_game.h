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

#ifndef ENVPOOL_CRAFTAX_CRAFTER_GAME_H_
#define ENVPOOL_CRAFTAX_CRAFTER_GAME_H_

#include <array>
#include <cstdint>
#include <list>
#include <vector>

#include "envpool/craftax/game.h"
#include "third_party/craftax/constants.h"

namespace craftax {

inline int InventoryRows(int columns) {
  // 16 items, including the four survival indicators.
  return (16 + columns - 1) / columns;
}

using CrafterCounts = std::array<int, classic::achievement::COUNT>;

// Crafter's semantic observation indexes materials first, then objects.
// Plants and arrows occupy cells just like creatures.
enum class Kind : std::uint8_t {
  kPlayer = 13,
  kCow,
  kZombie,
  kSkeleton,
  kArrow,
  kPlant
};

struct Object {
  Kind kind;
  Pos pos;
  int health;
  int direction{0};
  int timer{0};  // Zombie cooldown, skeleton reload or plant age.
  bool removed{false};

  bool Ripe() const { return timer > 300; }
};

class CrafterGame {
 public:
  static constexpr int kChunk = 12;
  const int kWidth, kHeight, kCols, kRows;
  Player player;
  CrafterCounts counts{};
  std::vector<int> map;
  std::list<Object> objects;
  float daylight{1};
  std::uint32_t render_seed{0};
#ifdef ENVPOOL_TEST
  // Exogenous inputs to the current step. The reference computes all events.
  std::vector<double> draws;
#endif

  CrafterGame(const std::vector<int>& area, const std::vector<int>& view,
              int seed)
      : kWidth(area[0]),
        kHeight(area[1]),
        kCols(view[0]),
        kRows(view[1]),
        map(kWidth * kHeight),
        at_(map.size()),
        rng_(seed) {}

  void Reset();
  float Step(int action);
  // Upstream indexes both maps by (x, y), unlike the rendered RGB image.
  int Index(Pos pos) const { return pos.x * kHeight + pos.y; }
  bool Inside(Pos pos) const {
    return pos.x >= 0 && pos.x < kWidth && pos.y >= 0 && pos.y < kHeight;
  }
  int Block(Pos pos) const {
    return Inside(pos) ? map[Index(pos)] : classic::block::OUT_OF_BOUNDS;
  }

 private:
  std::vector<Object*> at_;
  std::vector<Pos> chunks_;
  envpool::Random rng_;
  int timestep_{0}, last_health_{9};
  bool unlocked_{false};

  Object* At(Pos pos) const { return Inside(pos) ? at_[Index(pos)] : nullptr; }
  void VisitChunk(Pos pos);
  void Add(Kind kind, Pos pos, int direction = 0);
  void Remove(Object* obj);
  bool Free(Pos pos, bool arrow = false) const;
  bool Move(Object* obj, Pos delta);
  double Chance();
  int Choice(int n);
  void Generate();
  void UpdatePlayer(int action);
  void Unlock(int achievement);
  void Update(Object* obj);
  void Balance(Pos origin);
};

}  // namespace craftax

#endif  // ENVPOOL_CRAFTAX_CRAFTER_GAME_H_
