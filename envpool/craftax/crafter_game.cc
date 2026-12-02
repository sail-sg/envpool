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

// Adapted from Crafter 1.8.3, copyright (c) 2021 Danijar Hafner.
// The upstream MIT notice ships in craftax/CRAFTER_LICENSE.

#include "envpool/craftax/crafter_game.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "open-simplex-noise.h"

namespace craftax {
namespace b = classic::block;
namespace a = classic::action;
namespace c = classic::achievement;

namespace {

bool Walkable(int block) {
  return block == b::GRASS || block == b::PATH || block == b::SAND;
}

int Terrain(const osn_context* noise, Pos pos, double distance, bool* tunnel,
            envpool::Random* rng) {
  const double x = pos.x;
  const double y = pos.y;
  auto sample = [&](int z, double size) {
    return open_simplex_noise3(noise, x / size, y / size, z);
  };
  const double start = 1 / (1 + std::exp(distance - 4 - 2 * sample(8, 3)));
  if (start > 0.5) {
    return b::GRASS;
  }
  const double water = sample(3, 15) + 0.15 * sample(3, 5) + 0.1 - 2 * start;
  const double mountain =
      (sample(0, 15) + 0.3 * sample(0, 5)) / 1.3 - 4 * start - 0.3 * water;
  if (mountain > 0.15) {
    if (mountain > 0.3 && sample(6, 7) > 0.15) {
      return b::PATH;
    }
    if (open_simplex_noise3(noise, 2 * x / 3, y / 15, 7) > 0.4 ||
        open_simplex_noise3(noise, x / 15, 2 * y / 3, 7) > 0.4) {
      *tunnel = true;
      return b::PATH;
    }
    if (sample(1, 8) > 0 && rng->Uniform() > 0.85) {
      return b::COAL;
    }
    if (sample(2, 6) > 0.4 && rng->Uniform() > 0.75) {
      return b::IRON;
    }
    if (mountain > 0.18 && rng->Uniform() > 0.994) {
      return b::DIAMOND;
    }
    return mountain > 0.3 && sample(6, 5) > 0.35 ? b::LAVA : b::STONE;
  }
  if (water > 0.25 && water <= 0.35 && sample(4, 9) > -0.2) {
    return b::SAND;
  }
  if (water > 0.3) {
    return b::WATER;
  }
  return sample(5, 7) > 0 && rng->Uniform() > 0.8 ? b::TREE : b::GRASS;
}

}  // namespace

void CrafterGame::Generate() {
  osn_context* raw = nullptr;
  if (open_simplex_noise(rng_.Integer(std::numeric_limits<int>::max()), &raw) !=
      0) {
    throw std::bad_alloc();
  }
  std::unique_ptr<osn_context, decltype(&open_simplex_noise_free)> noise(
      raw, open_simplex_noise_free);
  for (int x = 0; x < kWidth; ++x) {
    for (int y = 0; y < kHeight; ++y) {
      const Pos pos{y, x};
      const double distance = EuclideanDistance(pos, player.player_position);
      bool tunnel = false;
      const int block = Terrain(noise.get(), pos, distance, &tunnel, &rng_);
      map[Index(pos)] = block;
      if (!Walkable(block)) {
        continue;
      }
      if (distance > 3 && block == b::GRASS && rng_.Uniform() > 0.985) {
        Add(Kind::kCow, pos);
      } else if (distance > 10 && rng_.Uniform() > 0.993) {
        Add(Kind::kZombie, pos);
      } else if (tunnel && rng_.Uniform() > 0.95) {
        Add(Kind::kSkeleton, pos);
      }
    }
  }
}

void CrafterGame::Reset() {
  player = Player{};
  player.player_position = {kHeight / 2, kWidth / 2};
  player.player_direction = a::DOWN;
  last_health_ = static_cast<int>(player.player_health);
  counts.fill(0);
  objects.clear();
  std::fill(at_.begin(), at_.end(), nullptr);
  chunks_.clear();
  VisitChunk(player.player_position);
  timestep_ = 0;
#ifdef ENVPOOL_TEST
  draws.clear();
#endif
  daylight = Daylight(timestep_, 300);
  Generate();
  render_seed = rng_.Bits();
}

// Upstream retains even vacated chunks and balances them in discovery order.
void CrafterGame::VisitChunk(Pos pos) {
  const Pos origin{pos.y / kChunk * kChunk, pos.x / kChunk * kChunk};
  if (std::find(chunks_.begin(), chunks_.end(), origin) == chunks_.end()) {
    chunks_.push_back(origin);
  }
}

void CrafterGame::Add(Kind kind, Pos pos, int direction) {
  int health = 1;
  if (kind == Kind::kZombie) {
    health = 5;
  } else if (kind == Kind::kCow || kind == Kind::kSkeleton) {
    health = 3;
  }
  objects.push_back({kind, pos, health, direction});
  at_[Index(pos)] = &objects.back();
  VisitChunk(pos);
}

void CrafterGame::Remove(Object* obj) {
  at_[Index(obj->pos)] = nullptr;
  obj->removed = true;
}

bool CrafterGame::Free(Pos pos, bool arrow) const {
  const int block = Block(pos);
  return pos != player.player_position && At(pos) == nullptr &&
         (Walkable(block) ||
          (arrow && (block == b::WATER || block == b::LAVA)));
}

bool CrafterGame::Move(Object* obj, Pos delta) {
  const Pos next = obj->pos + delta;
  if (!Free(next, obj->kind == Kind::kArrow)) {
    return false;
  }
  if (!obj->removed) {
    at_[Index(obj->pos)] = nullptr;
    at_[Index(next)] = obj;
    obj->pos = next;
    VisitChunk(next);
  }
  return true;
}

void CrafterGame::Unlock(int achievement) {
  if (achievement != c::COUNT) {
    unlocked_ |= counts[achievement]++ == 0;
  }
}

double CrafterGame::Chance() {
  const double value = rng_.Uniform();
#ifdef ENVPOOL_TEST
  draws.push_back(value);
#endif
  return value;
}

int CrafterGame::Choice(int n) {
  const int value = rng_.Integer(n);
#ifdef ENVPOOL_TEST
  draws.push_back(value);
#endif
  return value;
}

void CrafterGame::UpdatePlayer(int action) {
  auto& p = player;
  if (p.is_sleeping) {
    if (p.player_energy < 9) {
      action = a::SLEEP;
    } else {
      p.is_sleeping = false;
      Unlock(c::WAKE_UP);
    }
  }
  const Pos target = p.Target();
  if (action >= a::LEFT && action <= a::DOWN) {
    const Pos next = p.player_position + Direction(action);
    const bool lava = Block(next) == b::LAVA;
    p.Move(action, Free(next) || (lava && At(next) == nullptr));
    if (Block(p.player_position) == b::LAVA) {
      p.player_health = 0;
    }
    VisitChunk(p.player_position);
  } else if (action == a::SLEEP) {
    p.is_sleeping = p.player_energy < 9;
  } else if (action == a::DO && Inside(target)) {
    Object* obj = At(target);
    if (obj == nullptr) {
      int& block = map[Index(target)];
      Unlock(p.Collect(&block, block == b::GRASS && Chance() <= 0.1));
    } else if (obj->kind == Kind::kPlant) {
      if (obj->Ripe()) {
        obj->timer = 0;
        p.player_food += 4;
        Unlock(c::EAT_PLANT);
      }
    } else if (obj->kind != Kind::kArrow) {
      obj->health -= p.Damage(Rules::kCrafter);
      if (obj->health <= 0) {
        if (obj->kind == Kind::kCow) {
          p.EatCow();
          Unlock(c::EAT_COW);
        } else {
          Unlock(obj->kind == Kind::kZombie ? c::DEFEAT_ZOMBIE
                                            : c::DEFEAT_SKELETON);
        }
      }
    }
  } else if (action >= a::PLACE_STONE && action <= a::PLACE_PLANT &&
             Inside(target) && At(target) == nullptr) {
    const int event = p.Place(action, &map[Index(target)], Rules::kCrafter);
    if (event == c::PLACE_PLANT) {
      Add(Kind::kPlant, target);
    }
    Unlock(event);
  } else if (action >= a::MAKE_WOOD_PICKAXE) {
    const Pos pos = p.player_position;
    // World.nearby uses NumPy slices, including negative starts at the edge.
    bool table = false;
    bool furnace = false;
    for (int x = pos.x == 0 ? kWidth - 1 : pos.x - 1; x <= pos.x + 1; ++x) {
      for (int y = pos.y == 0 ? kHeight - 1 : pos.y - 1; y <= pos.y + 1; ++y) {
        table |= Block({y, x}) == b::CRAFTING_TABLE;
        furnace |= Block({y, x}) == b::FURNACE;
      }
    }
    if (table) {
      Unlock(p.Craft(action, furnace, Rules::kCrafter));
    }
  }
  p.UpdateLife();
  p.ClampInventory();
  p.player_food = std::min(p.player_food, 9);
  p.player_health = std::max(0.0f, p.player_health);
  if (p.player_health < last_health_) {
    p.is_sleeping = false;
  }
  last_health_ = static_cast<int>(p.player_health);
}

void CrafterGame::Update(Object* obj) {
  const Pos pos = obj->pos;
  const Pos delta = player.player_position - pos;
  const int distance = Distance(pos, player.player_position);
  auto random_dir = [&] { return Direction(1 + Choice(4)); };
  auto toward = [&](bool longer) {
    if ((std::abs(delta.x) > std::abs(delta.y)) == longer) {
      if (delta.x == 0) {
        return a::NOOP;
      }
      return delta.x > 0 ? a::RIGHT : a::LEFT;
    }
    if (delta.y == 0) {
      return a::NOOP;
    }
    return delta.y > 0 ? a::DOWN : a::UP;
  };
  if (obj->kind == Kind::kArrow) {
    const Pos direction = Direction(obj->direction);
    const Pos next = pos + direction;
    if (next == player.player_position) {
      player.player_health = std::max(0.0f, player.player_health - 2);
    } else if (auto* hit = At(next)) {
      hit->health -= 2;
    } else if (Move(obj, direction)) {
      return;
    } else if (Block(next) == b::CRAFTING_TABLE || Block(next) == b::FURNACE) {
      map[Index(next)] = b::PATH;
    }
    Remove(obj);
    return;
  }
  if (obj->kind == Kind::kPlant) {
    ++obj->timer;
    for (int dir = a::LEFT; dir <= a::DOWN; ++dir) {
      const auto* other = At(pos + Direction(dir));
      if (other != nullptr && other->kind != Kind::kPlant &&
          other->kind != Kind::kArrow) {
        --obj->health;
        break;
      }
    }
    if (obj->health <= 0) {
      Remove(obj);
    }
    return;
  }
  // In the original game a removed creature still finishes its current update.
  if (obj->health <= 0) {
    Remove(obj);
  }
  if (obj->kind == Kind::kCow) {
    if (Chance() < 0.5) {
      Move(obj, random_dir());
    }
  } else if (obj->kind == Kind::kZombie) {
    const bool chase = distance <= 8 && Chance() < 0.9;
    Move(obj, chase ? Direction(toward(Chance() < 0.8)) : random_dir());
    if (Distance(obj->pos, player.player_position) <= 1) {
      if (obj->timer > 0) {
        --obj->timer;
      } else {
        player.player_health =
            std::max(0.0f, player.player_health - (player.is_sleeping ? 7 : 2));
        obj->timer = 5;
      }
    }
  } else {
    obj->timer = std::max(0, obj->timer - 1);
    if (distance <= 3 && Move(obj, -Direction(toward(Chance() < 0.6)))) {
      return;
    }
    if (distance <= 5 && Chance() < 0.5) {
      const int dir = toward(true);
      const Pos start = pos + Direction(dir);
      if (obj->timer == 0 && dir != a::NOOP && Free(start, true)) {
        Add(Kind::kArrow, start, dir);
        obj->timer = 4;
      }
    } else if (distance <= 8 && Chance() < 0.3) {
      Move(obj, Direction(toward(Chance() < 0.6)));
    } else if (Chance() < 0.2) {
      Move(obj, random_dir());
    }
  }
}

void CrafterGame::Balance(Pos origin) {
  std::vector<Pos> grass;
  std::vector<Pos> path;
  std::vector<Object*> cows;
  std::vector<Object*> zombies;
  std::vector<Object*> skeletons;
  const int end_x = std::min(kWidth, origin.x + kChunk);
  const int end_y = std::min(kHeight, origin.y + kChunk);
  for (int x = origin.x; x < end_x; ++x) {
    for (int y = origin.y; y < end_y; ++y) {
      const Pos pos{y, x};
      if (Block(pos) == b::GRASS) {
        grass.push_back(pos);
      } else if (Block(pos) == b::PATH) {
        path.push_back(pos);
      }
      if (auto* obj = At(pos)) {
        if (obj->kind == Kind::kCow) {
          cows.push_back(obj);
        } else if (obj->kind == Kind::kZombie) {
          zombies.push_back(obj);
        } else if (obj->kind == Kind::kSkeleton) {
          skeletons.push_back(obj);
        }
      }
    }
  }
  auto balance = [&](Kind kind, const std::vector<Object*>& group,
                     const std::vector<Pos>& cells, int min_space,
                     int spawn_distance, int despawn_distance, double spawn,
                     double despawn, int low, int high) {
    const int count = static_cast<int>(group.size());
    if (static_cast<int>(cells.size()) >= min_space && count < low &&
        Chance() < spawn) {
      const Pos pos = cells[Choice(cells.size())];
      if (At(pos) == nullptr &&
          Distance(pos, player.player_position) >= spawn_distance) {
        Add(kind, pos);
      }
    } else if (count > high && Chance() < despawn) {
      auto* obj = group[Choice(count)];
      if (Distance(obj->pos, player.player_position) >= despawn_distance) {
        Remove(obj);
      }
    }
  };
  const int target = static_cast<int>(3.5 - 3 * daylight);
  balance(Kind::kZombie, zombies, grass, 50, 6, 0, 0.3, 0.4, target, target);
  balance(Kind::kSkeleton, skeletons, path, 6, 7, 7, 0.1, 0.1, 1, 2);
  balance(Kind::kCow, cows, grass, 30, 5, 5, 0.01, 0.1, 1,
          static_cast<int>(1.5 + daylight));
}

float CrafterGame::Step(int action) {
  ++timestep_;
#ifdef ENVPOOL_TEST
  draws.clear();
#endif
  daylight = Daylight(timestep_, 300);
  const float health = player.player_health;
  unlocked_ = false;
  // Only objects present before the player's turn get to act this tick.
  auto remaining = objects.size();
  UpdatePlayer(action);
  auto it = objects.begin();
  for (; remaining > 0; --remaining, ++it) {
    if (Distance(it->pos, player.player_position) <
        2 * std::max(kRows, kCols)) {
      Update(&*it);
    }
  }
  if (timestep_ % 10 == 0) {
    for (const Pos origin : chunks_) {
      Balance(origin);
    }
  }
  objects.remove_if([](const Object& obj) { return obj.removed; });
  render_seed = rng_.Bits();
  return (player.player_health - health) / 10 + static_cast<float>(unlocked_);
}

}  // namespace craftax
