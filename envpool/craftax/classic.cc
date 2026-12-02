// Copyright 2026 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Adapted from Crafter 1.8.3 (Danijar Hafner) and Craftax v1.6.1
// (Michael Matthews). Both MIT notices ship with the extension.

#include <algorithm>
#include <numeric>
#include <vector>

#include "envpool/craftax/game.h"
#include "third_party/craftax/constants.h"

namespace craftax {
namespace b = classic::block;
namespace a = classic::action;
namespace c = classic::achievement;

static bool Solid(int block) {
  return block == b::WATER || block == b::STONE || block == b::TREE ||
         block == b::COAL || block == b::IRON || block == b::DIAMOND ||
         block == b::CRAFTING_TABLE || block == b::FURNACE ||
         block == b::PLANT || block == b::RIPE_PLANT;
}

bool Game::ClassicSolid(Pos p) const { return Solid(Block(p)); }

bool Game::ClassicValid(Pos p) const {
  return InBounds(p) && !ClassicSolid(p) && !InMob(p) && Block(p) != b::LAVA;
}

// Player actions return an achievement index or COUNT for no event.
int Player::Craft(int action, bool furnace, Rules rules) {
  auto& inv = inventory;
  const std::array<int, 6> actions{a::MAKE_WOOD_PICKAXE, a::MAKE_STONE_PICKAXE,
                                   a::MAKE_IRON_PICKAXE, a::MAKE_WOOD_SWORD,
                                   a::MAKE_STONE_SWORD,  a::MAKE_IRON_SWORD};
  const std::array<int, 6> achievements{
      c::MAKE_WOOD_PICKAXE, c::MAKE_STONE_PICKAXE, c::MAKE_IRON_PICKAXE,
      c::MAKE_WOOD_SWORD,   c::MAKE_STONE_SWORD,   c::MAKE_IRON_SWORD};
  const std::array<int*, 6> tools{&inv.wood_pickaxe, &inv.stone_pickaxe,
                                  &inv.iron_pickaxe, &inv.wood_sword,
                                  &inv.stone_sword,  &inv.iron_sword};
  for (int i = 0; i < 6; ++i) {
    const int tier = i % 3;
    const bool stone = tier == 1 || (tier == 2 && rules == Rules::kClassic);
    if (action != actions[i] || inv.wood < 1 || (stone && inv.stone < 1) ||
        (tier == 2 && (!furnace || inv.coal < 1 || inv.iron < 1))) {
      continue;
    }
    --inv.wood;
    inv.stone -= static_cast<int>(stone);
    inv.coal -= static_cast<int>(tier == 2);
    inv.iron -= static_cast<int>(tier == 2);
    ++*tools[i];
    return achievements[i];
  }
  return c::COUNT;
}

void Game::Unlock(int achievement) {
  if (achievement != c::COUNT) {
    state.achievements[achievement] = 1u;
  }
}

int Player::Damage(Rules rules) const {
  const auto strength = [rules](int amount) {
    return rules == Rules::kClassic ? amount : static_cast<int>(amount > 0);
  };
  return std::max({1, 2 * strength(inventory.wood_sword),
                   3 * strength(inventory.stone_sword),
                   5 * strength(inventory.iron_sword)});
}

void Player::EatCow() {
  player_food = std::min(9, player_food + 6);
  player_hunger = 0;
}

void Game::ClassicDo(int action) {
  if (action != a::DO) {
    return;
  }
  const Pos pos = state.Target();
  const auto damage = static_cast<float>(state.Damage(Rules::kClassic));
  bool attacked = false;
  bool killed = false;
  const std::array<std::vector<Mob>*, 3> groups{
      &state.melee_mobs, &state.passive_mobs, &state.ranged_mobs};
  const std::array<int, 3> achievements{c::DEFEAT_ZOMBIE, c::EAT_COW,
                                        c::DEFEAT_SKELETON};
  for (int group = 0; group < 3; ++group) {
    auto& mobs = *groups[group];
    int target = 0;
    bool hit = false;
    for (int i = 0; i < static_cast<int>(mobs.size()); ++i) {
      if (mobs[i].mask && mobs[i].position == pos) {
        target = i;
        hit = true;
        break;
      }
    }
    const bool old_mask = mobs[target].mask;
    mobs[target].health -= hit ? damage : 0.0f;
    // Preserve the pinned upstream health-to-mask update, including inactive
    // slots. Using `mask && health > 0` here changes official behavior.
    for (auto& mob : mobs) {
      mob.mask = mob.health > 0;
    }
    const bool kill = old_mask && !mobs[target].mask;
    attacked |= hit;
    killed |= kill;
    state.achievements[achievements[group]] |= static_cast<int>(kill);
    if (group == 1 && kill) {
      state.EatCow();
    }
  }
  SetMob(pos, (state.mob_map[Index(pos)] != 0u) && !killed);
  if (!InBounds(pos) || attacked) {
    return;
  }
  int& block = state.map[Index(pos)];
  Unlock(state.Collect(&block, block == b::GRASS && rng_.Uniform() < 0.1f));
  if (block == b::RIPE_PLANT) {
    SetBlock(pos, b::PLANT);
    state.player_food = std::min(9, state.player_food + 4);
    state.player_hunger = 0;
    state.achievements[c::EAT_PLANT] = 1u;
    int index = 0;
    for (int i = 0; i < params.max_growing_plants; ++i) {
      if (state.growing_plants_positions[i] == pos) {
        index = i;
        break;
      }
    }
    state.growing_plants_age[index] = 0;
  }
}

int Player::Collect(int* block, bool sapling) {
  auto& inv = inventory;
  const std::array<int, 5> blocks{b::TREE, b::STONE, b::COAL, b::IRON,
                                  b::DIAMOND};
  const std::array<bool, 5> allowed{
      true, inv.wood_pickaxe != 0, inv.wood_pickaxe != 0,
      inv.stone_pickaxe != 0, inv.iron_pickaxe != 0};
  const std::array<int*, 5> resources{&inv.wood, &inv.stone, &inv.coal,
                                      &inv.iron, &inv.diamond};
  const std::array<int, 5> mining_achievements{
      c::COLLECT_WOOD, c::COLLECT_STONE, c::COLLECT_COAL, c::COLLECT_IRON,
      c::COLLECT_DIAMOND};
  for (int i = 0; i < 5; ++i) {
    if (*block == blocks[i] && allowed[i]) {
      *block = i == 0 ? b::GRASS : b::PATH;
      ++*resources[i];
      return mining_achievements[i];
    }
  }
  if (*block == b::GRASS && sapling) {
    ++inv.sapling;
    return c::COLLECT_SAPLING;
  }
  if (*block == b::WATER) {
    player_drink = std::min(9, player_drink + 1);
    player_thirst = 0;
    return c::COLLECT_DRINK;
  }
  return c::COUNT;
}

int Player::Place(int action, int* block, Rules rules) {
  auto& inv = inventory;
  const bool ground =
      !Solid(*block) && (*block != b::LAVA || rules == Rules::kClassic);
  const int cost = rules == Rules::kClassic ? 1 : 4;
  if (action == a::PLACE_TABLE && ground && inv.wood >= 2) {
    *block = b::CRAFTING_TABLE;
    inv.wood -= 2;
    return c::PLACE_TABLE;
  }
  if (action == a::PLACE_FURNACE && ground && inv.stone >= cost) {
    *block = b::FURNACE;
    inv.stone -= cost;
    return c::PLACE_FURNACE;
  }
  if (action == a::PLACE_STONE && (*block == b::WATER || !Solid(*block)) &&
      inv.stone > 0) {
    *block = b::STONE;
    --inv.stone;
    return c::PLACE_STONE;
  }
  if (action == a::PLACE_PLANT && *block == b::GRASS && inv.sapling > 0) {
    --inv.sapling;
    return c::PLACE_PLANT;
  }
  return c::COUNT;
}

void Game::ClassicPlace(int action) {
  const Pos pos = state.Target();
  if (!InBounds(pos) || InMob(pos)) {
    return;
  }
  const int event =
      state.Place(action, &state.map[Index(pos)], Rules::kClassic);
  Unlock(event);
  if (event == c::PLACE_PLANT) {
    SetBlock(pos, b::PLANT);
    for (int i = 0; i < params.max_growing_plants; ++i) {
      if (state.growing_plants_mask[i] == 0u) {
        state.growing_plants_positions[i] = pos;
        state.growing_plants_age[i] = 0;
        state.growing_plants_mask[i] = 1u;
        break;
      }
    }
  }
}

void Player::Move(int action, bool allowed) {
  const Pos delta = Direction(action);
  if (allowed) {
    player_position = player_position + delta;
  }
  if (delta != Pos{}) {
    player_direction = action;
  }
}

void Game::MoveMob(Mob* mob, Pos proposed, int cooldown) {
  const Pos position = ClassicValid(proposed) ? proposed : mob->position;
  const bool remains = Distance(mob->position, state.player_position) <
                       params.mob_despawn_distance;
  SetMob(mob->position,
         (state.mob_map[Index(mob->position)] != 0u) && !mob->mask);
  mob->mask = mob->mask && remains;
  SetMob(position, (state.mob_map[Index(position)] != 0u) || mob->mask);
  mob->position = position;
  mob->attack_cooldown = cooldown;
}

void Game::ClassicMobs() {
  for (auto& mob : state.melee_mobs) {
    const int distance = Distance(mob.position, state.player_position);
    const bool chase = distance < 10 && rng_.Uniform() < 0.75f;
    Pos proposed = mob.position + (chase ? TowardPlayer(mob.position)
                                         : Direction(1 + rng_.Integer(4)));
    const bool attack = distance == 1 && mob.attack_cooldown <= 0 && mob.mask;
    if (attack) {
      proposed = mob.position;
      state.player_health -= state.is_sleeping ? 7 : 2;
      state.achievements[c::WAKE_UP] |= static_cast<int>(state.is_sleeping);
      state.is_sleeping = false;
    }
    const int cooldown = attack ? 5 : mob.attack_cooldown - 1;
    MoveMob(&mob, proposed, cooldown);
  }
  for (auto& mob : state.passive_mobs) {
    const Pos proposed = mob.position + Direction(1 + rng_.Integer(8));
    MoveMob(&mob, proposed, mob.attack_cooldown);
  }
  for (auto& mob : state.ranged_mobs) {
    const Pos random = mob.position + Direction(1 + rng_.Integer(4));
    const Pos direction = TowardPlayer(mob.position);
    const int distance = Distance(mob.position, state.player_position);
    Pos proposed = distance >= 10 ? mob.position + direction : random;
    if (distance <= 3) {
      proposed = mob.position - direction;
    }
    if (rng_.Uniform() <= 0.85f) {
      proposed = random;
    }
    const bool attack = ((distance >= 4 && distance <= 5) ||
                         (distance <= 3 && !ClassicValid(proposed))) &&
                        mob.attack_cooldown <= 0 && mob.mask;
    if (attack) {
      for (int i = 0; i < params.max_mob_projectiles; ++i) {
        if (!state.mob_projectiles[i].mask) {
          state.mob_projectiles[i].position = mob.position;
          state.mob_projectiles[i].mask = true;
          state.mob_projectile_directions[i] = direction;
          break;
        }
      }
      proposed = mob.position;
    }
    MoveMob(&mob, proposed, attack ? 4 : mob.attack_cooldown - 1);
  }
  for (int i = 0; i < params.max_mob_projectiles; ++i) {
    auto& mob = state.mob_projectiles[i];
    const Pos proposed = mob.position + state.mob_projectile_directions[i];
    const int block = Block(proposed);
    const bool hit = proposed == state.player_position && mob.mask;
    const bool destroy =
        (block == b::FURNACE || block == b::CRAFTING_TABLE) && mob.mask;
    mob.mask = InBounds(proposed) &&
               (!ClassicSolid(proposed) || block == b::WATER) &&
               !InMob(proposed) && mob.mask;
    mob.position = proposed;
    if (hit) {
      state.player_health -= 2;
      state.is_sleeping = false;
    }
    SetBlock(proposed, destroy ? b::PATH : block);
  }
}

void Game::ClassicSpawn() {
  auto spawn = [&](std::vector<Mob>& mobs, float chance, int kind, int health) {
    auto slot = std::find_if(mobs.begin(), mobs.end(),
                             [](const Mob& mob) { return !mob.mask; });
    if (slot == mobs.end()) {
      SetMob(mobs.front().position, true);
      return;
    }
    const int min_distance = kind == 0 ? 3 : 9;
    if (params.mob_despawn_distance <= min_distance + 1 ||
        rng_.Uniform() >= chance) {
      return;
    }
    const int position = SampleCell(rng_, Cells(), [&](int cell) {
      const Pos pos{cell / params.width, cell % params.width};
      const int block = state.map[cell];
      const bool terrain =
          (kind < 2 && block == b::GRASS) || (kind > 0 && block == b::PATH);
      const int distance = Distance(pos, state.player_position);
      return terrain && distance > min_distance &&
             distance < params.mob_despawn_distance && !state.mob_map[cell];
    });
    if (position >= 0) {
      slot->position = {position / params.width, position % params.width};
      slot->health = static_cast<float>(health);
      slot->mask = true;
      SetMob(slot->position, true);
    }
  };
  spawn(state.passive_mobs, params.spawn_cow_chance, 0, params.cow_health);
  const float night = 1.0f - state.light_level;
  spawn(state.melee_mobs,
        params.spawn_zombie_base_chance +
            params.spawn_zombie_night_chance * night * night,
        1, params.zombie_health);
  spawn(state.ranged_mobs, params.spawn_skeleton_chance, 2,
        params.skeleton_health);
}

void Player::UpdateLife() {
  const float add = is_sleeping ? 0.5f : 1.0f;
  player_hunger += add;
  if (player_hunger > 25) {
    player_food = std::max(0, player_food - 1);
    player_hunger = 0;
  }
  player_thirst += add;
  if (player_thirst > 20) {
    player_drink = std::max(0, player_drink - 1);
    player_thirst = 0;
  }
  player_fatigue =
      is_sleeping ? std::min(player_fatigue - 1, 0.0f) : player_fatigue + 1;
  if (player_fatigue > 30) {
    player_energy = std::max(0, player_energy - 1);
    player_fatigue = 0;
  }
  if (player_fatigue < -10) {
    player_energy = std::min(9, player_energy + 1);
    player_fatigue = 0;
  }
  const bool necessities =
      player_food > 0 && player_drink > 0 && (player_energy > 0 || is_sleeping);
  const float recovering = is_sleeping ? 2.0f : 1.0f;
  const float starving = is_sleeping ? -0.5f : -1.0f;
  player_recover += necessities ? recovering : starving;
  if (player_recover > 25) {
    player_health = std::min(9.0f, player_health + 1);
    player_recover = 0;
  }
  if (player_recover < -15) {
    --player_health;
    player_recover = 0;
  }
}

void Game::Plants() {
  for (int i = 0; i < params.max_growing_plants; ++i) {
    auto& age = state.growing_plants_age[i];
    age = (age + 1) * state.growing_plants_mask[i];
    if (age >= 600) {
      SetBlock(state.growing_plants_positions[i], b::RIPE_PLANT, 0);
    }
  }
}

void Player::ClampInventory() {
  auto& inv = inventory;
  for (int* item :
       {&inv.wood, &inv.stone, &inv.coal, &inv.iron, &inv.diamond, &inv.sapling,
        &inv.wood_pickaxe, &inv.stone_pickaxe, &inv.iron_pickaxe,
        &inv.wood_sword, &inv.stone_sword, &inv.iron_sword}) {
    *item = std::min(9, *item);
  }
}

float Game::ClassicStep(int action) {
  const auto achievements = state.achievements;
  const float health = state.player_health;
  if (state.is_sleeping) {
    action = a::NOOP;
  }
  if (action >= a::MAKE_WOOD_PICKAXE && Near(b::CRAFTING_TABLE)) {
    Unlock(state.Craft(action, Near(b::FURNACE), Rules::kClassic));
  }
  ClassicDo(action);
  ClassicPlace(action);
  const Pos proposed = state.player_position + Direction(action);
  state.Move(action, ClassicValid(proposed) || Block(proposed) == b::LAVA);
  ClassicMobs();
  ClassicSpawn();
  Plants();
  state.is_sleeping |= action == a::SLEEP && state.player_energy < 9;
  if (state.is_sleeping && state.player_energy >= 9) {
    state.is_sleeping = false;
    Unlock(c::WAKE_UP);
  }
  state.UpdateLife();
  state.ClampInventory();
  if (Block(state.player_position) == b::LAVA) {
    state.player_health = 0;
  }
  state.player_health = std::max(0.0f, state.player_health);
  int earned = 0;
  for (std::size_t i = 0; i < achievements.size(); ++i) {
    earned += state.achievements[i] - achievements[i];
  }
  const float reward =
      std::fma(state.player_health - health, 0.1f, static_cast<float>(earned));
  ++state.timestep;
  state.light_level = Light(state.timestep);
  return reward;
}

}  // namespace craftax
