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

#include "envpool/craftax/crafter_game.h"

#include <gtest/gtest.h>

namespace craftax {
namespace a = classic::action;
namespace b = classic::block;

TEST(Crafter, SmeltIron) {
  CrafterGame game({3, 3}, {9, 9}, 0);
  game.Reset();
  auto& inv = game.player.inventory;
  inv.wood = 3;
  inv.stone = 3;
  inv.coal = 1;
  inv.iron = 1;
  EXPECT_EQ(game.Step(a::PLACE_FURNACE), 0);
  EXPECT_EQ(inv.stone, 3);
  game.Step(a::PLACE_TABLE);
  EXPECT_EQ(game.Step(a::MAKE_IRON_PICKAXE), 0);
  // Mine the fourth stone, then place the furnace on the cleared path.
  game.map[game.Index({1, 2})] = b::STONE;
  inv.wood_pickaxe = 1;
  game.Step(a::RIGHT);
  game.Step(a::DO);
  EXPECT_EQ(game.Step(a::PLACE_FURNACE), 1);
  EXPECT_EQ(inv.stone, 0);
  EXPECT_EQ(game.Step(a::MAKE_IRON_PICKAXE), 1);
  EXPECT_EQ(inv.iron_pickaxe, 1);
  EXPECT_EQ(inv.wood + inv.coal + inv.iron, 0);
}

}  // namespace craftax
