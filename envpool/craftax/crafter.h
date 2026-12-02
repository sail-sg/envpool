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

#ifndef ENVPOOL_CRAFTAX_CRAFTER_H_
#define ENVPOOL_CRAFTAX_CRAFTER_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "envpool/core/env.h"
#include "envpool/craftax/crafter_game.h"
#include "envpool/craftax/crafter_info.h"
#include "envpool/craftax/renderer.h"

namespace craftax {

struct CrafterFns {
  using Extent = std::variant<int, std::vector<int>>;
  static const auto& Pair(const Extent& extent) {
    return std::get<std::vector<int>>(extent);
  }

  static auto DefaultConfig() {
    return MakeDict("area"_.Bind(std::vector<int>{64, 64}),
                    "view"_.Bind(Extent{std::vector<int>{9, 9}}),
                    "size"_.Bind(Extent{std::vector<int>{64, 64}}),
                    "reward"_.Bind(true));
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    const auto& area = conf["area"_];
    const auto& view = Pair(conf["view"_]);
    const auto& size = Pair(conf["size"_]);
    for (const auto* dims : {&area, &view, &size}) {
      if (dims->size() != 2 || (*dims)[0] < 1 || (*dims)[1] < 1 ||
          (*dims)[0] > std::numeric_limits<int>::max() / 4 / (*dims)[1]) {
        throw std::invalid_argument(
            "Crafter requires positive (width, height) pairs");
      }
    }
    if (view[1] <= InventoryRows(view[0]) || size[0] / view[0] < 2 ||
        size[1] / view[1] < 2) {
      throw std::invalid_argument(
          "Crafter view must fit the inventory, scene and digits");
    }
    auto fields = MakeDict(
        "obs"_.Bind(Spec<std::uint8_t>({size[1], size[0], 3}, {0, 255})),
        TerminationSpec(conf), "info:discount"_.Bind(Spec<float>({}, {0, 1})),
        "info:reward"_.Bind(Spec<float>({})),
        "info:player_pos"_.Bind(Spec<std::int64_t>({2})),
        "info:semantic"_.Bind(Spec<std::uint8_t>(area, {1, 18})));
#ifdef ENVPOOL_TEST
    // At most five draws per active object, two per species per 12x12
    // chunk, and a possible sapling draw. The first entry holds the count.
    const int radius = 2 * std::max(view[0], view[1]);
    const auto active =
        std::min<std::int64_t>(area[0] * area[1], 2LL * radius * radius);
    constexpr int chunk = CrafterGame::kChunk;
    const int chunks =
        (1 + (area[0] - 1) / chunk) * (1 + (area[1] - 1) / chunk);
    const auto draws = 2 + 5 * active + 6 * chunks;
    if (draws > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("Crafter world exceeds test state size");
    }
    return ConcatDict(
        ConcatDict(fields, CrafterInfoSpec()),
        MakeDict("info:materials"_.Bind(Spec<std::uint8_t>(area)),
                 "info:draws"_.Bind(Spec<double>({static_cast<int>(draws)}))));
#else
    return ConcatDict(fields, CrafterInfoSpec());
#endif
  }

  template <typename Config>
  static auto ActionSpec(const Config&) {
    return MakeDict(
        "action"_.Bind(Spec<int>({-1}, {0, classic::action::COUNT - 1})));
  }
};

class CrafterSpec : public EnvSpec<CrafterFns> {
  static ConfigValues Normalize(const ConfigValues& values) {
    Config config(values);
    for (auto* dims : {&config["view"_], &config["size"_]}) {
      if (const auto* n = std::get_if<int>(dims)) {
        *dims = std::vector<int>{*n, *n};
      }
    }
    return config.AllValues();
  }

 public:
  const auto& View() const { return CrafterFns::Pair(config["view"_]); }
  const auto& Size() const { return CrafterFns::Pair(config["size"_]); }

  explicit CrafterSpec(const ConfigValues& values)
      : EnvSpec(Normalize(values)), textures(CrafterTextures(View(), Size())) {}
  std::shared_ptr<const Textures> textures;
};

class CrafterEnv : public TimeLimitEnv<CrafterSpec>, public RenderableEnv {
 public:
  explicit CrafterEnv(const Spec& spec, int env_id)
      : TimeLimitEnv(spec, env_id),
        game_(spec.config["area"_], spec.View(), seed_),
        frame_(spec.Size()[0] * spec.Size()[1] * 3) {}

  void Reset() override {
    game_.Reset();
    WriteState(0);
  }

  void Step(const Action& action) override {
    WriteState(game_.Step(action["action"_]));
  }

  std::pair<int, int> RenderSize(int width, int height) const override {
    const auto& size = spec_.Size();
    return {width > 0 ? width : size[0], height > 0 ? height : size[1]};
  }

  void Render(int width, int height, int camera_id,
              unsigned char* rgb) override {
    const auto& size = spec_.Size();
    RenderRgb(frame_, size[0], size[1], width, height, camera_id, rgb);
  }

 private:
  CrafterGame game_;
  std::vector<unsigned char> frame_;

  void WriteState(float reward) {
    const auto& p = game_.player;
    const bool dead = p.player_health <= 0;
    auto state = Transition(spec_.config["reward"_] ? reward : 0.0f, dead);
    const auto& size = spec_.Size();
    CrafterPixels(game_, *spec_.textures, size[0], size[1], frame_.data());
    state["obs"_].Assign(frame_.data(), frame_.size());
    state["info:discount"_] = static_cast<float>(!dead);
    state["info:reward"_] = reward;
    state["info:player_pos"_][0] = p.player_position.x;
    state["info:player_pos"_][1] = p.player_position.y;
    WriteCrafterInfo(state, p, game_.counts);
    auto* grid = static_cast<std::uint8_t*>(state["info:semantic"_].Data());
    static constexpr auto ids = [] {
      std::array<std::uint8_t, classic::block::COUNT> result{};
      for (std::size_t i = 1; i < std::size(kCrafterMaterials); ++i) {
        result[kCrafterMaterials[i]] = static_cast<std::uint8_t>(i);
      }
      return result;
    }();
    std::transform(game_.map.begin(), game_.map.end(), grid,
                   [](int block) { return ids[block]; });
#ifdef ENVPOOL_TEST
    state["info:materials"_].Assign(grid, game_.map.size());
    auto& draws = state["info:draws"_];
    CHECK_LT(game_.draws.size(), draws.size);
    draws.Fill(0);
    draws[0] = static_cast<double>(game_.draws.size());
    std::copy(game_.draws.begin(), game_.draws.end(),
              static_cast<double*>(draws.Data()) + 1);
#endif
    grid[game_.Index(p.player_position)] =
        static_cast<std::uint8_t>(Kind::kPlayer);
    for (const auto& obj : game_.objects) {
      grid[game_.Index(obj.pos)] = static_cast<std::uint8_t>(obj.kind);
    }
  }
};

}  // namespace craftax

#endif  // ENVPOOL_CRAFTAX_CRAFTER_H_
