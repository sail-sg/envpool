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

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "envpool/jaxmarl/match.h"
#include "envpool/jaxmarl/tiles.h"

namespace jaxmarl {
namespace {

struct Kitchen {
  bool v2;
  std::string_view name;
  int width;
  int ingredients;
  std::string_view grid;
  std::vector<int> starts, recipes;

  int Size() const { return static_cast<int>(grid.size()); }
  int Height() const { return Size() / width; }
};

const std::array kKitchens = {
#include "third_party/jaxmarl/overcooked.inc"
};

// V2 packs the plate and cooked flags below two bits per ingredient count.
constexpr int kPlate = 1, kCooked = 2, kDish = kPlate | kCooked;
constexpr int kCookTime = 20, kButtonTime = 10;
const std::array<cv::Point, 4> kDirs = {{{0, -1}, {0, 1}, {1, 0}, {-1, 0}}};

int Ingredient(int i) { return 4 << (2 * i); }
int Count(int item, int i) { return (item / Ingredient(i)) & 3; }
int Total(int item) {
  int n = 0;
  for (int bits = item >> 2; bits != 0; bits >>= 2) {
    n += bits & 3;
  }
  return n;
}

template <bool V2>
struct CookingFns {
  using Pixel = std::conditional_t<V2, int, std::uint8_t>;

  static const Kitchen& Layout(const std::string& name) {
    for (const auto& k : kKitchens) {
      if (k.v2 == V2 && k.name == name) {
        return k;
      }
    }
    throw std::invalid_argument("Unknown Overcooked layout: " + name);
  }

  static auto DefaultConfig() {
    auto common = MakeDict("layout"_.Bind(std::string("cramped_room")),
                           "random_reset"_.Bind(false));
    if constexpr (V2) {
      return ConcatDict(common,
                        MakeDict("agent_view_size"_.Bind(0),
                                 "random_agent_positions"_.Bind(false),
                                 "start_cooking_interaction"_.Bind(false),
                                 "negative_rewards"_.Bind(false),
                                 "sample_recipe_on_delivery"_.Bind(false),
                                 "indicate_successful_delivery"_.Bind(false)));
    } else {
      return common;
    }
  }

  template <class C>
  static int Configure(C& c) {
    if constexpr (V2) {
      if (c["agent_view_size"_] < 0 || c["agent_view_size"_] > 128) {
        throw std::invalid_argument(
            "agent_view_size must be between 0 and 128");
      }
    }
    return static_cast<int>(Layout(c["layout"_]).starts.size());
  }

  template <class C>
  static auto StateSpec(const C& c) {
    const auto& k = Layout(c["layout"_]);
    int w = k.width;
    int h = k.Height();
    int depth = 26;
    if constexpr (V2) {
      depth = 25 + 5 * k.ingredients + c["indicate_successful_delivery"_];
      if (c["agent_view_size"_]) {
        w = h = 2 * c["agent_view_size"_] + 1;
      }
    }
    return ConcatDict(
        PlayerInfo(c),
        MakeDict("obs"_.Bind(Spec<Pixel>({-1, h, w, depth}, {0, 255})),
#ifdef ENVPOOL_TEST
                 "info:recipe"_.Bind(Spec<int>({})),
#endif
                 "info:shaped_reward"_.Bind(Spec<float>({-1}))));
  }
  template <class C>
  static auto ActionSpec(const C&) {
    return MakeDict("players.action"_.Bind(Spec<int>({-1}, {0, 5})));
  }
};

struct Cell {
  int item = 0, timer = 0;
};

struct Chef {
  int pos = -1, dir = 0, held = 0;
};

const std::array<cv::Scalar, 4> kIngredients = {{
    {255, 255, 0},
    {0, 150, 0},
    {160, 32, 240},
    {0, 255, 255},
}};
const cv::Scalar kOrange{230, 180, 0}, kBlack = cv::Scalar::all(25);

void DrawIngredients(cv::Mat tile, int item,
                     const std::array<cv::Point, 3>& centers, int radius) {
  int n = 0;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < Count(item, i); ++j) {
      cv::circle(tile, centers[n++], radius, kIngredients[i], cv::FILLED);
    }
  }
}

void DrawItem(cv::Mat tile, int item, bool held, bool v2) {
  cv::Point at = held ? cv::Point{75, 75} : cv::Point{50, 50};
  if ((item & kPlate) != 0) {
    cv::circle(tile, at, held || !v2 ? 20 : 30, kWhite, cv::FILLED);
  }
  if ((item & kCooked) != 0) {
    if (v2) {
      int delta = held ? -10 : 10;
      DrawIngredients(tile, item,
                      {at + cv::Point(0, -delta), at + cv::Point(-10, delta),
                       at + cv::Point(10, delta)},
                      10);
    } else {
      cv::circle(tile, at, 13, kOrange, cv::FILLED);
    }
  } else if (item > kPlate) {
    DrawIngredients(tile, item, {at, at, at}, 15);
  }
}

void DrawStation(cv::Mat tile, char kind, const Cell& cell, int recipe,
                 bool v2) {
  if (kind == '.') {
    GridLines(tile);
    return;
  }
  tile.setTo(kGrey);
  if (kind == '#') {
    DrawItem(tile, cell.item, false, v2);
  } else if (kind == 'D') {
    tile(cv::Rect(10, 10, 80, 80)).setTo(kGreen);
  } else if (kind == 'L') {
    for (auto p : {cv::Point(30, 30), {75, 42}, {40, 75}}) {
      cv::circle(tile, p, 20, kWhite, cv::FILLED);
    }
  } else if (kind == 'B' || kind == 'R') {
    tile(cv::Rect(10, 10, 80, 80)).setTo(cv::Scalar(139, 69, 19));
    if (kind == 'R' || (cell.timer != 0)) {
      DrawItem(tile, recipe | kDish, false, v2);
    } else {
      cv::circle(tile, {50, 50}, 20, kRed, cv::FILLED);
    }
  } else if (kind == 'P') {
    if (!v2 && ((cell.item & kCooked) != 0)) {
      tile(cv::Rect(12, 23, 76, 12)).setTo(kOrange);
    } else {
      DrawIngredients(tile, cell.item, {cv::Point(23, 33), {77, 33}, {50, 33}},
                      13);
    }
    tile(cv::Rect(10, 33, 80, 57)).setTo(kBlack);
    if ((cell.item != 0) && ((cell.item & kCooked) == 0) && (cell.timer == 0)) {
      cv::line(tile, {10, 23}, {86, -1}, kBlack, 3);
      cv::line(tile, {37, 10}, {56, 4}, kBlack, 4);
    } else {
      tile(cv::Rect(10, 21, 80, 4)).setTo(kBlack);
      tile(cv::Rect(40, 16, 20, 5)).setTo(kBlack);
    }
  } else {
    for (auto p : {cv::Point(50, 15), {30, 40}, {80, 35}, {40, 80}, {75, 75}}) {
      cv::circle(tile, p, 15, kIngredients[kind - '0'], cv::FILLED);
    }
  }
  if (cell.timer != 0) {
    int duration = kind == 'P' ? kCookTime : kButtonTime;
    tile(cv::Rect(10, 83, 80 - 80 * cell.timer / duration, 5)).setTo(kGreen);
  }
}

template <bool V2>
class Cooking : public Match<CookingFns<V2>>, public RenderableEnv {
  using Fns = CookingFns<V2>;
  using Base = Match<Fns>;
  using Pixel = typename Fns::Pixel;
  using Base::kPlayers;
  using Base::rng_;
  using Base::spec_;

 public:
  using typename Base::Action;
  using typename Base::Spec;

  Cooking(const Spec& spec, int id)
      : Base(spec, id),
        k_(Fns::Layout(spec.config["layout"_])),
        cells_(k_.Size()) {}

  void Reset() override {
    const auto& c = spec_.config;
    bool random = c["random_reset"_];
    bool move = random;
    if constexpr (V2) {
      move |= c["random_agent_positions"_];
    }
    recipe_ = SampleRecipe();
    for (int i = 0; i < kPlayers; ++i) {
      chefs_[i] = {move ? SamplePosition(i) : k_.starts[i],
                   move || !V2 ? rng_.Integer(4) : 0,
                   random ? SampleItem(false) : 0};
    }
    for (int p = 0; p < k_.Size(); ++p) {
      cells_[p] = {};
      if (random && k_.grid[p] == 'P') {
        cells_[p] = SamplePot();
      } else if (V2 && random && k_.grid[p] == '#') {
        cells_[p].item = SampleItem(true);
      }
    }
    Write(0, {}, false);
  }

  void Step(const Action& action) override {
    const auto* acts =
        static_cast<const int*>(action["players.action"_].Data());
    std::array<int, 2> next;
    int plates = 0;
    for (int i = 0; i < kPlayers; ++i) {
      auto& chef = chefs_[i];
      plates += static_cast<int>(chef.held == kPlate);
      next[i] = chef.pos;
      if (acts[i] < 4) {
        constexpr std::array v2_directions = {2, 1, 3, 0};
        chef.dir = V2 ? v2_directions[acts[i]] : acts[i];
        int to = Neighbor(chef.pos, chef.dir);
        if (k_.grid[to] == '.') {
          next[i] = to;
        }
      }
    }
    // Simultaneous moves may follow a chef but cannot swap or overlap.
    if (kPlayers == 1 || (next[0] != next[1] && (next[0] != chefs_[1].pos ||
                                                 next[1] != chefs_[0].pos))) {
      for (int i = 0; i < kPlayers; ++i) {
        chefs_[i].pos = next[i];
      }
    }
    float reward = 0;
    std::array<float, 2> shaped{};
    bool delivered = false;
    for (int i = 0; i < kPlayers; ++i) {
      if (acts[i] == 5) {
        int before = chefs_[i].held;
        float score = Interact(chefs_[i], plates, &shaped[i]);
        delivered |= score > 0;
        reward += score;
        // V2 counts plates held at the start of simultaneous interactions.
        if (!V2) {
          plates += static_cast<int>(chefs_[i].held == kPlate) -
                    static_cast<int>(before == kPlate);
        }
      }
    }
    for (int p = 0; p < k_.Size(); ++p) {
      auto& cell = cells_[p];
      if (cell.timer == 0) {
        continue;
      }
      if (--cell.timer == 0 && k_.grid[p] == 'P') {
        cell.item |= kCooked;
      }
    }
    if constexpr (V2) {
      if (delivered && spec_.config["sample_recipe_on_delivery"_]) {
        recipe_ = SampleRecipe();
      }
    }
    Write(reward, shaped, delivered);
  }

  std::pair<int, int> RenderSize(int w, int h) const override {
    return {w > 0 ? w : k_.width * 32, h > 0 ? h : k_.Height() * 32};
  }

  void Render(int w, int h, int, unsigned char* rgb) override {
    cv::Mat board(k_.Height() * kTile, k_.width * kTile, CV_8UC3, cv::Scalar());
    for (int p = 0; p < k_.Size(); ++p) {
      cv::Mat tile = board(
          cv::Rect(p % k_.width * kTile, p / k_.width * kTile, kTile, kTile));
      DrawStation(tile, k_.grid[p], cells_[p], recipe_, V2);
      for (int i = 0; i < kPlayers; ++i) {
        if (p == chefs_[i].pos) {
          DrawAgent(tile, kDirs[chefs_[i].dir], i == 0 ? kRed : kBlue);
          DrawItem(tile, chefs_[i].held, true, V2);
        }
      }
    }
    ResizeBoard(board, w, h, rgb);
  }

 private:
  const Kitchen& k_;
  std::vector<Cell> cells_;
  std::array<Chef, 2> chefs_;
  int recipe_ = 0;

  int Neighbor(int pos, int dir) const {
    // The registered layouts are enclosed by solid stations and counters.
    return pos + kDirs[dir].x + k_.width * kDirs[dir].y;
  }

  int SamplePosition(int i) {
    std::vector<int> slots;
    if (V2) {
      slots.push_back(k_.starts[i]);
      for (size_t j = 0; j < slots.size(); ++j) {
        for (int d = 0; d < 4; ++d) {
          int p = Neighbor(slots[j], d);
          if (k_.grid[p] == '.' &&
              std::find(slots.begin(), slots.end(), p) == slots.end()) {
            slots.push_back(p);
          }
        }
      }
    } else {
      for (int p = 0; p < k_.Size(); ++p) {
        if (k_.grid[p] == '.') {
          slots.push_back(p);
        }
      }
    }
    if (i > 0) {
      slots.erase(std::remove(slots.begin(), slots.end(), chefs_[0].pos),
                  slots.end());
    }
    return slots[rng_.Integer(slots.size())];
  }

  int SampleRecipe() { return k_.recipes[rng_.Integer(k_.recipes.size())]; }
  int SampleItem(bool counter) {
    int x;
    if constexpr (V2) {
      x = counter ? rng_.WeightedIndex({5, 1, 3, 1})
                  : rng_.WeightedIndex({10, 2, 5, 3});
    } else {
      x = rng_.Integer(4);
    }
    if (x < 2) {
      return x;
    }
    return x == 2 ? Ingredient(rng_.Integer(k_.ingredients))
                  : SampleRecipe() | kDish;
  }

  bool ManualStart() const {
    if constexpr (V2) {
      return spec_.config["start_cooking_interaction"_];
    }
    return false;
  }

  Cell SamplePot() {
    if (!V2) {
      int status = rng_.Integer(24);
      if (status > kCookTime) {
        return {4 * (23 - status), 0};
      }
      return {recipe_ | ((status != 0) ? 0 : kCooked), status};
    }
    int phase = rng_.WeightedIndex({8, 7, 3, 2});
    if (phase == 0) {
      return {};
    }
    Cell pot{phase == 3 ? kCooked : 0,
             phase == 2 ? rng_.Integer(kCookTime) + 1 : 0};
    int n = phase == 1 || ManualStart() ? rng_.Integer(3) + 1 : 3;
    for (int i = 0; i < n; ++i) {
      pot.item += Ingredient(rng_.Integer(k_.ingredients));
    }
    return pot;
  }

  bool PlateNeeded(int held) const {
    int dishes = 0;
    for (int p = 0; p < k_.Size(); ++p) {
      if (cells_[p].item == kPlate) {
        return false;
      }
      dishes += static_cast<int>(k_.grid[p] == 'P' && cells_[p].item != 0);
    }
    return dishes > held;
  }

  float Interact(Chef& chef, int plates, float* shaped) {
    int p = Neighbor(chef.pos, chef.dir);
    int& hand = chef.held;
    auto& cell = cells_[p];
    char kind = k_.grid[p];
    if (kind == '#' && ((hand == 0) || (cell.item == 0))) {
      std::swap(hand, cell.item);
    } else if (kind == 'L' && (hand == 0)) {
      *shaped = PlateNeeded(plates) ? 3 : 0;
      hand = kPlate;
    } else if (kind >= '0' && kind <= '9' && (hand == 0)) {
      hand = Ingredient(kind - '0');
    } else if (kind == 'D' && ((hand & kCooked) != 0)) {
      bool match = hand == (recipe_ | kDish);
      hand = 0;
      if constexpr (V2) {
        if (!match && spec_.config["negative_rewards"_]) {
          return -20;
        }
      }
      return match ? 20 : 0;
    } else if (kind == 'B' && (hand == 0)) {
      cell.timer = kButtonTime;
      return -5;
    } else if (kind == 'P' && (cell.timer == 0)) {
      if ((cell.item & kCooked) != 0) {
        if (hand == kPlate) {
          hand |= cell.item;
          cell.item = 0;
          *shaped = hand == (recipe_ | kDish) ? 5 : 0;
        }
      } else if (ManualStart() && cell.item && (hand == 0)) {
        *shaped = cell.item == recipe_ ? 5 : 0;
        cell.timer = kCookTime;
      } else {
        if ((hand != 0) && ((hand & kDish) == 0) && Total(cell.item) < 3) {
          int mask = 3 * hand;
          *shaped = (cell.item & mask) < (recipe_ & mask) ? 3 : 0;
          cell.item += hand;
          hand = 0;
        }
        if (!ManualStart() && Total(cell.item) == 3) {
          cell.timer = kCookTime;
        }
      }
    }
    return 0;
  }

  void ObserveClassic(int i, int p, Pixel* out) const {
    const Cell& cell = cells_[p];
    char kind = k_.grid[p];
    int item = cell.item;
    for (int j = 0; j < kPlayers; ++j) {
      if (chefs_[j].pos == p) {
        int other = static_cast<int>(i != j);
        out[other] = out[2 + other * 4 + chefs_[j].dir] = 1;
        item = chefs_[j].held;
      }
    }
    bool ready = (item & kCooked) != 0;
    bool cooking = cell.timer > 0 && cell.timer < kCookTime;
    out[10] = kind == 'P';
    out[11] = kind == '#' && (item == 0);
    out[12] = kind == '0';
    out[14] = kind == 'L';
    out[15] = kind == 'D';
    out[16] = kind == 'P' && !ready && !cooking ? Count(item, 0) : 0;
    out[18] = ready || cooking ? 3 : 0;
    out[20] = cooking ? cell.timer : 0;
    out[21] = ready;
    out[22] = item == kPlate;
    out[23] = kind != 'P' && item == Ingredient(0);
    out[25] = this->CurrentMaxEpisodeSteps() - this->CurrentStep() < 40;
  }

  Pixel* EncodeItem(int item, Pixel* out) const {
    *out++ = item & kPlate;
    *out++ = (item & kCooked) != 0;
    for (int j = 0; j < k_.ingredients; ++j) {
      *out++ = Count(item, j);
    }
    return out;
  }

  void ObserveRecipe(int i, int p, bool delivered, Pixel* out) const {
    char kind = k_.grid[p];
    int stride = 7 + k_.ingredients;
    for (int j = 0; j < kPlayers; ++j) {
      if (chefs_[j].pos == p) {
        Pixel* agent = out + (i == j ? 0 : stride);
        agent[0] = agent[1 + chefs_[j].dir] = 1;
        EncodeItem(chefs_[j].held, agent + 5);
      }
    }
    out += 2 * stride;
    for (char symbol : std::string_view("#DPRBL")) {
      *out++ = kind == symbol;
    }
    for (int j = 0; j < k_.ingredients; ++j) {
      *out++ = kind == '0' + j;
    }
    bool visible = kind == 'R' || (kind == 'B' && cells_[p].timer > 0);
    out = EncodeItem(cells_[p].item, out);
    out = EncodeItem(visible ? recipe_ : 0, out);
    *out++ = kind == 'P' ? cells_[p].timer : 0;
    if (spec_.config["indicate_successful_delivery"_]) {
      *out = kind == 'D' && delivered;
    }
  }

  void Write(float reward, const std::array<float, 2>& shaped, bool delivered) {
    auto state = this->Transition(false);
    state["reward"_].Fill(reward);
    state["obs"_].Zero();
#ifdef ENVPOOL_TEST
    state["info:recipe"_] = recipe_;
#endif
    const auto& shape = spec_.state_spec["obs"_].shape;
    for (int i = 0; i < kPlayers; ++i) {
      state["info:shaped_reward"_][i] = shaped[i];
      auto* out = static_cast<Pixel*>(state["obs"_][i].Data());
      int x0 = 0;
      int y0 = 0;
      if constexpr (V2) {
        if (int view = spec_.config["agent_view_size"_]) {
          x0 = chefs_[i].pos % k_.width - view;
          y0 = chefs_[i].pos / k_.width - view;
        }
      }
      for (int y = std::max(0, y0); y < std::min(k_.Height(), y0 + shape[1]);
           ++y) {
        for (int x = std::max(0, x0); x < std::min(k_.width, x0 + shape[2]);
             ++x) {
          int p = y * k_.width + x;
          Pixel* tile = out + ((y - y0) * shape[2] + x - x0) * shape[3];
          if constexpr (V2) {
            ObserveRecipe(i, p, delivered, tile);
          } else {
            ObserveClassic(i, p, tile);
          }
        }
      }
    }
  }
};

}  // namespace

void RegisterCooking(py::module_& m) {
  REGISTER_MATCH(Overcooked, Cooking<false>)
  REGISTER_MATCH(OvercookedV2, Cooking<true>)
  py::list classic;
  py::list recipes;
  for (const auto& k : kKitchens) {
    (k.v2 ? recipes : classic).append(k.name);
  }
  m.attr("OVERCOOKED_LAYOUTS") = classic;
  m.attr("OVERCOOKED_V2_LAYOUTS") = recipes;
}

}  // namespace jaxmarl
