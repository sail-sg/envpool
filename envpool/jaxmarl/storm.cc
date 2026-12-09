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
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "envpool/jaxmarl/match.h"
#include "envpool/jaxmarl/tiles.h"

namespace jaxmarl {
namespace {

enum Mode : std::uint8_t { Grid, Pair, Matrix };
using Payoff = std::vector<std::vector<std::vector<float>>>;
using Point = cv::Point;
const std::array<Point, 4> kDirs = {{{0, 1}, {1, 0}, {0, -1}, {-1, 0}}};

// The first two games have fixed corner spawns on an 8 x 8 board.
const std::array<Point, 18> kSpawns = {{
    {0, 0},
    {0, 1},
    {0, 2},
    {1, 0},
    {1, 2},
    {0, 7},
    {0, 6},
    {0, 5},
    {1, 7},
    {7, 0},
    {7, 1},
    {7, 2},
    {6, 0},
    {7, 7},
    {7, 6},
    {7, 5},
    {6, 7},
    {6, 5},
}};
const std::array<Point, 12> kCoins = {{
    {1, 1},
    {1, 2},
    {2, 1},
    {1, 6},
    {2, 6},
    {1, 5},
    {6, 2},
    {5, 1},
    {6, 1},
    {6, 6},
    {6, 5},
    {5, 6},
}};

constexpr int kWall = -1, kBeam = -2, kCoin = -3;
const std::array<cv::Scalar, 2> kResourceColors = {{
    {44, 160, 44},
    {214, 39, 40},
}};
const std::array<cv::Scalar, 8> kPlayerColors = {{
    {255, 127, 14},
    {31, 119, 180},
    {236, 64, 122},
    {255, 235, 59},
    {41, 182, 246},
    {171, 71, 188},
    {121, 85, 72},
    {255, 205, 210},
}};

struct Player {
  Point pos;
  int dir = 0;
  int frozen = 0;
  std::array<int, 2> stock{};
  int Total() const { return stock[0] + stock[1]; }
};

template <Mode M>
struct StormFns {
  static constexpr std::array<int, 3> kChannels{16, 10, 14};
  static constexpr std::array<int, 3> kMaxPlayers{8, 2, 32};
  static auto ObsKey() {
    if constexpr (M == Grid) {
      return "obs:observations"_;
    } else if constexpr (M == Pair) {
      return "obs:observation"_;
    } else {
      return "obs"_;
    }
  }
  static auto DefaultConfig() {
    return MakeDict(
        "num_inner_steps"_.Bind(152), "num_outer_steps"_.Bind(1),
        "num_agents"_.Bind(2), "grid_size"_.Bind(8), "obs_size"_.Bind(5),
        "num_coins"_.Bind(6), "freeze_penalty"_.Bind(5),
        "fixed_coin_location"_.Bind(true),
        "payoff_matrix"_.Bind(Payoff{{{3, 0}, {5, 1}}, {{3, 5}, {0, 1}}}));
  }
  template <class C>
  static int Configure(C& c) {
    int n = c["num_agents"_];
    int side = c["grid_size"_];
    int view = c["obs_size"_];
    int coins = c["num_coins"_];
    if (n < 2 || n > kMaxPlayers[M] || side < 4 || side > 64 || view < 3 ||
        view > 31 || view % 2 == 0 || coins < 1 || coins > 127 ||
        n + 2 * coins > side * side ||
        (M != Matrix && (side != 8 || view != 5 || coins != 6)) ||
        c["freeze_penalty"_] < 2) {
      throw std::invalid_argument("Invalid STORM board or freeze duration");
    }
    const auto& payoff = c["payoff_matrix"_];
    if (payoff.size() != 2 ||
        std::any_of(payoff.begin(), payoff.end(), [](const auto& p) {
          return p.size() != 2 || p[0].size() != 2 || p[1].size() != 2;
        })) {
      throw std::invalid_argument("STORM requires two 2 by 2 payoff matrices");
    }
    LimitRounds(c);
    return n;
  }
  template <class C>
  static auto StateSpec(const C& c) {
    int v = c["obs_size"_];
    auto common = ConcatDict(
        PlayerInfo(c),
        MakeDict("info:inner_episode_done"_.Bind(Spec<bool>({})),
#ifdef ENVPOOL_TEST
                 "info:pose"_.Bind(Spec<int>({-1, 3})),
                 "info:coins"_.Bind(Spec<int>({2, c["num_coins"_], 3})),
#endif
                 ObsKey().Bind(Spec<float>({-1, v, v, kChannels[M]},
                                           {0, M == Matrix ? 127.f : 1.f}))));
    if constexpr (M == Matrix) {
      return ConcatDict(common,
                        MakeDict("info:coin_ratio"_.Bind(Spec<float>({}))));
    } else {
      return ConcatDict(common,
                        MakeDict("obs:inventory"_.Bind(Spec<std::int8_t>(
                            {-1, M == Grid ? 5 : 6}, {-128, 127}))));
    }
  }
  template <class C>
  static auto ActionSpec(const C&) {
    return MakeDict(
        "players.action"_.Bind(Spec<int>({-1}, {0, M == Matrix ? 7 : 4})));
  }
};

template <Mode M>
class Storm : public Match<StormFns<M>>, public RenderableEnv {
  using Fns = StormFns<M>;
  using Base = Match<Fns>;
  using Base::kPlayers;
  using Base::rng_;
  using Base::spec_;

 public:
  using typename Base::Action;
  using typename Base::Spec;

  Storm(const Spec& spec, int id)
      : Base(spec, id),
        kSide(spec.config["grid_size"_]),
        kView(spec.config["obs_size"_]),
        kCount(spec.config["num_coins"_]),
        grid_(kSide * kSide),
        agents_(kPlayers),
        coins_(2 * kCount),
        timers_(2 * kCount),
        rewards_(kPlayers),
        links_(kPlayers, std::vector<int>(kPlayers, -1)) {}

  void Reset() override {
    std::fill(grid_.begin(), grid_.end(), 0);
    std::fill(rewards_.begin(), rewards_.end(), 0);
    for (auto& row : links_) {
      std::fill(row.begin(), row.end(), -1);
    }
    auto slots = Spawns();
    for (int i = 0; i < kPlayers; ++i) {
      Spawn(i, slots[i]);
    }
    auto places = kCoins;
    bool fixed = spec_.config["fixed_coin_location"_];
    if (M != Matrix && !fixed) {
      rng_.Shuffle(&places);
    }
    for (int i = 0; i < 2 * kCount; ++i) {
      int kind = i / kCount;
      if constexpr (M == Matrix) {
        coins_[i] = slots[kPlayers + i];
      } else {
        // Grid's first resource is cooperation. Pair orders red before blue.
        int group = M == Grid ? kind : 1 - kind;
        int slot = fixed ? 2 * (i % kCount) + group
                         : (1 - group) * kCount + (i % kCount);
        coins_[i] = places[slot];
      }
      At(coins_[i]) = kCoin - kind;
      if (M == Grid) {
        timers_[i] = RollTimer();
      }
    }
    Write(this->CurrentStep() > 0);
  }

  void Step(const Action& action) override {
    if (this->CurrentStep() % spec_.config["num_inner_steps"_] == 0) {
      Reset();
      return;
    }
    constexpr int wait = M == Matrix ? 3 : 4;
    std::vector<int> acts(kPlayers);
    for (int i = 0; i < kPlayers; ++i) {
      acts[i] = (agents_[i].frozen != 0)
                    ? wait
                    : static_cast<int>(action["players.action"_][i]);
    }
    auto old = agents_;
    Move(acts, old);
    if (M != Grid) {
      PlacePlayers(old);
    }
    std::fill(rewards_.begin(), rewards_.end(), 0);
    Interact(acts);
    std::vector<bool> respawn(kPlayers);
    for (int i = 0; i < kPlayers; ++i) {
      if (old[i].frozen != 0) {
        respawn[i] = --agents_[i].frozen == 0;
      }
    }
    if (std::find(respawn.begin(), respawn.end(), true) != respawn.end()) {
      Respawn(respawn);
    }
    if (M == Grid) {
      PlacePlayers(old);
      for (int i = 0; i < 2 * kCount; ++i) {
        if (--timers_[i] == 0) {
          if (!At(coins_[i])) {
            At(coins_[i]) = kCoin - i / kCount;
          }
          timers_[i] = RollTimer();
        }
      }
    }
    Write(false);
  }

  std::pair<int, int> RenderSize(int w, int h) const override {
    return {w > 0 ? w : (kSide + 2) * 32,
            h > 0 ? h : (kSide + (M == Pair ? 8 : 4)) * 32};
  }
  void Render(int w, int h, int, unsigned char* rgb) override;

 private:
  const int kSide, kView, kCount;
  std::vector<int> grid_;
  std::vector<Player> agents_;
  std::vector<Point> coins_;
  std::vector<int> timers_;
  std::vector<float> rewards_;
  std::vector<std::vector<int>> links_;

  Point Clip(Point p) const {
    return {std::clamp(p.x, 0, kSide - 1), std::clamp(p.y, 0, kSide - 1)};
  }
  int& At(Point p) { return grid_[p.x * kSide + p.y]; }
  int Tile(Point p) const {
    return Clip(p) == p ? grid_[p.x * kSide + p.y] : kWall;
  }
  int RollTimer() { return rng_.Integer(7) + 3; }

  std::vector<Point> Spawns() {
    std::vector<Point> slots;
    if (M == Pair) {
      auto p = kSpawns[rng_.Integer(kSpawns.size())];
      slots = {{p.y, p.x}, {7 - p.y, 7 - p.x}};
    } else if (M == Grid) {
      // Upstream samples a sorted eight-element combination and takes its
      // prefix.
      std::array<int, 18> indices;
      std::iota(indices.begin(), indices.end(), 0);
      rng_.Shuffle(&indices);
      std::sort(indices.begin(), indices.begin() + 8);
      for (int i = 0; i < kPlayers; ++i) {
        slots.push_back(kSpawns[indices[i]]);
      }
    } else {
      for (int p = 0; p < kSide * kSide; ++p) {
        slots.emplace_back(p / kSide, p % kSide);
      }
      rng_.Shuffle(&slots);
    }
    return slots;
  }
  void Spawn(int i, Point pos) {
    agents_[i] = {pos, rng_.Integer(3), 0, {}};
    At(pos) = i + 1;
  }
  void PlacePlayers(const std::vector<Player>& old) {
    for (const auto& a : old) {
      At(a.pos) = 0;
    }
    for (int i = 0; i < kPlayers; ++i) {
      At(agents_[i].pos) = i + 1;
    }
  }

  void Respawn(const std::vector<bool>& reset) {
    auto slots = Spawns();
    if (M == Pair) {
      std::fill(grid_.begin(), grid_.end(), 0);
      for (int i = 0; i < 2 * kCount; ++i) {
        At(coins_[i]) = kCoin - i / kCount;
      }
    }
    std::vector<bool> missing(coins_.size());
    if (M == Matrix) {
      for (int i = 0; i < 2 * kCount; ++i) {
        missing[i] = At(coins_[i]) != kCoin - i / kCount;
      }
      for (const auto& a : agents_) {
        At(a.pos) = 0;
      }
    }
    int slot = 0;
    for (int i = 0; i < kPlayers; ++i) {
      if (reset[i]) {
        Spawn(i, slots[M == Matrix ? slot++ : i]);
      }
      if (M == Matrix) {
        At(agents_[i].pos) = i + 1;
      }
    }
    if (M == Matrix) {
      // The permutation is indexed by a pre-shuffle occupancy mask upstream.
      // Thus the new locations are distinct but can overlap an unchanged coin.
      for (int kind = 0; kind < 2; ++kind) {
        bool changed = false;
        int start = kind * kCount;
        for (int i = start; i < start + kCount; ++i) {
          if (missing[i]) {
            coins_[i] = slots[slot++];
            changed = true;
          }
        }
        if (changed) {
          for (int i = start; i < start + kCount; ++i) {
            At(coins_[i]) = kCoin - kind;
          }
        }
      }
    }
  }

  void Move(const std::vector<int>& acts, const std::vector<Player>& old) {
    for (int i = 0; i < kPlayers; ++i) {
      auto& a = agents_[i];
      if (acts[i] < 2) {
        a.dir = (a.dir + ((acts[i] != 0) ? 3 : 1)) % 4;
      } else if (acts[i] == 2) {
        a.pos = Clip(a.pos + kDirs[a.dir]);
      }
    }
    if (M == Grid) {
      // Grid reverts a move only when its pairwise decisions disagree.
      // With two players the single decision always agrees with itself.
      std::vector<int> blocks(kPlayers);
      std::vector<int> losses(kPlayers);
      for (int i = 0; i < kPlayers; ++i) {
        for (int j = i + 1; j < kPlayers; ++j) {
          if (agents_[i].pos != agents_[j].pos) {
            continue;
          }
          if (agents_[j].pos == old[j].pos) {
            ++blocks[i];
          } else if (agents_[i].pos == old[i].pos) {
            ++blocks[j];
          } else {
            // Grid fills the diagonal from row zero before dropping column
            // zero. Both players therefore use the same vote against seat 0.
            int loses = rng_.Integer(2);
            losses[i] += loses;
            losses[j] += i == 0 ? loses : 1 - loses;
          }
        }
      }
      for (int i = 0; i < kPlayers; ++i) {
        if ((blocks[i] > 0 && blocks[i] < kPlayers - 1) ||
            (losses[i] > 0 && losses[i] < kPlayers - 1)) {
          agents_[i].pos = old[i].pos;
        }
      }
    } else {
      std::vector<bool> visited(kPlayers);
      for (int i = 0; i < kPlayers; ++i) {
        if (visited[i]) {
          continue;
        }
        std::vector<int> group;
        int winner = -1;
        bool moving = false;
        for (int j = i; j < kPlayers; ++j) {
          if (!visited[j] && agents_[i].pos == agents_[j].pos) {
            group.push_back(j);
            visited[j] = true;
            if (old[j].pos != agents_[j].pos) {
              moving = true;
            } else if (winner < 0) {
              winner = j;
            }
          }
        }
        // A blocked chain can leave two players on one square. Both can
        // turn in place until someone actually moves into that square.
        if (!moving) {
          continue;
        }
        if (winner < 0) {
          winner = group[rng_.Integer(group.size())];
        }
        for (int j : group) {
          if (j != winner) {
            agents_[j] = old[j];
          }
        }
      }
    }
    for (auto& a : agents_) {
      int resource = At(a.pos);
      if (resource <= kCoin) {
        ++a.stock[kCoin - resource];
      }
    }
  }

  std::array<Point, 4> Targets(const Player& a) const {
    Point forward = kDirs[a.dir];
    Point side = kDirs[(a.dir + 1) % 4];
    Point front = a.pos + forward;
    auto flank = [&](Point target) {
      return Clip(target) == target ? target : Clip(front);
    };
    return {Clip(front), Clip(front + forward), flank(front + side),
            flank(front - side)};
  }

  std::array<float, 2> Score(int i, int j) const {
    std::array<float, 2> reward{};
    const auto& payoff = spec_.config["payoff_matrix"_];
    auto ratio = [&](int p, int kind) {
      return static_cast<float>(agents_[p].stock[kind]) /
             std::max(agents_[p].Total(), 1);
    };
    for (int a = 0; a < 2; ++a) {
      for (int b = 0; b < 2; ++b) {
        for (int side = 0; side < 2; ++side) {
          reward[side] += ratio(i, a) * payoff[side][a][b] * ratio(j, b);
        }
      }
    }
    return reward;
  }

  void Interact(const std::vector<int>& acts) {
    std::replace(grid_.begin(), grid_.end(), kBeam, 0);
    std::vector<std::array<Point, 4>> targets(kPlayers);
    std::vector<bool> fire(kPlayers);
    for (int i = 0; i < kPlayers; ++i) {
      targets[i] = Targets(agents_[i]);
      fire[i] =
          M == Matrix ? acts[i] >= 4 && agents_[i].Total() > 0 : acts[i] == 3;
    }
    if (M == Matrix) {
      Directed(acts, targets, fire);
    } else {
      auto hits = [&](int i, int j) {
        return fire[i] && std::any_of(targets[i].begin(), targets[i].end(),
                                      [&](Point p) { return At(p) == j + 1; });
      };
      std::vector<std::pair<int, int>> pairs;
      for (int i = 0; i < kPlayers; ++i) {
        for (int j = i + 1; j < kPlayers; ++j) {
          pairs.emplace_back(i, j);
        }
      }
      rng_.Shuffle(&pairs);
      // Grid processes num_agents shuffled entries. With just one pair JAX
      // visits it twice, clearing its reward mask but keeping both freezes.
      for (int k = 0; k < std::min(kPlayers, static_cast<int>(pairs.size()));
           ++k) {
        auto [i, j] = pairs[k];
        bool hit =
            M == Grid ? hits(i, j) && hits(j, i) : hits(i, j) || hits(j, i);
        if (!hit || (agents_[i].Total() == 0) || (agents_[j].Total() == 0)) {
          continue;
        }
        if ((agents_[i].frozen == 0) && (agents_[j].frozen == 0)) {
          auto reward = Score(i, j);
          // In Grid, later unselected pairs overwrite earlier rewards with
          // zero.
          if (M == Pair || kPlayers > 2) {
            rewards_[i] = j == kPlayers - 1 ? reward[0] : 0;
            rewards_[j] = i == kPlayers - 2 ? reward[1] : 0;
          }
        }
        agents_[i].frozen = agents_[j].frozen = spec_.config["freeze_penalty"_];
      }
    }
    for (int t = 0; t < 4; ++t) {
      // Matrix scatters one slice at a time. At duplicate indices the last
      // player writes, even if they are not currently firing.
      for (int i = 0; i < kPlayers; ++i) {
        Point at = targets[i][t];
        if (fire[i] && !At(at)) {
          if (M == Matrix &&
              std::any_of(targets.begin() + i + 1, targets.end(),
                          [&](const auto& cells) { return cells[t] == at; })) {
            continue;
          }
          At(at) = kBeam;
        }
      }
    }
  }

  void Directed(const std::vector<int>& acts,
                const std::vector<std::array<Point, 4>>& targets,
                const std::vector<bool>& fire) {
    std::vector<int> hit(kPlayers, -1);
    // Break ties uniformly within each of the two zap distances.
    std::vector<int> order(kPlayers);
    std::iota(order.begin(), order.end(), 0);
    rng_.Shuffle(&order);
    std::vector<std::array<bool, 2>> used(kPlayers);
    for (int i : order) {
      if (!fire[i]) {
        continue;
      }
      int t = acts[i] - 4;
      // In 0.2.0 the left action tests eligibility on the right, then
      // takes the item from the left. Preserve both parts of this rule.
      int test = At(targets[i][std::min(t, 2)]) - 1;
      int j = At(targets[i][t]) - 1;
      if (test < 0 || test == i || (agents_[test].Total() == 0) ||
          (agents_[test].frozen != 0) || j < 0 || (agents_[j].frozen != 0) ||
          used[j][t == 0 ? 0 : 1]) {
        continue;
      }
      hit[i] = j;
      used[j][t == 0 ? 0 : 1] = true;
    }
    for (auto& row : links_) {
      for (int& remaining : row) {
        if (remaining > 0) {
          --remaining;
        }
      }
    }
    std::vector<std::array<float, 2>> score(kPlayers);
    for (int i = 0; i < kPlayers; ++i) {
      int j = hit[i];
      if (j >= 0) {
        score[i] = Score(j, i);
        int delay = spec_.config["freeze_penalty"_];
        links_[i][j] = links_[j][i] = delay;
        agents_[i].frozen = agents_[j].frozen = delay;
      }
    }
    // The pinned Matrix game first gathers zapper rewards at the target
    // indices, then scatters zappee rewards, including the fallback row 0.
    for (int i = 0; i < kPlayers; ++i) {
      if (hit[i] >= 0) {
        rewards_[i] = score[hit[i]][0];
      }
    }
    auto zapper = rewards_;
    float first = hit[0] < 0 ? 0 : zapper[hit[0]] + score[0][1];
    for (int i = 0; i < kPlayers; ++i) {
      int j = hit[i];
      rewards_[std::max(j, 0)] = j < 0 ? first : zapper[j] + score[i][1];
    }
  }

  Point View(int i, int r, int c) const {
    const Player& a = agents_[i];
    return a.pos + kDirs[(a.dir + 1) % 4] * (r - kView / 2) + kDirs[a.dir] * c;
  }

  bool Disclosed(int i, int owner) const {
    // Matrix reads at most the first 12 nonzero freeze entries by item ID.
    const auto& row = links_[std::min(i + 5, kPlayers - 1)];
    return agents_[i].frozen && row[owner] &&
           std::count_if(row.begin(), row.begin() + owner,
                         [](int delay) { return delay != 0; }) < 12;
  }

  void Encode(int i, int item, float* out) const {
    int id = item;
    if (item < 0) {
      int channel = M == Matrix ? -1 - item
                                : (M == Pair ? 2 : 8) +
                                      (item <= kCoin ? kCoin - item : 1 - item);
      out[channel] = 1;
      id = channel + 1;
    } else if (item > 0) {
      int j = item - 1;
      int angle = (agents_[j].dir - agents_[i].dir + 4) % 4;
      if (M == Matrix) {
        // The Matrix encoder indexes one-hot channels by item ID (one
        // beyond the channel index) for self and disclosed inventories.
        bool self = j == std::min(i + 1, kPlayers - 1);
        out[self ? 4 : 5] = 1;
        if (j != i) {
          out[6 + angle] = 1;
        }
        out[10] = static_cast<float>(agents_[j].Total() > 0);
        int owner = (j + kPlayers - 1) % kPlayers;
        if (self || (j != 0 && Disclosed(i, owner))) {
          out[11] = agents_[owner].stock[0];
          out[12] = agents_[owner].stock[1];
        }
        out[13] = static_cast<float>(!self && agents_[owner].frozen > 0);
      } else {
        int channel = j == 0 ? i : j;
        out[j == i ? 0 : channel] = 1;
        if (M == Pair && i != j) {
          out[6 + angle] = 1;
        }
      }
    }
    // Grid looks up orientations for item IDs i+2 through i+n, including
    // resources and walls on larger rosters. Missing int8 entries are -128.
    if (M == Grid && id >= i + 2 && id <= i + kPlayers) {
      int dir = id < kPlayers ? agents_[id].dir : -128;
      auto rel = static_cast<std::int8_t>(dir - agents_[i].dir + 1);
      int bin = ((rel % 5) + 5) % 5;
      if (bin != 0) {
        out[11 + bin] = 1;
      }
    }
  }

  void Write(bool boundary) {
    auto state = this->Transition(false);
    state["info:inner_episode_done"_] = boundary;
    auto obs = state[Fns::ObsKey()];
    obs.Zero();
    int red = 0;
    int total = 0;
    for (int i = 0; i < kPlayers; ++i) {
      const auto& a = agents_[i];
      state["reward"_][i] = rewards_[i];
      auto* out = static_cast<float*>(obs[i].Data());
      for (int r = 0; r < kView; ++r) {
        for (int c = 0; c < kView; ++c) {
          Encode(i, Tile(View(i, r, c)), out);
          out += Fns::kChannels[M];
        }
      }
      if constexpr (M == Matrix) {
        red += a.stock[0];
        total += a.Total();
      } else {
        const Player& b = agents_[M == Pair ? 1 - i : i];
        auto inv = state["obs:inventory"_][i];
        inv[0] = a.stock[0];
        inv[1] = a.stock[1];
        inv[2] = a.Total() > 0;
        if (M == Pair) {
          inv[3] = b.Total() > 0;
        }
        for (int k = 0; k < 2; ++k) {
          inv[(M == Pair ? 4 : 3) + k] = (a.frozen != 0) ? b.stock[k] : 0;
        }
      }
#ifdef ENVPOOL_TEST
      state["info:pose"_](i, 0) = a.pos.x;
      state["info:pose"_](i, 1) = a.pos.y;
      state["info:pose"_](i, 2) = a.dir;
#endif
    }
    if constexpr (M == Matrix) {
      state["info:coin_ratio"_] = static_cast<float>(red) / std::max(total, 1);
    }
#ifdef ENVPOOL_TEST
    auto* coins = static_cast<int*>(state["info:coins"_].Data());
    for (int i = 0; i < 2 * kCount; ++i) {
      coins[3 * i] = coins_[i].x;
      coins[3 * i + 1] = coins_[i].y;
      coins[3 * i + 2] = timers_[i];
    }
#endif
  }
};

cv::Scalar Hue(int i, int n) {
  cv::Mat hsv(1, 1, CV_32FC3, cv::Scalar(360.f * i / n, 0.8f, 0.8f));
  cv::Mat rgb;
  cv::cvtColor(hsv, rgb, cv::COLOR_HSV2RGB);
  auto color = rgb.at<cv::Vec3f>(0, 0) * 255;
  return {color[0], color[1], color[2]};
}

template <Mode M>
void Storm<M>::Render(int w, int h, int, unsigned char* rgb) {
  auto [width, height] = RenderSize(0, 0);
  cv::Mat frame(height, width, CV_8UC3, cv::Scalar());
  cv::Mat tile(kTile, kTile, CV_8UC3);
  cv::Mat board = frame.rowRange(0, width);
  if (M == Pair && (agents_[0].frozen != 0)) {
    auto r = Score(0, 1);
    int mid = width / 2;
    const auto& winner = kPlayerColors[r[1] > r[0]];
    if (r[0] == -r[1]) {
      board.setTo(winner);
      if (r[0] == r[1]) {
        board.colRange(0, mid).setTo(kPlayerColors[1]);
      }
    } else {
      board.colRange(mid, width).setTo(kResourceColors[r[0] + r[1] <= 5]);
      board.colRange(0, mid).setTo(winner);
      if (r[0] == r[1]) {
        board(cv::Rect(0, 0, mid, mid)).setTo(kPlayerColors[1]);
      }
    }
  } else {
    for (int x = -1; x <= kSide; ++x) {
      for (int y = -1; y <= kSide; ++y) {
        Point p{x, y};
        tile.setTo(cv::Scalar());
        GridLines(tile);
        int item = Tile(p);
        if (item == kWall) {
          tile.setTo(cv::Scalar::all(127));
        } else if (item == kBeam) {
          tile.setTo(cv::Scalar(188, 189, 34));
        } else if (item <= kCoin) {
          int kind = kCoin - item;
          cv::circle(tile, {50, 50}, 31,
                     kResourceColors[M == Grid ? 1 - kind : kind], cv::FILLED);
        } else if (item > 0) {
          const Player& a = agents_[item - 1];
          auto color =
              M == Matrix ? Hue(item - 1, kPlayers) : kPlayerColors[item - 1];
          DrawAgent(tile, kDirs[a.dir], color, a.Total() > 0);
        }
        for (const auto& a : agents_) {
          Point offset = p - a.pos;
          int forward = offset.dot(kDirs[a.dir]);
          if (forward >= 0 && forward < kView &&
              std::abs(offset.dot(kDirs[(a.dir + 1) % 4])) <= kView / 2) {
            tile.convertTo(tile, -1, 0.7, 76.5);
            break;
          }
        }
        cv::Mat square = board(cv::Rect((x + 1) * 32, (y + 1) * 32, 32, 32));
        cv::resize(tile, square, square.size(), 0, 0, cv::INTER_AREA);
      }
    }
  }
  cv::flip(board, board, -1);
  int y = width;
  auto bar = [&](int count, int max, const cv::Scalar& color) {
    frame(cv::Rect(0, y, std::min(count, max) * (frame.cols / max), 32))
        .setTo(color);
    y += 32;
  };
  if (M == Pair) {
    for (const auto& a : agents_) {
      for (int i = 0; i < 2; ++i) {
        bar(a.stock[i], kCount, kResourceColors[i]);
      }
    }
  }
  int period = spec_.config["num_inner_steps"_];
  int elapsed = std::max(this->CurrentStep(), 0);
  bar(elapsed % period, period, kWhite);
  bar(elapsed / period, spec_.config["num_outer_steps"_], kWhite);
  ResizeBoard(frame, w, h, rgb);
}

}  // namespace

void RegisterStorm(py::module_& m) {
  REGISTER_MATCH(Storm, Storm<Grid>)
  REGISTER_MATCH(StormPair, Storm<Pair>)
  REGISTER_MATCH(StormMatrix, Storm<Matrix>)
}

}  // namespace jaxmarl
