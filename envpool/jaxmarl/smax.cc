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
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "envpool/jaxmarl/match.h"
#include "opencv2/imgproc.hpp"

namespace jaxmarl {
namespace {

struct Scenario {
  std::string_view name;
  std::string_view types;
  int allies;
  bool generate;
};

constexpr std::array kScenarios = {
    Scenario{"", "0000000000", 5, false},
#include "third_party/jaxmarl/smax.inc"
};

const Scenario& Map(const std::string& name) {
  for (const auto& s : kScenarios) {
    if (s.name == name) {
      return s;
    }
  }
  throw std::invalid_argument("Unknown SMAX map: " + name);
}

struct UnitType {
  char symbol;
  float speed, damage, range, sight, radius, health, cooldown;
};

constexpr std::array<UnitType, 6> kTypes = {{
    {'m', 3.15f, 9, 5, 9, 0.375f, 45, 0.61f},
    {'M', 2.25f, 10, 6, 10, 0.5625f, 125, 1.07f},
    {'s', 4.13f, 13, 6, 10, 0.625f, 160, 1.87f},
    {'Z', 3.15f, 8, 2, 9, 0.5f, 150, 0.86f},
    {'z', 4.13f, 5, 2, 8, 0.375f, 35, 0.5f},
    {'h', 3.15f, 12, 5, 9, 0.625f, 80, 0.59f},
}};

constexpr int kOwn = 10, kOther = 13, kSections = 32, kPerSection = 2;
constexpr float kSide = 32, kTick = 1.0f / 16;
constexpr int kTicks = 8;
using Vec = cv::Point2f;
const std::array<Vec, 5> kMoves = {{{0, 1}, {1, 0}, {0, -1}, {-1, 0}, {0, 0}}};

float Norm(Vec v) { return std::sqrt(v.dot(v)); }

int Heading(Vec dir) {
  auto less = [&](Vec a, Vec b) { return a.dot(dir) < b.dot(dir); };
  return static_cast<int>(
      std::max_element(kMoves.begin(), kMoves.end() - 1, less) -
      kMoves.begin());
}

struct Unit {
  int type = 0, attack = 0;
  float health = 0, cooldown = 0;
  Vec pos, move, target;
  const UnitType& Stats() const { return kTypes[type]; }
  bool Alive() const { return health > 0; }
  float Health() const { return health / Stats().health; }
  float Cooldown() const {
    return std::clamp(cooldown / Stats().cooldown, 0.0f, 1.0f);
  }
};

template <bool Continuous>
struct SmaxFns {
  static auto DefaultConfig() {
    return MakeDict(
        "scenario"_.Bind(std::string()), "heuristic"_.Bind(false),
        "num_allies"_.Bind(-1), "num_enemies"_.Bind(-1),
        "action_type"_.Bind(
            std::string(Continuous ? "continuous" : "discrete")),
        "observation_type"_.Bind(std::string("unit_list")),
        "enemy_shoots"_.Bind(true), "attack_mode"_.Bind(std::string("closest")),
        "use_self_play_reward"_.Bind(false), "see_enemy_actions"_.Bind(true),
        "won_battle_bonus"_.Bind(1.0f), "walls_cause_death"_.Bind(true));
  }

  template <class C>
  static int Configure(C& c) {
    const auto& s = Map(c["scenario"_]);
    auto resolve = [&](int& count, int preset) {
      if (count == -1) {
        count = preset;
      }
      if (count < 1 || count > 256 || (!s.name.empty() && count != preset)) {
        throw std::invalid_argument("Invalid unit count for SMAX scenario");
      }
    };
    resolve(c["num_allies"_], s.allies);
    resolve(c["num_enemies"_], static_cast<int>(s.types.size()) - s.allies);
    if ((c["observation_type"_] != "unit_list" &&
         c["observation_type"_] != "conic") ||
        (c["attack_mode"_] != "closest" && c["attack_mode"_] != "random")) {
      throw std::invalid_argument("Invalid SMAX observation or attack mode");
    }
    return c["num_allies"_] + (c["heuristic"_] ? 0 : c["num_enemies"_]);
  }

  template <class C>
  static int Actions(const C& c) {
    return 5 +
           std::max(c["num_enemies"_], c["heuristic"_] ? 0 : c["num_allies"_]);
  }

  template <class C>
  static auto StateSpec(const C& c) {
    int units = c["num_allies"_] + c["num_enemies"_];
    int slots =
        c["observation_type"_] == "conic" ? kSections * kPerSection : units - 1;
    int width = kOther * slots + kOwn;
    // A surround spawn or a collision push can cross the map boundary.
    // Bound relative features but keep the true, unclipped own position.
    std::vector<float> low(width, -1);
    std::vector<float> high(width, 1);
    for (int i : {1, 2}) {
      high[kOther * slots + i] = std::numeric_limits<float>::infinity();
      low[kOther * slots + i] = -std::numeric_limits<float>::infinity();
    }
    return ConcatDict(
        PlayerInfo(c),
        MakeDict(
            "obs"_.Bind(Spec<float>({-1, width}, std::make_tuple(low, high))),
            "info:world_state"_.Bind(Spec<float>({(kOwn + 2) * units})),
            "info:players.terminated"_.Bind(Spec<bool>({-1})),
#ifdef ENVPOOL_TEST
            "info:enemy_action"_.Bind(Spec<int>({c["num_enemies"_]})),
#endif
            "info:players.action_mask"_.Bind(Spec<bool>({-1, Actions(c)}))));
  }

  template <class C>
  static auto ActionSpec(const C& c) {
    if constexpr (Continuous) {
      return MakeDict("players.action"_.Bind(Spec<float>({-1, 4}, {0, 1})));
    } else {
      return MakeDict(
          "players.action"_.Bind(Spec<int>({-1}, {0, Actions(c) - 1})));
    }
  }
};

template <bool Continuous>
class Smax : public Match<SmaxFns<Continuous>>, public RenderableEnv {
  using Base = Match<SmaxFns<Continuous>>;
  using Base::kPlayers;
  using Base::rng_;

 public:
  using typename Base::Spec;
  Smax(const Spec& spec, int id)
      : Base(spec, id),
        c_(spec.config),
        map_(Map(c_["scenario"_])),
        kAllies(c_["num_allies"_]),
        kCount(kAllies + c_["num_enemies"_]),
        units_(kCount),
        push_(kCount),
        damage_(kCount) {}

  void Reset() override {
    std::fill(units_.begin(), units_.end(), Unit{});
    bool reflect = map_.generate && rng_.Integer(2);
    int inside = 0;
    std::array<Vec, 4> groups;
    Vec center{kSide / 2, kSide / 2};
    if (map_.generate && !reflect) {
      inside = rng_.Integer(2);
      for (int i = 0; i < 4; ++i) {
        Vec corner{i >= 2 ? kSide : 0.0f, (i % 2) * kSide};
        groups[i] = center + (corner - center) * Uniform(0, 1);
      }
    }
    for (int i = 0; i < kCount; ++i) {
      Unit& u = units_[i];
      int team = Team(i);
      if (map_.generate) {
        // The three generated scenarios have identical rosters on both sides.
        u.type = (team != 0) ? units_[i - kAllies].type : rng_.Integer(6);
      } else if (!map_.name.empty()) {
        u.type = map_.types[i] - '0';
      }
      u.health = u.Stats().health;
      if (reflect) {
        if (team == 0) {
          u.pos = {Uniform(0, kSide / 2), Uniform(0, kSide)};
        } else {
          auto pos = units_[i - kAllies].pos;
          u.pos = {kSide - pos.x, pos.y};
        }
      } else {
        Vec base{kSide * ((team != 0) ? 0.75f : 0.25f), center.y};
        if (map_.generate) {
          base = team == inside ? center : groups[rng_.Integer(4)];
        }
        u.pos = base + Vec{Uniform(-2, 2), Uniform(-2, 2)};
      }
    }
    Separate();
    for (Unit& u : units_) {
      u.target = Vec(kSide, kSide) - u.pos;
    }
    Write(false, {0, 0});
  }

  void Step(const typename Base::Action& action) override {
    const auto& controls = action["players.action"_];
    for (int i = 0; i < kCount; ++i) {
      if (i >= kPlayers) {
        Discrete(i, Opponent(i));
      } else if constexpr (Continuous) {
        Polar(i, static_cast<const float*>(controls.Data()) + 4 * i);
      } else {
        Discrete(i, controls[i]);
      }
    }
    std::array<float, 2> losses{};
    for (int t = 0; t < kTicks; ++t) {
      Tick(&losses);
    }
    std::array<bool, 2> alive{};
    for (int i = 0; i < kCount; ++i) {
      alive[Team(i)] |= units_[i].Alive();
    }
    std::array<float, 2> rewards{};
    for (int team = 0; team < 2; ++team) {
      if (!c_["use_self_play_reward"_]) {
        rewards[team] =
            losses[1 - team] / ((team != 0) ? kAllies : kCount - kAllies);
      }
      if (alive[team] && !alive[1 - team]) {
        rewards[team] += c_["won_battle_bonus"_];
      } else if (c_["use_self_play_reward"_] && !alive[team] &&
                 alive[1 - team]) {
        rewards[team] -= c_["won_battle_bonus"_];
      }
    }
    Write(!alive[0] || !alive[1], rewards);
  }

  std::pair<int, int> RenderSize(int w, int h) const override {
    return {w > 0 ? w : 640, h > 0 ? h : 640};
  }

  void Render(int w, int h, int, unsigned char* rgb) override {
    cv::Mat frame(h, w, CV_8UC3, rgb);
    frame.setTo(cv::Scalar::all(255));
    auto pixel = [&](Vec p) {
      return cv::Point(cvRound(w * p.x / kSide),
                       cvRound(h * (1 - p.y / kSide)));
    };
    std::vector<bool> targeted(kCount);
    std::vector<Vec> bullets;
    for (int i = 0; i < kCount; ++i) {
      const Unit& u = units_[i];
      if (u.attack && Shootable(i, Opposite(i, u.attack - 5))) {
        int j = Opposite(i, u.attack - 5);
        targeted[j] = true;
        bullets.push_back(units_[j].pos + (u.pos - units_[j].pos) / kTicks);
      }
    }
    for (int i = 0; i < kCount; ++i) {
      const Unit& u = units_[i];
      if (!u.Alive()) {
        continue;
      }
      cv::Scalar color =
          Team(i) ? cv::Scalar(0, 128, 0) : cv::Scalar(0, 0, 255);
      if (targeted[i]) {
        color = Team(i) ? cv::Scalar(50, 205, 50) : cv::Scalar(100, 149, 237);
      }
      float radius = u.Stats().radius / kSide;
      cv::Point at = pixel(u.pos);
      cv::Size axes{cvRound(w * radius), cvRound(h * radius)};
      cv::ellipse(frame, at, axes, 0, 0, 360, color, cv::FILLED, cv::LINE_AA);
      if (axes.width >= 5 && axes.height >= 5) {
        cv::putText(frame, std::string(1, u.Stats().symbol),
                    at + cv::Point(-axes.width / 2, axes.height / 2),
                    cv::FONT_HERSHEY_SIMPLEX,
                    std::min(axes.width, axes.height) / 22.0,
                    cv::Scalar::all(255), 1, cv::LINE_AA);
      }
    }
    for (Vec b : bullets) {
      cv::rectangle(frame, pixel(b), pixel(b + Vec{0.5f, 0.5f}),
                    cv::Scalar::all(128), cv::FILLED);
    }
  }

 private:
  const typename Spec::Config& c_;
  const Scenario& map_;
  const int kAllies, kCount;
  std::vector<Unit> units_;
  std::vector<Vec> push_;
  std::vector<float> damage_;

  float Uniform(float lo, float hi) {
    return static_cast<float>(rng_.Uniform(lo, hi));
  }
  int Team(int i) const { return static_cast<int>(i >= kAllies); }
  int Opponents(int i) const { return Team(i) ? kAllies : kCount - kAllies; }
  int Opposite(int i, int slot) const {
    return Team(i) ? kAllies - 1 - slot : kAllies + slot;
  }
  bool Shootable(int i, int j) const {
    const Unit& u = units_[i];
    return u.Alive() && units_[j].Alive() &&
           Norm(u.pos - units_[j].pos) < u.Stats().range;
  }

  void Discrete(int i, int a) {
    Unit& u = units_[i];
    u.move = kMoves[std::min(a, 4)];
    u.attack = a >= 5 && a < 5 + Opponents(i) ? a : 0;
  }

  void Polar(int i, const float* a) {
    Unit& u = units_[i];
    float theta = std::clamp(a[3], 0.0f, 1.0f) * static_cast<float>(2 * M_PI);
    Vec delta =
        Vec(std::cos(theta), std::sin(theta)) * std::clamp(a[2], 0.0f, 1.0f);
    // The oracle samples category 0 (move or select a new target) with
    // probability a[1] or a[0], respectively.
    if (rng_.Uniform() < a[1]) {
      u.move = delta;
      u.attack = 0;
    } else {
      u.move = {};
      if (rng_.Uniform() < a[0]) {
        float best = std::numeric_limits<float>::infinity();
        for (int s = 0; s < Opponents(i); ++s) {
          float distance = Norm(units_[Opposite(i, s)].pos - (u.pos + delta));
          if (distance < best || (Team(i) && distance == best)) {
            best = distance;
            u.attack = 5 + s;
          }
        }
      }
    }
  }

  int Opponent(int i) {
    const Unit& u = units_[i];
    if (!u.Alive()) {
      // The policy sees an all-zero observation, including its own position.
      // A dead unit cannot move but its action is visible in conic slots.
      return Heading(u.target);
    }
    if (u.attack && Shootable(i, Opposite(i, u.attack - 5))) {
      return u.attack;
    }
    int visible = 0;
    int in_range = 0;
    int attack = 0;
    float closest = u.Stats().range;
    Vec chase = u.target;
    for (int slot = 0; slot < kAllies; ++slot) {
      const Unit& enemy = units_[Opposite(i, slot)];
      if (!enemy.Alive()) {
        continue;
      }
      float dist = Norm(enemy.pos - u.pos);
      if (dist < u.Stats().sight && rng_.Integer(++visible) == 0) {
        chase = enemy.pos;
      }
      if (dist < u.Stats().range) {
        bool select = c_["attack_mode"_] == "random"
                          ? rng_.Integer(++in_range) == 0
                          : dist < closest;
        if (select) {
          closest = dist;
          attack = 5 + slot;
        }
      }
    }
    if (attack && c_["enemy_shoots"_]) {
      return attack;
    }
    return Heading(chase - u.pos);
  }

  void Separate() {
    std::fill(push_.begin(), push_.end(), Vec{});
    for (int i = 0; i < kCount; ++i) {
      if (!units_[i].Alive()) {
        continue;
      }
      for (int j = 0; j < i; ++j) {
        if (!units_[j].Alive()) {
          continue;
        }
        Vec delta = units_[i].pos - units_[j].pos;
        float radius = units_[i].Stats().radius + units_[j].Stats().radius;
        float distance = Norm(delta) + 1e-6f;
        if (distance < radius) {
          Vec correction = delta * (0.5f * (radius / distance - 1));
          push_[i] += correction;
          push_[j] -= correction;
        }
      }
    }
    for (int i = 0; i < kCount; ++i) {
      units_[i].pos += push_[i];
    }
  }

  void Tick(std::array<float, 2>* losses) {
    // Simultaneous attacks see the positions and health at the start of the
    // tick.
    std::fill(damage_.begin(), damage_.end(), 0);
    for (int i = 0; i < kCount; ++i) {
      Unit& u = units_[i];
      if ((u.attack != 0) && u.cooldown <= 0 &&
          Shootable(i, Opposite(i, u.attack - 5))) {
        damage_[Opposite(i, u.attack - 5)] += u.Stats().damage;
        u.cooldown = u.Stats().cooldown + Uniform(-kTick, 2 * kTick);
      } else {
        u.cooldown -= kTick;
      }
    }
    for (int i = 0; i < kCount; ++i) {
      Unit& u = units_[i];
      if (!u.Alive()) {
        continue;
      }
      u.pos += u.move * (u.Stats().speed * kTick);
      u.pos.x = std::clamp(u.pos.x, 0.0f, kSide);
      u.pos.y = std::clamp(u.pos.y, 0.0f, kSide);
      bool wall =
          u.pos.x == 0 || u.pos.y == 0 || u.pos.x == kSide || u.pos.y == kSide;
      float hp = wall && c_["walls_cause_death"_]
                     ? 0
                     : std::max(0.0f, u.health - damage_[i]);
      (*losses)[Team(i)] += (u.health - hp) / u.Stats().health;
      u.health = hp;
    }
    Separate();
  }

  void Own(int i, float* out, bool world) const {
    const Unit& u = units_[i];
    if (u.Alive()) {
      out[0] = u.Health();
      out[1] = world ? u.pos.x : u.pos.x / kSide;
      out[2] = world ? u.pos.y : u.pos.y / kSide;
      out[3] = world ? u.cooldown : u.Cooldown();
      out[4 + u.type] = 1;
    }
  }

  void Observe(int i, float* out) const {
    const Unit& u = units_[i];
    if (!u.Alive()) {
      return;
    }
    bool conic = c_["observation_type"_] == "conic";
    std::array<int, kSections> counts{};
    int slots = conic ? kSections * kPerSection : kCount - 1;
    Own(i, out + kOther * slots, false);
    for (int j = 0; j < kCount; ++j) {
      const Unit& v = units_[j];
      Vec delta = v.pos - u.pos;
      if (j == i || Norm(delta) >= u.Stats().sight) {
        continue;
      }
      int slot = j < i ? j : j - 1;
      if (conic) {
        // Upstream takes nonzero(mask * unit_index) in open angular
        // intervals. Unit 0 is absent and dead units can occupy a slot.
        float angle = std::atan2(delta.y, delta.x);
        float bin = (angle / static_cast<float>(M_PI) + 1) * (kSections * 0.5f);
        int section = static_cast<int>(bin);
        if (j == 0 || section < 0 || section >= kSections || bin == section ||
            counts[section] == kPerSection) {
          continue;
        }
        slot = kPerSection * section + counts[section]++;
      } else if (!v.Alive()) {
        continue;
      } else if (Team(i)) {
        slot = slots - 1 - slot;
      }
      float* view = out + kOther * slot;
      view[0] = v.Health();
      view[1] = delta.x / u.Stats().sight;
      view[2] = delta.y / u.Stats().sight;
      if (c_["see_enemy_actions"_] || Team(i) == Team(j)) {
        view[3] = v.move.x;
        view[4] = v.move.y;
        view[5] = v.attack / static_cast<float>(4 + Opponents(j));
      }
      view[6] = v.Cooldown();
      view[7 + v.type] = 1;
    }
  }

  void Write(bool terminal, std::array<float, 2> rewards) {
    auto state = this->Transition(terminal);
    state["obs"_].Zero();
    state["info:world_state"_].Zero();
    state["info:players.action_mask"_].Zero();
    auto* world = static_cast<float*>(state["info:world_state"_].Data());
    for (int i = 0; i < kCount; ++i) {
      const Unit& u = units_[i];
      Own(i, world + kOwn * i, true);
      world[kOwn * kCount + i] = Team(i);
      world[(kOwn + 1) * kCount + i] = u.type;
#ifdef ENVPOOL_TEST
      if (Team(i)) {
        int a = static_cast<int>(
            std::find(kMoves.begin(), kMoves.end() - 1, u.move) -
            kMoves.begin());
        state["info:enemy_action"_][i - kAllies] =
            (u.attack != 0) ? u.attack : a;
      }
#endif
      if (i >= kPlayers) {
        continue;
      }
      Observe(i, static_cast<float*>(state["obs"_][i].Data()));
      state["reward"_][i] = rewards[Team(i)];
      state["info:players.terminated"_][i] = !u.Alive();
      auto mask = state["info:players.action_mask"_][i];
      for (int a = 0; a < 5; ++a) {
        mask[a] = u.Alive() || a == 4;
      }
      for (int slot = 0; slot < Opponents(i); ++slot) {
        mask[slot + 5] = Shootable(i, Opposite(i, slot));
      }
    }
  }
};

}  // namespace

void RegisterSmax(py::module_& m) {
  REGISTER_MATCH(Smax, Smax<false>)
  REGISTER_MATCH(ContinuousSmax, Smax<true>)
  py::list maps;
  for (const auto& map : kScenarios) {
    if (!map.name.empty()) {
      maps.append(map.name);
    }
  }
  m.attr("SMAX_MAPS") = maps;
}

}  // namespace jaxmarl
