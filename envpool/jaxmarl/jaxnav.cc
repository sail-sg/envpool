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

constexpr float kPi = static_cast<float>(M_PI);
constexpr float kDt = 0.1f, kMaxTurn = 0.6f, kRadius = 0.3f;
constexpr float kRange = 6.0f, kResolution = 0.05f;
constexpr int kSamples = 120;
using Point = cv::Point2f;

struct Course {
  std::string_view name;
  int width;
  std::string_view cells;
  std::vector<std::array<float, 5>> poses;

  int Height() const {
    return cells.empty() ? width : static_cast<int>(cells.size()) / width;
  }
};

const std::array kCourses = {
    Course{"", 11, "", {}},
#include "third_party/jaxmarl/jaxnav.inc"
};

const Course& Layout(const std::string& name) {
  for (const auto& course : kCourses) {
    if (course.name == name) {
      return course;
    }
  }
  throw std::invalid_argument("Unknown JaxNav scenario: " + name);
}

float Wrap(float x) {
  if (x >= kPi) {
    return x - 2 * kPi;
  }
  return x < -kPi ? x + 2 * kPi : x;
}

Point Direction(float theta) { return {std::cos(theta), std::sin(theta)}; }
Point Side(Point dir) { return {-dir.y, dir.x}; }
float Length(Point p) { return std::sqrt(p.dot(p)); }

struct Square {
  Point center;
  Point dir;
  float half;
  float Extent(Point axis) const {
    return half * (std::abs(dir.dot(axis)) + std::abs(Side(dir).dot(axis)));
  }

  bool Overlaps(const Square& other) const {
    Point delta = center - other.center;
    std::array axes{dir, Side(dir), other.dir, Side(other.dir)};
    return std::all_of(axes.begin(), axes.end(), [&](Point axis) {
      return std::abs(delta.dot(axis)) <= Extent(axis) + other.Extent(axis);
    });
  }

  // Intersect a beam with the two slabs of the oriented robot. If the
  // sensor starts inside the robot the first visible edge is the exit.
  float Intersect(Point pos, Point ray) const {
    float enter = -kRange;
    float exit = kRange;
    for (Point axis : {dir, Side(dir)}) {
      float start = (pos - center).dot(axis);
      float velocity = ray.dot(axis);
      if (velocity == 0) {
        if (std::abs(start) > half) {
          return kRange;
        }
        continue;
      }
      float lo = (-half - start) / velocity;
      float hi = (half - start) / velocity;
      enter = std::max(enter, std::min(lo, hi));
      exit = std::min(exit, std::max(lo, hi));
    }
    if (exit < 0 || exit < enter) {
      return kRange;
    }
    return enter < 0 ? exit : enter;
  }
};

struct Robot {
  Point pos, goal;
  float angle = 0, speed = 0, turn = 0;
  bool collision = false, goal_reached = false, done = false;
  Square Body() const { return {pos, Direction(angle), 0.25f}; }
};

template <bool Discrete>
struct NavFns {
  static auto DefaultConfig() {
    return MakeDict("act_type"_.Bind(std::string("Continuous")),
                    "scenario"_.Bind(std::string()), "num_agents"_.Bind(-1),
                    "lidar_num_beams"_.Bind(200), "evaporating"_.Bind(false),
                    "rew_lambda"_.Bind(0.5f), "share_only_sparse"_.Bind(false));
  }
  template <class C>
  static int Configure(C& c) {
    const auto& course = Layout(c["scenario"_]);
    int preset = static_cast<int>(course.poses.size());
    int& n = c["num_agents"_];
    if (n == -1) {
      n = preset ? preset : 2;
    }
    if (n < 1 || n > 16 || (preset && n != preset) ||
        c["lidar_num_beams"_] < 2 || c["lidar_num_beams"_] > 4096 ||
        !(c["rew_lambda"_] >= 0 && c["rew_lambda"_] <= 1)) {
      throw std::invalid_argument(
          "Invalid JaxNav robot count, LiDAR size or reward weight");
    }
    return n;
  }
  template <class C>
  static auto StateSpec(const C& c) {
#ifdef ENVPOOL_TEST
    const auto& course = Layout(c["scenario"_]);
#endif
    constexpr float inf = std::numeric_limits<float>::infinity();
    return ConcatDict(
        PlayerInfo(c),
        MakeDict("obs"_.Bind(
                     Spec<float>({-1, c["lidar_num_beams"_] + 5}, {-inf, inf})),
#ifdef ENVPOOL_TEST
                 "info:map"_.Bind(Spec<int>({course.Height(), course.width})),
                 "info:pose"_.Bind(Spec<float>({-1, 3})),
                 "info:goal"_.Bind(Spec<float>({-1, 2})),
#endif
                 "info:GoalR"_.Bind(Spec<int>({-1})),
                 "info:MapC"_.Bind(Spec<int>({-1})),
                 "info:AgentC"_.Bind(Spec<int>({-1})),
                 "info:TimeO"_.Bind(Spec<bool>({-1})),
                 "info:players.terminated"_.Bind(Spec<bool>({-1}))));
  }
  template <class C>
  static auto ActionSpec(const C&) {
    if constexpr (Discrete) {
      return MakeDict("players.action"_.Bind(Spec<int>({-1}, {0, 14})));
    } else {
      return MakeDict("players.action"_.Bind(Spec<float>(
          {-1, 2}, std::make_tuple(std::vector<float>{0, -kPi / 6},
                                   std::vector<float>{1, kPi / 6}))));
    }
  }
};

template <bool Discrete>
class Nav : public Match<NavFns<Discrete>>, public RenderableEnv {
  using Base = Match<NavFns<Discrete>>;
  using Base::kPlayers;
  using Base::rng_;
  using Base::spec_;

 public:
  using typename Base::Action;
  using typename Base::Spec;

  Nav(const Spec& spec, int id)
      : Base(spec, id),
        map_(Layout(spec.config["scenario"_])),
        walls_(map_.width * map_.Height()),
        robots_(kPlayers),
        bodies_(kPlayers),
        beams_(spec.config["lidar_num_beams"_]) {}

  void Reset() override {
    if (map_.cells.empty()) {
      RandomMap();
    } else {
      for (size_t i = 0; i < walls_.size(); ++i) {
        walls_[i] = static_cast<int>(map_.cells[i] == '#');
      }
      for (int i = 0; i < kPlayers; ++i) {
        auto [x, y, theta, gx, gy] = map_.poses[i];
        robots_[i] = {{x, y}, {gx, gy}, theta};
      }
    }
    Write({});
  }

  void Step(const Action& action) override {
    auto old = robots_;
    bool evaporating = spec_.config["evaporating"_];
    const auto& acts = action["players.action"_];
    for (int i = 0; i < kPlayers; ++i) {
      auto& a = robots_[i];
      if (a.done || a.collision) {
        a.speed = a.turn = 0;
        if (evaporating) {
          a.pos = {};
        }
        continue;
      }
      float v;
      float w;
      if constexpr (Discrete) {
        int id = acts[i];
        int speed_level = id / 5;
        v = speed_level * 0.5f;
        w = 0.5f - (id % 5) * 0.25f;
      } else {
        v = acts(i, 0);
        w = acts(i, 1);
      }
      a.speed += std::clamp(std::clamp(v, 0.f, 1.f) - a.speed, -kDt, kDt);
      a.turn +=
          std::clamp(std::clamp(w, -kMaxTurn, kMaxTurn) - a.turn, -kDt, kDt);
      a.pos += Direction(a.angle) * a.speed * kDt;
      a.angle = Wrap(a.angle + a.turn * kDt);
    }
    Write(old);
  }

  std::pair<int, int> RenderSize(int w, int h) const override {
    return {w > 0 ? w : map_.width * 32, h > 0 ? h : map_.Height() * 32};
  }
  void Render(int w, int h, int, unsigned char* rgb) override;

 private:
  const Course& map_;
  std::vector<int> walls_;
  std::vector<Robot> robots_;
  std::vector<Square> bodies_;
  int beams_;

  bool Wall(int x, int y) const {
    return x < 0 || y < 0 || x >= map_.width || y >= map_.Height() ||
           (walls_[y * map_.width + x] != 0);
  }
  template <class Predicate>
  bool HitsWall(Point pos, Predicate intersects) const {
    int x = static_cast<int>(pos.x);
    int y = static_cast<int>(pos.y);
    for (int r = y - 1; r <= y + 1; ++r) {
      for (int c = x - 1; c <= x + 1; ++c) {
        if (Wall(c, r) && intersects(Point{c + 0.5f, r + 0.5f})) {
          return true;
        }
      }
    }
    return false;
  }

  bool Crowded(Point pos, float radius) const {
    return HitsWall(pos, [&](Point center) {
      Point d = pos - center;
      float dx = std::max(std::abs(d.x) - 0.5f, 0.f);
      float dy = std::max(std::abs(d.y) - 0.5f, 0.f);
      return dx * dx + dy * dy <= radius * radius;
    });
  }

  bool Spawn(int i) {
    float low = 1 + kRadius;
    float high = map_.width - 1 - kRadius;
    auto position = [&] { return static_cast<float>(rng_.Uniform(low, high)); };
    auto angle = [&] { return static_cast<float>(rng_.Uniform(-kPi, kPi)); };
    Point start{position(), position()};
    float range = position();
    Point goal = start + Direction(angle()) * range;
    goal.x = std::clamp(goal.x, low, high);
    goal.y = std::clamp(goal.y, low, high);
    if (Length(start - goal) <= 2 * kRadius || Crowded(start, 1.5f * kRadius) ||
        Crowded(goal, kRadius)) {
      return false;
    }
    for (int j = 0; j < i; ++j) {
      if (Length(start - robots_[j].pos) <= 3 * kRadius ||
          Length(goal - robots_[j].goal) <= 3 * kRadius) {
        return false;
      }
    }
    robots_[i] = {start, goal, angle()};
    return true;
  }

  void RandomMap() {
    std::vector<int> interior;
    for (int y = 1; y + 1 < map_.Height(); ++y) {
      for (int x = 1; x + 1 < map_.width; ++x) {
        interior.push_back(y * map_.width + x);
      }
    }
    std::fill(walls_.begin(), walls_.end(), 1);
    int placed = 0;
    do {
      // Retry a crowded map if the last agents cannot find a legal spawn.
      int clutter = rng_.Integer(static_cast<int>(0.3 * interior.size()));
      rng_.Shuffle(&interior);
      for (int j = 0; j < static_cast<int>(interior.size()); ++j) {
        walls_[interior[j]] = static_cast<int>(j < clutter);
      }
      placed = 0;
      for (int attempt = 0; placed < kPlayers && attempt < 4096; ++attempt) {
        placed += Spawn(placed);
      }
    } while (placed < kPlayers);
  }

  int Sense(int i, Point ray) const {
    Point origin = robots_[i].pos;
    int first = kSamples - 1;
    for (int j = 0; j < kPlayers; ++j) {
      if (i != j) {
        float d = bodies_[j].Intersect(origin, ray);
        first = std::min(first, static_cast<int>(d / kResolution));
      }
    }
    // The grid uses samples including both endpoints. Robot intersections
    // instead use floor(distance / resolution), as in the upstream sensor.
    for (int s = 0; s < first; ++s) {
      Point p = origin + ray * (kRange * s / (kSamples - 1));
      if (Wall(static_cast<int>(p.x), static_cast<int>(p.y))) {
        return s;
      }
    }
    return first;
  }

  float Observe(int i, float* out) const {
    const auto& a = robots_[i];
    int closest = kSamples - 1;
    for (int j = 0; j < beams_; ++j) {
      float theta = a.angle + (2.f * j / (beams_ - 1) - 1) * kPi;
      int index = Sense(i, Direction(theta));
      closest = std::min(closest, index);
      *out++ = static_cast<float>(index) / (kSamples - 1) - 0.5f;
    }
    Point delta = a.goal - a.pos;
    *out++ = a.speed - 0.5f;
    *out++ = a.turn / kMaxTurn;
    *out++ = std::min(Length(delta), kRange) / kRange - 0.5f;
    *out++ = Wrap(std::atan2(delta.y, delta.x) - a.angle) / kPi;
    *out = spec_.config["rew_lambda"_] - 0.5f;
    return closest * kRange / (kSamples - 1);
  }

  void Write(const std::vector<Robot>& old) {
    bool reset = old.empty();
    bool evaporating = spec_.config["evaporating"_];
    bool timeout = this->CurrentStep() >= this->CurrentMaxEpisodeSteps();
    bool complete = !reset;
    std::vector<bool> wall(kPlayers);
    std::vector<bool> agent(kPlayers);
    for (int i = 0; i < kPlayers; ++i) {
      bodies_[i] = robots_[i].Body();
    }
    for (int i = 0; !reset && i < kPlayers; ++i) {
      auto& a = robots_[i];
      if (!old[i].done) {
        wall[i] = HitsWall(a.pos, [&](Point center) {
          return bodies_[i].Overlaps({center, {1, 0}, 0.5f});
        });
        for (int j = 0; j < kPlayers; ++j) {
          if (i != j && bodies_[i].Overlaps(bodies_[j])) {
            agent[i] = true;
          }
        }
        a.collision = a.collision || wall[i] || agent[i];
        a.goal_reached = a.goal_reached || Length(a.pos - a.goal) <= 0.5f;
      }
      complete &= a.collision || a.goal_reached;
    }
    auto state = this->Transition(complete);
#ifdef ENVPOOL_TEST
    std::copy(walls_.begin(), walls_.end(),
              static_cast<int*>(state["info:map"_].Data()));
#endif
    std::vector<float> reward(kPlayers);
    float shared = 0;
    for (int i = 0; i < kPlayers; ++i) {
      auto& a = robots_[i];
      bool finished = a.goal_reached || a.collision;
      a.done = evaporating ? finished : complete;
      const auto& prev = reset ? a : old[i];
      bool reached = a.goal_reached && !prev.goal_reached;
      state["info:players.terminated"_][i] = a.done;
      state["discount"_][i] = a.done ? 0.0f : 1.0f;
      state["info:GoalR"_][i] = reached;
      state["info:MapC"_][i] = wall[i] && !prev.collision;
      state["info:AgentC"_][i] = agent[i] && !prev.collision;
      state["info:TimeO"_][i] =
          timeout && !(evaporating ? prev.done : finished);
#ifdef ENVPOOL_TEST
      state["info:pose"_](i, 0) = a.pos.x;
      state["info:pose"_](i, 1) = a.pos.y;
      state["info:pose"_](i, 2) = a.angle;
      state["info:goal"_](i, 0) = a.goal.x;
      state["info:goal"_](i, 1) = a.goal.y;
#endif
      float nearest = Observe(i, static_cast<float*>(state["obs"_][i].Data()));
      if (reset || prev.done) {
        continue;
      }
      float sparse = reached ? 4.f : 0.f;
      if (a.collision && !prev.collision) {
        sparse -= 4;
      }
      if (!prev.collision && !prev.goal_reached) {
        sparse -= 0.01f;
      }
      float progress =
          0.25f * (Length(prev.pos - a.goal) - Length(a.pos - a.goal));
      reward[i] = sparse + (a.goal_reached ? 0 : progress) -
                  (nearest <= kRadius + 0.1f ? 0.1f : 0.f);
      shared += spec_.config["share_only_sparse"_] ? sparse : reward[i];
    }
    float weight = spec_.config["rew_lambda"_];
    for (int i = 0; i < kPlayers; ++i) {
      state["reward"_][i] =
          weight * reward[i] + (1 - weight) * shared / kPlayers;
    }
  }
};

template <bool Discrete>
void Nav<Discrete>::Render(int w, int h, int, unsigned char* rgb) {
  cv::Mat image(h, w, CV_8UC3, rgb);
  const cv::Scalar black{};
  const cv::Scalar red{255, 0, 0};
  image.setTo(cv::Scalar::all(255));
  auto pixel = [&](Point p) {
    return cv::Point(cvRound(p.x * w / map_.width),
                     h - cvRound(p.y * h / map_.Height()));
  };
  for (int y = 0; y < map_.Height(); ++y) {
    for (int x = 0; x < map_.width; ++x) {
      if (Wall(x, y)) {
        image(cv::Rect(pixel(Point(x, y + 1)), pixel(Point(x + 1, y))))
            .setTo(black);
      }
    }
  }
  for (const auto& a : robots_) {
    auto shape = a.Body();
    Point dx = shape.dir * shape.half;
    Point dy = Side(dx);
    std::array vertices = {pixel(a.pos + dx + dy), pixel(a.pos + dx - dy),
                           pixel(a.pos - dx - dy), pixel(a.pos - dx + dy)};
    cv::fillConvexPoly(image, vertices.data(), 4,
                       a.done || this->IsDone() ? black : red);
    cv::line(image, pixel(a.pos), pixel(a.pos + dx), black, 1, cv::LINE_AA);
    cv::drawMarker(image, pixel(a.goal), cv::Scalar(0, 128, 0),
                   cv::MARKER_CROSS, 9, 1, cv::LINE_AA);
  }
  cv::Mat overlay = image.clone();
  for (const auto& a : robots_) {
    cv::line(overlay, pixel(a.pos), pixel(a.goal), black, 1, cv::LINE_AA);
  }
  cv::addWeighted(image, 0.5, overlay, 0.5, 0, image);
}

}  // namespace

void RegisterNav(py::module_& m) {
  REGISTER_MATCH(Nav, Nav<false>)
  REGISTER_MATCH(DiscreteNav, Nav<true>)
  py::list courses;
  for (const auto& course : kCourses) {
    if (!course.name.empty()) {
      courses.append(course.name);
    }
  }
  m.attr("JAXNAV_MAPS") = courses;
}

}  // namespace jaxmarl
