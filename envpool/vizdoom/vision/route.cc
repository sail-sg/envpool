/*
 * Copyright 2026 Garena Online Private Limited
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <pybind11/complex.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <tuple>
#include <vector>

#include "envpool/vizdoom/vision/bindings.h"
#include "envpool/vizdoom/vision/scene.h"

// Keep a 16-unit grid relative to where we first spawned. Only observed,
// walked or inferred passages are recorded. We never load a level layout.

namespace vizdoom::vision {
namespace {

constexpr int side = 768, origin = (side / 2) * (side + 1), sum = side * side;
constexpr std::array<int, 8> offset = {
    1, side + 1, side, side - 1, -1, -side - 1, -side, 1 - side,
};
constexpr int inf = 10000000;
int index(Vec p) {
  return origin + std::lrint(p.real() / 16) + side * std::lrint(p.imag() / 16);
}
Vec place(int i) {
  return Vec((i % side - side / 2) * 16, (i / side - side / 2) * 16);
}
bool inside(Vec p) {
  return std::abs(p.real()) < 5900 && std::abs(p.imag()) < 5900;
}
Vec unit(Vec p) { return p / (std::abs(p) + 1e-6f); }
template <class F>
void line(Vec p, Vec q, F plot) {
  int n = std::ceil(std::abs(q - p) * .125f), last = -1;
  for (int j = 0; j <= n; ++j) {
    Vec a = p + (q - p) * (static_cast<float>(j) / std::max(n, 1));
    if (!inside(a)) break;
    int i = index(a);
    if (i != last && !plot(i)) break;
    last = i;
  }
}

enum { Explore, Hint, Door, Button, Loot, Look };
struct Feature {
  int kind, id;
  Vec point, normal;
  float width, interest, cost;
};
struct Plan {
  Vec waypoint, look, destination, inspect;
  int kind, id, door;
  bool reverse;
  float value;
};

struct Tile {
  float wall = 0, read = 0, visited = 0, asked = 0, bump = 0;
  int when = -1;
  bool recorded = false, step = false;
  float obstruction = 0;
  int passage = -1, price = 0, shut = 0;
  int via = 0, dist = inf;
  int sign = inf;
  float clue = 1;
};

// The most expensive edge is shorter than one turn of the bucket wheel.
struct Wheel {
  std::array<std::vector<int>, 256> bins;
  int first = 0, waiting = 0;
  void push(int i, int d) {
    bins[d & 255].push_back(i);
    ++waiting;
  }
  int take() {
    while (bins[first & 255].empty()) ++first;
    auto& b = bins[first & 255];
    int i = b.back();
    b.pop_back();
    --waiting;
    return i;
  }
  void reset() { first = 0; }
};

struct Body {
  Vec at, moving;
  float reach, weight;
};

struct Atlas {
  std::vector<Tile> map{sum};
  std::vector<int> recorded, route;
  Wheel queue;
  Plan goal{}, previous{};
  int tick = -1;
  Vec last, here, face, speed;
  float tempo, depth, thorough;
  Atlas(float pace, float confidence, float look, float caution)
      : tempo(pace), depth(confidence), thorough(look), avoid(caution) {}
  std::vector<Feature> features;

  Tile& add(int i) {
    Tile& t = map[i];
    if (!t.recorded) {
      t.recorded = true;
      recorded.push_back(i);
    }
    return t;
  }

  void observe(int frame, Vec pos, Vec gaze, const Ray* survey, Vec ran_into) {
    for (int k = 0; k < 128; k++) {
      const Ray& r = survey[k];
      Vec v = gaze * Vec(1, (k - 63.5f) / 48);
      float range = std::min(1100.f, r.clear);
      if (range < 0) continue;
      line(pos, pos + v * range, [&](int i) {
        Tile& t = add(i);
        if (t.when != frame) {
          t.when = frame;
          t.wall = std::max(-2.f, t.wall - (r.wall >= 0 ? 1.f : .35f));
        }
        return true;
      });
    }
    int prev = -3;
    Vec start;
    for (int k = 0; k < 128; k++) {
      const Ray& r = survey[k];
      if (r.range > 0 && r.range <= 1150) {
        Vec p = pos + gaze * Vec(1, (k - 63.5f) / 48) * r.range;
        bool firm = r.wall >= 0;
        Vec n = firm ? Face(static_cast<int>(r.wall)) : unit(p - pos);
        float focus = std::min(1.f, 220.f / std::max(6.f, r.range)) *
                      std::max(0.f, Dot(n, unit(p - pos)));
        auto solid = [&](int i) {
          Tile& t = add(i);
          if (t.when != ~frame) {
            t.when = ~frame;
            t.wall = std::min(2.f, t.wall + (firm ? 2.5f : .7f));
            t.read = std::min(2.f, std::max(focus, t.read) + focus * .08f);
          }
          return true;
        };
        if (firm && k - prev <= 4 && prev >= 0 && r.wall == survey[prev].wall &&
            std::abs(Dot(n, start - p)) < 5 && std::abs(start - p) < 105)
          line(start, p, solid);
        if (inside(p)) solid(index(p));
        if (firm) {
          prev = k;
          start = p;
        }
      }
    }
    if (std::abs(ran_into) > .5f && inside(pos + ran_into)) {
      Vec wall = pos + ran_into, edge = Across(unit(ran_into));
      for (int k : {-13, 0, 13}) {
        int i = index(wall + static_cast<float>(k) * edge);
        if (inside(place(i))) add(i).bump += k ? .72f : 1.f;
      }
    }
    if (tick != frame - 1 || std::abs(last - pos) > 135) last = pos;
    line(last, pos, [&](int i) {
      Tile& t = add(i);
      t.step = true;
      t.wall = -2;
      t.bump = 0;
      for (int y = -6; y <= 6; y += 2)
        for (int x = -6; x <= 6; x += 2) {
          int j = i + x + y * side;
          map[j + (frame & 1) + ((frame >> 1) & 1) * side].visited += .02f;
        }
      return true;
    });
    tick = frame;
    last = pos;
  }

  float avoid = 0;
  std::vector<Body> monsters;

  void warn() {
    if (avoid <= 0) return;
    for (const Body& m : monsters) {
      Vec p = m.at + 1.5f * m.moving;
      if (!inside(p)) continue;
      int center = index(p);
      for (int y = -11; y <= 11; ++y)
        for (int x = -11; x <= 11; ++x) {
          int i = center + x + y * side;
          Tile& t = map[i];
          if (!t.price) continue;
          float room = std::max(0.f, std::abs(place(i) - p) - m.reach);
          float delay = 29 / (1 + room * room * .0020f);
          // We might have to stop to kill this one.
          t.price = std::min(204.f, t.price + m.weight * avoid * delay);
        }
    }
  }

  void open(int n) {
    for (int i : recorded) {
      Tile& t = map[i];
      t.obstruction = 0;
      t.passage = -1;
      t.shut = 0;
      t.clue = 1;
      t.dist = t.sign = inf;
    }
    for (int i : recorded) {
      Tile& t = map[i];
      float w = std::max(t.wall, std::min(3.1f, t.bump * .92f));
      if (w > 0) {
        for (int y = -2; y <= 2; ++y)
          for (int x = -2; x <= 2; ++x) {
            int d = std::max(std::abs(x), std::abs(y));
            float& r = map[i + x + y * side].obstruction;
            r = std::max(r, d == 2 ? w * .16f : d == 1 ? w * .76f : w * 1.5f);
          }
      }
    }
    for (int j = 0; j < n; j++) {
      const Feature& f = features[j];
      if (f.kind != Door || f.cost > 10) continue;
      int across_width = std::max(0.f, f.width * .5f - 26.f) / 10;
      for (int k = -across_width; k <= across_width; ++k) {
        Vec p = f.point + static_cast<float>(10 * k) * Across(f.normal);
        line(p - 32.f * f.normal, p + 44.f * f.normal, [&](int i) {
          Tile& t = add(i);
          t.passage = j;
          t.obstruction = 0;
          if (std::abs(Dot(place(i) - p, f.normal) - 8) < 13)
            t.shut = std::min(136.f, 48 * f.cost);
          return true;
        });
      }
    }
    for (int i : recorded) {
      Tile& t = map[i];
      float r = t.obstruction;
      t.price =
          t.step && t.bump < 1 && r < 2 ? 16 + 13 * std::min(1.f, r)
          : r >= 2.4f
              ? 0
              : std::min(190.f, 17 + 9 * r + 29 * r * r + 8 * (t.wall > -.45f));
    }
  }

  template <int Tile::* D>
  void spread() {
    queue.reset();
    while (queue.waiting) {
      int i = queue.take();
      Tile& t = map[i];
      if (t.*D != queue.first) continue;
      for (int k = 0; k < 8; ++k) {
        int j = i + offset[k];
        Tile& s = map[j];
        if (!s.price) continue;
        int add = s.price + (s.shut && !t.shut ? s.shut : 0);
        if (k & 1) {
          if (!map[i + offset[k - 1]].price &&
              !map[i + offset[(k + 1) & 7]].price)
            continue;
          add += add * 53 / 128;
        }
        if (D == &Tile::dist) {
          // A running start.
          if (queue.first < 64)
            add -= Dot(speed, Face(k)) * .11f * (64 - queue.first) * .015625f;
        }
        int g = queue.first + std::min(252, std::max(4, add));
        if (g < s.*D) {
          s.*D = g;
          if (D == &Tile::dist)
            s.via = i;
          else
            s.clue = t.clue;
          queue.push(j, g);
        }
      }
    }
  }

  int near(Vec p, int r) {
    if (!inside(p)) return -1;
    int i = index(p);
    if (map[i].dist != inf) return i;
    int where = -1;
    float best = inf;
    for (int y = -r; y <= r; ++y)
      for (int x = -r; x <= r; ++x) {
        int b = i + x + side * y;
        if (map[b].dist == inf) continue;
        float cost = std::norm(place(b) - p) + .25f * map[b].dist;
        if (cost < best) {
          best = cost;
          where = b;
        }
      }
    return where;
  }

  void paths(int n) {
    int start = index(last);
    if (!map[start].price) map[start].price = 16;
    map[start].dist = 0;
    map[start].via = start;
    queue.push(start, 0);
    spread<&Tile::dist>();
    for (int k = 0; k < n; ++k) {
      const Feature& f = features[k];
      if (f.kind != Hint) continue;
      int a = near(f.point + 72.f * f.normal, 6),
          b = near(f.point - 48.f * f.normal, 5);
      if (a != -1 && b != -1 && Dot(place(a) - place(b), f.normal) > 47) {
        map[b].sign = map[a].sign = 0;
        map[a].clue = depth;
        queue.push(b, 0);
        queue.push(a, 0);
      }
    }
    spread<&Tile::sign>();
  }

  int end = origin;
  void offer(int tile, Vec point, Vec inspect, float value, float extra,
             int kind = Explore, int id = -1) {
    Tile& t = map[tile];
    if (t.dist == inf || value <= 0) return;
    float delay = tempo + std::abs(point - place(tile)) + t.dist + extra;
    // Budget for turning our head or doubling back at the destination.
    delay += (1.f - Dot(face, unit(inspect - here))) *
             (delay < tempo + 180 ? 36 : 10);
    if (kind != Loot) value *= t.clue;
    float score = value * tempo / delay;
    if (std::norm(previous.destination - point) < 85 * 85 &&
        std::norm(previous.inspect - inspect) < 160 * 160 &&
        kind == previous.kind)
      score *= 1.14f;
    if (score > goal.value) {
      goal.destination = point;
      goal.inspect = inspect;
      goal.value = score;
      goal.kind = kind;
      goal.id = id;
      end = tile;
    }
  }

  float ahead(int i, int step) {
    for (int k = 1; k <= 4; ++k) {
      if (map[i + step * k].wall >= .8f) return 0;
    }
    float open = 0;
    for (int k = 1; k <= 8; ++k) {
      Tile& a = map[i + step * k];
      if (a.wall >= .55f) break;
      if (!a.recorded) open++;
    }
    return open / 8;
  }

  void explore(float thorough) {
    for (int i : recorded) {
      Tile& t = map[i];
      if (t.dist == inf || t.obstruction > 1.6f) continue;
      // Nothing measured ahead, and enough unexplored space for a passage.
      for (int k = 0; k < 8; k += 2) {
        Tile& a = map[i + offset[k]];
        if (a.recorded) continue;
        float prospect = ahead(i, offset[k]);
        if (prospect <= 0) continue;
        float right = ahead(i + offset[(k + 2) & 7] * 2, offset[k]);
        float left = ahead(i + offset[(k + 6) & 7] * 2, offset[k]);
        float uncertainty = prospect * (.065f + .77f * std::max(left, right) +
                                        .165f * std::min(left, right));
        Vec forward = Face(k);
        int near = i - offset[k] * 3;
        if (map[near].dist > t.dist || map[near].obstruction > .6f) near = i;
        float gain = (uncertainty + .04f) /
                     (1 + 2 * t.asked * t.asked + .1f * t.visited +
                      3 * t.obstruction * t.obstruction);
        offer(near, place(i) + forward * 32.f, place(i) + forward * 159.f, gain,
              24);
      }
      if (t.obstruction > .55f) continue;
      for (int k = 0; k < 8; k += 2) {
        Tile& a = map[i + 5 * offset[k]];
        if (a.wall < .75f || t.passage >= 0) continue;
        Vec wall = place(i + 5 * offset[k]);
        float gain = thorough * std::max(.015f, 1 - a.read) / (1 + 2 * t.asked);
        // Check that the wall will be visible from there.
        if (map[i + offset[k] * 2].obstruction < .9f)
          offer(i, place(i), wall, gain, 0, Look);
      }
    }
  }

  void select(int n, float thorough) {
    goal = {};
    goal.id = goal.door = -1;
    goal.destination = here + 96.f * face;
    goal.inspect = here + 200.f * Across(face);
    end = index(last);
    explore(thorough);
    for (int j = 0; j < n; ++j) {
      const Feature& f = features[j];
      float reach = f.kind == Button ? -33
                    : f.kind == Door ? 65
                    : f.kind == Hint ? 108
                    : f.kind == Look ? -96
                                     : 0;
      Vec p = f.point + reach * f.normal;
      int i = near(p, 6);
      if (i < 0) continue;
      float value = f.interest;
      float d = std::max(0.f, (std::abs(place(i) - p) - 25) / 64);
      value /= 1.f + 2 * d * d;
      if (f.kind == Loot || f.kind == Look) value /= 1 + .2f * map[i].asked;
      offer(i, p,
            (f.kind == Door || f.kind == Hint) ? p + f.normal * 80.f : f.point,
            value, f.cost * 52, f.kind, j);
    }
  }

  float shortcut(Vec to) {
    // Same costs as the path search. We don't want to "simplify"
    // our way right back into the obstacle the path goes around.
    int prev = index(last);
    float total = 0, d = std::abs(to - last);
    if (d > 630 || !inside(to)) return inf;
    int n = static_cast<int>(std::ceil(d / 7));
    if (!n) return 0;
    Vec increment = (to - last) / static_cast<float>(n);
    for (int j = 0; j < n; ++j) {
      int i = index(last + increment * (j + .5f));
      const Tile& t = map[i];
      if (!t.recorded) {
        total += 1.5f * d / n;
        continue;
      }
      if (!t.price) return inf;
      float run = 0;
      if (j * d / n < 60)
        run = Dot(speed, unit(increment)) * .11f * (60 - j * d / n) / 60;
      total += (d / n) * std::max(4.f, t.price - run) / 16 +
               (map[prev].shut ? 0 : t.shut);
      prev = i;
    }
    return total;
  }

  void run() {
    route.clear();
    for (int i = end; i != map[i].via; i = map[i].via) route.push_back(i);
    std::reverse(route.begin(), route.end());
    int furthest = -1;
    Vec from = here;
    goal.waypoint = last;
    const int count = static_cast<int>(route.size());
    for (int k = 0; k < count && k < 22; ++k) {
      Vec to = place(route[k]);
      if (k == 0 || shortcut(to) <= 16 + map[route[k]].dist * 1.04f) {
        goal.waypoint = to;
        furthest = k;
      } else if (k - furthest > 5) {
        break;
      }
    }
    float tail = std::abs(goal.destination - place(end));
    if (furthest + 1 == count &&
        shortcut(goal.destination) < map[end].dist + 20 + tail * 1.7f)
      goal.waypoint = goal.destination;
    goal.look =
        furthest + 5 >= count ? goal.inspect : place(route[furthest + 5]);
    for (int k = 0; k < count && k <= furthest + 3 && map[route[k]].dist < 235;
         ++k) {
      int j = map[route[k]].passage;
      if (j < 0) continue;
      const Feature& f = features[j];
      Vec q =
          (k + 6 >= count ? goal.destination : place(route[k + 6])) - f.point;
      bool through = Dot(q, f.normal) > 0,
           front = Dot(from - f.point, f.normal) < 0;
      if (front == through) {
        goal.door = f.id;
        goal.reverse = !front;
        break;
      }
    }
    previous = goal;
    // We made a bet on what's down this hall. Account for time spent
    // following it, including trying to see through a narrow opening.
    if (!inside(goal.destination)) return;
    int center = index(goal.destination);
    float weight = std::max(.075f, 1 - std::abs(here - goal.destination) / 360);
    for (int y = -6; y <= 6; ++y)
      for (int x = -6; x <= 6; ++x) {
        int d = std::max(std::abs(y), std::abs(x));
        map[center + x + y * side].asked += .25f * weight / (1 + .14f * d * d);
      }
  }

  using Target = std::tuple<int, int, Vec, Vec, float, float, float>;
  using Threat = std::tuple<Vec, Vec, float, float>;
  py::tuple Race(int t, const Scene& view, Vec pos, Vec gaze,
                 std::array<Vec, 3> due, const std::vector<Target>& targets,
                 Vec bump, const std::vector<Threat>& threats) {
    if (!inside(pos)) throw py::value_error("Position outside the drawing");
    speed = due[0];
    here = due[1];
    face = due[2];
    if (!(std::abs(here) < 30000 && std::abs(speed) < 30000 &&
          std::abs(gaze) < 2 && std::abs(face) < 2))
      throw py::value_error("Invalid motion estimate");
    features.clear();
    for (auto [kind, id, p, n, w, gain, cost] : targets) {
      if (!(std::abs(n) < 2 && w >= 0 && w < 6000 && std::abs(cost) < 1e6))
        throw py::value_error("Invalid landmark");
      features.push_back({kind, id, p, n, w, gain, cost});
    }
    monsters.clear();
    for (auto [p, v, r, w] : threats) monsters.push_back({p, v, r, w});
    observe(t, pos, gaze, view.rays.data(), bump);
    int n = static_cast<int>(features.size());
    open(n);
    warn();
    paths(n);
    select(n, thorough);
    run();
    return py::make_tuple(goal.waypoint, goal.look, goal.kind, goal.id,
                          goal.door, goal.reverse);
  }
  std::array<int, 5> Stride(float yaw, float attitude) const;
};

// Approximate remaining travel time at points between our waypoints. Seed
// the field with the ETA along our route. Sweeping also lets us consider paths
// through space we haven't seen or aren't sure about yet.
struct Field {
  static constexpr int radius = 24, stride = 2 * radius + 1,
                       size = stride * stride, middle = size / 2;
  struct Value {
    float left, contact, pace;
  };
  std::array<Value, size> estimate;
  Vec center;

  int local(Vec p) {
    p = (p - center) * .0625f;
    int x = std::lrint(p.real()), y = std::lrint(p.imag());
    return std::max(std::abs(x), std::abs(y)) <= radius
               ? middle + y * stride + x
               : -1;
  }
  explicit Field(const Atlas& atlas) {
    center = place(index(atlas.last));
    for (int y = -radius; y <= radius; y++)
      for (int x = -radius; x <= radius; x++) {
        Vec p = center + Vec(16 * x, 16 * y);
        Value& v = estimate[middle + x + stride * y];
        v = {static_cast<float>(inf), 2, 256};
        if (!inside(p)) continue;
        const Tile& t = atlas.map[index(p)];
        v.pace = t.recorded ? (t.price ? t.price : 224) : 24;
        v.contact = t.recorded ? std::max(0.f, t.obstruction - .65f) : .04f;
      }
    // The destination may be just beyond a frontier.
    float air = std::abs(place(atlas.end) - atlas.goal.destination);
    float remainder = atlas.map[atlas.end].dist + air;
    estimate[middle].left = remainder;
    for (int i : atlas.route) {
      int at = local(place(i));
      if (at >= 0) estimate[at].left = remainder - atlas.map[i].dist;
    }
    int target = local(atlas.goal.destination);
    if (target >= 0 && estimate[target].contact < 1) estimate[target].left = 0;
    for (int j = 0; j < 2; j++) {
      sweep(1);
      sweep(-1);
    }
  }
  void sweep(int sign) {
    for (int c = stride; c < size - stride; ++c) {
      if (!((c + 1) % stride) || !(c % stride)) continue;
      int at = sign == 1 ? c : size - 1 - c;
      Value& v = estimate[at];
      float straight =
          std::min(estimate[at - sign].left, estimate[at - stride * sign].left);
      float diagonal = std::min(estimate[at - stride * sign - 1].left,
                                estimate[at - stride * sign + 1].left);
      v.left =
          std::min({v.left, straight + v.pace, diagonal + 1.4142f * v.pace});
    }
  }
  template <float Value::* member>
  float read(Vec p) const {
    p = (p - center) * .0625f;
    float x =
        std::clamp(p.real() + radius, 1.f, static_cast<float>(stride - 3));
    float y =
        std::clamp(p.imag() + radius, 1.f, static_cast<float>(stride - 3));
    int u = x, v = y;
    auto row = estimate.data() + v * stride + u;
    float a = row[0].*member, b = row[1].*member;
    float top = a + (x - u) * (b - a);
    row += stride;
    a = row[0].*member;
    b = row[1].*member;
    return top + (y - v) * (a + (x - u) * (b - a) - top);
  }
  float wall(Vec p) const { return read<&Value::contact>(p); }
  float left(Vec p) const { return read<&Value::left>(p); }
};
struct Thrust {
  int run, forward, side;
  Vec speed, distance;
};
struct State {
  Vec p, v;
  float score, potential, key;
  int first;
  bool operator<(const State& s) const { return key < s.key; }
};
// Decide how to get there while our head/gun is turned in the direction
// requested by the navigator or gunner.
std::array<int, 5> Atlas::Stride(float yaw, float attitude) const {
  if (!std::isfinite(yaw) || tick < 0)
    throw py::value_error("Choose a route before running");
  constexpr int breadth = 32, horizon = 5;
  const Field field(*this);
  Thrust button[18];
  constexpr float drag = .9061f;
  for (int k = 0; k < 18; k++) {
    int run = k / 9, forward = k / 3 % 3 - 1, side = k % 3 - 1;
    Vec add = Vec(66.63f * forward, 53.29f * side) * (.5f + .5f * run);
    button[k] = {run, forward, side, add * .326f, add * (1 - .787f)};
  }
  Vec facing = this->face;
  Vec twist = std::polar(1.f, yaw * .017453293f);
  Vec velocity = 0.f, walk = 0.f;
  // Displacement for a unit input, including our first turn.
  for (int i = 0; i < 4; ++i) {
    facing *= twist;
    velocity = velocity * drag + .0939f * facing;
    walk += velocity * .25f;
  }
  State beam[breadth], candidate[18 * breadth];
  int count = 1;
  beam[0] = {this->here, this->speed, 0, field.left(this->here), 0, -1};
  float discount = 1, best = -1e30f;
  int command = 0;
  const Vec end = this->goal.destination;

  for (int t = 0; t < horizon; ++t) {
    Vec delta[18], speed[18];
    for (int k = 0; k < 18; k++) {
      speed[k] = button[k].speed * (t ? facing : velocity * (1 / .326f));
      delta[k] = t ? button[k].distance * facing
                   : button[k].speed * (walk * (1 / .326f));
    }
    int n = 0;
    for (int i = 0; i < count; i++) {
      const State& s = beam[i];
      for (int k = 0; k < 18; k++) {
        if (k == 4) continue;  // same as releasing all arrows with run held
        Vec slide = .787f * s.v + delta[k];
        Vec to = s.p + slide;
        Vec momentum = .674f * s.v + speed[k];
        // Don't count progress made by running through a wall or monster.
        float scrape = field.wall(to);
        float along = field.wall(to - .5f * slide);
        float risk = 31 * (scrape * scrape + along * along) + 5 * scrape;
        for (const Body& m : this->monsters) {
          Vec p = m.at + static_cast<float>(t + 1) * m.moving;
          Vec relative = slide - m.moving, final = to - p;
          if (std::norm(final) > 350 * 350) continue;
          float before = Dot(final, relative) / (std::norm(relative) + 1e-3f);
          Vec closest = final - relative * std::clamp(before, 0.f, 1.f);
          float room = std::abs(closest) - m.reach,
                late = std::abs(final) - m.reach;
          float exposed = std::max(0.f, room + 26);
          float hit = 110 / (1 + exposed * exposed * .002f);
          risk +=
              m.weight * (hit + std::max(0.f, 12.f - late) * 1.4f) * attitude;
        }
        float after = field.left(to);
        float meters = std::abs(slide);
        float progress =
            std::clamp(s.potential - after, -1.3f * meters, 1.3f * meters);
        float score = s.score + discount * (progress - 46 - risk);
        float out = field.left(to + .42f * momentum);
        float key =
            score + .8f * discount * std::clamp(after - out, -32.f, 32.f);
        int first = s.first < 0 ? k : s.first;
        if (std::norm(to - end) < 23 * 23 || t == horizon - 1) {
          float rating = std::norm(to - end) < 23 * 23
                             ? score + discount * (after - std::abs(to - end))
                             : key;
          if (rating > best) {
            best = rating;
            command = first;
          }
        } else {
          candidate[n++] = {to, momentum, score, after, key, first};
        }
      }
    }
    if (!n) break;
    discount *= .86f;
    std::make_heap(candidate, candidate + n);
    count = 0;
    int keep = std::min(n, breadth), seen = 0;
    while (n && count < keep && seen++ < 112) {
      State s = candidate[0];
      std::pop_heap(candidate, candidate + n--);
      bool duplicate = false;
      for (int i = 0; i < count && !duplicate; i++)
        duplicate = std::norm(s.p - beam[i].p) < 14 * 14 &&
                    std::norm(s.v - beam[i].v) < 16 * 16;
      if (!duplicate) beam[count++] = s;
    }
  }
  const Thrust& b = button[command];
  return {b.run, b.forward > 0, b.forward < 0, b.side > 0, b.side < 0};
}
}  // namespace
void BindRoutes(py::module_& m) {
  m.attr("HINT") = static_cast<int>(Hint);
  m.attr("DOOR") = static_cast<int>(Door);
  m.attr("BUTTON") = static_cast<int>(Button);
  m.attr("LOOT") = static_cast<int>(Loot);
  m.attr("LOOK") = static_cast<int>(Look);
  py::class_<Atlas>(m, "Atlas")
      .def(py::init<float, float, float, float>())
      .def("plan", &Atlas::Race)
      .def("stride", &Atlas::Stride);
}
}  // namespace vizdoom::vision
