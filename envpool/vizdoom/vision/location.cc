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

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <tuple>
#include <vector>

#include "envpool/vizdoom/vision/bindings.h"
#include "envpool/vizdoom/vision/scene.h"

// Find our place among the walls we have actually seen.

namespace vizdoom::vision {
namespace {
// A run of rays hit a continuous face from lo to hi along its tangent.
struct Wall {
  float d, lo, hi;
  int direction, views, last;
};

struct Pair {
  float residual, low, high, sharpness, support, length;
  int source;
};

constexpr int kRadius = 112;
using Axis = std::array<float, 2 * kRadius + 1>;
struct Surveyor {
  int now = 0;
  std::array<std::vector<Wall>, 8> anchors;
  std::vector<Wall> here;
  std::array<std::vector<Pair>, 4> pairs;
  std::vector<Vec> seeds;
  std::array<std::vector<float>, 4> peaks;
  bool local = true;
  void Group(Vec at, const std::complex<double>* points, const Scene& view) {
    here.clear();
    int last = -8;
    for (int i = 0; i < 128; i++) {
      int axis = view.rays[i].wall;
      if (axis < 0) {
        continue;
      }
      Vec pt(points[i]);
      if (!std::isfinite(std::norm(at + pt))) {
        continue;
      }
      Vec q = (at + pt) * std::conj(Face(axis % 4));
      float d = q.real();
      float t = q.imag();
      // Thicken each sample by the spacing to its neighbours.
      float space = .0104f * std::abs(pt);
      float low = t - space;
      float high = t + space;
      auto* a = here.empty() ? nullptr : &here.back();
      if ((a != nullptr) && i - last <= 5 && a->direction == axis &&
          std::abs(a->d - d) < .28f && high + 22.f > a->lo &&
          low - 22.f < a->hi) {
        a->d += (d - a->d) / ++a->views;
        a->lo = std::min(a->lo, low);
        a->hi = std::max(a->hi, high);
      } else {
        here.push_back({d, low, high, axis, 1, now});
      }
      last = i;
    }
  }

  void Consider(Vec error) {
    std::array<Axis, 4> vote{};
    for (auto& p : pairs) {
      p.clear();
    }
    for (int j = 0; j < static_cast<int>(here.size()); j++) {
      const auto& h = here[j];
      int i = h.direction % 4;
      float span = h.hi - h.lo;
      // Seeing the face at a different angle still gives the same distance.
      float a = std::sqrt(h.views + span * .06f);
      float along = Dot(Across(Face(i)), error);
      for (const auto& old : anchors[h.direction]) {
        if (local && now - old.last > 8) {
          continue;
        }
        float u = old.d - h.d;
        if (std::abs(u) > kRadius - 3) {
          continue;
        }
        float lo = old.lo - h.hi;
        float hi = old.hi - h.lo;
        if (lo > kRadius || hi < -kRadius) {
          continue;
        }
        float count = std::sqrt(static_cast<float>(std::min(old.views, 8)));
        float reference =
            local ? 1.f : 1.f + .6f / (1.f + (now - old.last) * .09f);
        float length = std::min(old.hi - old.lo, span);
        float value = a * count * reference;
        pairs[i].push_back({u, lo, hi, 1.f, value, std::max(2.f, length), j});
        int x = static_cast<int>(std::round(u));
        float dist = std::max(lo - along, along - hi);
        value *= dist > 0 ? 1 / (1 + dist / 28.f) : 1.f;
        for (int k = x - 2; k <= x + 2; k++) {
          float delta = k - u;
          vote[i][k + kRadius] += value / (1 + delta * delta);
        }
      }
    }
    for (int i = 0; i < 4; i++) {
      peaks[i].clear();
      auto& v = vote[i];
      for (int j = 0; j < 3; j++) {
        int b = std::max_element(v.begin(), v.end()) - v.begin();
        float middle = v[b];
        if (middle <= 1.5f || b <= 0 || b + 1 >= static_cast<int>(v.size())) {
          break;
        }
        float lo = v[b - 1];
        float hi = v[b + 1];
        peaks[i].push_back(b - kRadius +
                           .5f * (hi - lo) / (2 * middle - lo - hi + .001f));
        for (int k = std::max(b - 3, 0); k <= std::min(b + 3, 2 * kRadius);
             k++) {
          v[k] = 0;
        }
      }
    }
  }

  void Propose(Vec base, Vec here) {
    seeds = {base, here, Vec{}};
    for (int i = 0; i < 4; i++) {
      for (float u : peaks[i]) {
        Vec n = Face(i);
        Vec y = Across(n);
        seeds.push_back(u * n + Dot(base, y) * y);
        seeds.push_back(u * n + Dot(here, y) * y);
        for (int j = 0; j < i; j++) {
          for (float v : peaks[j]) {
            seeds.push_back(n * u +
                            y * ((v - Dot(n, Face(j)) * u) / Dot(y, Face(j))));
          }
        }
      }
    }
  }

  static float Overlap(float y, Pair p) {
    return std::clamp(
        (4.f + std::min(y - p.low, p.high - y)) / (4.f + p.length), 0.f, 1.f);
  }

  struct Evidence {
    float score, ii, ij, jj, r, s;
  };
  Evidence Verify(Vec shift) {
    Evidence t{};
    for (int i = 0; i < 4; i++) {
      const float x = Dot(Face(i), shift);
      const float y = Dot(Across(Face(i)), shift);
      int which = -1;
      float weight = 0;
      float advantage = 0;
      float total = 0;
      float value = 0;
      for (auto p : pairs[i]) {
        if (which != p.source) {
          t.score += value;
          total += value;
          weight += advantage;
          value = advantage = 0;
          which = p.source;
        }
        float delta = p.residual - x;
        if (std::abs(delta) > 3) {
          continue;
        }
        float merit = p.support * Overlap(y, p) / (1 + delta * delta * 1.5f);
        if (merit > value) {
          value = merit;
          advantage = merit * delta;
        }
      }
      t.score += value;
      total += value;
      weight += advantage;
      auto n = Face(i);
      t.ii += total * n.real() * n.real();
      t.jj += total * n.imag() * n.imag();
      t.ij += total * n.imag() * n.real();
      t.r += weight * n.real();
      t.s += weight * n.imag();
    }
    return t;
  }

  float Penalty(Vec u, Vec sensor, Vec start) {
    float slip = std::norm(u);
    float sideways =
        std::max(std::norm(u - .5f * start) - .25f * std::norm(start), 0.f);
    float difference = std::norm(u - sensor);
    return 1.3f * std::log1p(slip / 8) + 2.2f * std::log1p(difference / 5) +
           std::log1p(sideways / 36) + (.001f * sideways);
  }

  Vec Localize(Vec sensor, Vec start, bool recent) {
    local = recent;
    Consider(sensor);
    Propose(sensor, start);
    Vec best = sensor;
    auto merit = [&](Vec shift) {
      return Verify(shift).score - Penalty(shift, sensor, start);
    };
    float score = merit(sensor);
    for (Vec z : seeds) {
      auto a = Verify(z);
      if (a.score < 2) {
        continue;
      }
      float prec = .09f / (1 + .03f * std::norm(sensor - z));
      Vec delta = prec * (sensor - z);
      a.r += delta.real();
      a.s += delta.imag();
      a.ii += prec;
      a.jj += prec;
      float det = std::max(a.ii * a.jj - a.ij * a.ij, .0001f);
      Vec better = {(a.r * a.jj - a.s * a.ij) / det,
                    (a.s * a.ii - a.r * a.ij) / det};
      // Sliding a segment along a wall can increase the overlap, even
      // when nothing we saw tells us we moved along the wall. Compare
      // poses after fitting the components the observations constrain.
      z += better;
      float value = merit(z);
      if (value > score) {
        best = z;
        score = value;
      }
    }
    return best;
  }

  void Record(Vec shift) {
    for (Wall s : here) {
      if (s.views < 3 || s.hi - s.lo < 2) {
        continue;
      }
      auto& ledger = anchors[s.direction];
      int k = s.direction % 4;
      Vec patch = shift * std::conj(Face(k));
      s.d += patch.real();
      s.lo += patch.imag();
      s.hi += patch.imag();
      s.views = 1;
      Wall* put = nullptr;
      for (Wall& a : ledger) {
        if (std::abs(a.d - s.d) < .4f &&
            std::min(a.hi, s.hi) + 4 > std::max(a.lo, s.lo)) {
          if (put == nullptr || a.last > put->last) {
            put = &a;
          }
        }
      }
      if (put != nullptr) {
        if (put->last != now) {
          put->views++;
        }
        put->d += (s.d - put->d) / std::min(put->views + 1, 48);
        put->lo = std::min(put->lo, s.lo);
        put->hi = std::max(put->hi, s.hi);
        put->last = now;
      } else {
        ledger.push_back(s);
      }
      if (ledger.size() > 1200) {
        std::nth_element(ledger.begin(), ledger.begin() + 1000, ledger.end(),
                         [](Wall a, Wall b) {
                           auto rate = [](Wall s) {
                             return s.last + 18 * std::min(s.views, 100);
                           };
                           return rate(a) > rate(b);
                         });
        ledger.resize(1000);
      }
    }
  }
  py::tuple Match(const Scene& view, const Array<std::complex<double>>& points,
                  Vec p, Vec fresh, Vec last) {
    Check(points, {128});
    ++now;
    if (!std::isfinite(std::norm(p) + std::norm(fresh) + std::norm(last))) {
      throw py::value_error("Invalid displacement");
    }
    Group(p, points.data(), view);
    Vec recent = Localize(fresh - p, last - p, true);
    Vec stable = Localize(recent, last - p, false);
    Record(stable);
    return py::make_tuple(recent, stable);
  }
};
}  // namespace
void BindLocalization(py::module_& m) {
  py::class_<Surveyor>(m, "Surveyor")
      .def(py::init<>())
      .def("match", &Surveyor::Match);
}
}  // namespace vizdoom::vision
