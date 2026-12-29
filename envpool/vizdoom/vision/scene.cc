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

#include "envpool/vizdoom/vision/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace vizdoom::vision {
namespace {
constexpr float kTau = 6.28318530718f;
constexpr float kOctant = kTau / 8;
constexpr float kClearanceSq = 33 * 33;

// In the rooms we've seen, most walls meet at multiples of 45 degrees.
// If two readings are on the same wall, the direction of the line
// through them gives the direction the player is facing (modulo 45).
struct Ballot {
  static constexpr int kBins = 1024;
  std::array<float, kBins> votes{};
  float total = 0;

  void Support(const Sample& left, const Sample& right) {
    Vec a =
        right.ray * right.measurement.near - left.ray * left.measurement.far;
    Vec b =
        right.ray * right.measurement.far - left.ray * left.measurement.near;
    Vec span = right.point - left.point;
    float length = std::norm(span);
    if (length > 192 * 192 || length < 6 * 6) {
      return;
    }
    float spread = -Dot(Across(span), b - a) / length;
    if (spread > .07f) {
      return;
    }
    float angle = -std::arg(span);
    int i = std::lround((angle - spread * .5f) * kBins / kOctant) - 1;
    int j = std::lround((angle + spread * .5f) * kBins / kOctant) + 2;
    i &= kBins - 1;
    j &= kBins - 1;
    float vote = left.weight * right.weight / (.005f + spread);
    votes[i] += vote;
    votes[j] -= vote;
    if (i > j) {
      votes[0] += vote;
    }
    total += vote;
  }

  Vec Read(Vec expected, float* confidence) {
    float prior = std::arg(expected);
    float best = 0;
    float turn = 0;
    // Some corners are built out of shorter, slanted walls. Their
    // bearings put a second peak 18.4 degrees away. Crossing such a
    // room we used to think *we* were turning 18 degrees at a time.
    for (int i = 1; i < kBins; ++i) {
      votes[i] += votes[i - 1];
    }
    const int slant = std::lround(kBins * 18.435f / 45);
    for (int i = 0; i < kBins; ++i) {
      float d = std::remainder(i * kOctant / kBins - prior, kOctant);
      float oblique =
          votes[(i + slant) % kBins] + votes[(i + kBins - slant) % kBins];
      float trust = .65f + .6f / (1 + 9200 * d * d);
      float value = (votes[i] + .65f * oblique) * trust;
      if (value > best) {
        best = value;
        turn = d;
      }
    }
    *confidence = best / (3600 + 1.25f * total);
    float required = .046f + .18f * std::min(1.f, std::abs(turn) * 20);
    if (*confidence < required) {
      return expected;
    }
    return expected * std::polar(1.f, turn);
  }
};

template <class F>
void Neighbors(const std::vector<Sample>& samples, int span, F visit) {
  int first = 0;
  for (int j = 1; j < static_cast<int>(samples.size()); ++j) {
    const auto& b = samples[j];
    while (b.measurement.column - samples[first].measurement.column > span) {
      ++first;
    }
    // Up close, the gaps between fence bars can take up half the
    // screen. Can we fit between them? Use their measured separation.
    int begin = b.at_eye && std::norm(b.point) < 128 * 128 ? 0 : first;
    for (int i = begin; i < j; ++i) {
      const Sample& a = samples[i];
      if (i >= first ||
          (a.at_eye && std::norm(a.point - b.point) < kClearanceSq)) {
        visit(a, b, i, j);
      }
    }
  }
}

struct LineFit {
  float votes = 0, total = 0, distance = 0;
  void Add(float vote, float weight, float d) {
    votes += vote;
    total += vote * weight;
    distance += vote * weight * d;
  }
};

int Octant(Vec n) {
  constexpr float d = .41421356f;
  float x = std::abs(n.real());
  float y = std::abs(n.imag());
  int i = 1;
  if (x < y * d) {
    i = 2;
  } else if (y < x * d) {
    i = 0;
  }
  if (n.real() < 0) {
    i = 4 - i;
  }
  return n.imag() >= 0 ? i : ((8 - i) & 7);
}
}  // namespace

void Scene::Look(const std::uint8_t* rgb, int spacing, Vec expected) {
  std::vector<Strip> vertical;
  std::vector<float> lower;
  Survey(rgb, camera, spacing, &vertical, &lower);
  float scale = camera.focal_y;
  Vec phase{};
  float sum = 0;
  for (const auto& s : vertical) {
    if (s.first > camera.cy || s.last < camera.cy) {
      continue;
    }
    phase += std::polar(s.evidence, kTau * s.height_phase);
    sum += s.evidence;
  }
  float concentration = std::abs(phase) / (sum + 24);
  float eye = std::arg(phase) / kTau;
  samples.clear();
  for (auto s : vertical) {
    Vec ray = {1, (s.column - camera.cx) / camera.focal_x};
    float up = (camera.cy - s.first) * s.range / scale;
    float down = (s.last - camera.cy) * s.range / scale;
    float err = std::remainder(s.height_phase - eye, 1.f);
    float w =
        s.evidence / (s.evidence + 18) / (1 + 70 * concentration * err * err);
    if (w < .115f) {
      continue;
    }
    samples.push_back({s, ray, s.range * ray, w, 0, -1, up > -10 && down > -8});
  }
  heading = Compass(expected);
  for (auto& s : samples) {
    s.ray *= heading;
    s.point *= heading;
  }
  FindFaces();
  for (int i = 0; i < kRays; ++i) {
    int col = (i + .5f) * camera.width / (spacing * kRays);
    rays[i] = {lower[std::min(col, static_cast<int>(lower.size() - 1))], -1,
               -1};
  }
  Join();
}

Vec Scene::Compass(Vec expected) {
  Ballot ballot;
  int gap = camera.width / 22;
  Neighbors(samples, 3 * gap, [&](const Sample& a, const Sample& b, int, int) {
    if (b.measurement.column - a.measurement.column >= gap &&
        a.measurement.last >= camera.cy && b.measurement.last >= camera.cy &&
        a.at_eye && b.at_eye && a.weight * b.weight > .059f) {
      // A monster or a projectile can look like a wall, always
      // square to the camera, even if we're looking at the room
      // obliquely. Don't let it turn the compass.
      if (a.measurement.near > b.measurement.far ||
          b.measurement.near > a.measurement.far) {
        ballot.Support(a, b);
      }
    }
  });
  return ballot.Read(expected, &confidence);
}

void Scene::FindFaces() {
  std::vector<std::array<LineFit, 8>> lines(samples.size());
  int gap = camera.width / 144;
  Neighbors(samples, 10 * gap,
            [&](const Sample& a, const Sample& b, int i, int j) {
              if (b.measurement.column - a.measurement.column < gap) {
                return;
              }
              Vec delta = b.point - a.point;
              if (std::norm(delta) > 104 * 104) {
                return;
              }
              int axis = (Octant(delta) + 6) & 7;
              Vec n = Face(axis);
              float x = Dot(a.ray, n);
              float y = Dot(b.ray, n);
              if (x < .13f || y < .13f) {
                return;
              }
              float da = x * a.measurement.range;
              float db = y * b.measurement.range;
              float wa = x * (a.measurement.far - a.measurement.near);
              float wb = y * (b.measurement.far - b.measurement.near);
              if (std::abs(da - db) > .5f * (wa + wb) + .17f) {
                return;
              }
              float vote = std::min(1.f, std::abs(Dot(delta, Across(n))) / 20);
              lines[i][axis].Add(vote * b.weight, 1 / (.2f + wb), db);
              lines[j][axis].Add(vote * a.weight, 1 / (.2f + wa), da);
            });
  for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
    float best = .65f;
    auto& s = samples[i];
    for (int k = 0; k < 8; ++k) {
      auto f = lines[i][k];
      if (f.votes <= best) {
        continue;
      }
      best = f.votes;
      s.normal = k;
      float x = Dot(s.ray, Face(k));
      s.perpendicular = std::clamp(f.distance / f.total, x * s.measurement.near,
                                   x * s.measurement.far);
      s.point = s.ray * (s.perpendicular / x);
    }
  }
}

void Scene::Join() {
  std::vector<int> end;
  end.reserve(samples.size());
  for (auto& s : samples) {
    end.push_back(s.measurement.column);
  }
  Neighbors(
      samples, camera.width / 9,
      [&](const Sample& a, const Sample& b, int i, int) {
        if (a.normal < 0 || b.normal != a.normal || !a.at_eye || !b.at_eye) {
          return;
        }
        // If two bars are too close for us to fit through, mark the gap
        // as blocked even where we can see the wall in the room beyond.
        if (std::norm(a.point - b.point) < kClearanceSq &&
            std::abs(a.perpendicular - b.perpendicular) < 2.1f) {
          end[i] = b.measurement.column;
        }
      });
  for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
    auto& s = samples[i];
    if (!s.at_eye || s.normal < 0) {
      continue;
    }
    int start = s.measurement.column * kRays / camera.width;
    int last = end[i] * kRays / camera.width;
    for (int k = start; k <= last; ++k) {
      float x = (k + .5f) * camera.width / kRays - .5f;
      float approach = Dot(heading * Vec(1, (x - camera.cx) / camera.focal_x),
                           Face(s.normal));
      if (approach <= .05f) {
        continue;
      }
      float d = s.perpendicular / approach;
      Ray& ray = rays[k];
      if (ray.wall < 0 || d < ray.range) {
        ray = {std::max(0.f, d - 2), d, s.normal};
      }
    }
  }
}
}  // namespace vizdoom::vision
