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

#include "envpool/vizdoom/vision/walls.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace vizdoom::vision {
namespace {

// Trace a vertical wall through a column of the image. If the color
// changes at row y, we crossed a texel boundary between y-1 and y.
// For two changes n texels apart, this confines the depth in focal units
// to the interval (n/(dy+1), n/(dy-1)). Intersect those intervals.
struct Point {
  int y, n;
};
struct Slope {
  int rise, run;
  bool operator<(Slope b) const { return rise * b.run < b.rise * run; }
  float Value() const { return static_cast<float>(rise) / run; }
};
int Turn(Point a, Point b, Point c) {
  return (b.y - a.y) * (c.n - a.n) - (b.n - a.n) * (c.y - a.y);
}

// Only vertices on the two convex hulls can tighten either bound.
template <bool lower>
struct Chain {
  std::vector<Point> points;
  void Add(Point b) {
    while (points.size() >= 2) {
      int k = Turn(points[points.size() - 2], points.back(), b);
      if (lower ? k > 0 : k < 0) {
        break;
      }
      points.pop_back();
    }
    points.push_back(b);
  }
};

class Trace {
 public:
  void Begin(int y) {
    lower_.points.clear();
    upper_.points.clear();
    Add({y, 0});
    min_ = {1, 192};
    max_ = {4, 5};
  }

  bool Follow(int y, bool first) {
    Point from = lower_.points.back();
    Point next = {y, 1};
    if (!first) {
      float steps = (y - from.y) * .5f * (min_.Value() + max_.Value());
      next.n = from.n + std::max(1, static_cast<int>(std::round(steps)));
    }
    auto lo = min_;
    auto hi = max_;
    if (!Fits(next, &lo, &hi)) {
      if (first) {
        return false;
      }
      // The previous edges may not reveal how many texels lost
      // contrast. Try a neighbor before splitting the surface.
      int start = next.n;
      ++next.n;
      if (!Fits(next, &lo, &hi)) {
        next.n = start - 1;
        if (next.n <= from.n || !Fits(next, &lo, &hi)) {
          return false;
        }
      }
    }
    min_ = lo;
    max_ = hi;
    Add(next);
    return true;
  }

  Strip Measure(int x, Camera camera, int count) const {
    float near = min_.Value();
    float far = max_.Value();
    float z = (near + far) * .5f;
    auto phase = [cy = camera.cy, z](Point p) {
      return p.n - (p.y - cy - .5f) * z;
    };
    float base = phase(lower_.points.front());
    float bottom = base;
    float top = base;
    for (auto p : lower_.points) {
      bottom = std::min(bottom, phase(p));
    }
    for (auto p : upper_.points) {
      top = std::max(top, phase(p));
    }
    float offset = (bottom + top) * .5f;
    return {x,
            lower_.points.front().y,
            lower_.points.back().y,
            z * camera.focal_y,
            near * camera.focal_y,
            far * camera.focal_y,
            offset - std::floor(offset),
            -(count - 3) * std::log(z)};
  }

 private:
  bool Fits(Point next, Slope* lo, Slope* hi) const {
    *lo = min_;
    *hi = max_;
    for (auto a : lower_.points) {
      Slope s = {next.n - a.n, next.y - a.y + 1};
      if (*lo < s) {
        *lo = s;
      }
    }
    if (!(*lo < *hi)) {
      return false;
    }
    for (auto a : upper_.points) {
      Slope s = {next.n - a.n, next.y - a.y - 1};
      if (s < *hi) {
        *hi = s;
      }
    }
    return *lo < *hi;
  }
  void Add(Point p) {
    lower_.Add(p);
    upper_.Add(p);
  }
  Chain<true> lower_;
  Chain<false> upper_;
  Slope min_, max_;
};

}  // namespace

void Survey(const std::uint8_t* rgb, Camera camera, int spacing,
            std::vector<Strip>* strips, std::vector<float>* lower) {
  int w = camera.width;
  int h = camera.height;
  int rows = camera.scene_rows;
  if (w <= 0 || w > 4096 || h <= 0 || h > 4096 || rows < 1 || rows > h ||
      spacing < 1 || spacing > w) {
    throw std::invalid_argument("Expected CHW RGB");
  }
  int plane = w * h;
  Trace scan;
  // Separate the columns in small groups so neighboring rays share cache lines.
  int count = (w + spacing / 2) / spacing;
  std::vector<int> columns(8 * rows);
  strips->clear();
  lower->clear();
  for (int group = 0; group < count; group += 8) {
    int n = std::min(count - group, 8);
    std::array<int, 8> ends = {{}};
    for (int y = 1; y < rows; ++y) {
      for (int k = 0; k < n; ++k) {
        int x = (group + k) * spacing + spacing / 2;
        int i = y * w + std::min(w - 1, x);
        bool edge =
            (static_cast<int>(rgb[i] != rgb[i - w]) |
             static_cast<int>(rgb[i + plane] != rgb[i + plane - w]) |
             static_cast<int>(rgb[i + 2 * plane] != rgb[i + 2 * plane - w])) !=
            0;
        if (edge) {
          columns[k * rows + ends[k]++] = y;
        }
      }
    }
    for (int k = 0; k < n; ++k) {
      int x = std::min(w - 1, (group + k) * spacing + spacing / 2);
      const int* edge = &columns[k * rows];
      // A solid wall spanning this band can change color at most once
      // per texel. Use the closest edges, allowing a pixel for rounding.
      float empty = 0;
      int span = rows / 14;
      int lo = static_cast<int>(camera.cy) - span / 2;
      const int* a = std::lower_bound(edge, edge + ends[k], lo);
      int changes = std::lower_bound(a, edge + ends[k], lo + span) - a;
      for (int delta = 1; delta < changes; delta *= 4) {
        int closest = span;
        for (int j = delta; j < changes; ++j) {
          closest = std::min(closest, a[j] - a[j - delta]);
        }
        empty = std::max(empty, delta * camera.focal_y / (closest + 1));
      }
      lower->push_back(empty);
      for (int start = 0; start + 4 < ends[k];) {
        if (edge[start + 1] - edge[start] < 2) {
          ++start;
          continue;
        }
        scan.Begin(edge[start]);
        int i = start + 1;
        while (i < ends[k] && scan.Follow(edge[i], i == start + 1)) {
          ++i;
        }
        if (i - start >= 5) {
          Strip s = scan.Measure(x, camera, i - start);
          if (s.evidence > 6) {
            strips->push_back(s);
            start = i - 2;
            continue;
          }
        }
        ++start;
      }
    }
  }
}
}  // namespace vizdoom::vision
