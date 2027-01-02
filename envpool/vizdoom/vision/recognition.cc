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

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "envpool/vizdoom/vision/bindings.h"

namespace vizdoom::vision {
namespace {
using Ink = uint8_t;
// One bit per light level at which this pixel matches our photograph.
void Tally(std::array<int, 32>& bins, uint32_t lights) {
  if (lights == 0u) {
    return;
  }
  for (int i = 0; i < 32; ++i) {
    bins[i] += (lights >> i) & 1;
  }
}

constexpr int kBits = 20;
constexpr int kBuckets = 1 << kBits;
uint32_t Bucket(uint64_t v) {
  return (v * 0x9e3779b97f4a7c15ULL) >> (64 - kBits);
}
constexpr int kLength = 6;
// A key is six consecutive runs of colour, starting and ending
// part-way through a run. Their five boundaries give a scale.
struct Word {
  uint64_t key;
  uint16_t photo;
  uint8_t x, y;
  std::array<uint8_t, 4> offsets;
};
struct Run {
  Ink ink;
  int y;
};
template <class F>
int Runs(Run* dst, int n, F colour) {
  int k = 0;
  int last = -1;
  for (int y = 0; y < n; y++) {
    const Ink i = colour(y);
    if (i != last) {
      dst[k++] = Run{i, y};
      last = i;
    }
  }
  return k;
}
template <class F>
void Groups(const Run* r, int n, F process) {
  uint64_t v = 0;
  int valid = 0;
  for (int end = 0; end < n; end++) {
    v = (v >> 8) | (static_cast<uint64_t>(r[end].ink) << (8 * (kLength - 1)));
    valid = r[end].ink == 255 ? 0 : valid + 1;
    if (valid >= kLength) {
      process(v, end + 2 - kLength);
    }
  }
}
struct Match {
  int16_t photo, u, v;
  uint8_t x, y;
  int16_t v_end, y_end;
  float small, big;
};
// The fast pass discards common strings of colours and indexes the
// others by hash. Verification then asks whether a single light level
// explains the whole sprite, including pixels not used for the lookup.
struct Library {
  std::vector<Word> words;
  std::vector<int> first;
  std::vector<float> inverse;
  std::vector<uint64_t> filter;
  Library(int count, const int16_t* shapes, const Ink* pictures, int lights,
          const Ink* shades)
      : first(kBuckets + 1), inverse(512), filter(kBuckets / 64) {
    for (int i = 1; i < 512; ++i) {
      inverse[i] = 1.f / i;
    }
    std::vector<Word> list;
    int offset = 0;
    std::array<Run, 512> r;
    for (int k = 0; k < count; k++) {
      int h = shapes[2 * k];
      int w = shapes[2 * k + 1];
      for (int l = 0; l < lights; l++) {
        const Ink* row = shades + l * 256;
        for (int x = 0; x < w; x++) {
          int n = Runs(r.data(), h, [&](int y) {
            return row[pictures[offset + y * w + x]];
          });
          Groups(r.data(), n, [&](uint64_t v, int j) {
            // Ignore short repeated patterns. Grey brickwork is full of these.
            std::array<int, kLength> ink;
            int distinct = 0;
            for (int l = 0; l < kLength; l++) {
              ink[l] = (v >> (8 * l)) & 255;
              int i = 0;
              while (i < l && ink[i] != ink[l]) {
                i++;
              }
              distinct += i == l;
            }
            if (distinct < 5) {
              return;
            }
            Word s{v,
                   static_cast<uint16_t>(k),
                   static_cast<uint8_t>(x),
                   static_cast<uint8_t>(r[j].y),
                   {}};
            for (int t = 0; t < 4; t++) {
              s.offsets[t] = r[j + 1 + t].y - r[j].y;
            }
            list.push_back(s);
          });
        }
      }
      offset += w * h;
    }
    std::sort(list.begin(), list.end(), [](const Word& a, const Word& b) {
      return a.key == b.key ? memcmp(&a, &b, sizeof(Word)) < 0 : a.key < b.key;
    });
    list.erase(std::unique(list.begin(), list.end(),
                           [](auto a, auto b) {
                             return !memcmp(&a, &b, sizeof(Word));
                           }),
               list.end());
    int kept = 0;
    for (int i = 0; i < static_cast<int>(list.size());) {
      int start = i++;
      while (i < static_cast<int>(list.size()) &&
             list[start].key == list[i].key) {
        ++i;
      }
      if (i - start > 24) {
        continue;
      }
      for (int j = start; j < i; ++j) {
        first[Bucket(list[j].key) + 1]++;
        list[kept++] = list[j];
      }
    }
    for (int i = 0; i < kBuckets; i++) {
      first[i + 1] += first[i];
    }
    words.resize(kept);
    auto at = first;
    for (int i = 0; i < kept; i++) {
      int b = Bucket(list[i].key);
      words[at[b]++] = list[i];
      filter[b / 64] |= 1ull << (b % 64);
    }
  }
  void Collect(int W, int H, const Ink* image, std::vector<Match>& dest,
               int stride) const {
    std::array<Run, 302> r;
    for (int u = stride / 2; u < W; u += stride) {
      const Ink* column = image + u * H;
      int n = Runs(r.data(), H, [&](int y) { return column[y]; });
      Groups(r.data(), n, [&](uint64_t ink, int j) {
        const int b = Bucket(ink);
        if (!(filter[b / 64] & (1ull << (b % 64)))) {
          return;
        }
        for (int k = first[b]; k != first[b + 1]; k++) {
          auto ref = words[k];
          if (ref.key != ink) {
            continue;
          }
          std::array<int, 5> ys = {0, ref.offsets[0], ref.offsets[1],
                                   ref.offsets[2], ref.offsets[3]};
          float lo = .15f;
          float hi = 40;
          for (int a = 1; a < 5; a++) {
            for (int c = 0; c < a; c++) {
              float f = inverse[ys[a] - ys[c]];
              int length = r[j + a].y - r[j + c].y;
              lo = std::max(lo, (length - 1) * f);
              hi = std::min(hi, (length + 1) * f);
            }
          }
          if (lo + .00001f < hi) {
            dest.push_back({static_cast<int16_t>(ref.photo),
                            static_cast<int16_t>(u),
                            static_cast<int16_t>(r[j].y), ref.x, ref.y,
                            static_cast<int16_t>(r[j + 4].y),
                            static_cast<int16_t>(ys[4] + ref.y), lo, hi});
          }
        }
      });
    }
  }
};

struct Pose {
  int id;
  float size, u, v;
};
struct Bounds {
  int h, w;
};
// Regress picture scale and centre from pairs of corresponding points.
// Each correspondence gives one horizontal and two vertical constraints.
struct Fit {
  float mm = 0, mp = 0, mx = 0, my = 0, x = 0, y = 0, n = 0, ss = 0, s = 0;
  int left = 1000, right = -1, top = 1000, bottom = -1;
  void Add(const Match& m, Bounds b, float aspect, float wt, bool flip) {
    float a = (m.x + .5f - .5f * b.w) * (flip ? -aspect : aspect);
    float j = m.y - .5f * b.h;
    float k = m.y_end - .5f * b.h;
    float p = m.v - .5f;
    float q = m.v_end - .5f;
    mx += wt * a;
    my += wt * (j + k);
    x += wt * m.u;
    y += wt * (p + q);
    mm += wt * (a * a + j * j + k * k);
    mp += wt * (a * m.u + j * p + k * q);
    n += wt;
    ss += wt;
    s += wt * .5f * (m.small + m.big);
    if (wt > .15f) {
      left = std::min<int>(left, m.x);
      right = std::max<int>(right, m.x);
      top = std::min<int>(top, m.y);
      bottom = std::max<int>(bottom, m.y_end);
    }
  }
  Pose Point(int id) {
    const float penalty = 2;
    float inv = 1 / n;
    float d = mm + ss * penalty - inv * (mx * mx + .5f * my * my);
    float scale = (mp + s * penalty - inv * (mx * x + .5f * my * y)) / d;
    return {id, scale, (x - scale * mx) * inv, .5f * (y - scale * my) * inv};
  }
};
float Weight(const Match& m, Bounds b, float aspect, bool flip, Pose p,
             float sigma) {
  float xx = (m.x + .5f - .5f * b.w) * (flip ? -aspect : aspect);
  float u = (p.u + p.size * xx - m.u) / std::max(1.f, p.size * .56f);
  float v = p.v + p.size * (m.y - .5f * b.h);
  float w = v + p.size * (m.y_end - m.y);
  float err = .5f * (std::abs(v - m.v + .5f) + std::abs(w - m.v_end + .5f)) +
              std::abs(u);
  return err >= 3 * sigma ? 0 : sigma * sigma / (sigma * sigma + err * err);
}
struct MatchList {
  int model, x, y, first, last, len, left, right, next;
};
constexpr uint32_t kSlots = 1 << 15;
unsigned Slot(int id, int x, int y) {
  return (static_cast<uint32_t>(id) * 17 + static_cast<uint32_t>(x) * 251 +
          static_cast<uint32_t>(y) * 1543) %
         kSlots;
}
struct Candidate {
  Pose pose;
  float score;
  bool flip;
};
struct Voter {
  std::vector<int> next;
  std::vector<int> head;
  std::vector<MatchList> bins;
  Voter() : head(kSlots, -1) {}
  template <bool create>
  int At(int id, int x, int y) {
    int& first = head[Slot(id, x, y)];
    for (int k = first; k != -1; k = bins[k].next) {
      if (bins[k].model == id && bins[k].x == x && bins[k].y == y) {
        return k;
      }
    }
    if (!create) {
      return -1;
    }
    bins.push_back({id, x, y, -1, -1, 0, 1000, -1, first});
    return first = static_cast<int>(bins.size()) - 1;
  }
  void Measure(const std::vector<Match>& m, const std::vector<Bounds>& sizes,
               float aspect, std::vector<Candidate>& found, bool flip) {
    // Bin approximate centres. Then fit a tighter pose to the supporting words.
    for (auto b : bins) {
      head[Slot(b.model, b.x, b.y)] = -1;
    }
    bins.clear();
    next.resize(m.size());
    float across = flip ? -aspect : aspect;
    for (int i = 0; i < static_cast<int>(m.size()); i++) {
      const auto& z = m[i];
      auto b = sizes[z.photo];
      float s = .5f * (z.big + z.small);
      int x = static_cast<int>(
          std::floor((z.u - (z.x + .5f - .5f * b.w) * across * s) / 6));
      int y = static_cast<int>(std::floor(
          .5f * (z.v + z.v_end - 1 - (z.y + z.y_end - b.h) * s) / 6));
      MatchList& bin = bins[At<true>(z.photo, x, y)];
      next[i] = bin.first;
      bin.first = i;
      bin.len++;
      bin.left = std::min<int>(bin.left, z.x);
      bin.right = std::max<int>(bin.right, z.x);
    }
    for (int i = 0; i < static_cast<int>(bins.size()); i++) {
      MatchList& bin = bins[i];
      if (bin.len < 3 || bin.left == bin.right) {
        continue;
      }
      std::array<int, 9> near;
      int n = 0;
      bool best = true;
      for (int x = bin.x - 1; x <= bin.x + 1; x++) {
        for (int y = bin.y - 1; y <= bin.y + 1; y++) {
          int j = At<false>(bin.model, x, y);
          if (j < 0) {
            continue;
          }
          if (bins[j].len > bin.len || (bins[j].len == bin.len && j < i)) {
            best = false;
          }
          near[n++] = j;
        }
      }
      if (!best) {
        continue;
      }
      Fit f;
      Bounds wh = sizes[bin.model];
      for (int j = bin.first; j != -1; j = next[j]) {
        f.Add(m[j], wh, aspect, 1, flip);
      }
      for (int pass = 0; pass < 3; pass++) {
        auto p = f.Point(bin.model);
        f = Fit();
        uint64_t hitx = 0;
        uint64_t hity = 0;
        for (int a = 0; a < n; a++) {
          for (int j = bins[near[a]].first; j != -1; j = next[j]) {
            float w =
                Weight(m[j], wh, aspect, flip, p, pass == 0 ? 2.1f : .92f);
            if (w > 0) {
              f.Add(m[j], wh, aspect, w, flip);
            }
            if (w >= .35f) {
              hitx |= 1ULL << (m[j].x % 64);
              hity |= 1ULL << (m[j].y % 64);
            }
          }
        }
        if (f.n < 2) {
          break;
        }
        if (pass == 2) {
          int width = std::bitset<64>(hitx).count();
          int height = std::bitset<64>(hity).count();
          float score = std::sqrt(static_cast<float>(width * height));
          if (width >= 2 && height >= 2 && f.right - f.left >= 2) {
            found.push_back({f.Point(bin.model), score, flip});
          }
        }
      }
    }
  }
};
struct Verify {
  struct Patch {
    std::vector<std::array<Ink, 3>> dots;
    int h, w;
  };
  std::vector<Patch> patterns;
  std::vector<std::vector<std::array<Ink, 3>>> telltales;
  std::vector<Bounds> shapes;
  std::array<uint32_t, 65536> light{};
  Verify(int count, const int16_t* sizes, const Ink* pix, int lamps,
         const Ink* colors) {
    for (int s = 0; s < lamps; s++) {
      for (int x = 0; x < 256; x++) {
        light[x * 256 + colors[s * 256 + x]] |= 1u << s;
      }
    }
    for (int i = 0; i < count; i++) {
      Patch art{{}, sizes[2 * i], sizes[2 * i + 1]};
      for (int y = 0; y < art.h; y++) {
        for (int x = 0; x < art.w; x++) {
          Ink col = *pix++;
          if (col != 255) {
            art.dots.push_back({static_cast<Ink>(x), static_cast<Ink>(y), col});
          }
        }
      }
      if (art.dots.size() > 125) {
        std::vector<std::array<Ink, 3>> samples;
        samples.reserve(125);
        for (int x = 0; x < 125; x++) {
          samples.push_back(art.dots[x * art.dots.size() / 125]);
        }
        art.dots = std::move(samples);
      }
      shapes.push_back({art.h, art.w});
      patterns.push_back(std::move(art));
    }
  }
  float Agreement(Candidate c, const Ink* image, int w, int h,
                  float aspect) const {
    std::array<int, 32> vote{};
    const auto& patch = patterns[c.pose.id];
    float sy = c.pose.size;
    float sx = (c.flip ? -aspect : aspect) * sy;
    float left = c.pose.u - sx * .5f * (patch.w - 1);
    float top = c.pose.v - sy * .5f * (patch.h - 1);
    int samples = 0;
    for (auto key : patch.dots) {
      float fx = left + key[0] * sx;
      float fy = top + key[1] * sy;
      int u = static_cast<int>(std::round(fx));
      int v = static_cast<int>(std::round(fy));
      if (static_cast<unsigned>(u) >= static_cast<unsigned>(w) ||
          static_cast<unsigned>(v) >= static_cast<unsigned>(h)) {
        continue;
      }
      if (std::abs(fx - u) > .52f * std::abs(sx) ||
          std::abs(fy - v) > .52f * sy) {
        continue;
      }
      samples++;
      uint32_t mask = light[key[2] * 256 + image[u * h + v]];
      Tally(vote, mask);
    }
    return static_cast<float>(*std::max_element(vote.begin(), vote.end())) /
           (samples + 6);
  }
};

// A point on a vertical surface, in camera coordinates.
// The photographed texture's centre is (X,Y,Z); Z increases downward.
// Moving one texel to the right adds (a,b,0).
constexpr float kFx = 240, kFy = 288, kCx = 320, kCy = 150, kTau = 6.283185307f;
struct Face {
  float a, b, x, y, z;
};
struct Moments {
  float xx = 0, xy = 0, yy = 0, xv = 0, yv = 0;
  std::array<float, 2> x{};
  std::array<float, 2> y{};
  std::array<float, 2> v{};
  std::array<float, 2> n{};
  float range = 0, depth = 0;
  void ComparePixel(int i, float L, float R, float val, float weight) {
    x[i] += weight * L;
    y[i] += weight * R;
    v[i] += weight * val;
    n[i] += weight;
    xx += weight * L * L;
    xy += weight * L * R;
    yy += weight * R * R;
    xv += weight * L * val;
    yv += weight * R * val;
  }
  bool Solve(Face& p, float freedom) {
    for (int i = 0; i < 2; i++) {
      if (n[i] < 1e-5f) {
        return false;
      }
      xx -= x[i] * x[i] / n[i];
      xy -= x[i] * y[i] / n[i];
      yy -= y[i] * y[i] / n[i];
      xv -= x[i] * v[i] / n[i];
      yv -= y[i] * v[i] / n[i];
    }
    // Near the horizon, the spacing of changes down a column
    // is a useful independent constraint on the distance.
    xx += range * .0005f;
    xv += depth * .0005f;
    yy += freedom;
    float d = xx * yy - xy * xy;
    if (d < 1.e-9f) {
      return false;
    }
    float angle = std::clamp((xx * yv - xy * xv) / d, -.28f, .28f);
    float coord_x = (xv - xy * angle) / xx;
    float s = std::sin(angle);
    float c = std::cos(angle);
    p = {c * p.a - s * p.b, s * p.a + c * p.b, coord_x,
         (coord_x * x[0] + angle * y[0] - v[0]) / n[0],
         (coord_x * x[1] + angle * y[1] - v[1]) / n[1]};
    return true;
  }
};
float Agreement(const Verify& v, int id, Face p, const Ink* image, int w, int h,
                bool verify = false) {
  std::array<std::array<int, 32>, 5> hits{};
  int total = 0;
  const auto& art = v.patterns[id];
  for (auto pt : verify ? v.telltales[id] : art.dots) {
    float local_x = pt[0] + .5f - .5f * art.w;
    float local_y = pt[1] + .5f - .5f * art.h;
    float x = p.x + local_x * p.a;
    if (x <= 0) {
      continue;
    }
    int u = static_cast<int>(std::round(kCx + kFx * (p.y + p.b * local_x) / x));
    int y = static_cast<int>(std::round(kCy + kFy * (p.z + local_y) / x));
    if (static_cast<unsigned>(u) >= static_cast<unsigned>(w) ||
        static_cast<unsigned>(y) >= static_cast<unsigned>(h)) {
      continue;
    }
    // Was this texel wide enough to land on that pixel?
    float k = (u - kCx) / kFx;
    float dx = (k * x - p.y - p.b * local_x) / std::max(.01f, p.b - k * p.a);
    float dy = (y - kCy) / kFy * (x + p.a * dx) - p.z - local_y;
    if (std::abs(dx) > .56f || std::abs(dy) > .56f) {
      continue;
    }
    uint32_t light = v.light[(static_cast<int>(pt[2]) << 8) + image[u * h + y]];
    auto& tally = hits[pt[0] * 4 / art.w];
    total++;
    Tally(tally, light);
  }
  int best = 0;
  for (auto& q : hits) {
    best += *std::max_element(q.begin(), q.end());
  }
  return best / static_cast<float>(total + 6);
}
void Update(Face p, Bounds wh, const Match& m, Moments& f, float sigma,
            uint64_t& cols, uint64_t& rows) {
  float u = m.x + .5f - .5f * wh.w;
  float a = p.a;
  float b = p.b;
  float x = (m.u - kCx) / kFx;
  float v = (m.v - .5f - kCy) / kFy;
  float r = m.y - .5f * wh.h;
  float last = (m.v_end - .5f - kCy) / kFy;
  float t = m.y_end - .5f * wh.h;
  float depth = p.x + u * a;
  float across = b - a * x;
  float wt = 1;
  if (sigma > 0) {
    float ex = depth * x - (p.y + b * u);
    float du = std::clamp(ex / std::max(.1f, across), -.5f, .5f);
    depth += a * du;
    float err = std::abs(ex) / std::max(.8f, across) +
                .5f * (std::abs(v * depth - p.z - r) +
                       std::abs(last * depth - p.z - t));
    if (depth < 6 || err > 2.8f * sigma) {
      return;
    }
    wt = sigma * sigma / (sigma * sigma + err * err);
    if (wt > .3f) {
      cols |= 1ull << (m.x % 64);
      rows |= 1ull << (m.y % 64);
    }
  }
  f.ComparePixel(0, x, (-b * x - a) * u, across * u, wt);
  f.ComparePixel(1, v, -b * v * u, r - a * v * u, wt);
  f.ComparePixel(1, last, -b * last * u, t - a * last * u, wt);
  f.range += wt;
  f.depth += wt * (2 * kFy / (m.small + m.big) - a * u);
}
struct WallVoter : Voter {
  struct Solution {
    Face pose;
    int id;
    float score;
  };
  void Surfaces(const std::vector<Match>& matches,
                const std::vector<Bounds>& sizes, float yaw,
                std::vector<Solution>& found) {
    for (auto b : bins) {
      head[Slot(b.model, b.x, b.y)] = -1;
    }
    bins.clear();
    std::array<Face, 8> axes;
    for (int j = 0; j < 8; j++) {
      float ang = kTau * j / 8 - yaw;
      axes[j].a = -std::sin(ang);
      axes[j].b = std::cos(ang);
    }
    next.resize(matches.size() * 8);
    for (int i = 0; i < static_cast<int>(matches.size()); i++) {
      auto m = matches[i];
      auto b = sizes[m.photo];
      float z = 2 * kFy / (m.small + m.big);
      float ray = (m.u - kCx) / kFx;
      float u = m.x + .5f - .5f * b.w;
      float coord_z = z * ((.5f * (m.v + m.v_end - 1) - kCy) / kFy) -
                      .5f * (m.y + m.y_end - b.h);
      for (int j = 0; j < 8; j++) {
        Face p = axes[j];
        if (p.b - p.a * ray < .16f) {
          continue;
        }
        float coord_x = z - u * p.a;
        if (coord_x < 6) {
          continue;
        }
        int x = static_cast<int>(
            std::floor(kFx * (ray * z - p.b * u) / (coord_x * 9)));
        int y = static_cast<int>(std::floor(kFy * coord_z / (coord_x * 9)));
        auto& bin = bins[At<true>(8 * m.photo + j, x, y)];
        next[8 * i + j] = bin.first;
        bin.first = i;
        bin.len++;
        bin.left = std::min<int>(bin.left, m.x);
        bin.right = std::max<int>(bin.right, m.x);
      }
    }
    for (int i = 0; i < static_cast<int>(bins.size()); i++) {
      auto bin = bins[i];
      if (bin.len < 3 || bin.right - bin.left < 2) {
        continue;
      }
      std::array<int, 9> near;
      int n = 0;
      bool lead = true;
      for (int x = bin.x - 1; x <= bin.x + 1 && lead; x++) {
        for (int y = bin.y - 1; y <= bin.y + 1; y++) {
          int a = At<false>(bin.model, x, y);
          if (a < 0) {
            continue;
          }
          if (bins[a].len > bin.len || (bins[a].len == bin.len && a < i)) {
            lead = false;
            break;
          }
          near[n++] = a;
        }
      }
      if (!lead) {
        continue;
      }
      int axis = bin.model % 8;
      int id = bin.model / 8;
      auto wh = sizes[id];
      Face p = axes[axis];
      p.x = p.y = p.z = 0;
      for (int pass = 0; pass < 4; pass++) {
        uint64_t cx = 0;
        uint64_t cy = 0;
        Moments f;
        for (int m = 0; m < n; m++) {
          int a = near[m];
          if (pass == 0 && a != i) {
            continue;
          }
          for (int j = bins[a].first; j != -1; j = next[8 * j + axis]) {
            constexpr std::array<float, 4> weight{0, 2.8f, .8f, .8f};
            Update(p, wh, matches[j], f, weight[pass], cx, cy);
          }
        }
        if (!f.Solve(p, pass <= 1 ? 153.f : 13.f)) {
          break;
        }
        if (pass == 3) {
          int width = std::bitset<64>(cx).count();
          int height = std::bitset<64>(cy).count();
          if (width >= 2 && height >= 2) {
            found.push_back(
                {p, id, std::sqrt(static_cast<float>(width * height))});
          }
        }
      }
    }
  }
};

struct Reference {
  Library words;
  Verify patches;
  Reference(int n, const int16_t* shape, const Ink* samples, const Ink* shades)
      : words(n, shape, samples, 32, shades),
        patches(n, shape, samples, 32, shades) {}
  static std::unique_ptr<Reference> Make(const Array<int16_t>& shapes,
                                         const Array<Ink>& images,
                                         const Array<Ink>& shades,
                                         const Array<Ink>& details) {
    Check(shapes, {-1, 2});
    if (shapes.shape(0) > 512) {
      throw py::value_error("Too many reference photos");
    }
    int count = shapes.shape(0);
    auto sizes = shapes.unchecked<2>();
    int total = 0;
    for (int j = 0; j < count; ++j) {
      for (int i = 0; i < 2; ++i) {
        if (sizes(j, i) < 1 || sizes(j, i) > 256) {
          throw py::value_error("Photo doesn't fit in index");
        }
      }
      total += sizes(j, 0) * sizes(j, 1);
    }
    if (total > 2000000) {
      throw py::value_error("Photo album too large");
    }
    Check(images, {total});
    Check(shades, {32, 256});
    Check(details, {-1, 256, 3});
    auto book = std::make_unique<Reference>(count, shapes.data(), images.data(),
                                            shades.data());
    if (details.shape(0) != 0) {
      Check(details, {count, 256, 3});
      auto xy = details.unchecked<3>();
      for (int i = 0; i < count; ++i) {
        auto& points = book->patches.telltales.emplace_back();
        for (int k = 0; k < 256; ++k) {
          if (xy(i, k, 0) >= sizes(i, 1) || xy(i, k, 1) >= sizes(i, 0)) {
            throw py::value_error("Sample outside photograph");
          }
          points.push_back({xy(i, k, 0), xy(i, k, 1), xy(i, k, 2)});
        }
      }
    }
    return book;
  }
  py::list Locate(const Array<Ink>& im) const {
    Check(im, {640, 302});
    std::vector<Match> matches;
    matches.reserve(6000);
    words.Collect(640, 302, im.data(), matches, 3);
    thread_local Voter bins;
    constexpr float aspect = 5.f / 6;
    std::vector<Candidate> found;
    for (bool flip : {false, true}) {
      bins.Measure(matches, patches.shapes, aspect, found, flip);
    }
    py::list results;
    for (auto c : found) {
      float brightness = patches.Agreement(c, im.data(), 640, 302, aspect);
      if ((brightness > .55f && c.score >= 2.f) ||
          (brightness > .16f && c.score >= 5.f)) {
        const auto& p = c.pose;
        results.append(
            py::make_tuple(p.id, p.u, p.v, p.size, c.score * brightness));
      }
    }
    return results;
  }
  py::list Panels(const Array<Ink>& im, float yaw) const {
    Check(im, {640, 302});
    if (!std::isfinite(yaw)) {
      throw py::value_error("Invalid heading");
    }
    std::vector<Match> matches;
    matches.reserve(3000);
    words.Collect(640, 302, im.data(), matches, 6);
    thread_local WallVoter bins;
    std::vector<WallVoter::Solution> found;
    bins.Surfaces(matches, patches.shapes, yaw, found);
    py::list results;
    for (const auto& item : found) {
      int i = item.id;
      auto p = item.pose;
      float quality = Agreement(patches, i, p, im.data(), 640, 302);
      if (!patches.telltales.empty() &&
          Agreement(patches, i, p, im.data(), 640, 302, true) < .22f) {
        continue;
      }
      float votes = item.score;
      if ((votes >= 4.8f && quality >= .57f) ||
          (votes >= 7.8f && quality >= .35f) ||
          (votes >= 3 && quality >= .76f)) {
        results.append(py::make_tuple(i, p.a, p.b, p.x, p.y, p.z,
                                      votes * quality, quality));
      }
    }
    return results;
  }
};
Array<Ink> Encode(const Array<Ink>& rgb, const Array<Ink>& palette) {
  Check(rgb, {3, 360, 640});
  Check(palette, {1 << 24});
  const Ink* r = rgb.data();
  const Ink* g = r + 360 * 640;
  const Ink* b = g + 360 * 640;
  Array<Ink> columns({640, 302});
  Ink* out = columns.mutable_data();
  const Ink* index = palette.data();
  for (int top = 0; top < 302; top += 16) {
    for (int x = 0; x < 640; ++x) {
      for (int y = top; y < std::min(302, top + 16); ++y) {
        int i = y * 640 + x;
        out[302 * x + y] = index[(r[i] << 16) | (g[i] << 8) | b[i]];
      }
    }
  }
  return columns;
}
}  // namespace
void BindRecognition(py::module_& m) {
  py::class_<Reference>(m, "Reference")
      .def(py::init(&Reference::Make))
      .def("panels", &Reference::Panels)
      .def("locate", &Reference::Locate);
  m.def("encode", &Encode);
}
}  // namespace vizdoom::vision
