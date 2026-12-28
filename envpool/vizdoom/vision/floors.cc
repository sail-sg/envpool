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
#include <memory>
#include <utility>
#include <vector>

#include "envpool/vizdoom/vision/bindings.h"
#include "third_party/numpy/pocketfft_hdronly.h"

// Measure the orientation and height of a textured floor in a perspective
// image.

namespace vizdoom::vision {
namespace {
using C = std::complex<float>;
constexpr float kTau = 6.283185307179586f;
constexpr int kW = 640;
constexpr int kH = 302;
constexpr int kN = 2048;
constexpr int kM = 40;
constexpr int kP = 2048;
constexpr int kQ = 1280;
constexpr int kSub = 512;
struct Spectrum {
  std::array<C, kN> cent;
  C FieldValue(float u, const std::array<float, 6>& weights) const {
    int start = static_cast<int>(std::floor(u)) - 2;
    C sum{};
    for (int j = 0; j < 6; j++) {
      sum += weights[j] * cent[(start + j) & (kN - 1)];
    }
    return sum;
  }
};
C Phasor(float a) { return {std::cos(kTau * a), std::sin(kTau * a)}; }
struct Surface {
  float forward, side;
  C response;
};
struct Line {
  float ahead, across;
  int y;
  Spectrum fft;
  alignas(64) std::array<float, kP> re;
  alignas(64) std::array<float, kP> im;
};
float Depth(int i) {
  const int centered = i - kP / 2;
  return centered * .125f;
}
struct Find {
  alignas(64) std::array<double, kN> data{};
  alignas(64) std::array<std::complex<double>, kN / 2 + 1> bins{};
  std::array<std::array<float, 6>, kSub + 1> weights;
  std::array<Line, kM> lines;
  Find() {
    for (int i = 0; i <= kSub; i++) {
      for (int a = 0; a < 6; a++) {
        double w = 1;
        double u = 2. + static_cast<double>(i) / kSub;
        for (int b = 0; b < 6; b++) {
          if (b != a) {
            w *= (u - b) / (a - b);
          }
        }
        weights[i][a] = w;
      }
    }
    for (int j = 0; j < kM; j++) {
      auto& r = lines[j];
      r.y = 208 + j * 91 / (kM - 1);
      r.across = 1.2f / (r.y - 150.5f);
      r.ahead = 240 * r.across;
      for (int i = 0; i < kP; i++) {
        auto z = Phasor(r.ahead * Depth(i));
        r.re[i] = z.real();
        r.im[i] = z.imag();
      }
    }
  }
  void Read(const uint8_t* image, bool ceiling) {
    for (auto& r : lines) {
      const auto* const row = image + (ceiling ? kH - 1 - r.y : r.y);
      int total = 0;
      for (int i = 0; i < kW - 1; i++) {
        total += static_cast<int>(row[kH * i] != row[kH * (i + 1)]);
      }
      const double mean = static_cast<double>(total) / (kW - 1);
      for (int i = 0; i < kW - 1; i++) {
        data[(i - 319) & (kN - 1)] =
            (static_cast<double>(row[kH * i] != row[kH * (i + 1)]) - mean) /
            (kW - 1);
      }
      static const pocketfft::shape_t shape{kN};
      static const pocketfft::stride_t in{sizeof(data[0])};
      static const pocketfft::stride_t out{sizeof(bins[0])};
      pocketfft::r2c(shape, in, out, 0, true, data.data(), bins.data(), 1.0, 1);
      for (int i = 0; i <= kN / 2; i++) {
        r.fft.cent[i] = std::conj(C(bins[i]));
      }
      for (int i = kN / 2 + 1; i < kN; i++) {
        r.fft.cent[i] = C(bins[kN - i]);
      }
    }
  }
  C At(const Line& r, float q) const {
    float f = r.across * q * kN;
    int tap = std::lrint((f - std::floor(f)) * kSub);
    return r.fft.FieldValue(f, weights[tap]);
  }
  C Value(float p, float q) const {
    C z{};
    for (const auto& r : lines) {
      z += At(r, q) * Phasor(p * r.ahead + q * .5f * r.across);
    }
    return z / static_cast<float>(kM);
  }
  std::vector<Surface> Propose(int best = 7) {
    std::array<float, kQ> power{};
    for (auto& r : lines) {
      float step = r.across * (kN * .09375f);
      for (int i = 10; i < kQ; i++) {
        const int k = static_cast<int>(std::round(i * step)) & (kN - 1);
        if (k >= 6 && k < kN - 6) {
          power[i] += std::norm(r.fft.cent[k]);
        }
      }
    }
    std::vector<int> local;
    for (int i = 64; i < kQ - 1; i++) {
      if (power[i] > power[i - 1] && power[i] > power[i + 1]) {
        local.push_back(i);
      }
    }
    int count = std::min<int>(best, local.size());
    std::partial_sort(local.begin(), local.begin() + count, local.end(),
                      [&](int i, int j) { return power[i] > power[j]; });
    std::vector<Surface> out;
    for (int k = 0; k < count; k++) {
      alignas(64) std::array<float, kP> vr{};
      alignas(64) std::array<float, kP> vi{};
      float q = local[k] * .09375f;
      for (auto& row : lines) {
        C z = At(row, q) * Phasor(.5f * row.across * q);
        for (int i = 0; i < kP; i++) {
          vr[i] += z.real() * row.re[i] - z.imag() * row.im[i];
          vi[i] += z.imag() * row.re[i] + z.real() * row.im[i];
        }
      }
      int winner = 0;
      float score = -1;
      for (int i = 0; i < kP; i++) {
        float s = vr[i] * vr[i] + vi[i] * vi[i];
        if (s > score) {
          score = s;
          winner = i;
        }
      }
      if (score > kM * kM * .007f * .007f) {
        out.push_back({Depth(winner), q,
                       C(vr[winner], vi[winner]) / static_cast<float>(kM)});
      }
    }
    return out;
  }
  C Adjust(float& p, float& q) {
    C mid = Value(p, q);
    for (float step : {.06f, .032f, .014f}) {
      C xp = Value(p + step, q);
      C xn = Value(p - step, q);
      C yp = Value(p, q + step);
      C yn = Value(p, q - step);
      float xx = std::norm(xp);
      float x0 = std::norm(xn);
      float yy = std::norm(yp);
      float y0 = std::norm(yn);
      float c = std::norm(mid);
      float cross = .25f * (std::norm(Value(p + step, q + step)) -
                            std::norm(Value(p + step, q - step)) -
                            std::norm(Value(p - step, q + step)) +
                            std::norm(Value(p - step, q - step)));
      float forward = (2 * c - xx - x0);
      float mixed = -cross;
      float lateral = (2 * c - yy - y0);
      float det = forward * lateral - mixed * mixed;
      float gp = .5f * (xx - x0);
      float gq = .5f * (yy - y0);
      if (det > 0 && forward > 0 && lateral > 0) {
        p += step * std::clamp((lateral * gp - mixed * gq) / det, -1.f, 1.f);
        q += step * std::clamp((forward * gq - mixed * gp) / det, -1.f, 1.f);
        mid = Value(p, q);
      } else {
        if (std::max(xx, x0) > c && std::max(xx, x0) > std::max(yy, y0)) {
          p += xx > x0 ? step : -step;
        } else if (std::max(yy, y0) > c) {
          q += yy > y0 ? step : -step;
        }
        mid = Value(p, q);
      }
    }
    return mid;
  }
};

Array<C> Planes(const Array<uint8_t>& img, bool ceiling) {
  Check(img, {kW, kH});
  thread_local auto storage = std::make_unique<Find>();
  auto& field = *storage;
  field.Read(img.data(), ceiling);
  auto flat = field.Propose();
  Array<C> surfaces({static_cast<int>(flat.size()), 3});
  auto rows = surfaces.mutable_unchecked<2>();
  int i = 0;
  for (auto g : flat) {
    C strong = field.Adjust(g.forward, g.side);
    rows(i, 0) = {g.side, g.forward};
    rows(i, 1) = field.Value(g.side, -g.forward);
    rows(i++, 2) = strong;
  }
  return surfaces;
}

struct Phases {
  std::array<int, 129> votes{};
  int bias = 0;
  float chance = 0;
  void Add(float a, float b) {
    if (a > b) {
      std::swap(a, b);
    }
    float width = b - a;
    if (width >= 1.0f || width < .002f) {
      return;
    }
    int high = static_cast<int>(std::ceil(-128 * a));
    int low = static_cast<int>(std::ceil(-128 * b));
    chance += width;
    if (high == low) {
      return;
    }
    if (high - low >= 128) {
      bias++;
      return;
    }
    high &= 127;
    low &= 127;
    votes[low]++;
    votes[high]--;
    if (low > high) {
      bias++;
    }
  }
  float Solve(float estimate, float prior) {
    int total = bias;
    std::array<float, 128> count;
    float best = -1.e8;
    for (int k = 0; k < 128; k++) {
      total += votes[k];
      count[k] = static_cast<float>(total) +
                 prior * std::cos(kTau * (k / 128.f - estimate));
      best = std::max(count[k], best);
    }
    C mean(0, 0);
    for (int k = 0; k < 128; k++) {
      float w = 1 - (best - count[k]) / std::max(1.f, (best - chance) * .06f);
      if (w > 0) {
        mean += Phasor(k / 128.f) * w;
      }
    }
    return std::arg(mean) / kTau;
  }
};
struct Positions {
  // Projection into hypothetical tile coordinates for each pixel.
  std::array<C, kH> origin;
  std::array<C, kH> stride;
  Positions(C basis, C phase, bool up) {
    C arm(0, 1);
    for (int row = 0; row < kH; row++) {
      float side = 1.2f / std::max(.5f, (up ? 150.5f - row : row - 150.5f));
      stride[row] = basis * arm * side;
      origin[row] = phase + basis * C(240, -319) * side;
    }
  }
  C At(int x, int y) const {
    return origin[y] + static_cast<float>(x) * stride[y];
  }
};
int Same(float x, float y) {
  return static_cast<int>(std::floor(x) == std::floor(y));
}
C RefinePhase(const uint8_t* img, bool up, C basis, C seed) {
  Positions raw(basis, C(), up);
  std::array<float, 2> guess = {seed.real(), seed.imag()};
  for (int dim = 0; dim < 2; dim++) {
    float fixed = guess[1 - dim];
    Phases intervals;
    auto pair = [&](C a, C b) {
      if (!dim) {
        if (Same(a.imag() + fixed, b.imag() + fixed)) {
          intervals.Add(a.real(), b.real());
        }
      } else if (Same(a.real() + fixed, b.real() + fixed)) {
        intervals.Add(a.imag(), b.imag());
      }
    };
    for (int j = 211; j < 301; j += 4) {
      int y = up ? 301 - j : j;
      for (int x = 0; x < kW - 1; x += 3) {
        int ink = img[kH * x + y];
        C a = raw.At(x, y);
        if (ink != img[kH * (x + 1) + y]) {
          pair(a, a + raw.stride[y]);
        }
        if (ink != img[kH * x + y + 1]) {
          pair(a, raw.At(x, y + 1));
        }
      }
    }
    guess[dim] = intervals.Solve(guess[dim], dim == 0 ? 0 : 1);
  }
  return {guess[0], guess[1]};
}
constexpr int kAcross = 40;
constexpr int kBands = 37;
struct Histogram {
  // Pick one representative of each of the two checkerboard halves.
  int cell, ink;
};
constexpr int Address(int x, int y) { return (x & 63) + ((y & 63) << 6); }
int Parity(int x, int y) { return ((x ^ y) >> 6) & 1; }
struct Evidence {
  std::array<std::array<Histogram, 4096>, 2> lookup;
  std::array<std::array<float, kAcross>, kBands> tiles;
  std::array<std::array<float, kAcross>, kBands> grid;
  std::array<std::array<int, kAcross>, kBands> dots;
  void Correlation(const uint8_t* img, const float* affinity, bool up, C basis,
                   C phase, int skip) {
    Positions plane(basis, phase, up);
    for (auto& r : lookup) {
      for (auto& v : r) {
        v = {-1, -1};
      }
    }
    // Sample a reference colour, preferring pixels near the middle of
    // the view of this floor. This avoids using a distant patch of sky.
    for (int j = 165; j < kH; j++) {
      int y = up ? 301 - j : j;
      for (int x = 1; x < kW; x += skip) {
        C at = plane.At(x, y);
        int u = std::floor(at.real());
        int v = std::floor(at.imag());
        lookup[Parity(u, v)][Address(u, v)] = {u / 64 + v / 64 * 20000,
                                               img[kH * x + y]};
      }
    }
    tiles.fill({});
    dots.fill({});
    grid.fill({});
    for (int j = 154; j < kH; j++) {
      int y = up ? 301 - j : j;
      int band = (301 - j) / 4;
      float df = plane.stride[y].real();
      float ds = plane.stride[y].imag();
      float chance =
          1 - std::max(0.f, 1 - std::abs(df)) * std::max(0.f, 1 - std::abs(ds));
      for (int x = 0; x < kW - 1; x += skip) {
        C at = plane.At(x, y);
        int u = std::floor(at.real());
        int v = std::floor(at.imag());
        int k = Address(u, v);
        const auto& table = lookup[1 - Parity(u, v)];
        int ink = img[kH * x + y];
        if (table[k].ink != -1) {
          int offset = Address(u + 3, v + 5);
          const auto* score = affinity + 256 * ink;
          if (table[offset].ink != -1) {
            tiles[band][x / 16] +=
                score[table[k].ink] - score[table[offset].ink];
            dots[band][x / 16]++;
          }
        }
        if (chance < .88f && ink != img[kH * (x + 1) + y]) {
          bool fit = u != std::floor(at.real() + df) ||
                     v != std::floor(at.imag() + ds);
          grid[band][x / 16] += fit ? 1 - chance : -2 * chance;
        }
      }
    }
    for (int i = 0; i < kBands; i++) {
      for (int j = 0; j < kAcross; j++) {
        tiles[i][j] /= std::max(10, dots[i][j]);
        grid[i][j] *= skip / 64.f;
      }
    }
  }
};

struct Tile {
  float quality;
  std::array<std::array<float, kAcross>, kBands> edge;
  std::array<std::array<float, kAcross>, kBands> repeat;
  std::array<std::array<float, kAcross>, kBands> trust;
  explicit Tile(const Evidence& e) {
    quality = 0;
    for (int r = 0; r < kBands; r++) {
      for (int x = 0; x < kAcross; x++) {
        float pitch = 0;
        float pattern = 0;
        float weight = 0;
        for (int i = std::max(0, r - 1); i <= std::min(kBands - 1, r + 1);
             i++) {
          for (int j = std::max(0, x - 1); j <= std::min(kAcross - 1, x + 1);
               j++) {
            float w =
                (1 + static_cast<int>(j == x)) * (1 + static_cast<int>(i == r));
            pitch += w * e.grid[i][j];
            pattern += w * e.tiles[i][j];
            weight += w;
          }
        }
        edge[r][x] = pitch / weight;
        repeat[r][x] = pattern / weight;
        float v = std::max(1.65f * edge[r][x], repeat[r][x]);
        trust[r][x] = std::max(0.f, v - .09f);
        quality += trust[r][x];
      }
    }
    quality /= kBands * kAcross;
  }
  void Image(const uint8_t* img, bool up, C basis, C phase,
             const float* brightness, float* out) {
    Positions uv(basis, phase, up);
    std::array<float, 4096> ink{};
    std::array<float, 4096> count{};
    for (int j = 155; j < kH; j++) {
      int y = up ? 301 - j : j;
      int r = (301 - j) / 4;
      for (int x = 0; x < kW; x += 2) {
        float w = trust[r][x / 16];
        if (w <= 0) {
          continue;
        }
        C coord = uv.At(x, y);
        int spot = Address(static_cast<int>(std::floor(coord.real())),
                           static_cast<int>(std::floor(coord.imag())));
        float wt = w;
        count[spot] += wt;
        ink[spot] += brightness[img[kH * x + y]] * wt;
      }
    }
    for (int i = 0; i < 4096; ++i) {
      if (count[i] > 0) {
        ink[i] /= count[i];
      }
      count[i] = std::min(1.f, count[i] * 2.5f);
      out[i] = 0;
    }
    for (int y = 0; y < 64; y++) {
      for (int x = 0; x < 64; x++) {
        int a = Address(x, y);
        for (int b : {Address(x + 1, y), Address(x, y + 1)}) {
          float w = std::min(count[a], count[b]);
          float d = ink[b] - ink[a];
          float val = w * std::clamp(d, -36.f, 36.f);
          out[a] -= val;
          out[b] += val;
        }
      }
    }
  }
};

py::tuple Texture(const Array<uint8_t>& image, const Array<float>& affinity,
                  const Array<float>& brightness, bool up, C basis, C phase) {
  Check(image, {kW, kH});
  Check(affinity, {256, 256});
  Check(brightness, {256});
  if (std::abs(basis) >= 1024 || std::abs(phase) >= 16) {
    throw py::value_error("Invalid floor estimate");
  }
  const uint8_t* cols = image.data();
  phase = RefinePhase(cols, up, basis, phase);
  Evidence votes;
  votes.Correlation(cols, affinity.data(), up, basis, phase, 3);
  Tile tile(votes);
  Array<float> raster({64, 64});
  tile.Image(cols, up, basis, phase, brightness.data(), raster.mutable_data());
  return py::make_tuple(phase, tile.quality, raster);
}
}  // namespace
void BindFloors(py::module_& m) {
  m.def("planes", &Planes);
  m.def("texture", &Texture);
}
}  // namespace vizdoom::vision
