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
constexpr float tau = 6.283185307179586f;
constexpr int W = 640, H = 302, N = 2048, M = 40, P = 2048, Q = 1280, sub = 512;
struct Spectrum {
  C cent[N];
  C sample(float u, const float* weights) const {
    int start = static_cast<int>(std::floor(u)) - 2;
    C sum{};
    for (int j = 0; j < 6; j++) sum += weights[j] * cent[(start + j) & (N - 1)];
    return sum;
  }
};
C phasor(float a) { return {std::cos(tau * a), std::sin(tau * a)}; }
struct Surface {
  float forward, side;
  C response;
};
struct Line {
  float ahead, across;
  int y;
  Spectrum fft;
  alignas(64) float re[P], im[P];
};
float depth(int i) { return (i - P / 2) * .125f; }
struct Find {
  alignas(64) double data[N]{};
  alignas(64) std::complex<double> bins[N / 2 + 1]{};
  Line lines[M];
  float weights[sub + 1][6];
  Find() {
    for (int i = 0; i <= sub; i++)
      for (int a = 0; a < 6; a++) {
        double w = 1, u = 2. + static_cast<double>(i) / sub;
        for (int b = 0; b < 6; b++)
          if (b != a) w *= (u - b) / (a - b);
        weights[i][a] = w;
      }
    for (int j = 0; j < M; j++) {
      auto& r = lines[j];
      r.y = 208 + j * 91 / (M - 1);
      r.across = 1.2f / (r.y - 150.5f);
      r.ahead = 240 * r.across;
      for (int i = 0; i < P; i++) {
        auto z = phasor(r.ahead * depth(i));
        r.re[i] = z.real();
        r.im[i] = z.imag();
      }
    }
  }
  void read(const uint8_t* image, bool ceiling) {
    for (auto& r : lines) {
      const auto row = image + (ceiling ? H - 1 - r.y : r.y);
      int total = 0;
      for (int i = 0; i < W - 1; i++) total += row[H * i] != row[H * (i + 1)];
      const double mean = static_cast<double>(total) / (W - 1);
      for (int i = 0; i < W - 1; i++)
        data[(i - 319) & (N - 1)] =
            ((row[H * i] != row[H * (i + 1)]) - mean) / (W - 1);
      static const pocketfft::shape_t shape{N};
      static const pocketfft::stride_t in{sizeof(*data)}, out{sizeof(*bins)};
      pocketfft::r2c(shape, in, out, 0, true, data, bins, 1.0, 1);
      for (int i = 0; i <= N / 2; i++) r.fft.cent[i] = std::conj(C(bins[i]));
      for (int i = N / 2 + 1; i < N; i++) r.fft.cent[i] = C(bins[N - i]);
    }
  }
  C at(const Line& r, float q) const {
    float f = r.across * q * N;
    int tap = std::lrint((f - std::floor(f)) * sub);
    return r.fft.sample(f, weights[tap]);
  }
  C value(float p, float q) const {
    C z{};
    for (auto& r : lines)
      z += at(r, q) * phasor(p * r.ahead + q * .5f * r.across);
    return z / static_cast<float>(M);
  }
  std::vector<Surface> propose(int best = 7) {
    float power[Q]{};
    for (auto& r : lines) {
      float step = r.across * (N * .09375f);
      for (int i = 10; i < Q; i++) {
        const int k = static_cast<int>(i * step + .5f) & (N - 1);
        if (k >= 6 && k < N - 6) power[i] += std::norm(r.fft.cent[k]);
      }
    }
    std::vector<int> local;
    for (int i = 64; i < Q - 1; i++)
      if (power[i] > power[i - 1] && power[i] > power[i + 1])
        local.push_back(i);
    int count = std::min<int>(best, local.size());
    std::partial_sort(local.begin(), local.begin() + count, local.end(),
                      [&](int i, int j) { return power[i] > power[j]; });
    std::vector<Surface> out;
    for (int k = 0; k < count; k++) {
      alignas(64) float vr[P]{}, vi[P]{};
      float q = local[k] * .09375f;
      for (auto& row : lines) {
        C z = at(row, q) * phasor(.5f * row.across * q);
        for (int i = 0; i < P; i++) {
          vr[i] += z.real() * row.re[i] - z.imag() * row.im[i];
          vi[i] += z.imag() * row.re[i] + z.real() * row.im[i];
        }
      }
      int winner = 0;
      float score = -1;
      for (int i = 0; i < P; i++) {
        float s = vr[i] * vr[i] + vi[i] * vi[i];
        if (s > score) {
          score = s;
          winner = i;
        }
      }
      if (score > M * M * .007f * .007f)
        out.push_back({depth(winner), q,
                       C(vr[winner], vi[winner]) / static_cast<float>(M)});
    }
    return out;
  }
  C adjust(float& p, float& q) {
    C mid = value(p, q);
    for (float step : {.06f, .032f, .014f}) {
      C xp = value(p + step, q), xn = value(p - step, q),
        yp = value(p, q + step), yn = value(p, q - step);
      float xx = std::norm(xp), x0 = std::norm(xn), yy = std::norm(yp),
            y0 = std::norm(yn), c = std::norm(mid);
      float cross = .25f * (std::norm(value(p + step, q + step)) -
                            std::norm(value(p + step, q - step)) -
                            std::norm(value(p - step, q + step)) +
                            std::norm(value(p - step, q - step)));
      float A = (2 * c - xx - x0), B = -cross, D = (2 * c - yy - y0),
            det = A * D - B * B;
      float gp = .5f * (xx - x0), gq = .5f * (yy - y0);
      if (det > 0 && A > 0 && D > 0) {
        p += step * std::clamp((D * gp - B * gq) / det, -1.f, 1.f);
        q += step * std::clamp((A * gq - B * gp) / det, -1.f, 1.f);
        mid = value(p, q);
      } else {
        if (std::max(xx, x0) > c && std::max(xx, x0) > std::max(yy, y0))
          p += xx > x0 ? step : -step;
        else if (std::max(yy, y0) > c)
          q += yy > y0 ? step : -step;
        mid = value(p, q);
      }
    }
    return mid;
  }
};

Array<C> Planes(Array<uint8_t> img, bool ceiling) {
  Check(img, {W, H});
  thread_local auto storage = std::make_unique<Find>();
  auto& field = *storage;
  field.read(img.data(), ceiling);
  auto flat = field.propose();
  Array<C> surfaces({static_cast<int>(flat.size()), 3});
  auto rows = surfaces.mutable_unchecked<2>();
  int i = 0;
  for (auto g : flat) {
    C strong = field.adjust(g.forward, g.side);
    rows(i, 0) = {g.side, g.forward};
    rows(i, 1) = field.value(g.side, -g.forward);
    rows(i++, 2) = strong;
  }
  return surfaces;
}

struct Phases {
  int votes[129]{};
  int bias = 0;
  float chance = 0;
  void add(float a, float b) {
    if (a > b) std::swap(a, b);
    float width = b - a;
    if (width >= 1.0f || width < .002f) return;
    int high = static_cast<int>(std::ceil(-128 * a)),
        low = static_cast<int>(std::ceil(-128 * b));
    chance += width;
    if (high == low) return;
    if (high - low >= 128) {
      bias++;
      return;
    }
    high &= 127;
    low &= 127;
    votes[low]++;
    votes[high]--;
    if (low > high) bias++;
  }
  float solve(float estimate, float prior) {
    int total = bias;
    float count[128], best = -1.e8;
    for (int k = 0; k < 128; k++) {
      total += votes[k];
      count[k] = static_cast<float>(total) +
                 prior * std::cos(tau * (k / 128.f - estimate));
      best = std::max(count[k], best);
    }
    C mean(0, 0);
    for (int k = 0; k < 128; k++) {
      float w = 1 - (best - count[k]) / std::max(1.f, (best - chance) * .06f);
      if (w > 0) mean += phasor(k / 128.f) * w;
    }
    return std::arg(mean) / tau;
  }
};
struct Positions {
  // Projection into hypothetical tile coordinates for each pixel.
  C origin[H], stride[H];
  Positions(C basis, C phase, bool up) {
    C arm(0, 1);
    for (int row = 0; row < H; row++) {
      float side = 1.2f / std::max(.5f, (up ? 150.5f - row : row - 150.5f));
      stride[row] = basis * arm * side;
      origin[row] = phase + basis * C(240, -319) * side;
    }
  }
  C at(int x, int y) const {
    return origin[y] + static_cast<float>(x) * stride[y];
  }
};
int same(float x, float y) { return std::floor(x) == std::floor(y); }
C refine_phase(const uint8_t* img, bool up, C basis, C seed) {
  Positions raw(basis, C(), up);
  float guess[] = {seed.real(), seed.imag()};
  for (int dim = 0; dim < 2; dim++) {
    float fixed = guess[1 - dim];
    Phases intervals;
    auto pair = [&](C a, C b) {
      if (!dim) {
        if (same(a.imag() + fixed, b.imag() + fixed))
          intervals.add(a.real(), b.real());
      } else if (same(a.real() + fixed, b.real() + fixed)) {
        intervals.add(a.imag(), b.imag());
      }
    };
    for (int j = 211; j < 301; j += 4) {
      int y = up ? 301 - j : j;
      for (int x = 0; x < W - 1; x += 3) {
        int ink = img[H * x + y];
        C a = raw.at(x, y);
        if (ink != img[H * (x + 1) + y]) pair(a, a + raw.stride[y]);
        if (ink != img[H * x + y + 1]) pair(a, raw.at(x, y + 1));
      }
    }
    guess[dim] = intervals.solve(guess[dim], dim == 0 ? 0 : 1);
  }
  return {guess[0], guess[1]};
}
constexpr int across = 40, bands = 37;
struct Histogram {
  // Pick one representative of each of the two checkerboard halves.
  int cell, ink;
};
constexpr int address(int x, int y) { return (x & 63) + ((y & 63) << 6); }
int parity(int x, int y) { return ((x ^ y) >> 6) & 1; }
struct Evidence {
  Histogram lookup[2][4096];
  float tiles[bands][across];
  float grid[bands][across];
  int dots[bands][across];
  void measure(const uint8_t* img, const float* affinity, bool up, C basis,
               C phase, int skip) {
    Positions plane(basis, phase, up);
    for (auto& r : lookup)
      for (auto& v : r) v = {-1, -1};
    // Sample a reference colour, preferring pixels near the middle of
    // the view of this floor. This avoids using a distant patch of sky.
    for (int j = 165; j < H; j++) {
      int y = up ? 301 - j : j;
      for (int x = 1; x < W; x += skip) {
        C at = plane.at(x, y);
        int u = std::floor(at.real()), v = std::floor(at.imag());
        lookup[parity(u, v)][address(u, v)] = {u / 64 + v / 64 * 20000,
                                               img[H * x + y]};
      }
    }
    std::fill_n(&tiles[0][0], bands * across, 0);
    std::fill_n(&dots[0][0], bands * across, 0);
    std::fill_n(&grid[0][0], bands * across, 0);
    for (int j = 154; j < H; j++) {
      int y = up ? 301 - j : j;
      int band = (301 - j) / 4;
      float df = plane.stride[y].real(), ds = plane.stride[y].imag();
      float chance =
          1 - std::max(0.f, 1 - std::abs(df)) * std::max(0.f, 1 - std::abs(ds));
      for (int x = 0; x < W - 1; x += skip) {
        C at = plane.at(x, y);
        int u = std::floor(at.real()), v = std::floor(at.imag()),
            k = address(u, v);
        auto table = lookup[1 - parity(u, v)];
        int ink = img[H * x + y];
        if (table[k].ink != -1) {
          int offset = address(u + 3, v + 5);
          const auto* score = affinity + 256 * ink;
          if (table[offset].ink != -1) {
            tiles[band][x / 16] +=
                score[table[k].ink] - score[table[offset].ink];
            dots[band][x / 16]++;
          }
        }
        if (chance < .88f && ink != img[H * (x + 1) + y]) {
          bool fit = u != std::floor(at.real() + df) ||
                     v != std::floor(at.imag() + ds);
          grid[band][x / 16] += fit ? 1 - chance : -2 * chance;
        }
      }
    }
    for (int i = 0; i < bands; i++)
      for (int j = 0; j < across; j++) {
        tiles[i][j] /= std::max(10, dots[i][j]);
        grid[i][j] *= skip / 64.f;
      }
  }
};

struct Tile {
  float quality;
  float edge[bands][across], repeat[bands][across];
  float trust[bands][across];
  explicit Tile(const Evidence& e) {
    quality = 0;
    for (int r = 0; r < bands; r++)
      for (int x = 0; x < across; x++) {
        float pitch = 0, pattern = 0, weight = 0;
        for (int i = std::max(0, r - 1); i <= std::min(bands - 1, r + 1); i++)
          for (int j = std::max(0, x - 1); j <= std::min(across - 1, x + 1);
               j++) {
            float w = (1 + (j == x)) * (1 + (i == r));
            pitch += w * e.grid[i][j];
            pattern += w * e.tiles[i][j];
            weight += w;
          }
        edge[r][x] = pitch / weight;
        repeat[r][x] = pattern / weight;
        float v = std::max(1.65f * edge[r][x], repeat[r][x]);
        trust[r][x] = std::max(0.f, v - .09f);
        quality += trust[r][x];
      }
    quality /= bands * across;
  }
  void image(const uint8_t* img, bool up, C basis, C phase,
             const float* brightness, float* out) {
    Positions uv(basis, phase, up);
    float ink[4096]{}, count[4096]{};
    for (int j = 155; j < H; j++) {
      int y = up ? 301 - j : j;
      int r = (301 - j) / 4;
      for (int x = 0; x < W; x += 2) {
        float w = trust[r][x / 16];
        if (w <= 0) continue;
        C coord = uv.at(x, y);
        int spot = address(static_cast<int>(std::floor(coord.real())),
                           static_cast<int>(std::floor(coord.imag())));
        float wt = w;
        count[spot] += wt;
        ink[spot] += brightness[img[H * x + y]] * wt;
      }
    }
    for (int i = 0; i < 4096; ++i) {
      if (count[i] > 0) ink[i] /= count[i];
      count[i] = std::min(1.f, count[i] * 2.5f);
      out[i] = 0;
    }
    for (int y = 0; y < 64; y++)
      for (int x = 0; x < 64; x++) {
        int a = address(x, y);
        for (int b : {address(x + 1, y), address(x, y + 1)}) {
          float w = std::min(count[a], count[b]);
          float d = ink[b] - ink[a];
          float val = w * std::clamp(d, -36.f, 36.f);
          out[a] -= val;
          out[b] += val;
        }
      }
  }
};

py::tuple Texture(Array<uint8_t> image, Array<float> affinity,
                  Array<float> brightness, bool up, C basis, C phase) {
  Check(image, {W, H});
  Check(affinity, {256, 256});
  Check(brightness, {256});
  if (!(std::abs(basis) < 1024 && std::abs(phase) < 16))
    throw py::value_error("Invalid floor estimate");
  const uint8_t* cols = image.data();
  phase = refine_phase(cols, up, basis, phase);
  Evidence votes;
  votes.measure(cols, affinity.data(), up, basis, phase, 3);
  Tile tile(votes);
  Array<float> raster({64, 64});
  tile.image(cols, up, basis, phase, brightness.data(), raster.mutable_data());
  return py::make_tuple(phase, tile.quality, raster);
}
}  // namespace
void BindFloors(py::module_& m) {
  m.def("planes", &Planes);
  m.def("texture", &Texture);
}
}  // namespace vizdoom::vision
