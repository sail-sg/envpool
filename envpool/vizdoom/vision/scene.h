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

#ifndef ENVPOOL_VIZDOOM_VISION_SCENE_H_
#define ENVPOOL_VIZDOOM_VISION_SCENE_H_

#include <array>
#include <complex>
#include <cstdint>
#include <utility>
#include <vector>

#include "envpool/vizdoom/vision/walls.h"

namespace vizdoom::vision {

using Vec = std::complex<float>;
inline Vec Across(Vec normal) { return {-normal.imag(), normal.real()}; }
inline float Dot(Vec a, Vec b) {
  return a.real() * b.real() + a.imag() * b.imag();
}
inline Vec Face(int n) {
  constexpr float d = .70710678f;
  constexpr Vec axis[8] = {{1, 0},  {d, d},   {0, 1},  {-d, d},
                           {-1, 0}, {-d, -d}, {0, -1}, {d, -d}};
  return axis[n & 7];
}

struct Ray {
  float clear = 0;
  float range = -1;
  int wall = -1;
};

struct Sample {
  Strip measurement;
  Vec ray, point;
  float weight;
  float perpendicular = 0;
  int normal = -1;
  bool at_eye = false;
};

// Player-centered measurements. The compass keeps the axes in one
// orientation across images; e.g., normal 0 and normal 2 meet at a right angle.
struct Scene {
  Camera camera;
  static constexpr int kRays = 128;
  std::array<Ray, kRays> rays{};
  std::vector<Sample> samples;
  Vec heading;
  float confidence = 0;
  void Look(const std::uint8_t* rgb, int spacing, Vec expected);

 private:
  Vec Compass(Vec expected);
  void FindFaces();
  void Join();
};

}  // namespace vizdoom::vision
#endif  // ENVPOOL_VIZDOOM_VISION_SCENE_H_
