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

#ifndef ENVPOOL_VIZDOOM_VISION_WALLS_H_
#define ENVPOOL_VIZDOOM_VISION_WALLS_H_

#include <complex>
#include <cstdint>
#include <vector>

namespace vizdoom::vision {

// Calibration of the first-person view, excluding the status bar.
struct Camera {
  int width, height, scene_rows;
  float focal_x, focal_y, cx, cy;
};

// In one column of the picture, from first to last, the color
// changes line up with a regular grid on a vertical surface.
// Range is the forward component of distance in world units.
struct Strip {
  int column, first, last;
  float range, near, far;
  float height_phase;
  float evidence;
};

void Survey(const std::uint8_t* rgb, Camera camera, int spacing,
            std::vector<Strip>* strips, std::vector<float>* lower);

}  // namespace vizdoom::vision

#endif  // ENVPOOL_VIZDOOM_VISION_WALLS_H_
