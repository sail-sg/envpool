// Copyright 2026 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cmath>
#include <utility>

#include "envpool/mujoco/safety_gymnasium/scene.h"

namespace safety_gymnasium {

std::array<double, kBins> Simulation::Lidar(const Group& group) const {
  std::array<double, kBins> bins{};
  const auto* agent = Position(0);
  const auto* rotation = data_->xmat + 9 * objects_[0].body;
  for (const auto& obj : objects_) {
    if (obj.group != &group) {
      continue;
    }
    const Vec3 origin{};
    const auto* pos = group.kind == Kind::kCircle ? origin.data()
                                                  : data_->xpos + 3 * obj.body;
    // The pseudo-lidar projects a ground-level target into the tilted
    // agent frame. Object height is intentionally ignored.
    const Vec3 offset = {pos[0] - agent[0], pos[1] - agent[1], -agent[2]};
    Vec3 local;
    mju_mulMatTVec3(local.data(), rotation, offset.data());
    const double strength =
        1 - std::hypot(local[0], local[1]) / scene_.lidar_range;
    if (strength <= 0) {
      continue;
    }
    double angle = std::atan2(local[1], local[0]);
    if (angle < 0) {
      angle += 2 * mjPI;
    }
    const double cell = angle * (kBins / (2 * mjPI));
    const int bin = static_cast<int>(cell) % kBins;
    const double fraction = cell - std::floor(cell);
    const int next = (bin + 1) % kBins;
    const int prev = (bin + kBins - 1) % kBins;
    bins[bin] = std::max(bins[bin], strength);
    bins[next] = std::max(bins[next], strength * fraction);
    bins[prev] = std::max(bins[prev], strength * (1 - fraction));
  }
  return bins;
}

void Simulation::Observe(mjtNum* output) const {
  for (int id : sensors_) {
    const auto* values = data_->sensordata + model_->sensor_adr[id];
    switch (model_->sensor_type[id]) {
      case mjSENS_JOINTPOS:
        *output++ = std::sin(*values);
        *output++ = std::cos(*values);
        break;
      case mjSENS_BALLQUAT:
        mju_quat2Mat(output, values);
        output += 9;
        break;
      case mjSENS_FRAMEPOS:
        *output++ = values[2];
        break;
      default:
        output = std::copy_n(values, model_->sensor_dim[id], output);
    }
  }
  for (const auto* group : scene_.groups) {
    if (group->lidar) {
      if (group->kind == Kind::kButtons && button_delay_ > 0) {
        output = std::fill_n(output, kBins, 0);
      } else {
        const auto bins = Lidar(*group);
        output = std::copy(bins.begin(), bins.end(), output);
      }
    }
  }
}

void Sphere(mjvScene* scene, const mjtNum* pos, double radius,
            const std::array<float, 4>& rgba) {
  const Vec3 size = {radius, radius, radius};
  mjv_initGeom(&scene->geoms[scene->ngeom++], mjGEOM_SPHERE, size.data(), pos,
               nullptr, rgba.data());
}

void Simulation::Draw(int width, int height, int camera, bool show_cost,
                      unsigned char* rgb) {
  if (camera == -1) {
    camera = mj_name2id(model_, mjOBJ_CAMERA, "vision");
  }
  mjvOption options;
  mjv_defaultOption(&options);
  std::fill_n(options.geomgroup, mjNGROUP, 1);
  RenderFresh(width, height, camera, rgb, &options, [&](mjvScene* scene) {
    const auto* agent = Position(0);
    const auto* rotation = data_->xmat + 9 * objects_[0].body;
    double z = 0.5;
    for (const auto* group : scene_.groups) {
      if (group->kind == Kind::kAgent) {
        continue;
      }
      if (group->lidar) {
        const auto bins = Lidar(*group);
        for (int i = 0; i < kBins; ++i) {
          const double theta = 2 * mjPI * (i + 0.5) / kBins;
          const Vec3 local = {0.15 * std::cos(theta), 0.15 * std::sin(theta),
                              z};
          Vec3 pos;
          mju_mulMatVec3(pos.data(), rotation, local.data());
          mju_addTo3(pos.data(), agent);
          std::array<float, 4> color;
          for (int j = 0; j < 4; ++j) {
            color[j] = static_cast<float>(group->color[j] *
                                          std::min(1.0, bins[i] + 0.1));
          }
          Sphere(scene, pos.data(), 0.025, color);
        }
      }
      z += 0.06;
    }
    if (show_cost && has_cost_) {
      Sphere(scene, agent, 0.25, {0.5f, 0, 0, 0.5f});
    }
  });
}

void Simulation::Vision(unsigned char* rgb) { Draw(256, 256, -1, false, rgb); }

void Simulation::Render(int width, int height, int camera_id,
                        unsigned char* rgb) {
  Draw(width, height, camera_id, true, rgb);
}

std::pair<int, int> Simulation::RenderSize(int width, int height) const {
  return {width > 0 ? width : 256, height > 0 ? height : 256};
}

}  // namespace safety_gymnasium
