// Copyright 2026 Garena Online Private Limited
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <array>
#include <cmath>
#include <vector>

#include "envpool/mpe2/model.h"

namespace mpe2 {

void Model::PreyForces(std::vector<Vec>* forces) {
  // JaxMARL passes the same key to each prey, so they share 100 candidates.
  std::array<Vec, kCandidates> rays;
  for (int i = 0; i < kCandidates; ++i) {
    auto length = static_cast<float>(random.Uniform());
    auto angle = static_cast<float>(random.Uniform(0, 2));
#ifdef ENVPOOL_TEST
    candidates_[i] = {length, angle};
#endif
    const float theta = 3.14159265359f * std::sqrt(angle);
    rays[i] = {std::sqrt(length) * std::cos(theta),
               std::sqrt(length) * std::sin(theta)};
  }
  const int hunters = kOptions.adversaries;
  const bool sum = kOptions.variant == Variant::kFacmacSum;
  for (int i = 0; i < kOptions.good; ++i) {
    // In 0.2.0 the origin indexes the expanding action list, not the
    // final player list. "min" takes argmin of a scalar, selecting hunter 0.
    const Entity& origin = entities[hunters - 1 + 2 * i];
    double best = -1;
    Vec chosen{};
    for (const Vec& ray : rays) {
      int waypoints = sum ? 5 : 1;
      double score = 0;
      for (int k = 1; k <= waypoints; ++k) {
        double x = origin.pos[0] + ray[0] * k / waypoints;
        double y = origin.pos[1] + ray[1] * k / waypoints;
        bool contact = false;
        int obstacles = sum ? static_cast<int>(entities.size()) : hunters;
        for (int j = 0; j < obstacles; ++j) {
          const auto& e = entities[j];
          double d = std::hypot(x - e.pos[0], y - e.pos[1]);
          contact |= d < e.size + origin.size;
          if (k == waypoints && j < (sum ? hunters : 1)) {
            score += d;
          }
        }
        // The published policy rejects a waypoint with *no* contact.
        if (!contact) {
          score = -1;
          break;
        }
      }
      if (score > best) {
        best = score;
        chosen = ray;
      }
    }
    (*forces)[hunters + i] = chosen;
  }
}

}  // namespace mpe2
