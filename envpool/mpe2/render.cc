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

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "envpool/mpe2/model.h"
#include "envpool/utils/font.h"
#include "third_party/mpe2/font.h"

namespace mpe2 {
namespace {
std::vector<std::pair<int, int>> CircleExtents(int radius) {
  std::vector<std::pair<int, int>> spans(2 * radius, {0, radius});
  int x = 0;
  int y = radius;
  int error = 1 - radius;
  auto update = [&](int row, int half) {
    if (row >= 0 && row < 2 * radius) {
      // Nearest/furthest boundary pixels define the one-pixel outline. A
      // smaller filled circle has different rounding at shallow slopes.
      spans[row].first = std::max(spans[row].first, half);
      spans[row].second = std::min(spans[row].second, std::max(0, half - 1));
    }
  };
  while (x <= y) {
    update(radius - y, x);
    update(radius + y - 1, x);
    update(radius - x, y);
    update(radius + x - 1, y);
    ++x;
    if (error < 0) {
      error += 2 * x + 1;
    } else {
      --y;
      error += 2 * (x - y) + 1;
    }
  }
  return spans;
}

void Circle(unsigned char* rgb, int width, int height, int cx, int cy,
            int radius, const Color& color) {
  if (radius <= 0) {
    return;
  }
  auto spans = CircleExtents(radius);
  for (int row = 0; row < 2 * radius; ++row) {
    int y = cy - radius + row;
    if (y < 0 || y >= height) {
      continue;
    }
    auto [outside, inside] = spans[row];
    for (int x = std::max(0, cx - outside); x < std::min(width, cx + outside);
         ++x) {
      bool border = x < cx - inside || x >= cx + inside;
      for (int c = 0; c < 3; ++c) {
        rgb[(y * width + x) * 3 + c] =
            border ? 0 : static_cast<unsigned char>(color[c] * 200);
      }
    }
  }
}

}  // namespace

void Render(const Model& model, int width, int height, std::uint8_t* rgb) {
  std::fill_n(rgb, width * height * 3, 255);
  double range = 0;
  for (const auto& e : model.entities) {
    if (e.alive) {
      for (double x : e.pos) {
        range = std::max(range, std::abs(x));
      }
    }
  }
  if (range == 0) {
    range = 1;
  }
  // Upstream always fits positions to live bounds; the flag affects radii only.
  double scale = 0.9 * model.original_range / range;
  const double radius_scale = std::min(width, height) / 2.0;
  const int center_x = width / 2;
  const int center_y = height / 2;
  int line = 0;
  for (const auto& e : model.entities) {
    if (!e.alive) {
      continue;
    }
    int x = static_cast<int>(std::floor(e.pos[0] / range * width / 2) * 0.9 +
                             center_x);
    int y = static_cast<int>(std::floor(-e.pos[1] / range * height / 2) * 0.9 +
                             center_y);
    int radius = static_cast<int>(e.size * radius_scale *
                                  (model.kOptions.rescaling ? scale : 1));
    Circle(rgb, width, height, x, y, radius, e.color);
    if (e.silent) {
      continue;
    }
    std::string message = e.name + " sends ";
    if (std::all_of(e.comm.begin(), e.comm.end(),
                    [](double c) { return c == 0; })) {
      message += '_';
    } else if (model.kOptions.continuous) {
      std::ostringstream stream;
      stream << '[' << std::fixed << std::setprecision(2);
      for (std::size_t i = 0; i < e.comm.size(); ++i) {
        if (i != 0u) {
          stream << ',';
        }
        stream << e.comm[i];
      }
      stream << ']';
      message += stream.str();
    } else {
      message += static_cast<char>(
          'A' + std::distance(e.comm.begin(),
                              std::max_element(e.comm.begin(), e.comm.end())));
    }
    message += "   ";
    static const envpool::render::Font font(kFont, 24);
    font.Draw(rgb, width, height, static_cast<int>(width * 0.05),
              static_cast<int>(height * 0.95 - height * 0.05 * line), message);
    ++line;
  }
}
}  // namespace mpe2
