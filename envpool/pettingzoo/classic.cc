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

#include "envpool/pettingzoo/classic.h"

#include <array>
#include <string>

namespace pettingzoo {

cv::Mat RPS::Draw() const {
  const double h = size.height;
  const double w = size.width;
  cv::Mat frame(size, CV_8UC3, cv::Scalar::all(255));
  auto draw = [&](int move, int side, bool large, double y) {
    if (move == none_ || move < 0 || move >= 5) {
      return;
    }
    static constexpr std::array<const char*, 5> names{
        "Rock", "Paper", "Scissors", "Spock", "Lizard"};
    static constexpr std::array<double, 5> ratios{10.0 / 13, 14.0 / 12,
                                                  14.0 / 13, 1, 1};
    double width = h / (large ? 7 : 9);
    double gap = h / (large ? 42 : 18);
    if (!large && move >= 3) {
      side = 1 - side;
    }
    double x = w / 2 + (side != 0 ? gap : -width - gap);
    Paint(frame, names[move], {static_cast<int>(x), static_cast<int>(y)},
          {static_cast<int>(move == 4 ? width / 2 : width),
           static_cast<int>(width * ratios[move])});
  };
  for (int i = 0; i < 10; ++i) {
    int row = i / 2;
    draw(history_[i], i % 2, false, h * 7 / 24 + h / 7 * row);
  }
  for (int p = 0; p < 2; ++p) {
    Label(frame, size.height / 25, "Agent " + std::to_string(p + 1),
          {static_cast<int>(w / 2 + (p != 0 ? 1 : -1) * w * 11 / 40),
           size.height / 40});
    draw(history_[p], p, true, h / 12);
  }
  return frame;
}

}  // namespace pettingzoo
