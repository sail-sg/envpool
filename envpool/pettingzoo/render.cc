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

#include "envpool/pettingzoo/render.h"

#include <array>
#include <string>
#include <unordered_map>

#include "envpool/utils/font.h"

namespace pettingzoo {
#include "envpool/pettingzoo/font.inc"

const cv::Mat& Sprite(const std::string& name) {
  using envpool::render::Decode;
  static const std::unordered_map<std::string, cv::Mat> images{
#include "envpool/pettingzoo/sprites.inc"
  };
  return images.at(name);
}

void Paint(cv::Mat& frame, const std::string& name, cv::Point pos,
           cv::Size size) {
  envpool::render::PaintSprite(frame, Sprite(name), pos, size);
}

void Label(cv::Mat& frame, int size, const std::string& text, cv::Point center,
           std::array<int, 3> color) {
  thread_local std::unordered_map<int, envpool::render::Font> fonts;
  const auto& font = fonts.try_emplace(size, kFont, size).first->second;
  font.Draw(frame.data, frame.cols, frame.rows, center.x - font.Width(text) / 2,
            center.y - size / 2, text, color);
}

}  // namespace pettingzoo
