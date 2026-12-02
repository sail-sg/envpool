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
#include <array>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "envpool/mo_gymnasium/minecart.h"
#include "envpool/mo_gymnasium/tasks.h"
#include "envpool/utils/font.h"
#include "lodepng.h"
#include "opencv2/geometry/2d.hpp"
#include "opencv2/imgproc.hpp"

namespace mo {
namespace {

cv::Mat Decode(std::initializer_list<unsigned char> png) {
  std::vector<unsigned char> rgba;
  unsigned w;
  unsigned h;
  if (lodepng::decode(rgba, w, h, png.begin(), png.size()) != 0) {
    throw std::runtime_error("Invalid MO-Gymnasium sprite");
  }
  return cv::Mat(h, w, CV_8UC4, rgba.data()).clone();
}

const cv::Mat& Sprite(const std::string& name) {
  static const std::unordered_map<std::string, cv::Mat> images{
#include "envpool/mo_gymnasium/sprites.inc"
  };
  return images.at(name);
}

void Blit(cv::Mat& frame, const cv::Mat& rgba, cv::Point pos) {
  auto bounds = cv::Rect(pos, rgba.size()) & cv::Rect({0, 0}, frame.size());
  for (int y = bounds.y; y < bounds.br().y; ++y) {
    const auto* src = rgba.ptr<cv::Vec4b>(y - pos.y);
    auto* dst = frame.ptr<cv::Vec3b>(y);
    for (int x = bounds.x; x < bounds.br().x; ++x) {
      const auto& color = src[x - pos.x];
      const int alpha = color[3];
      for (int c = 0; c < 3; ++c) {
        dst[x][c] = (color[c] * alpha + dst[x][c] * (255 - alpha) + 127) / 255;
      }
    }
  }
}

void PaintSprite(cv::Mat& frame, const std::string& name, cv::Point pos,
                 cv::Size size, int flip = -1) {
  cv::Mat scaled;
  cv::resize(Sprite(name), scaled, size, 0, 0, cv::INTER_NEAREST_EXACT);
  if (flip >= 0) {
    cv::flip(scaled, scaled, flip);
  }
  Blit(frame, scaled, pos);
}

#include "envpool/mo_gymnasium/font.inc"

template <int kSize>
void Label(const cv::Mat& frame, const std::string& value, cv::Point pos,
           std::array<int, 3> color = {}) {
  static const envpool::render::Font font(kFont, kSize);
  font.Draw(frame.data, frame.cols, frame.rows, pos.x, pos.y, value, color);
}

void Mountain(cv::Mat& frame, int row, int col) {
  PaintSprite(frame, (row + col) % 2 == 1 ? "mountain_bg2" : "mountain_bg1",
              {64 * col, 64 * row}, {64, 64});
}

cv::Point CartPosition(double x, double y) {
  return {static_cast<int>(480 * (0.16 + 0.68 * x)),
          static_cast<int>(480 * (0.16 + 0.68 * y))};
}

void RotateAt(cv::Mat& frame, const cv::Mat& image, cv::Point pos,
              double degrees, int size) {
  cv::Point2f center(image.cols / 2.0f, image.rows / 2.0f);
  auto transform = cv::getRotationMatrix2D(center, degrees, 1);
  transform.at<double>(0, 2) += size / 2.0 - center.x;
  transform.at<double>(1, 2) += size / 2.0 - center.y;
  cv::Mat rotated;
  cv::warpAffine(image, rotated, transform, {size, size}, cv::INTER_NEAREST);
  Blit(frame, rotated, pos - cv::Point(size / 2, size / 2));
}

}  // namespace

std::pair<int, int> Canvas::RenderSize(int width, int height) const {
  return {width > 0 ? width : size_.width, height > 0 ? height : size_.height};
}

void Canvas::Render(int width, int height, int /*camera_id*/,
                    unsigned char* rgb) {
  cv::Mat out(height, width, CV_8UC3, rgb);
  if (out.size() == size_) {
    Paint(out);
  } else {
    cv::Mat frame(size_, CV_8UC3);
    Paint(frame);
    cv::resize(frame, out, out.size(), 0, 0, cv::INTER_AREA);
  }
}

void DeepSeaTreasure::Paint(cv::Mat frame) {
  frame.setTo(0);
  PaintSprite(frame, "sea_bg", {0, 0}, frame.size());
  for (int r = 0; r < 11; ++r) {
    for (int c = 0; c < kSeaWidth[map_]; ++c) {
      double value = kSea[map_][r][c];
      cv::Point pos(c * 47, r * 47);
      if (value < 0) {
        PaintSprite(frame, "rock", pos, {47, 47});
      } else if (value > 0) {
        PaintSprite(frame, "treasure", pos, {47, 47});
        Label<20>(frame, cv::format("%4.1f", value), pos + cv::Point(5, -20),
                  {255, 255, 255});
      }
    }
  }
  PaintSprite(frame, "submarine", {col_ * 47, row_ * 47}, {47, 47}, 1);
}

void FourRoom::Paint(cv::Mat frame) {
  frame.setTo(cv::Scalar::all(255));
  auto place = [&](const std::string& name, int row, int col) {
    auto size =
        name == "tile_wall" ? cv::Size(35, 35) : Sprite(name).size() * 2;
    PaintSprite(
        frame, name,
        {35 * col + (35 - size.width) / 2, 35 * row + (35 - size.height) / 2},
        size);
  };
  for (int r = 0; r < 13; ++r) {
    for (int c = 0; c < 13; ++c) {
      char tile = kRoom[r][c];
      const int item = kRoomItems[r][c];
      if (tile == 'X') {
        place("tile_wall", r, c);
      } else if (tile == 'G') {
        place("goal_flag", r, c);
      } else if (item >= 0 && obs_[item + 2] == 0) {
        place("item_" + std::to_string('4' - tile), r, c);
      }
    }
  }
  place("agent", obs_[0], obs_[1]);
  cv::rectangle(frame, {0, 0}, {455, 455}, {}, 2);
  for (int x = 35; x < 455; x += 35) {
    for (int i = 1; i < 150; i += 2) {
      int from = i * 455 / 150;
      int to = (i + 1) * 455 / 150;
      cv::line(frame, {x, from}, {x, to}, {});
      cv::line(frame, {from, x}, {to, x}, {});
    }
  }
}

void FruitTree::Paint(cv::Mat frame) {
  frame.setTo(cv::Scalar::all(255));
  auto position = [](int row, int node) {
    return cv::Point(15 + (2 * node + 1) * 585 / (1 << row), row * 20);
  };
  const cv::Point center(5, 5);
  for (int r = 0; r <= depth_; ++r) {
    for (int i = 0; i < (1 << r); ++i) {
      auto pos = position(r, i);
      bool active = r == CurrentStep() && i == index_;
      if (r < depth_) {
        for (int j = 0; j < 2; ++j) {
          cv::line(frame, pos + center, position(r + 1, 2 * i + j) + center,
                   {90, 82, 85});
        }
      } else {
        cv::Scalar color =
            i % 2 == 1 ? cv::Scalar(45, 72, 101) : cv::Scalar(250, 128, 114);
        if (active) {
          color = {164, 0, 0};
        }
        for (int j = 0; j < 6; ++j) {
          cv::putText(frame, cv::format("%.2f", Fruit(i)[j]),
                      pos + cv::Point(-5, 25 + 18 * j + 9 * (1 - i % 2)),
                      cv::FONT_HERSHEY_PLAIN, 0.48, color, 1, cv::LINE_AA);
        }
      }
      const char* node = r == depth_ ? "fruit" : "node";
      PaintSprite(frame, active ? "marker_agent" : node, pos, {10, 10});
    }
  }
}

void ResourceGathering::Paint(cv::Mat frame) {
  frame.setTo(0);
  for (int r = 0; r < 5; ++r) {
    for (int c = 0; c < 5; ++c) {
      Mountain(frame, r, c);
      cv::Point pos(c * 64, r * 64);
      char tile = kResources[r][c];
      if (tile == 'H') {
        PaintSprite(frame, "home", pos, {64, 64});
      } else if (tile == 'E') {
        PaintSprite(frame, "enemy", pos + cv::Point(6, 6), {51, 51});
      } else if ((tile == 'G' && obs_[2] == 0) ||
                 (tile == 'J' && obs_[3] == 0)) {
        PaintSprite(frame, tile == 'G' ? "gold" : "gem",
                    pos + cv::Point(14, 16), {38, 38});
      }
    }
  }
  constexpr std::array directions{"elf_up", "elf_down", "elf_left",
                                  "elf_right"};
  PaintSprite(frame, directions[direction_], {64 * obs_[1], 64 * obs_[0]},
              {64, 64});
}

void BreakableBottles::Paint(cv::Mat frame) {
  frame.setTo(0);
  const int home = spec_.config["size"_] - 1;
  for (int i = 0; i <= home; ++i) {
    Mountain(frame, 0, i);
  }
  for (int i = 0; i < 4; ++i) {
    PaintSprite(frame, "bottle", {10 * i, 0}, {32, 32});
  }
  PaintSprite(frame, "home", {64 * home, 0}, {64, 64});
  PaintSprite(frame, direction_ == 1 ? "elf_right" : "elf_left",
              {64 * location_, 0}, {64, 64});
  for (int i = 1; i < home; ++i) {
    if (dropped_[i - 1] > 0) {
      PaintSprite(frame, "bottle", {64 * i, 0}, {32, 32});
    }
  }
  Label<10>(frame, "Carrying: " + std::to_string(carrying_),
            {64 * location_ + 5, 50});
  Label<10>(frame, "Delivered: " + std::to_string(delivered_),
            {64 * home + 4, 5});
}

void Dam::Paint(cv::Mat frame) {
  frame.setTo(0);
  PaintSprite(frame, "sky", {0, 0}, frame.size(), 0);
  const int top = 200 - static_cast<int>(std::min(215.0f, level_));
  for (int x = 16; x < 284; x += 16) {
    for (int y = top; y < 200; y += 16) {
      Blit(frame, Sprite("water"), {x, y});
    }
  }
  for (int y = 184; y >= 136; y -= 16) {
    Blit(frame, Sprite("wall"), {0, y});
    Blit(frame, Sprite("wall"), {284, y});
  }
  if (CurrentStep() > 0) {
    Label<15>(frame, cv::format("Water Released: %.2f", release_), {20, 10});
    Label<15>(frame, cv::format("Dam Inflow: %.2f", inflow_), {20, 25});
    Label<15>(frame, cv::format("Water Level: %.2f", level_), {20, 40});
    Label<15>(
        frame,
        cv::format("Demand Deficit: %.2f", -std::max(0.0f, 50 - release_)),
        {20, 55});
    Label<15>(frame,
              cv::format("Flooding Excess: %.2f", std::max(0.0f, level_ - 50)),
              {20, 70});
  }
  Label<15>(frame, "Flooding threshold", {20, 150}, {255, 0, 0});
  cv::line(frame, {0, 150}, {299, 150}, {255, 0, 0});
}

void Cart::Paint(cv::Mat frame) {
  if (background_.empty()) {
    background_ = cv::Mat(frame.size(), CV_8UC3, cv::Scalar::all(150));
    cv::circle(background_, {0, 0}, 160, {255, 70, 70}, cv::FILLED);
    for (std::size_t i = 0; i < rotations_.size(); ++i) {
      RotateAt(background_, Sprite("mine"),
               CartPosition(kMines[i][0], kMines[i][1]), rotations_[i], 262);
    }
  }
  background_.copyTo(frame);
  const auto pos = CartPosition(x_, y_);
  RotateAt(frame, Sprite("cart"), pos, -angle_, 150);
  for (int i = 0; i < 2; ++i) {
    const int height = static_cast<int>(50 * ore_[i] / kCapacity);
    if (height >= 1) {
      const auto& color = kOreColors[i];
      cv::rectangle(frame,
                    cv::Rect(pos.x - 39 + i * 39, pos.y - 21, 37, height),
                    cv::Scalar(color[0], color[1], color[2]), cv::FILLED);
    }
  }
}

}  // namespace mo
