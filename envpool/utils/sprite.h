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

#ifndef ENVPOOL_UTILS_SPRITE_H_
#define ENVPOOL_UTILS_SPRITE_H_

#include <initializer_list>
#include <stdexcept>
#include <vector>

#include "lodepng.h"
#include "opencv2/geometry/2d.hpp"
#include "opencv2/imgproc.hpp"

namespace envpool::render {

inline cv::Mat Decode(std::initializer_list<unsigned char> png) {
  std::vector<unsigned char> rgba;
  unsigned w;
  unsigned h;
  if (lodepng::decode(rgba, w, h, png.begin(), png.size()) != 0) {
    throw std::runtime_error("Invalid PNG sprite");
  }
  return cv::Mat(h, w, CV_8UC4, rgba.data()).clone();
}

inline void Blit(cv::Mat& frame, const cv::Mat& rgba, cv::Point pos) {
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

inline void PaintSprite(cv::Mat& frame, const cv::Mat& image, cv::Point pos,
                        cv::Size size, int flip = -1) {
  cv::Mat scaled;
  cv::resize(image, scaled, size, 0, 0, cv::INTER_NEAREST_EXACT);
  if (flip >= 0) {
    cv::flip(scaled, scaled, flip);
  }
  Blit(frame, scaled, pos);
}

inline void RotateAt(cv::Mat& frame, const cv::Mat& image, cv::Point pos,
                     double degrees, int size) {
  cv::Point2f center(image.cols / 2.0f, image.rows / 2.0f);
  auto transform = cv::getRotationMatrix2D(center, degrees, 1);
  transform.at<double>(0, 2) += size / 2.0 - center.x;
  transform.at<double>(1, 2) += size / 2.0 - center.y;
  cv::Mat rotated;
  cv::warpAffine(image, rotated, transform, {size, size}, cv::INTER_NEAREST);
  Blit(frame, rotated, pos - cv::Point(size / 2, size / 2));
}

}  // namespace envpool::render
#endif  // ENVPOOL_UTILS_SPRITE_H_
