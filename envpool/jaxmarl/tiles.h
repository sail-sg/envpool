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

#ifndef ENVPOOL_JAXMARL_TILES_H_
#define ENVPOOL_JAXMARL_TILES_H_

#include <array>

#include "opencv2/imgproc.hpp"

namespace jaxmarl {

// Draw the grid games in tile coordinates, then downsample the whole board.
inline constexpr int kTile = 100;
inline const cv::Scalar kGrey = cv::Scalar::all(100);
inline const cv::Scalar kWhite = cv::Scalar::all(255);
inline const cv::Scalar kRed{255, 0, 0}, kBlue{0, 0, 255}, kGreen{0, 255, 0};

inline void GridLines(const cv::Mat& tile) {
  tile.rowRange(0, 3).setTo(kGrey);
  tile.colRange(0, 3).setTo(kGrey);
}

inline void DrawAgent(cv::Mat tile, cv::Point facing, const cv::Scalar& color,
                      bool hat = false) {
  cv::Point center{50, 50};
  cv::Point side{-facing.y, facing.x};
  if (hat) {
    std::array border = {center + facing * 82, center - facing * 60 + side * 59,
                         center - facing * 60 - side * 59};
    cv::fillConvexPoly(tile, border.data(), 3, kWhite);
  }
  std::array triangle = {center + facing * 37, center - facing * 38 + side * 31,
                         center - facing * 38 - side * 31};
  cv::fillConvexPoly(tile, triangle.data(), 3, color);
}

inline void ResizeBoard(const cv::Mat& board, int w, int h,
                        unsigned char* rgb) {
  cv::Mat target(h, w, CV_8UC3, rgb);
  cv::resize(board, target, target.size(), 0, 0, cv::INTER_AREA);
}

}  // namespace jaxmarl
#endif  // ENVPOOL_JAXMARL_TILES_H_
