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

#ifndef ENVPOOL_UTILS_RESIZE_NEAREST_H_
#define ENVPOOL_UTILS_RESIZE_NEAREST_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

// Resample a packed HWC RGB image without blending neighboring tiles.
inline void ResizeNearest(const std::uint8_t* src, int src_width,
                          int src_height, std::uint8_t* dst, int dst_width,
                          int dst_height) {
  if (dst_width == src_width && dst_height == src_height) {
    std::memcpy(dst, src, static_cast<std::size_t>(src_width) * src_height * 3);
    return;
  }
  for (int y = 0; y < dst_height; ++y) {
    auto sy = static_cast<std::size_t>(y) * src_height / dst_height;
    for (int x = 0; x < dst_width; ++x) {
      auto sx = static_cast<std::size_t>(x) * src_width / dst_width;
      std::memcpy(dst, src + (sy * src_width + sx) * 3, 3);
      dst += 3;
    }
  }
}

#endif  // ENVPOOL_UTILS_RESIZE_NEAREST_H_
