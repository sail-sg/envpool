// Copyright 2026 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef ENVPOOL_CRAFTAX_RENDERER_H_
#define ENVPOOL_CRAFTAX_RENDERER_H_

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include "envpool/craftax/game.h"

namespace craftax {

struct EncodedTexture {
  const char* name;
  const unsigned char* bytes;
  std::size_t size;
};
extern const EncodedTexture* const kTextures;
extern const std::size_t kTextureCount;

// Float RGB on the official 0..255 scale. Pixel observations divide by 255;
// public RGB rendering converts to uint8 only after the final composite.
std::vector<float> Pixels(const Game& game, int tile_size);

class CrafterGame;
class Textures;
std::shared_ptr<const Textures> CrafterTextures(const std::vector<int>& view,
                                                const std::vector<int>& size);
void CrafterPixels(const CrafterGame& game, const Textures& textures, int width,
                   int height, unsigned char* rgb);

template <typename Pixel>
void RenderRgb(const std::vector<Pixel>& pixels, int source_width,
               int source_height, int width, int height, int camera_id,
               unsigned char* rgb) {
  if (camera_id != -1 && camera_id != 0) {
    throw std::invalid_argument("This game has one camera");
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const auto source =
          (static_cast<std::size_t>(y) * source_height / height * source_width +
           static_cast<std::size_t>(x) * source_width / width) *
          3;
      for (int c = 0; c < 3; ++c) {
        rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
            static_cast<unsigned char>(
                std::clamp<float>(pixels[source + c], 0.0f, 255.0f));
      }
    }
  }
}

}  // namespace craftax

#endif  // ENVPOOL_CRAFTAX_RENDERER_H_
