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
#ifndef ENVPOOL_UTILS_FONT_H_
#define ENVPOOL_UTILS_FONT_H_

#include <ft2build.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include FT_FREETYPE_H

namespace envpool::render {

// Rasterize a small embedded ASCII font once per size.
class Font {
  struct Glyph {
    int left, top, width, height, advance;
    std::vector<unsigned char> alpha;
  };

  std::array<Glyph, 128> glyphs_{};

 public:
  template <typename Bytes>
  Font(const Bytes& data, int size) {
    FT_Library library;
    if (FT_Init_FreeType(&library) != 0) {
      throw std::runtime_error("Cannot initialize font renderer");
    }
    FT_Face face;
    if (FT_New_Memory_Face(library, std::data(data), std::size(data), 0,
                           &face) != 0) {
      FT_Done_FreeType(library);
      throw std::runtime_error("Cannot load font");
    }
    FT_Set_Char_Size(face, 0, size * 64, 72, 72);
    for (int i = 32; i < 127; ++i) {
      FT_Load_Char(face, i, FT_LOAD_RENDER | FT_LOAD_FORCE_AUTOHINT);
      auto& bitmap = face->glyph->bitmap;
      auto& g = glyphs_[i];
      g = {face->glyph->bitmap_left,
           face->glyph->bitmap_top,
           static_cast<int>(bitmap.width),
           static_cast<int>(bitmap.rows),
           static_cast<int>(face->glyph->advance.x >> 6),
           {}};
      g.alpha.resize(g.width * g.height);
      for (int y = 0; y < g.height; ++y) {
        std::copy_n(bitmap.buffer + y * bitmap.pitch, g.width,
                    g.alpha.data() + y * g.width);
      }
    }
    FT_Done_Face(face);
    FT_Done_FreeType(library);
  }

  int Width(const std::string& text) const {
    int width = 0;
    for (unsigned char c : text) {
      width += glyphs_.at(c).advance;
    }
    return width;
  }

  void Draw(unsigned char* rgb, int width, int height, int x, int y,
            const std::string& text, std::array<int, 3> color = {}) const {
    int top = 0;
    int left = glyphs_.at(static_cast<unsigned char>(text[0])).left;
    for (unsigned char c : text) {
      top = std::max(top, glyphs_.at(c).top);
    }
    x -= left;
    for (unsigned char c : text) {
      const auto& g = glyphs_.at(c);
      for (int gy = 0; gy < g.height; ++gy) {
        for (int gx = 0; gx < g.width; ++gx) {
          int px = x + g.left + gx;
          int py = y + top - g.top + gy;
          if (px < 0 || py < 0 || px >= width || py >= height) {
            continue;
          }
          int alpha = g.alpha[gy * g.width + gx];
          for (int channel = 0; channel < 3; ++channel) {
            auto& value = rgb[(py * width + px) * 3 + channel];
            value = static_cast<unsigned char>(
                (value * (255 - alpha) + color[channel] * alpha + 127) / 255);
          }
        }
      }
      x += g.advance;
    }
  }
};

}  // namespace envpool::render

#endif  // ENVPOOL_UTILS_FONT_H_
