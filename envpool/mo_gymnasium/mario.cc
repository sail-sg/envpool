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

#include "envpool/mo_gymnasium/mario.h"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace mo {
namespace {

// nes-py expects its caller to validate the cartridge. The pixel and original
// v7.4.0 cartridges use the same executable and RAM layout.
std::string ValidateRom(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::array<unsigned char, 40976> data;
  constexpr std::array<unsigned char, 8> header{'N', 'E', 'S', 0x1a,
                                                2,   1,   1,   0};
  if (!file.read(reinterpret_cast<char*>(data.data()), data.size()) ||
      !std::equal(header.begin(), header.end(), data.begin()) ||
      crc32(0, data.data() + 16, 32768) != 0x967a605f) {
    throw std::invalid_argument(
        "mo-supermario-v0 requires a compatible Super Mario Bros. cartridge. "
        "Set rom_path to a local .nes file.");
  }
  return path;
}

}  // namespace

MOSuperMarioBros::MOSuperMarioBros(const Spec& spec, int id)
    : Task(spec, id),
      Canvas(256, 240),
      nes_(ValidateRom(spec.config["rom_path"_])) {
  nes_.reset();
  auto start = [this] {
    Advance(8);
    Advance(0);
  };
  start();
  while (Digits(0x7f8, 3) == 0) {
    start();
    nes_.get_memory_buffer()[0x7a0] = 0;
  }
  int time;
  do {
    time = Digits(0x7f8, 3);
    start();
  } while (Digits(0x7f8, 3) >= time);
  nes_.backup();
}

void MOSuperMarioBros::Advance(int buttons) {
  *nes_.get_controller(0) = static_cast<std::uint8_t>(buttons);
  nes_.step();
}

int MOSuperMarioBros::Digits(int offset, int count) {
  const auto* digits = nes_.get_memory_buffer() + offset;
  int result = 0;
  for (int i = 0; i < count; ++i) {
    result = 10 * result + digits[i];
  }
  return result;
}

void MOSuperMarioBros::Reset() {
  nes_.restore();
  previous_ = {};
  Publish(true);
}

void MOSuperMarioBros::Step(const Action& action) {
  Advance(action["action"_]);
  Publish(false);
}

void MOSuperMarioBros::Publish(bool reset) {
  auto* ram = nes_.get_memory_buffer();
  const Stats stats{256 * ram[0x6d] + ram[0x86], Digits(0x7f8, 3), ram[0x75a],
                    Digits(0x7ed, 2), Digits(0x7de, 6)};
  const bool flag =
      ram[0x770] == 2 ||
      (ram[0x1d] == 3 && std::any_of(ram + 0x16, ram + 0x1b, [](int enemy) {
         return enemy == 0x2d || enemy == 0x31;
       }));
  const bool died = stats.life < previous_.life;
  const bool game_over = stats.life == 255;
  auto state = NewState(flag || game_over || (died && stats.life > 0));
  state["info:x_pos"_] = stats.x;
  state["info:y_pos"_] = (ram[0xb5] == 0 ? 510 : 255) - ram[0x3b8];
  state["info:life"_] = stats.life;
  state["info:time"_] = stats.time;
  state["info:coins"_] = stats.coins;
  state["info:score"_] = stats.score + (flag ? 10000 : 0);
  state["info:flag_get"_] = flag;
  state["info:status"_] = std::min<int>(2, ram[0x756]);
  state["info:stage"_] = 1 + ram[0x75c];
  state["info:world"_] = 1 + ram[0x75f];
  if (!reset) {
    const int dx = stats.x - previous_.x;
    const int coins = 100 * (stats.coins - previous_.coins);
    const int score =
        coins > 0 || flag || game_over ? 0 : stats.score - previous_.score;
    const std::array delta{dx < -5 ? 0 : dx,
                           std::min(0, stats.time - previous_.time),
                           died ? -25 : 0, coins, score};
    for (int i = 0; i < 5; ++i) {
      state["reward"_](0, i) = delta[i] * (5.0f / 150);
    }
    previous_ = stats;
  }

  // The original wrapper records info before skipping animations, and the
  // screen after them. A lost life is therefore reported on the next step.
  if (!reset && !game_over) {
    if (ram[0xe] == 11 || ram[0xb5] > 1) {
      ram[0xe] = 6;
      Advance(0);
    }
    if (ram[0x770] == 2) {
      const int time = Digits(0x7f8, 3);
      while (Digits(0x7f8, 3) == time) {
        Advance(0);
      }
    }
    if (ram[0x6de] > 1 && ram[0x6de] < 255) {
      ram[0x6de] = 1;
    }
    while (ram[0xe] < 6 || ram[0xe] == 7 || ram[0x770] == 2) {
      ram[0x7a0] = 0;
      Advance(0);
    }
  }
  Paint(cv::Mat(240, 256, CV_8UC3, state["obs"_].Data()));
}

void MOSuperMarioBros::Paint(cv::Mat frame) {
  auto* screen = nes_.get_screen_buffer();
  for (int i = 0; i < 240 * 256; ++i) {
    frame.data[3 * i] = static_cast<unsigned char>(screen[i] >> 16);
    frame.data[3 * i + 1] = static_cast<unsigned char>(screen[i] >> 8);
    frame.data[3 * i + 2] = static_cast<unsigned char>(screen[i]);
  }
}

}  // namespace mo
