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

#ifndef ENVPOOL_MO_GYMNASIUM_MARIO_H_
#define ENVPOOL_MO_GYMNASIUM_MARIO_H_

#include <cstdint>
#include <string>

#include "emulator.hpp"
#include "envpool/mo_gymnasium/tasks.h"

namespace mo {

struct MarioFns : Discrete<256> {
  static auto DefaultConfig() {
    return MakeDict("rom_path"_.Bind(std::string()));
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    return MakeDict(
        TerminationSpec(conf),
        "obs"_.Bind(Spec<std::uint8_t>({240, 256, 3}, {0, 255})),
        "info:coins"_.Bind(Spec<int>({})),
        "info:flag_get"_.Bind(Spec<bool>({})), "info:life"_.Bind(Spec<int>({})),
        "info:score"_.Bind(Spec<int>({})), "info:stage"_.Bind(Spec<int>({})),
        "info:status"_.Bind(Spec<int>({}, {0, 2})),
        "info:time"_.Bind(Spec<int>({})), "info:world"_.Bind(Spec<int>({})),
        "info:x_pos"_.Bind(Spec<int>({})), "info:y_pos"_.Bind(Spec<int>({})));
  }

  template <typename Config>
  static auto RewardSpec(const Config&) {
    return Spec<float>({-1, 5},
                       {{-kInf, -kInf, -25, 0, 0}, {kInf, 0, 0, 100, kInf}});
  }
};

class MOSuperMarioBros : public Task<MarioFns>, public Canvas {
 public:
  MOSuperMarioBros(const Spec& spec, int id);
  void Reset() override;
  void Step(const Action& action) override;

 private:
  struct Stats {
    int x{0}, time{0}, life{2}, coins{0}, score{0};
  };

  NES::Emulator nes_;
  Stats previous_;
  void Advance(int buttons);
  int Digits(int offset, int count);
  void Publish(bool reset);
  void Paint(cv::Mat frame) override;
};

}  // namespace mo
#endif  // ENVPOOL_MO_GYMNASIUM_MARIO_H_
