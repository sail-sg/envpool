/*
 * Copyright 2021 Garena Online Private Limited
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ENVPOOL_VIZDOOM_UTILS_H_
#define ENVPOOL_VIZDOOM_UTILS_H_

#include <array>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "ViZDoom.h"

namespace vizdoom {

using VzdActT = std::vector<double>;
using DeltaRange = std::tuple<int, float, float>;
using DeltaConfig = std::map<std::string, DeltaRange>;

inline std::string GameVariableName(GameVariable variable) {
  // ViZDoom 1.3.3 returns "UNKNOWN" for these four combat counters.
  switch (variable) {
    case HITCOUNT:
      return "HITCOUNT";
    case HITS_TAKEN:
      return "HITS_TAKEN";
    case DAMAGECOUNT:
      return "DAMAGECOUNT";
    case DAMAGE_TAKEN:
      return "DAMAGE_TAKEN";
    default:
      return gameVariableToString(variable);
  }
}

// Keep the discrete action indices in ViZDoom button order, independent
// of the order in which the scenario lists the buttons.
inline void BuildActionSetImpl(
    unsigned first, const std::array<int, BUTTON_COUNT>& index,
    const std::array<DeltaRange, BUTTON_COUNT>& deltas, VzdActT* action,
    std::vector<VzdActT>* result) {
  if (first == BUTTON_COUNT) {
    result->push_back(*action);
    return;
  }
  if (first >= BINARY_BUTTON_COUNT) {
    const auto [count, low, high] = deltas[first];
    if (count <= 1) {
      BuildActionSetImpl(first + 1, index, deltas, action, result);
      return;
    }
    const float step = (high - low) / static_cast<float>(count - 1);
    float value = low;
    for (int i = 0; i < count; ++i, value += step) {
      (*action)[index[first]] = value;
      BuildActionSetImpl(first + 1, index, deltas, action, result);
    }
    return;
  }

  // Select none or one of each group of mutually exclusive buttons.
  unsigned last = first;
  if (first == SELECT_WEAPON1) {
    last = SELECT_WEAPON0;
  } else if (first == MOVE_RIGHT || first == MOVE_BACKWARD ||
             first == TURN_RIGHT || first == LOOK_UP || first == MOVE_UP ||
             first == SELECT_NEXT_WEAPON || first == SELECT_NEXT_ITEM) {
    ++last;
  }
  BuildActionSetImpl(last + 1, index, deltas, action, result);
  for (unsigned button = first; button <= last; ++button) {
    if (index[button] != -1) {
      (*action)[index[button]] = 1;
      BuildActionSetImpl(last + 1, index, deltas, action, result);
      (*action)[index[button]] = 0;
    }
  }
}

inline std::vector<VzdActT> BuildActionSet(const std::vector<Button>& buttons,
                                           bool force_speed,
                                           const DeltaConfig& delta_config) {
  std::array<int, BUTTON_COUNT> index;
  index.fill(-1);
  std::array<DeltaRange, BUTTON_COUNT> deltas{};
  VzdActT action(buttons.size());
  for (std::size_t i = 0; i < buttons.size(); ++i) {
    const Button button = buttons[i];
    if (button == SPEED && force_speed) {
      action[i] = 1;
      continue;
    }
    index[button] = static_cast<int>(i);
    if (isDeltaButton(button)) {
      auto it = delta_config.find(buttonToString(button));
      if (it != delta_config.end()) {
        deltas[button] = it->second;
      }
    }
  }
  std::vector<VzdActT> result;
  BuildActionSetImpl(0, index, deltas, &action, &result);
  return result;
}

}  // namespace vizdoom

#endif  // ENVPOOL_VIZDOOM_UTILS_H_
