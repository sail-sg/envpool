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

#ifndef ENVPOOL_CORE_ENV_SPEC_H_
#define ENVPOOL_CORE_ENV_SPEC_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "envpool/core/array.h"
#include "envpool/core/dict.h"

inline auto common_config = MakeDict(
    "num_envs"_.Bind(1), "batch_size"_.Bind(0), "num_threads"_.Bind(0),
    "max_num_players"_.Bind(1), "thread_affinity_offset"_.Bind(-1),
    "base_path"_.Bind(std::string("envpool")), "seed"_.Bind(42),
    "env_seed"_.Bind(std::vector<int>{}), "gym_reset_return_info"_.Bind(true),
    "max_episode_steps"_.Bind(std::numeric_limits<int>::max()));
// Note: this action order is hardcoded in async_envpool Send function
// and env ParseAction function for performance
inline auto common_action_spec = MakeDict(
    "env_id"_.Bind(Spec<int>({})), "players.env_id"_.Bind(Spec<int>({-1})));
// Note: this state order is hardcoded in async_envpool Recv function
inline auto common_state_spec =
    MakeDict("info:env_id"_.Bind(Spec<int>({})),
             "info:players.env_id"_.Bind(Spec<int>({-1})),
             "elapsed_step"_.Bind(Spec<int>({})), "done"_.Bind(Spec<bool>({})),
             "reward"_.Bind(Spec<float>({-1})),
             "discount"_.Bind(Spec<float>({-1}, {0.0, 1.0})),
             "step_type"_.Bind(Spec<int>({})), "trunc"_.Bind(Spec<bool>({})));

template <typename Fns, typename Config, typename = void>
struct HasRewardSpec : std::false_type {};

template <typename Fns, typename Config>
struct HasRewardSpec<
    Fns, Config, std::void_t<decltype(Fns::RewardSpec(std::declval<Config>()))>>
    : std::true_type {};

/**
 * EnvSpec function, it constructs the env spec when a Config is passed.
 */
template <typename EnvFns>
class EnvSpec {
 public:
  using EnvFnsType = EnvFns;
  using Config = decltype(ConcatDict(common_config, EnvFns::DefaultConfig()));
  using ConfigKeys = typename Config::Keys;
  using ConfigValues = typename Config::Values;
  using StateSpec = decltype(ConcatDict(
      common_state_spec, EnvFns::StateSpec(std::declval<Config>())));
  using ActionSpec = decltype(ConcatDict(
      common_action_spec, EnvFns::ActionSpec(std::declval<Config>())));
  using StateKeys = typename StateSpec::Keys;
  using ActionKeys = typename ActionSpec::Keys;

  // For C++
  Config config;
  StateSpec state_spec;
  ActionSpec action_spec;
  // A positive count guarantees stable slots, even if the user reserves
  // extra capacity in max_num_players. Zero leaves the count dynamic.
  int fixed_num_players;
  std::vector<ShapeSpec> action_shapes;
  static inline const Config kDefaultConfig =
      ConcatDict(common_config, EnvFns::DefaultConfig());

  EnvSpec() : EnvSpec(kDefaultConfig) {}
  explicit EnvSpec(const ConfigValues& conf, int players = 0)
      : config(conf),
        state_spec(ConcatDict(common_state_spec, EnvFns::StateSpec(config))),
        action_spec(ConcatDict(common_action_spec, EnvFns::ActionSpec(config))),
        fixed_num_players(players),
        action_shapes(action_spec.template AllValues<ShapeSpec>()) {
    // Vector rewards occupy the same buffer slot as scalar rewards.
    if constexpr (HasRewardSpec<EnvFns, Config>::value) {
      state_spec["reward"_] = EnvFns::RewardSpec(config);
    }
    if (config["batch_size"_] > config["num_envs"_]) {
      throw std::invalid_argument(
          "It is required that batch_size <= num_envs, got num_envs = " +
          std::to_string(config["num_envs"_]) +
          ", batch_size = " + std::to_string(config["batch_size"_]));
    }
    if (config["batch_size"_] == 0) {
      config["batch_size"_] = config["num_envs"_];
    }
  }
};

// Stable player slots allow the pool to validate complete matches before
// dispatch. Resolve the roster once, independently of any reserved capacity.
template <typename Fns, typename Rules = Fns>
class FixedPlayerSpec : public EnvSpec<Fns> {
  using Base = EnvSpec<Fns>;
  using Values = typename Base::ConfigValues;

  template <typename T>
  static void CheckFinite(const T& value) {
    if constexpr (std::is_floating_point_v<T>) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("Game parameters must be finite");
      }
    }
  }
  template <typename T>
  static void CheckFinite(const std::vector<T>& values) {
    for (const auto& value : values) {
      CheckFinite(value);
    }
  }

  static std::pair<Values, int> Normalize(const Values& values) {
    std::apply([](const auto&... v) { (CheckFinite(v), ...); }, values);
    typename Base::Config c(values);
    int players = Rules::Configure(c);
    if (c["max_episode_steps"_] < 1) {
      throw std::invalid_argument("max_episode_steps must be positive");
    }
    auto& capacity = c["max_num_players"_];
    if (players < 1 || (capacity != 1 && capacity < players)) {
      throw std::invalid_argument("Invalid player count or max_num_players");
    }
    capacity = std::max(capacity, players);
    return {c.AllValues(), players};
  }

  explicit FixedPlayerSpec(const std::pair<Values, int>& config)
      : Base(config.first, config.second) {}

 public:
  explicit FixedPlayerSpec(const Values& values)
      : FixedPlayerSpec(Normalize(values)) {}
};

// Resolve an intrinsic horizon and an optional shorter user limit before
// building the public config and allocating any state or action buffers.
template <typename Fns>
class TimeLimitSpec : public EnvSpec<Fns> {
  using Base = EnvSpec<Fns>;
  using Values = typename Base::ConfigValues;

  static Values Limit(const Values& values) {
    typename Base::Config config(values);
    int& steps = config["max_episode_steps"_];
    steps = static_cast<int>(
        std::min<std::int64_t>(steps, Fns::EpisodeLimit(config)));
    return config.AllValues();
  }

 public:
  explicit TimeLimitSpec(
      const Values& values = Base::kDefaultConfig.AllValues())
      : Base(Limit(values)) {}
};

#endif  // ENVPOOL_CORE_ENV_SPEC_H_
