// Copyright 2026 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef ENVPOOL_HIGHWAY_NATIVE_TASK_ENV_H_
#define ENVPOOL_HIGHWAY_NATIVE_TASK_ENV_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/highway/highway_env.h"
#include "envpool/highway/official_observation.h"
#include "envpool/highway/official_task.h"

namespace highway {
namespace native {

inline double Clip(double v, double low, double high) {
  return std::clamp(v, low, high);
}

inline int ClipInt(int v, int low, int high) {
  return std::clamp(v, low, high);
}

inline double Uniform(std::mt19937* gen, double low, double high) {
  std::uniform_real_distribution<double> dist(low, high);
  return dist(*gen);
}

inline highway::official::MetaAction ToMetaAction(int action) {
  using highway::official::MetaAction;
  action = ClipInt(action, 0, 4);
  if (action == 0) {
    return MetaAction::kLaneLeft;
  }
  if (action == 2) {
    return MetaAction::kLaneRight;
  }
  if (action == 3) {
    return MetaAction::kFaster;
  }
  if (action == 4) {
    return MetaAction::kSlower;
  }
  return MetaAction::kIdle;
}

inline double LMap(double value, double x0, double x1, double y0, double y1) {
  return y0 + (value - x0) * (y1 - y0) / (x1 - x0);
}

inline int Pix(double length, double scaling) {
  return static_cast<int>(length * scaling);
}

inline std::uint8_t Lighten(std::uint8_t value, double ratio = 0.68) {
  return static_cast<std::uint8_t>(
      std::min(static_cast<int>(static_cast<double>(value) / ratio), 255));
}

inline void Fill(unsigned char* rgb, int width, int height, std::uint8_t r,
                 std::uint8_t g, std::uint8_t b) {
  for (int i = 0; i < width * height; ++i) {
    rgb[3 * i + 0] = r;
    rgb[3 * i + 1] = g;
    rgb[3 * i + 2] = b;
  }
}

inline void SetPixel(unsigned char* rgb, int width, int height, int x, int y,
                     std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return;
  }
  const int offset = 3 * (y * width + x);
  rgb[offset + 0] = r;
  rgb[offset + 1] = g;
  rgb[offset + 2] = b;
}

struct SpritePixel {
  std::uint8_t r{0};
  std::uint8_t g{0};
  std::uint8_t b{0};
  bool opaque{false};
};

class Sprite {
 public:
  explicit Sprite(int size)
      : size_(std::max(1, size)), pixels_(size_ * size_) {}

  [[nodiscard]] int size() const { return size_; }

  void Set(int x, int y, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    if (x < 0 || x >= size_ || y < 0 || y >= size_) {
      return;
    }
    SpritePixel& pixel = pixels_[y * size_ + x];
    pixel.r = r;
    pixel.g = g;
    pixel.b = b;
    pixel.opaque = true;
  }

  [[nodiscard]] const SpritePixel& Get(int x, int y) const {
    return pixels_[y * size_ + x];
  }

 private:
  int size_{1};
  std::vector<SpritePixel> pixels_;
};

inline void FillRect(unsigned char* rgb, int width, int height, int x, int y,
                     int w, int h, std::uint8_t r, std::uint8_t g,
                     std::uint8_t b) {
  for (int yy = std::max(y, 0); yy < std::min(y + h, height); ++yy) {
    for (int xx = std::max(x, 0); xx < std::min(x + w, width); ++xx) {
      SetPixel(rgb, width, height, xx, yy, r, g, b);
    }
  }
}

inline void FillSpriteRect(Sprite* sprite, int x, int y, int w, int h,
                           std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  for (int yy = std::max(y, 0); yy < std::min(y + h, sprite->size()); ++yy) {
    for (int xx = std::max(x, 0); xx < std::min(x + w, sprite->size()); ++xx) {
      sprite->Set(xx, yy, r, g, b);
    }
  }
}

inline void DrawSpriteRectOutline(Sprite* sprite, int x, int y, int w, int h,
                                  std::uint8_t r, std::uint8_t g,
                                  std::uint8_t b) {
  if (w <= 0 || h <= 0) {
    return;
  }
  FillSpriteRect(sprite, x, y, w, 1, r, g, b);
  FillSpriteRect(sprite, x, y + h - 1, w, 1, r, g, b);
  FillSpriteRect(sprite, x, y, 1, h, r, g, b);
  FillSpriteRect(sprite, x + w - 1, y, 1, h, r, g, b);
}

inline void BlitSprite(unsigned char* rgb, int width, int height,
                       const Sprite& sprite, int cx, int cy) {
  const int left = static_cast<int>(static_cast<double>(cx) -
                                    static_cast<double>(sprite.size()) / 2.0);
  const int top = static_cast<int>(static_cast<double>(cy) -
                                   static_cast<double>(sprite.size()) / 2.0);
  for (int y = 0; y < sprite.size(); ++y) {
    for (int x = 0; x < sprite.size(); ++x) {
      const SpritePixel& pixel = sprite.Get(x, y);
      if (pixel.opaque) {
        SetPixel(rgb, width, height, left + x, top + y, pixel.r, pixel.g,
                 pixel.b);
      }
    }
  }
}

inline void BlitRotatedSprite(unsigned char* rgb, int width, int height,
                              const Sprite& sprite, int cx, int cy,
                              double heading) {
  if (std::abs(heading) <= 2.0 * 3.14159265358979323846 / 180.0) {
    BlitSprite(rgb, width, height, sprite, cx, cy);
    return;
  }
  const double cos_h = std::cos(heading);
  const double sin_h = std::sin(heading);
  const double half = static_cast<double>(sprite.size()) / 2.0;
  const double radius = std::ceil(std::sqrt(2.0) * half);
  const int min_x = std::max(0, static_cast<int>(std::floor(cx - radius)));
  const int max_x =
      std::min(width - 1, static_cast<int>(std::ceil(cx + radius)));
  const int min_y = std::max(0, static_cast<int>(std::floor(cy - radius)));
  const int max_y =
      std::min(height - 1, static_cast<int>(std::ceil(cy + radius)));
  for (int y = min_y; y <= max_y; ++y) {
    for (int x = min_x; x <= max_x; ++x) {
      const double dx = static_cast<double>(x) + 0.5 - static_cast<double>(cx);
      const double dy = static_cast<double>(y) + 0.5 - static_cast<double>(cy);
      const double local_x = dx * cos_h + dy * sin_h + half;
      const double local_y = -dx * sin_h + dy * cos_h + half;
      const int sx = static_cast<int>(std::floor(local_x));
      const int sy = static_cast<int>(std::floor(local_y));
      if (sx < 0 || sx >= sprite.size() || sy < 0 || sy >= sprite.size()) {
        continue;
      }
      const SpritePixel& pixel = sprite.Get(sx, sy);
      if (pixel.opaque) {
        SetPixel(rgb, width, height, x, y, pixel.r, pixel.g, pixel.b);
      }
    }
  }
}

inline void DrawLine(unsigned char* rgb, int width, int height, int x0, int y0,
                     int x1, int y1, std::uint8_t r, std::uint8_t g,
                     std::uint8_t b, int thickness = 1) {
  const int dx = x1 - x0;
  const int dy = y1 - y0;
  const int steps = std::max(std::abs(dx), std::abs(dy));
  if (steps == 0) {
    const int brush_size = std::max(1, thickness);
    const int brush_offset = -(brush_size - 1) / 2;
    FillRect(rgb, width, height, x0 + brush_offset, y0 + brush_offset,
             brush_size, brush_size, r, g, b);
    return;
  }
  const int sx = dx < 0 ? -1 : 1;
  const int sy = dy < 0 ? -1 : 1;
  const int abs_dx = std::abs(dx);
  const int abs_dy = std::abs(dy);
  int err = abs_dx - abs_dy;
  int x = x0;
  int y = y0;
  const int brush_size = std::max(1, thickness);
  const int brush_offset = -(brush_size - 1) / 2;
  const int pygame_width2_dx = abs_dx >= abs_dy ? 0 : 1;
  const int pygame_width2_dy = abs_dx >= abs_dy ? 1 : 0;
  const auto draw_pixel = [&](int px, int py) {
    if (thickness == 1) {
      SetPixel(rgb, width, height, px, py, r, g, b);
    } else if (thickness == 2) {
      SetPixel(rgb, width, height, px, py, r, g, b);
      SetPixel(rgb, width, height, px + pygame_width2_dx, py + pygame_width2_dy,
               r, g, b);
    } else {
      FillRect(rgb, width, height, px + brush_offset, py + brush_offset,
               brush_size, brush_size, r, g, b);
    }
  };
  while (true) {
    draw_pixel(x, y);
    if (x == x1 && y == y1) {
      break;
    }
    const int err2 = 2 * err;
    if (err2 > -abs_dy) {
      err -= abs_dy;
      x += sx;
    }
    if (err2 < abs_dx) {
      err += abs_dx;
      y += sy;
    }
  }
}

class NativeBaseFns : public HighwayTiming {
 public:
  static constexpr int kControls = 0;
  static decltype(auto) DefaultConfig() {
    return MakeDict(
        "scenario"_.Bind(std::string("merge")), "duration"_.Bind(40),
        "simulation_frequency"_.Bind(15), "policy_frequency"_.Bind(1),
        "spawn_probability"_.Bind(0.6), "screen_width"_.Bind(600),
        "screen_height"_.Bind(150), "render_agent"_.Bind(true),
        "neighbour_vehicles_connected_lanes"_.Bind(false),
        "lanes_count"_.Bind(2), "vehicles_count"_.Bind(3),
        "before_merge_length"_.Bind(150.0), "converge_merge_length"_.Bind(80.0),
        "parallel_merge_length"_.Bind(80.0), "after_merge_length"_.Bind(150.0),
        "roundabout_radius"_.Bind(20.0), "roundabout_lanes"_.Bind(2));
  }
};

template <int N>
class NativeContinuousFns : public NativeBaseFns {
 public:
  static constexpr int kControls = N;
  template <typename Config>
  static decltype(auto) ActionSpec(const Config&) {
    return MakeDict("action"_.Bind(Spec<float>({N}, {-1.0, 1.0})));
  }
};

class NativeKinematics5Fns : public NativeBaseFns {
 public:
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    const float inf = std::numeric_limits<float>::infinity();
    return MakeDict("obs"_.Bind(Spec<float>({5, 5}, {-inf, inf})),
                    TerminationSpec(conf), "info:speed"_.Bind(Spec<float>({})),
                    "info:crashed"_.Bind(Spec<bool>({})));
  }

  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(MarkDiscrete(Spec<int>({-1}, {0, 4}))));
  }
};

class NativeKinematics7Action5Fns : public NativeBaseFns {
 public:
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    const float inf = std::numeric_limits<float>::infinity();
    return MakeDict("obs"_.Bind(Spec<float>({15, 7}, {-inf, inf})),
                    TerminationSpec(conf), "info:speed"_.Bind(Spec<float>({})),
                    "info:crashed"_.Bind(Spec<bool>({})));
  }

  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(MarkDiscrete(Spec<int>({-1}, {0, 4}))));
  }
};

class NativeKinematics7Action3Fns : public NativeBaseFns {
 public:
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    const float inf = std::numeric_limits<float>::infinity();
    return MakeDict("obs"_.Bind(Spec<float>({15, 7}, {-inf, inf})),
                    TerminationSpec(conf), "info:speed"_.Bind(Spec<float>({})),
                    "info:crashed"_.Bind(Spec<bool>({})));
  }

  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(MarkDiscrete(Spec<int>({-1}, {0, 2}))));
  }
};

class NativeKinematics8ContinuousFns : public NativeContinuousFns<2> {
 public:
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    const float inf = std::numeric_limits<float>::infinity();
    return MakeDict("obs"_.Bind(Spec<float>({5, 8}, {-inf, inf})),
                    TerminationSpec(conf), "info:speed"_.Bind(Spec<float>({})),
                    "info:crashed"_.Bind(Spec<bool>({})));
  }
};

template <int Horizon>
class NativeTTCFns : public NativeBaseFns {
 public:
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    return MakeDict("obs"_.Bind(Spec<float>({3, 3, Horizon}, {0.0, 1.0})),
                    TerminationSpec(conf), "info:speed"_.Bind(Spec<float>({})),
                    "info:crashed"_.Bind(Spec<bool>({})));
  }

  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict("action"_.Bind(MarkDiscrete(Spec<int>({-1}, {0, 4}))));
  }
};

class NativeGoalFns : public NativeContinuousFns<2> {
 public:
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    const double inf = std::numeric_limits<double>::infinity();
    return MakeDict("obs:observation"_.Bind(Spec<double>({6}, {-inf, inf})),
                    "obs:achieved_goal"_.Bind(Spec<double>({6}, {-inf, inf})),
                    "obs:desired_goal"_.Bind(Spec<double>({6}, {-inf, inf})),
                    TerminationSpec(conf), "info:speed"_.Bind(Spec<float>({})),
                    "info:crashed"_.Bind(Spec<bool>({})),
                    "info:is_success"_.Bind(Spec<bool>({})));
  }
};

constexpr int kLidarCells = 16;
constexpr double kLidarRange = 60;

class RandomRoadFns : public NativeContinuousFns<2> {
 public:
  static auto DefaultConfig() {
    return MakeDict(
        "scenario"_.Bind(std::string("random_road")),
        "simulation_frequency"_.Bind(15), "policy_frequency"_.Bind(1),
        "screen_width"_.Bind(1200), "screen_height"_.Bind(700),
        "max_timesteps"_.Bind(1000), "parking_seed"_.Bind(0),
        "curb_collision_reward"_.Bind(-10.0), "parking_reward"_.Bind(10.0),
        "timestep_reward"_.Bind(-0.01), "parking_score_threshold"_.Bind(0.7),
        "parking_score_weights"_.Bind(std::vector<double>{0.5, 1, 3}),
        "route_following_reward_scalar"_.Bind(0.1));
  }

  template <typename Config>
  static std::int64_t EpisodeLimit(const Config& conf) {
    const std::int64_t seconds = conf["max_timesteps"_];
    if (seconds < 0) {
      throw std::invalid_argument("max_timesteps must be nonnegative");
    }
    // RandomRoad truncates strictly after max_timesteps seconds.
    return seconds * PolicyFrequency(conf) + 1;
  }

  template <typename Config>
  static auto StateSpec(const Config& conf) {
    const auto& weights = conf["parking_score_weights"_];
    if (conf["parking_seed"_] < 0 || weights.size() != 3 ||
        std::any_of(
            weights.begin(), weights.end(),
            [](double w) { return !std::isfinite(w) || w < 0; })) {
      throw std::invalid_argument(
          "Expected a nonnegative parking_seed and "
          "three nonnegative parking_score_weights");
    }
    for (double value :
         {conf["curb_collision_reward"_], conf["parking_reward"_],
          conf["timestep_reward"_], conf["parking_score_threshold"_],
          conf["route_following_reward_scalar"_]}) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument(
            "RandomRoad reward parameters must be finite");
      }
    }
    const float inf = std::numeric_limits<float>::infinity();
    return MakeDict(
        "obs:lane_lidar"_.Bind(Spec<float>({kLidarCells, 2}, {-1, 1})),
        "obs:lidar"_.Bind(Spec<float>({kLidarCells, 2}, {-1, 1})),
        "obs:navigation"_.Bind(Spec<float>({3}, {{0, -1, -1}, {inf, 1, 1}})),
        "obs:relative_goal"_.Bind(Spec<float>({4}, {-inf, inf})),
        TerminationSpec(conf), "info:speed"_.Bind(Spec<float>({})),
        "info:crashed"_.Bind(Spec<bool>({})),
        "info:parked"_.Bind(Spec<bool>({})));
  }
};

class NativeAttributesFns : public NativeContinuousFns<1> {
 public:
  static decltype(auto) DefaultConfig() {
    return ConcatDict(
        NativeBaseFns::DefaultConfig(),
        MakeDict("state_noise"_.Bind(0.05), "derivative_noise"_.Bind(0.05)));
  }

  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    const double inf = std::numeric_limits<double>::infinity();
    return MakeDict(
        "obs:state"_.Bind(Spec<double>({4, 1}, {-inf, inf})),
        "obs:derivative"_.Bind(Spec<double>({4, 1}, {-inf, inf})),
        "obs:reference_state"_.Bind(Spec<double>({4, 1}, {-inf, inf})),
        TerminationSpec(conf));
  }
};

class NativeOccupancyFns : public NativeContinuousFns<1> {
 public:
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    const float inf = std::numeric_limits<float>::infinity();
    return MakeDict("obs"_.Bind(Spec<float>({2, 12, 12}, {-inf, inf})),
                    TerminationSpec(conf), "info:speed"_.Bind(Spec<float>({})),
                    "info:crashed"_.Bind(Spec<bool>({})));
  }
};

class NativeMultiAgentFns : public NativeBaseFns {
 public:
  static decltype(auto) DefaultConfig() {
    return ConcatDict(NativeBaseFns::DefaultConfig(),
                      MakeDict("terminate_on_any_crash"_.Bind(true)));
  }

  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    const float inf = std::numeric_limits<float>::infinity();
    // TODO(jiayi): Expose per-player termination for
    // intersection-multi-agent-v1/v2.
    // The official wrapper can return mixed terminal tuples such as
    // (false, true), while EnvPool's top-level done is env-level scalar.
    return MakeDict(
        "obs:players.obs"_.Bind(Spec<float>({-1, 15, 7}, {-inf, inf})),
        TerminationSpec(conf), "info:players.speed"_.Bind(Spec<float>({-1})),
        "info:players.crashed"_.Bind(Spec<bool>({-1})));
  }

  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    return MakeDict(
        "players.action"_.Bind(MarkDiscrete(Spec<int>({-1}, {0, 2}))));
  }
};

using NativeK5Spec = TimeLimitSpec<NativeKinematics5Fns>;
using NativeK75Spec = TimeLimitSpec<NativeKinematics7Action5Fns>;
using NativeK73Spec = TimeLimitSpec<NativeKinematics7Action3Fns>;
using NativeK8CSpec = TimeLimitSpec<NativeKinematics8ContinuousFns>;
using NativeTTC5Spec = TimeLimitSpec<NativeTTCFns<5>>;
using NativeTTC16Spec = TimeLimitSpec<NativeTTCFns<16>>;
using NativeGoalSpec = TimeLimitSpec<NativeGoalFns>;
using RandomRoadSpec = TimeLimitSpec<RandomRoadFns>;
using NativeAttributesSpec = TimeLimitSpec<NativeAttributesFns>;
using NativeOccupancySpec = TimeLimitSpec<NativeOccupancyFns>;
using NativeMultiAgentSpec = TimeLimitSpec<NativeMultiAgentFns>;

using NativeKinematics5EnvSpec = NativeK5Spec;
using NativeKinematics7Action5EnvSpec = NativeK75Spec;
using NativeKinematics7Action3EnvSpec = NativeK73Spec;
using NativeKinematics8ContinuousEnvSpec = NativeK8CSpec;
using NativeGoalEnvSpec = NativeGoalSpec;
using NativeAttributesEnvSpec = NativeAttributesSpec;
using NativeOccupancyEnvSpec = NativeOccupancySpec;
using NativeMultiAgentEnvSpec = NativeMultiAgentSpec;

template <typename SpecT>
class NativeTaskEnv : public TimeLimitEnv<SpecT>, public RenderableEnv {
 public:
  using Base = TimeLimitEnv<SpecT>;
  using Spec = typename Base::Spec;
  using State = typename Base::State;
  using Action = typename Base::Action;
  static constexpr bool kCheckFiniteActions = SpecT::EnvFnsType::kControls > 0;

  NativeTaskEnv(const Spec& spec, int env_id)
      : Base(spec, env_id),
        scenario_(spec.config["scenario"_]),
        simulation_frequency_(spec.config["simulation_frequency"_]),
        policy_frequency_(spec.config["policy_frequency"_]) {
    if (!SupportsScenario()) {
      throw std::invalid_argument("Scenario does not match this Highway task");
    }
  }

  void Reset() override {
    time_ = 0.0;
    if constexpr (std::is_same_v<SpecT, RandomRoadSpec>) {
      official_road_ = official::MakeRandomRoad(
          &this->gen_, this->spec_.config["parking_seed"_]);
    } else {
      ResetOfficialBackend();
    }
    if constexpr (std::is_same_v<SpecT, NativeMultiAgentSpec>) {
      WriteOfficialMultiAgentState(false);
    } else {
      WriteState(0.0f, false);
    }
  }

  void Step(const Action& action) override {
    if constexpr (std::is_same_v<SpecT, NativeMultiAgentSpec>) {
      StepOfficialMultiAgentIntersection(action);
    } else if constexpr (std::is_same_v<SpecT, NativeAttributesSpec>) {
      StepOfficialLaneKeeping(action);
    } else if constexpr (std::is_same_v<SpecT, NativeOccupancySpec>) {
      StepOfficialRacetrack(action);
    } else if constexpr (SpecT::EnvFnsType::kControls == 2) {
      StepOfficialContinuous(action);
    } else {
      StepOfficialDiscrete(action);
    }
  }

  [[nodiscard]] std::pair<int, int> RenderSize(int width,
                                               int height) const override {
    const int default_width = this->spec_.config["screen_width"_];
    const int default_height = this->spec_.config["screen_height"_];
    return {width > 0 ? width : default_width,
            height > 0 ? height : default_height};
  }

  void Render(int width, int height, int camera_id,
              unsigned char* rgb) override {
    (void)camera_id;
    if (!official_road_) {
      throw std::runtime_error("reset before rendering");
    }
    Fill(rgb, width, height, 100, 100, 100);
    const auto transform = OfficialRenderCamera(width, height);
    DrawOfficialRoad(rgb, width, height, transform);
    for (const auto& object : official_road_->objects) {
      DrawOfficialObject(rgb, width, height, transform, object);
    }
    for (const auto& vehicle : official_road_->vehicles) {
      DrawOfficialVehicle(rgb, width, height, transform, vehicle);
    }
    if constexpr (std::is_same_v<SpecT, RandomRoadSpec>) {
      DrawSensors(rgb, width, height, transform);
    }
  }

  [[nodiscard]] HighwayDebugState DebugState() const {
    if (!official_road_) {
      throw std::runtime_error("reset before inspecting the road");
    }
    HighwayDebugState state;
    state.scenario = scenario_;
    state.simulation_frequency = simulation_frequency_;
    state.policy_frequency = policy_frequency_;
    state.elapsed_step = this->CurrentStep();
    state.time = time_;
    const std::vector<official::LaneIndex> lane_indexes =
        official_road_->network.LaneIndexes();
    state.road_lanes.reserve(lane_indexes.size());
    for (const official::LaneIndex& lane_index : lane_indexes) {
      const official::Lane& source =
          official_road_->network.GetLane(lane_index);
      HighwayLaneDebugState lane;
      lane.from = lane_index.from;
      lane.to = lane_index.to;
      lane.index = lane_index.id;
      lane.kind = static_cast<int>(source.Kind());
      lane.start_x = source.Start().x;
      lane.start_y = source.Start().y;
      lane.end_x = source.End().x;
      lane.end_y = source.End().y;
      lane.center_x = source.Center().x;
      lane.center_y = source.Center().y;
      lane.width = source.Width();
      const auto line_types = source.LineTypes();
      lane.line_type0 = static_cast<int>(line_types[0]);
      lane.line_type1 = static_cast<int>(line_types[1]);
      lane.forbidden = source.Forbidden();
      lane.speed_limit = source.SpeedLimit();
      lane.priority = source.Priority();
      lane.amplitude = source.Amplitude();
      lane.pulsation = source.Pulsation();
      lane.phase = source.Phase();
      lane.radius = source.Radius();
      lane.start_phase = source.StartPhase();
      lane.end_phase = source.EndPhase();
      lane.clockwise = source.Clockwise();
      state.road_lanes.push_back(lane);
    }
    state.road_objects.reserve(official_road_->objects.size());
    for (const official::RoadObject& source : official_road_->objects) {
      HighwayRoadObjectDebugState object;
      object.kind = static_cast<int>(source.kind);
      object.x = source.position.x;
      object.y = source.position.y;
      object.heading = source.heading;
      object.speed = source.speed;
      object.length = source.length;
      object.width = source.width;
      object.collidable = source.collidable;
      object.solid = source.solid;
      object.check_collisions = source.check_collisions;
      object.crashed = source.crashed;
      object.hit = source.hit;
      state.road_objects.push_back(object);
    }
    state.vehicles.reserve(official_road_->vehicles.size());
    for (const official::Vehicle& source : official_road_->vehicles) {
      HighwayVehicleDebugState vehicle;
      vehicle.kind = static_cast<int>(source.kind);
      vehicle.lane_from = source.lane_index.from;
      vehicle.lane_to = source.lane_index.to;
      vehicle.lane_index = source.lane_index.id;
      vehicle.target_lane_from = source.target_lane_index.from;
      vehicle.target_lane_to = source.target_lane_index.to;
      vehicle.target_lane_index = source.target_lane_index.id;
      vehicle.speed_index = source.speed_index;
      vehicle.x = source.position.x;
      vehicle.y = source.position.y;
      vehicle.heading = source.heading;
      vehicle.speed = source.speed;
      vehicle.target_speed = source.target_speed;
      vehicle.target_speed0 = source.target_speeds[0];
      vehicle.target_speed1 = source.target_speeds[1];
      vehicle.target_speed2 = source.target_speeds[2];
      vehicle.has_goal = source.has_goal;
      vehicle.goal_x = source.goal_position.x;
      vehicle.goal_y = source.goal_position.y;
      vehicle.goal_heading = source.goal_heading;
      vehicle.goal_speed = source.goal_speed;
      vehicle.idm_delta = source.idm_delta;
      vehicle.timer = source.timer;
      vehicle.crashed = source.crashed;
      vehicle.on_road = official_road_->network.GetLane(source.lane_index)
                            .OnLane(source.position);
      vehicle.check_collisions = source.check_collisions;
      vehicle.enable_lane_change = source.enable_lane_change;
      vehicle.route_from.reserve(source.route.size());
      vehicle.route_to.reserve(source.route.size());
      vehicle.route_id.reserve(source.route.size());
      for (const official::LaneIndex& lane_index : source.route) {
        vehicle.route_from.push_back(lane_index.from);
        vehicle.route_to.push_back(lane_index.to);
        vehicle.route_id.push_back(lane_index.id);
      }
      state.vehicles.push_back(vehicle);
    }
    return state;
  }

 private:
  std::string scenario_;
  int simulation_frequency_;
  int policy_frequency_;
  double time_{0.0};
  std::optional<official::Road> official_road_;
  int official_ego_index_{0};
  int official_player_count_{1};
  int official_last_action_{1};
  double official_last_continuous_action_norm_{0.0};
  official::LaneIndex official_active_lane_index_{"c", "d", 0};

  [[nodiscard]] bool SupportsScenario() const {
    return (std::is_same_v<SpecT, NativeK5Spec> &&
            (IsMergeScenario() || IsRoundaboutScenario())) ||
           (std::is_same_v<SpecT, NativeK75Spec> && scenario_ == "exit") ||
           (std::is_same_v<SpecT, NativeK73Spec> &&
            scenario_ == "intersection") ||
           (std::is_same_v<SpecT, NativeK8CSpec> &&
            scenario_ == "intersection_continuous") ||
           (std::is_same_v<SpecT, NativeMultiAgentSpec> &&
            scenario_ == "intersection_multi") ||
           (std::is_same_v<SpecT, NativeTTC5Spec> && scenario_ == "two_way") ||
           (std::is_same_v<SpecT, NativeTTC16Spec> && scenario_ == "u_turn") ||
           (std::is_same_v<SpecT, NativeAttributesSpec> &&
            scenario_ == "lane_keeping") ||
           (std::is_same_v<SpecT, NativeGoalSpec> && IsParkingScenario()) ||
           (std::is_same_v<SpecT, RandomRoadSpec> &&
            scenario_ == "random_road") ||
           (std::is_same_v<SpecT, NativeOccupancySpec> &&
            (scenario_ == "racetrack" || scenario_ == "racetrack_oval" ||
             scenario_ == "racetrack_large"));
  }

  [[nodiscard]] bool IsParkingScenario() const {
    return scenario_ == "parking" || scenario_ == "parking_action_repeat" ||
           scenario_ == "parking_parked";
  }

  [[nodiscard]] bool IsMergeScenario() const {
    return scenario_ == "merge" || scenario_ == "merge_generic";
  }

  [[nodiscard]] bool IsRoundaboutScenario() const {
    return scenario_ == "roundabout" || scenario_ == "roundabout_generic";
  }

  [[nodiscard]] official::Vehicle& OfficialEgo() {
    return official_road_->vehicles[official_ego_index_];
  }

  [[nodiscard]] const official::Vehicle& OfficialEgo() const {
    return official_road_->vehicles[official_ego_index_];
  }

  [[nodiscard]] official::Vehicle& OfficialPlayer(int player) {
    return official_road_->vehicles[player];
  }

  [[nodiscard]] const official::Vehicle& OfficialPlayer(int player) const {
    return official_road_->vehicles[player];
  }

  void ResetOfficialBackend() {
    const bool connected =
        this->spec_.config["neighbour_vehicles_connected_lanes"_];
    official_player_count_ = 1;
    if (IsParkingScenario()) {
      official_road_ = official::MakeParkingRoad();
      std::uniform_int_distribution<int> spot_dist(0, 27);
      const double heading = Uniform(&this->gen_, 0.0, 2.0 * kPi);
      official_ego_index_ = official::ResetParkingVehicles(
          &*official_road_, 0.0, heading, spot_dist(this->gen_),
          scenario_ == "parking_parked");
    } else if (scenario_ == "exit") {
      official_road_ = official::MakeExitRoad();
      official_ego_index_ =
          official::ResetExitVehicles(&*official_road_, &this->gen_);
    } else if (scenario_ == "intersection" ||
               scenario_ == "intersection_continuous") {
      official_road_ = official::MakeIntersectionRoad();
      official_road_->connected_lane_neighbors = connected;
      official_ego_index_ = official::ResetIntersectionVehicles(
          &*official_road_, &this->gen_, 1, simulation_frequency_);
    } else if (scenario_ == "intersection_multi") {
      official_road_ = official::MakeIntersectionRoad();
      official_road_->connected_lane_neighbors = connected;
      official_ego_index_ = official::ResetIntersectionVehicles(
          &*official_road_, &this->gen_, 2, simulation_frequency_);
      official_player_count_ = 2;
    } else if (scenario_ == "lane_keeping") {
      official_road_ = official::MakeLaneKeepingRoad();
      official_ego_index_ = official::ResetLaneKeepingVehicle(&*official_road_);
      official_active_lane_index_ = {"c", "d", 0};
    } else if (scenario_.find("racetrack") == 0) {
      official_road_ = official::MakeRacetrackRoad(scenario_);
      official_ego_index_ =
          official::ResetRacetrackVehicles(&*official_road_, &this->gen_);
      official_active_lane_index_ = OfficialEgo().lane_index;
    } else if (IsRoundaboutScenario()) {
      if (scenario_ == "roundabout_generic") {
        official_road_ = official::MakeRoundaboutGenericRoad(
            this->spec_.config["roundabout_radius"_],
            this->spec_.config["roundabout_lanes"_]);
        official_ego_index_ = official::ResetRoundaboutGenericVehicles(
            &*official_road_, this->spec_.config["vehicles_count"_],
            &this->gen_);
      } else {
        official_road_ = official::MakeRoundaboutRoad();
        official_ego_index_ =
            official::ResetRoundaboutVehicles(&*official_road_, &this->gen_);
      }
    } else if (scenario_ == "two_way") {
      official_road_ = official::MakeTwoWayRoad();
      official_ego_index_ =
          official::ResetTwoWayVehicles(&*official_road_, &this->gen_);
    } else if (scenario_ == "u_turn") {
      official_road_ = official::MakeUTurnRoad();
      official_ego_index_ =
          official::ResetUTurnVehicles(&*official_road_, &this->gen_);
    } else if (scenario_ == "merge_generic") {
      const int lanes = this->spec_.config["lanes_count"_];
      const double before = this->spec_.config["before_merge_length"_];
      const double converge = this->spec_.config["converge_merge_length"_];
      const double parallel = this->spec_.config["parallel_merge_length"_];
      official_road_ = official::MakeMergeGenericRoad(
          lanes, before, converge, parallel,
          this->spec_.config["after_merge_length"_]);
      official_ego_index_ = official::ResetMergeGenericVehicles(
          &*official_road_, lanes, this->spec_.config["vehicles_count"_],
          before + converge + parallel, &this->gen_);
    } else {
      official_road_ = official::MakeMergeRoad();
      const double p0 = Uniform(&this->gen_, -5.0, 5.0);
      const double p1 = Uniform(&this->gen_, -5.0, 5.0);
      const double p2 = Uniform(&this->gen_, -5.0, 5.0);
      const double v0 = Uniform(&this->gen_, -1.0, 1.0);
      const double v1 = Uniform(&this->gen_, -1.0, 1.0);
      const double v2 = Uniform(&this->gen_, -1.0, 1.0);
      official_ego_index_ = official::ResetMergeVehicles(&*official_road_, p0,
                                                         p1, p2, v0, v1, v2);
    }
    official_road_->connected_lane_neighbors = connected;
    official_last_action_ = 1;
    official_last_continuous_action_norm_ = 0.0;
  }

  void StepOfficialDiscrete(const Action& action) {
    const int index = ClipInt(static_cast<int>(action["action"_]), 0, 4);
    official_last_action_ = scenario_ == "intersection"
                                ? IntersectionLongitudinalAction(index)
                                : index;
    official::ActMDP(&OfficialEgo(), official_road_->network,
                     ToMetaAction(official_last_action_));
    StepOfficialRoadFrames();
    const bool terminated =
        OfficialEgo().crashed ||
        (IsMergeScenario() &&
         OfficialEgo().position.x >
             (scenario_ == "merge_generic"
                  ? this->spec_.config["before_merge_length"_] +
                        this->spec_.config["converge_merge_length"_] +
                        this->spec_.config["parallel_merge_length"_] +
                        this->spec_.config["after_merge_length"_] - 90.0
                  : 370.0)) ||
        (scenario_ == "intersection" &&
         OfficialIntersectionArrived(OfficialEgo()));
    WriteState(static_cast<float>(OfficialReward()), terminated);
    UpdateOfficialTraffic();
  }

  void StepOfficialMultiAgentIntersection(const Action& action) {
    for (int player = 0; player < official_player_count_; ++player) {
      const int index =
          ClipInt(static_cast<int>(action["players.action"_][player]), 0, 2);
      official::ActMDP(&OfficialPlayer(player), official_road_->network,
                       ToMetaAction(IntersectionLongitudinalAction(index)));
    }
    StepOfficialRoadFrames();
    bool any_player_crashed = false;
    bool all_players_arrived = true;
    bool all_players_done = true;
    for (int player = 0; player < official_player_count_; ++player) {
      const auto& vehicle = OfficialPlayer(player);
      const bool arrived = OfficialIntersectionArrived(vehicle);
      any_player_crashed = any_player_crashed || vehicle.crashed;
      all_players_arrived = all_players_arrived && arrived;
      all_players_done = all_players_done && (vehicle.crashed || arrived);
    }
    // v0 reports joint termination; v1/v2 expose each player's termination.
    const bool terminated = this->spec_.config["terminate_on_any_crash"_]
                                ? any_player_crashed || all_players_arrived
                                : all_players_done;
    WriteOfficialMultiAgentState(terminated);
    UpdateOfficialTraffic();
  }

  void StepOfficialLaneKeeping(const Action& action) {
    official::LowLevelAction low_level;
    const double steering = ClippedContinuousAction(action, 0);
    official_last_continuous_action_norm_ = std::abs(steering);
    low_level.steering = OfficialContinuousMap(steering, -kPi / 3.0, kPi / 3.0);
    low_level.acceleration = 0.0;
    OfficialEgo().Act(low_level);

    State state = this->Transition(0, false);
    WriteOfficialAttributes(&state);

    const double dt = 1.0 / static_cast<double>(simulation_frequency_);
    OfficialBicycleStep(&OfficialEgo(), dt);
    time_ += 1.0 / static_cast<double>(policy_frequency_);
    state["reward"_] = static_cast<float>(OfficialLaneKeepingReward());
  }

  void StepOfficialRacetrack(const Action& action) {
    official::LowLevelAction low_level;
    const double steering = ClippedContinuousAction(action, 0);
    official_last_continuous_action_norm_ = std::abs(steering);
    low_level.steering = OfficialContinuousMap(steering, -kPi / 4.0, kPi / 4.0);
    low_level.acceleration = 0.0;
    OfficialEgo().Act(low_level);

    StepOfficialRoadFrames();
    const bool terminated =
        OfficialEgo().crashed || !OfficialOnRoad(OfficialEgo());
    WriteState(static_cast<float>(OfficialRacetrackReward()), terminated);
  }

  void StepOfficialContinuous(const Action& action) {
    constexpr double kLimit =
        std::is_same_v<SpecT, NativeK8CSpec> ? kPi / 3 : kPi / 4;
    official::LowLevelAction low_level;
    low_level.acceleration =
        OfficialContinuousMap(ClippedContinuousAction(action, 0), -5.0, 5.0);
    low_level.steering = OfficialContinuousMap(
        ClippedContinuousAction(action, 1), -kLimit, kLimit);
    OfficialEgo().Act(low_level);
    StepOfficialRoadFrames();
    if constexpr (std::is_same_v<SpecT, RandomRoadSpec>) {
      const auto [reward, ended] = RandomRoadReward();
      WriteState(static_cast<float>(reward), ended);
    } else if constexpr (std::is_same_v<SpecT, NativeGoalSpec>) {
      WriteState(static_cast<float>(OfficialParkingReward()),
                 OfficialEgo().crashed || OfficialParkingSuccess());
    } else {
      WriteState(
          static_cast<float>(OfficialIntersectionReward(OfficialEgo())),
          OfficialEgo().crashed || OfficialIntersectionArrived(OfficialEgo()));
      UpdateOfficialTraffic();
    }
  }

  void UpdateOfficialTraffic() {
    if (scenario_.find("intersection") == 0) {
      // IntersectionEnv returns the pre-spawn observation, then updates
      // traffic.
      official::UpdateIntersectionTraffic(
          &*official_road_, &this->gen_, official_player_count_,
          this->spec_.config["spawn_probability"_]);
    }
  }

  void StepOfficialRoadFrames() {
    const int frames = std::max(1, simulation_frequency_ / policy_frequency_);
    const double dt = 1.0 / static_cast<double>(simulation_frequency_);
    for (int frame = 0; frame < frames; ++frame) {
      official_road_->Act();
      official_road_->Step(dt);
    }
    time_ += 1.0 / static_cast<double>(policy_frequency_);
  }

  [[nodiscard]] double ClippedContinuousAction(const Action& action,
                                               int index) const {
    return Clip(action["action"_][index], -1.0, 1.0);
  }

  [[nodiscard]] static int IntersectionLongitudinalAction(int action_id) {
    if (action_id == 0) {
      return 4;
    }
    if (action_id == 2) {
      return 3;
    }
    return 1;
  }

  [[nodiscard]] static double OfficialContinuousMap(double value, double low,
                                                    double high) {
    const float value32 = static_cast<float>(value);
    const float low32 = static_cast<float>(low);
    const float high32 = static_cast<float>(high);
    return static_cast<double>(low32 + (high32 - low32) * (value32 - -1.0f) /
                                           (1.0f - -1.0f));
  }

  [[nodiscard]] double OfficialReward() const {
    const official::Vehicle& ego = OfficialEgo();
    if (scenario_ == "intersection") {
      return OfficialIntersectionReward(ego);
    }
    if (scenario_ == "two_way") {
      const std::vector<official::LaneIndex> neighbours =
          official_road_->network.AllSideLanes(ego.lane_index);
      const double high_speed_reward =
          static_cast<double>(ego.speed_index) /
          static_cast<double>(ego.target_speeds.size() - 1);
      const double left_lane_reward =
          (static_cast<double>(neighbours.size() - 1) -
           static_cast<double>(ego.target_lane_index.id)) /
          static_cast<double>(std::max<int>(neighbours.size() - 1, 1));
      return 0.8 * high_speed_reward + 0.2 * left_lane_reward;
    }
    if (scenario_ == "u_turn") {
      const std::vector<official::LaneIndex> neighbours =
          official_road_->network.AllSideLanes(ego.lane_index);
      const double lane_reward =
          static_cast<double>(ego.lane_index.id) /
          static_cast<double>(std::max<int>(neighbours.size() - 1, 1));
      const double speed_reward =
          Clip(LMap(ego.speed, 8.0, 24.0, 0.0, 1.0), 0.0, 1.0);
      const double on_road_reward =
          official_road_->network.GetLane(ego.lane_index).OnLane(ego.position)
              ? 1.0
              : 0.0;
      const double weighted = -1.0 * static_cast<double>(ego.crashed) +
                              0.1 * lane_reward + 0.4 * speed_reward;
      return LMap(weighted, -1.0, 0.5, 0.0, 1.0) * on_road_reward;
    }
    if (IsRoundaboutScenario()) {
      const double high_speed_reward =
          static_cast<double>(ego.speed_index) /
          static_cast<double>(ego.target_speeds.size() - 1);
      const double lane_change_reward = static_cast<double>(
          official_last_action_ == 0 || official_last_action_ == 2);
      const double on_road_reward =
          official_road_->network.GetLane(ego.lane_index).OnLane(ego.position)
              ? 1.0
              : 0.0;
      const double weighted = -1.0 * static_cast<double>(ego.crashed) +
                              0.2 * high_speed_reward +
                              -0.05 * lane_change_reward;
      return LMap(weighted, -1.0, 0.2, 0.0, 1.0) * on_road_reward;
    }
    if (scenario_ == "exit") {
      const bool success =
          (ego.target_lane_index.from == "1" &&
           ego.target_lane_index.to == "2" && ego.target_lane_index.id == 6) ||
          (ego.target_lane_index.from == "2" &&
           ego.target_lane_index.to == "exit" && ego.target_lane_index.id == 0);
      const double scaled_speed =
          Clip(LMap(ego.speed, 20.0, 30.0, 0.0, 1.0), 0.0, 1.0);
      const double weighted =
          1.0 * static_cast<double>(success) + 0.1 * scaled_speed;
      return Clip(LMap(weighted, 0.0, 1.0, 0.0, 1.0), 0.0, 1.0);
    }
    const double scaled_speed = LMap(ego.speed, 20.0, 30.0, 0.0, 1.0);
    double merging_speed_reward = 0.0;
    for (const official::Vehicle& vehicle : official_road_->vehicles) {
      if (vehicle.lane_index.from == "b" && vehicle.lane_index.to == "c" &&
          vehicle.lane_index.id == 2 &&
          vehicle.kind != official::VehicleKind::kVehicle) {
        merging_speed_reward +=
            (vehicle.target_speed - vehicle.speed) / vehicle.target_speed;
      }
    }
    const double weighted =
        -1.0 * static_cast<double>(ego.crashed) +
        0.1 * static_cast<double>(ego.lane_index.id) + 0.2 * scaled_speed +
        -0.05 * static_cast<double>(official_last_action_ == 0 ||
                                    official_last_action_ == 2) +
        -0.5 * merging_speed_reward;
    return LMap(weighted, -1.0 + -0.5, 0.2 + 0.1, 0.0, 1.0);
  }

  [[nodiscard]] double OfficialIntersectionReward(
      const official::Vehicle& vehicle) const {
    if (OfficialIntersectionArrived(vehicle)) {
      return 1.0;
    }
    const double speed_reward =
        Clip(LMap(vehicle.speed, 7.0, 9.0, 0.0, 1.0), 0.0, 1.0);
    const bool on_road = official_road_->network.GetLane(vehicle.lane_index)
                             .OnLane(vehicle.position);
    return (-5.0 * static_cast<double>(vehicle.crashed) + speed_reward) *
           static_cast<double>(on_road);
  }

  [[nodiscard]] bool OfficialOnRoad(const official::Vehicle& vehicle) const {
    return official_road_->network.GetLane(vehicle.lane_index)
        .OnLane(vehicle.position);
  }

  [[nodiscard]] double OfficialLaneKeepingReward() const {
    const official::Lane& lane =
        official_road_->network.GetLane(official_active_lane_index_);
    const double lateral =
        lane.LocalCoordinates(OfficialEgo().position).lateral;
    return 1.0 - std::pow(lateral / lane.Width(), 2.0);
  }

  [[nodiscard]] double OfficialRacetrackReward() const {
    const official::Vehicle& ego = OfficialEgo();
    const official::Lane& lane =
        official_road_->network.GetLane(ego.lane_index);
    const double lateral = lane.LocalCoordinates(ego.position).lateral;
    const double lane_centering_reward = 1.0 / (1.0 + 4.0 * lateral * lateral);
    const double weighted = lane_centering_reward -
                            0.3 * official_last_continuous_action_norm_ -
                            static_cast<double>(ego.crashed);
    const double normalized = LMap(weighted, -1.0, 1.0, 0.0, 1.0);
    return normalized * static_cast<double>(OfficialOnRoad(ego));
  }

  [[nodiscard]] std::array<double, 6> OfficialBicycleDerivative(
      const official::Vehicle& vehicle,
      const std::array<double, 6>& state) const {
    constexpr double mass = 1.0;
    constexpr double length_a = official::kVehicleLength / 2.0;
    constexpr double length_b = official::kVehicleLength / 2.0;
    constexpr double inertia_z =
        (official::kVehicleLength * official::kVehicleLength +
         official::kVehicleWidth * official::kVehicleWidth) /
        12.0;
    constexpr double friction_front = 15.0 * mass;
    constexpr double friction_rear = 15.0 * mass;

    const double heading = state[2];
    double speed = state[3];
    const double lateral_speed = state[4];
    const double yaw_rate = state[5];
    const double delta_f = vehicle.action.steering;
    const double theta_vf =
        std::atan2(lateral_speed + length_a * yaw_rate, speed);
    const double theta_vr =
        std::atan2(lateral_speed - length_b * yaw_rate, speed);
    double f_yf = 2.0 * friction_front * (delta_f - theta_vf);
    double f_yr = 2.0 * friction_rear * (0.0 - theta_vr);
    if (std::abs(speed) < 1.0) {
      f_yf = -mass * lateral_speed - inertia_z / length_a * yaw_rate;
      f_yr = -mass * lateral_speed + inertia_z / length_a * yaw_rate;
    }
    const double d_lateral_speed =
        1.0 / mass * (f_yf + f_yr) - yaw_rate * speed;
    const double d_yaw_rate =
        1.0 / inertia_z * (length_a * f_yf - length_b * f_yr);
    const double c = std::cos(heading);
    const double s = std::sin(heading);
    const double speed_x = c * speed - s * lateral_speed;
    const double speed_y = s * speed + c * lateral_speed;
    return {speed_x,         speed_y,   yaw_rate, vehicle.action.acceleration,
            d_lateral_speed, d_yaw_rate};
  }

  void OfficialBicycleStep(official::Vehicle* vehicle, double dt) {
    vehicle->action.steering =
        Clip(vehicle->action.steering, -kPi / 2.0, kPi / 2.0);
    vehicle->yaw_rate = Clip(vehicle->yaw_rate, -2.0 * kPi, 2.0 * kPi);
    const std::array<double, 6> state0{
        vehicle->position.x, vehicle->position.y,    vehicle->heading,
        vehicle->speed,      vehicle->lateral_speed, vehicle->yaw_rate};
    const double half_dt = dt / 2.0;
    const std::array<double, 6> k1 =
        OfficialBicycleDerivative(*vehicle, state0);
    std::array<double, 6> state1;
    for (int i = 0; i < 6; ++i) {
      state1[i] = state0[i] + k1[i] * half_dt;
    }
    const std::array<double, 6> k2 =
        OfficialBicycleDerivative(*vehicle, state1);
    std::array<double, 6> state2;
    for (int i = 0; i < 6; ++i) {
      state2[i] = state0[i] + k2[i] * half_dt;
    }
    const std::array<double, 6> k3 =
        OfficialBicycleDerivative(*vehicle, state2);
    std::array<double, 6> state3;
    for (int i = 0; i < 6; ++i) {
      state3[i] = state0[i] + k3[i] * dt;
    }
    const std::array<double, 6> k4 =
        OfficialBicycleDerivative(*vehicle, state3);
    std::array<double, 6> new_state;
    for (int i = 0; i < 6; ++i) {
      new_state[i] =
          state0[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    vehicle->position = {new_state[0], new_state[1]};
    vehicle->heading = new_state[2];
    vehicle->speed = new_state[3];
    vehicle->lateral_speed = new_state[4];
    vehicle->yaw_rate = new_state[5];
    vehicle->UpdateLane(official_road_->network);
  }

  [[nodiscard]] std::array<double, 6> OfficialParkingAchievedGoal() const {
    const official::Vehicle& ego = OfficialEgo();
    return {ego.position.x / 100.0, ego.position.y / 100.0,
            ego.Velocity().x / 5.0, ego.Velocity().y / 5.0,
            std::cos(ego.heading),  std::sin(ego.heading)};
  }

  [[nodiscard]] std::array<double, 6> OfficialParkingDesiredGoal() const {
    const official::Vehicle& ego = OfficialEgo();
    return {ego.goal_position.x / 100.0, ego.goal_position.y / 100.0, 0.0, 0.0,
            std::cos(ego.goal_heading),  std::sin(ego.goal_heading)};
  }

  [[nodiscard]] double OfficialParkingComputeReward() const {
    const std::array<double, 6> achieved = OfficialParkingAchievedGoal();
    const std::array<double, 6> desired = OfficialParkingDesiredGoal();
    constexpr std::array<double, 6> weights{1.0, 0.3, 0.0, 0.0, 0.02, 0.02};
    double weighted_distance = 0.0;
    for (int i = 0; i < 6; ++i) {
      weighted_distance += weights[i] * std::abs(achieved[i] - desired[i]);
    }
    return -std::sqrt(weighted_distance);
  }

  [[nodiscard]] double OfficialParkingReward() const {
    return OfficialParkingComputeReward() +
           -5.0 * static_cast<double>(OfficialEgo().crashed);
  }

  std::pair<double, bool> RandomRoadReward() {
    auto& ego = OfficialEgo();
    const auto& c = this->spec_.config;
    const double cost = c["timestep_reward"_];
    if (official_road_->TouchesCurb(ego)) {
      ego.crashed = true;
      const double remaining = c["max_timesteps"_] + 1.0 - time_;
      return {c["curb_collision_reward"_] + std::min(remaining * cost, 0.0),
              true};
    }
    const auto delta = ego.goal_position - ego.position;
    const double distance = Norm(delta);
    const auto& w = c["parking_score_weights"_];
    const double alignment =
        1 - std::abs(std::cos(ego.heading - ego.goal_heading));
    const double score = std::sqrt(
        w[0] * distance + w[1] * std::abs(ego.speed) + w[2] * alignment);
    if (score < c["parking_score_threshold"_]) {
      return {c["parking_reward"_], true};
    }
    const double progress =
        distance == 0 ? 0 : Dot(delta, ego.Velocity()) / distance;
    return {cost + c["route_following_reward_scalar"_] * progress, false};
  }

  [[nodiscard]] bool OfficialParkingSuccess() const {
    return OfficialParkingComputeReward() > -0.12;
  }

  [[nodiscard]] bool OfficialIntersectionArrived(
      const official::Vehicle& ego) const {
    if (ego.lane_index.from.rfind("il", 0) != 0 ||
        ego.lane_index.to.rfind("o", 0) != 0) {
      return false;
    }
    const official::Lane& lane =
        official_road_->network.GetLane(ego.lane_index);
    return lane.LocalCoordinates(ego.position).longitudinal >= 25.0;
  }

  void WriteOfficialMultiAgentState(bool terminated) {
    State state = this->Transition(0, terminated, official_player_count_);
    auto obs = state["obs:players.obs"_];
    official::KinematicObservationConfig config;
    config.vehicles_count = 15;
    config.features = {
        official::KinematicFeature::kPresence,
        official::KinematicFeature::kX,
        official::KinematicFeature::kY,
        official::KinematicFeature::kVx,
        official::KinematicFeature::kVy,
        official::KinematicFeature::kCosH,
        official::KinematicFeature::kSinH,
    };
    config.absolute = true;
    config.x_min = -100.0;
    config.x_max = 100.0;
    config.y_min = -100.0;
    config.y_max = 100.0;
    config.vx_min = -20.0;
    config.vx_max = 20.0;
    config.vy_min = -20.0;
    config.vy_max = 20.0;
    config.include_obstacles = false;
    for (int player = 0; player < official_player_count_; ++player) {
      const official::Vehicle& vehicle = OfficialPlayer(player);
      const std::vector<float> rows =
          official::ObserveKinematics(*official_road_, vehicle, config);
      for (int r = 0; r < 15; ++r) {
        for (int c = 0; c < 7; ++c) {
          obs(player, r, c) = rows[7 * r + c];
        }
      }
      if (this->CurrentStep() > 0) {
        state["reward"_][player] =
            static_cast<float>(OfficialIntersectionReward(vehicle));
      }
      state["info:players.speed"_][player] = static_cast<float>(vehicle.speed);
      state["info:players.crashed"_][player] = vehicle.crashed;
    }
  }

  void WriteState(float reward, bool terminated) {
    auto state = this->Transition(reward, terminated);
    if constexpr (std::is_same_v<SpecT, NativeK5Spec>) {
      WriteOfficialKinematics(&state);
    } else if constexpr (std::is_same_v<SpecT, NativeK75Spec>) {
      WriteOfficialExitKinematics(&state);
    } else if constexpr (std::is_same_v<SpecT, NativeK73Spec>) {
      WriteOfficialIntersectionKinematics(&state);
    } else if constexpr (std::is_same_v<SpecT, NativeK8CSpec>) {
      WriteOfficialIntersectionContinuousKinematics(&state);
    } else if constexpr (std::is_same_v<SpecT, NativeGoalSpec>) {
      WriteOfficialGoal(&state);
    } else if constexpr (std::is_same_v<SpecT, NativeAttributesSpec>) {
      WriteOfficialAttributes(&state);
    } else if constexpr (std::is_same_v<SpecT, NativeOccupancySpec>) {
      WriteOfficialOccupancy(&state);
    } else if constexpr (std::is_same_v<SpecT, NativeTTC5Spec>) {
      WriteOfficialTTC<5>(&state);
    } else if constexpr (std::is_same_v<SpecT, NativeTTC16Spec>) {
      WriteOfficialTTC<16>(&state);
    } else if constexpr (std::is_same_v<SpecT, RandomRoadSpec>) {
      WriteRandomRoad(&state, terminated && !OfficialEgo().crashed);
    }
  }

  void WriteOfficialKinematics(State* state) {
    official::KinematicObservationConfig config;
    config.vehicles_count = 5;
    config.features = {
        official::KinematicFeature::kPresence, official::KinematicFeature::kX,
        official::KinematicFeature::kY,        official::KinematicFeature::kVx,
        official::KinematicFeature::kVy,
    };
    if (IsRoundaboutScenario()) {
      config.absolute = true;
      config.x_min = -100.0;
      config.x_max = 100.0;
      config.y_min = -100.0;
      config.y_max = 100.0;
      config.vx_min = -15.0;
      config.vx_max = 15.0;
      config.vy_min = -15.0;
      config.vy_max = 15.0;
    } else if (IsMergeScenario()) {
      config.y_min = -2.0 * kLaneWidth;
      config.y_max = 2.0 * kLaneWidth;
    }
    const std::vector<float> rows =
        official::ObserveKinematics(*official_road_, OfficialEgo(), config);
    auto obs = (*state)["obs"_];
    for (int r = 0; r < 5; ++r) {
      for (int c = 0; c < 5; ++c) {
        obs(r, c) = rows[5 * r + c];
      }
    }
    (*state)["info:speed"_] = static_cast<float>(OfficialEgo().speed);
    (*state)["info:crashed"_] = OfficialEgo().crashed;
  }

  void WriteOfficialExitKinematics(State* state) {
    official::KinematicObservationConfig config;
    config.vehicles_count = 15;
    config.features = {
        official::KinematicFeature::kPresence,
        official::KinematicFeature::kX,
        official::KinematicFeature::kY,
        official::KinematicFeature::kVx,
        official::KinematicFeature::kVy,
        official::KinematicFeature::kCosH,
        official::KinematicFeature::kSinH,
    };
    config.clip = false;
    config.y_min = -24.0;
    config.y_max = 24.0;
    const official::Lane& exit_pre_lane =
        official_road_->network.GetLane({"1", "2", 6});
    config.ego_x_override =
        exit_pre_lane.LocalCoordinates(OfficialEgo().position).longitudinal;
    const std::vector<float> rows =
        official::ObserveKinematics(*official_road_, OfficialEgo(), config);
    auto obs = (*state)["obs"_];
    for (int r = 0; r < 15; ++r) {
      for (int c = 0; c < 7; ++c) {
        obs(r, c) = rows[7 * r + c];
      }
    }
    (*state)["info:speed"_] = static_cast<float>(OfficialEgo().speed);
    (*state)["info:crashed"_] = OfficialEgo().crashed;
  }

  void WriteOfficialIntersectionKinematics(State* state) {
    official::KinematicObservationConfig config;
    config.vehicles_count = 15;
    config.features = {
        official::KinematicFeature::kPresence,
        official::KinematicFeature::kX,
        official::KinematicFeature::kY,
        official::KinematicFeature::kVx,
        official::KinematicFeature::kVy,
        official::KinematicFeature::kCosH,
        official::KinematicFeature::kSinH,
    };
    config.absolute = true;
    config.x_min = -100.0;
    config.x_max = 100.0;
    config.y_min = -100.0;
    config.y_max = 100.0;
    config.vx_min = -20.0;
    config.vx_max = 20.0;
    config.vy_min = -20.0;
    config.vy_max = 20.0;
    config.include_obstacles = false;
    const std::vector<float> rows =
        official::ObserveKinematics(*official_road_, OfficialEgo(), config);
    auto obs = (*state)["obs"_];
    for (int r = 0; r < 15; ++r) {
      for (int c = 0; c < 7; ++c) {
        obs(r, c) = rows[7 * r + c];
      }
    }
    (*state)["info:speed"_] = static_cast<float>(OfficialEgo().speed);
    (*state)["info:crashed"_] = OfficialEgo().crashed;
  }

  void WriteOfficialIntersectionContinuousKinematics(State* state) {
    official::KinematicObservationConfig config;
    config.vehicles_count = 5;
    config.features = {
        official::KinematicFeature::kPresence,
        official::KinematicFeature::kX,
        official::KinematicFeature::kY,
        official::KinematicFeature::kVx,
        official::KinematicFeature::kVy,
        official::KinematicFeature::kLongOff,
        official::KinematicFeature::kLatOff,
        official::KinematicFeature::kAngOff,
    };
    config.absolute = true;
    config.x_min = -100.0;
    config.x_max = 100.0;
    config.y_min = -100.0;
    config.y_max = 100.0;
    config.vx_min = -20.0;
    config.vx_max = 20.0;
    config.vy_min = -20.0;
    config.vy_max = 20.0;
    config.include_obstacles = false;
    const std::vector<float> rows =
        official::ObserveKinematics(*official_road_, OfficialEgo(), config);
    auto obs = (*state)["obs"_];
    for (int r = 0; r < 5; ++r) {
      for (int c = 0; c < 8; ++c) {
        obs(r, c) = rows[8 * r + c];
      }
    }
    (*state)["info:speed"_] = static_cast<float>(OfficialEgo().speed);
    (*state)["info:crashed"_] = OfficialEgo().crashed;
  }

  template <int Horizon>
  void WriteOfficialTTC(State* state) {
    const std::vector<float> rows = official::ObserveTimeToCollision(
        *official_road_, OfficialEgo(),
        1.0 / static_cast<double>(policy_frequency_),
        static_cast<double>(Horizon));
    auto obs = (*state)["obs"_];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < Horizon; ++k) {
          obs(i, j, k) = rows[(i * 3 + j) * Horizon + k];
        }
      }
    }
    (*state)["info:speed"_] = static_cast<float>(OfficialEgo().speed);
    (*state)["info:crashed"_] = OfficialEgo().crashed;
  }

  [[nodiscard]] std::pair<official::Vec2, double> LaneRay(int index) const {
    const auto& ego = OfficialEgo();
    const double angle = ego.heading + 2 * kPi * index / kLidarCells;
    const official::Vec2 ray{std::cos(angle), std::sin(angle)};
    return {ray, official_road_->CurbDistance(ego.position, ray, kLidarRange)};
  }

  void WriteRandomRoad(State* state, bool parked) {
    const auto& ego = OfficialEgo();
    const auto delta = ego.goal_position - ego.position;
    const auto facing = ego.Direction();
    const double bearing = std::atan2(delta.y, delta.x) - ego.heading;
    auto nav = (*state)["obs:navigation"_];
    nav[0] = Norm(delta) / 100;
    nav[1] = std::cos(bearing);
    nav[2] = std::sin(bearing);
    auto goal = (*state)["obs:relative_goal"_];
    goal[0] = Dot(delta, facing) / 100;
    goal[1] = Dot(delta, {-facing.y, facing.x}) / 100;
    goal[2] = std::cos(ego.goal_heading - ego.heading);
    goal[3] = std::sin(ego.goal_heading - ego.heading);
    // Parking spots are non-solid. Only the lane sensor has targets.
    (*state)["obs:lidar"_].Fill(1.0f);
    auto lidar = (*state)["obs:lane_lidar"_];
    const auto velocity = ego.Velocity();
    for (int i = 0; i < kLidarCells; ++i) {
      const auto [ray, distance] = LaneRay(i);
      lidar(i, 0) = distance / kLidarRange;
      lidar(i, 1) = -Dot(velocity, ray) / kLidarRange;
    }
    (*state)["info:speed"_] = static_cast<float>(ego.speed);
    (*state)["info:crashed"_] = ego.crashed;
    (*state)["info:parked"_] = parked;
  }

  void WriteOfficialGoal(State* state) {
    auto observation = (*state)["obs:observation"_];
    auto achieved_goal = (*state)["obs:achieved_goal"_];
    auto desired_goal = (*state)["obs:desired_goal"_];
    const std::array<double, 6> achieved = OfficialParkingAchievedGoal();
    const std::array<double, 6> desired = OfficialParkingDesiredGoal();
    for (int i = 0; i < 6; ++i) {
      observation[i] = achieved[i];
      achieved_goal[i] = achieved[i];
      desired_goal[i] = desired[i];
    }
    (*state)["info:is_success"_] = OfficialParkingSuccess();
    (*state)["info:speed"_] = static_cast<float>(OfficialEgo().speed);
    (*state)["info:crashed"_] = OfficialEgo().crashed;
  }

  void WriteOfficialAttributes(State* state) {
    auto s = (*state)["obs:state"_];
    auto d = (*state)["obs:derivative"_];
    auto r = (*state)["obs:reference_state"_];
    const official::Vehicle& ego = OfficialEgo();
    const std::array<double, 6> bicycle_state{ego.position.x,    ego.position.y,
                                              ego.heading,       ego.speed,
                                              ego.lateral_speed, ego.yaw_rate};
    const std::array<double, 6> derivative =
        OfficialBicycleDerivative(ego, bicycle_state);
    const official::Lane& lane =
        official_road_->network.GetLane(official_active_lane_index_);
    const official::LaneCoordinates local = lane.LocalCoordinates(ego.position);
    const double reference_heading = lane.HeadingAt(local.longitudinal);
    const double reference_y = ego.position.y - local.lateral;
    const std::array<double, 4> state_values{ego.position.y, ego.heading,
                                             ego.lateral_speed, ego.yaw_rate};
    const std::array<double, 4> derivative_values{derivative[1], derivative[2],
                                                  derivative[4], derivative[5]};
    const std::array<double, 4> reference_values{reference_y, reference_heading,
                                                 0.0, 0.0};
    const double state_noise = this->spec_.config["state_noise"_];
    const double derivative_noise = this->spec_.config["derivative_noise"_];
    for (int i = 0; i < 4; ++i) {
      s(i, 0) =
          state_values[i] + Uniform(&this->gen_, -state_noise, state_noise);
      r(i, 0) = reference_values[i];
    }
    for (int i = 0; i < 4; ++i) {
      d(i, 0) = derivative_values[i] +
                Uniform(&this->gen_, -derivative_noise, derivative_noise);
    }
  }

  [[nodiscard]] std::pair<int, int> OfficialOccupancyIndex(
      official::Vec2 position) const {
    const official::Vehicle& ego = OfficialEgo();
    position = position - ego.position;
    const double c = std::cos(ego.heading);
    const double s = std::sin(ego.heading);
    const double aligned_x = c * position.x + s * position.y;
    const double aligned_y = -s * position.x + c * position.y;
    return {static_cast<int>(std::floor((aligned_x + 18.0) / 3.0)),
            static_cast<int>(std::floor((aligned_y + 18.0) / 3.0))};
  }

  template <typename Obs>
  void SetOfficialOccupancy(Obs obs, int layer, official::Vec2 position,
                            float value) const {
    const auto [i, j] = OfficialOccupancyIndex(position);
    if (0 <= i && i < 12 && 0 <= j && j < 12) {
      obs(layer, i, j) = value;
    }
  }

  void WriteOfficialOccupancy(State* state) {
    auto obs = (*state)["obs"_];
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
          obs(c, i, j) = 0.0f;
        }
      }
    }

    for (int index = static_cast<int>(official_road_->vehicles.size()) - 1;
         index >= 0; --index) {
      SetOfficialOccupancy(obs, 0, official_road_->vehicles[index].position,
                           1.0f);
    }

    constexpr double lane_waypoints_spacing = 3.0;
    for (const official::Lane* lane : official_road_->network.Lanes()) {
      const double origin =
          lane->LocalCoordinates(OfficialEgo().position).longitudinal;
      for (double waypoint = origin - 100.0; waypoint < origin + 100.0;
           waypoint += lane_waypoints_spacing) {
        const double clipped = Clip(waypoint, 0.0, lane->Length());
        SetOfficialOccupancy(obs, 1, lane->Position(clipped, 0.0), 1.0f);
      }
    }
    (*state)["info:speed"_] = static_cast<float>(OfficialEgo().speed);
    (*state)["info:crashed"_] = OfficialEgo().crashed;
  }

  struct OfficialRenderTransform {
    double scaling{5.5};
    double origin_x{0.0};
    double origin_y{0.0};

    [[nodiscard]] int Pix(double length) const {
      return native::Pix(length, scaling);
    }

    [[nodiscard]] std::pair<int, int> Pos2Pix(official::Vec2 position) const {
      return {Pix(position.x - origin_x), Pix(position.y - origin_y)};
    }
  };

  [[nodiscard]] double OfficialRenderScaling() const {
    if (IsParkingScenario()) {
      return 7.0;
    }
    if (scenario_ == "exit") {
      return 5.0;
    }
    if (scenario_ == "lane_keeping") {
      return 7.0;
    }
    if (scenario_ == "intersection" || scenario_ == "intersection_multi" ||
        scenario_ == "intersection_continuous") {
      return 7.15;
    }
    return 5.5;
  }

  [[nodiscard]] std::pair<double, double> OfficialRenderCentering() const {
    if (IsParkingScenario()) {
      return {0.5, 0.5};
    }
    if (scenario_ == "intersection" || scenario_ == "intersection_multi" ||
        scenario_ == "intersection_continuous" || IsRoundaboutScenario()) {
      return {0.5, 0.6};
    }
    if (scenario_.find("racetrack") == 0) {
      return {0.5, 0.5};
    }
    if (scenario_ == "lane_keeping") {
      return {0.4, 0.5};
    }
    return {0.3, 0.5};
  }

  [[nodiscard]] OfficialRenderTransform OfficialRenderCamera(int width,
                                                             int height) const {
    const double scaling = OfficialRenderScaling();
    const auto [center_x, center_y] = OfficialRenderCentering();
    const official::Vec2 focus = OfficialEgo().position;
    return {scaling, focus.x - center_x * static_cast<double>(width) / scaling,
            focus.y - center_y * static_cast<double>(height) / scaling};
  }

  void DrawOfficialStripe(unsigned char* rgb, int width, int height,
                          const OfficialRenderTransform& transform,
                          const official::Lane& lane, double start, double end,
                          double lateral) const {
    start = Clip(start, 0.0, lane.Length());
    end = Clip(end, 0.0, lane.Length());
    if (std::abs(start - end) <= 1.5) {
      return;
    }
    DrawBoundary(rgb, width, height, transform, lane.Position(start, lateral),
                 lane.Position(end, lateral));
  }

  void DrawBoundary(unsigned char* rgb, int width, int height,
                    const OfficialRenderTransform& transform, official::Vec2 a,
                    official::Vec2 b) const {
    const auto [x0, y0] = transform.Pos2Pix(a);
    const auto [x1, y1] = transform.Pos2Pix(b);
    DrawLine(rgb, width, height, x0, y0, x1, y1, 255, 255, 255,
             std::max(1, transform.Pix(0.3)));
  }

  void DrawSensors(unsigned char* rgb, int width, int height,
                   const OfficialRenderTransform& transform) const {
    const auto& ego = OfficialEgo();
    const auto [x, y] = transform.Pos2Pix(ego.position);
    for (int i = 0; i < kLidarCells; ++i) {
      const auto [ray, distance] = LaneRay(i);
      const auto [u, v] = transform.Pos2Pix(ego.position + distance * ray);
      DrawLine(rgb, width, height, x, y, u, v, 0, 0, 0);
    }
    const auto [gx, gy] = transform.Pos2Pix(ego.goal_position);
    DrawLine(rgb, width, height, x, y, gx, gy, 200, 200, 0);

    // The object sensor uses world-aligned sectors, all at maximum range.
    auto edge = [&](int i) {
      const double angle = 2 * kPi * (i - 0.5) / kLidarCells;
      const official::Vec2 ray{std::cos(angle), std::sin(angle)};
      return transform.Pos2Pix(ego.position + kLidarRange * ray);
    };
    auto previous = edge(kLidarCells - 1);
    for (int i = 0; i < kLidarCells; ++i) {
      auto point = edge(i);
      DrawLine(rgb, width, height, previous.first, previous.second, point.first,
               point.second, 0, 0, 0);
      previous = point;
    }
  }

  void DrawOfficialLane(unsigned char* rgb, int width, int height,
                        const OfficialRenderTransform& transform,
                        const official::Lane& lane) const {
    constexpr double kStripeSpacing = 4.33;
    constexpr double kStripeLength = 3.0;
    const int stripes_count =
        static_cast<int>(2.0 * static_cast<double>(height + width) /
                         (kStripeSpacing * transform.scaling));
    const official::LaneCoordinates origin_coordinates =
        lane.LocalCoordinates({transform.origin_x, transform.origin_y});
    const double s0 = (std::floor(static_cast<double>(static_cast<int>(
                                      origin_coordinates.longitudinal)) /
                                  kStripeSpacing) -
                       static_cast<double>(stripes_count / 2)) *
                      kStripeSpacing;
    const auto line_types = lane.LineTypes();
    for (int side = 0; side < 2; ++side) {
      const double lateral = (static_cast<double>(side) - 0.5) * lane.Width();
      if (line_types[side] == official::LineType::kStriped) {
        for (int k = 0; k < stripes_count; ++k) {
          const double start = s0 + static_cast<double>(k) * kStripeSpacing;
          DrawOfficialStripe(rgb, width, height, transform, lane, start,
                             start + kStripeLength, lateral);
        }
      } else if (line_types[side] == official::LineType::kContinuous) {
        for (int k = 0; k < stripes_count; ++k) {
          const double start = s0 + static_cast<double>(k) * kStripeSpacing;
          DrawOfficialStripe(rgb, width, height, transform, lane, start,
                             start + kStripeSpacing, lateral);
        }
      } else if (line_types[side] == official::LineType::kContinuousLine) {
        DrawOfficialStripe(rgb, width, height, transform, lane, s0,
                           s0 + stripes_count * kStripeSpacing + kStripeLength,
                           lateral);
      }
    }
  }

  void DrawOfficialRoad(unsigned char* rgb, int width, int height,
                        const OfficialRenderTransform& transform) const {
    if constexpr (std::is_same_v<SpecT, RandomRoadSpec>) {
      for (const auto& [a, b] : official_road_->curbs) {
        DrawBoundary(rgb, width, height, transform, a, b);
      }
      return;
    }
    for (const official::Lane* lane : official_road_->network.Lanes()) {
      DrawOfficialLane(rgb, width, height, transform, *lane);
    }
  }

  void DrawOfficialObject(unsigned char* rgb, int width, int height,
                          const OfficialRenderTransform& transform,
                          const official::RoadObject& object) const {
    const bool landmark = object.kind == official::RoadObjectKind::kLandmark;
    const bool red_obstacle =
        object.kind == official::RoadObjectKind::kObstacle && object.crashed;
    const bool green_landmark = landmark && object.hit;
    std::uint8_t r = landmark ? 100 : 200;
    std::uint8_t g = landmark ? 200 : 200;
    std::uint8_t b = landmark ? 255 : 0;
    if (red_obstacle) {
      r = 255;
      g = 100;
      b = 100;
    }
    if (green_landmark) {
      r = 50;
      g = 200;
      b = 0;
    }
    const auto object_pixel_position = transform.Pos2Pix(object.position);
    const int object_px = object_pixel_position.first;
    const int object_py = object_pixel_position.second;
    const int sprite_px = transform.Pix(object.length);
    const int rect_y = transform.Pix(object.length / 2.0 - object.width / 2.0);
    const int rect_h = transform.Pix(object.width);
    const double heading =
        std::abs(object.heading) > 2.0 * kPi / 180.0 ? object.heading : 0.0;
    Sprite object_sprite(sprite_px);
    FillSpriteRect(&object_sprite, 0, rect_y, sprite_px, rect_h, r, g, b);
    DrawSpriteRectOutline(&object_sprite, 0, rect_y, sprite_px, rect_h, 60, 60,
                          60);
    BlitRotatedSprite(rgb, width, height, object_sprite, object_px, object_py,
                      heading);
  }

  void DrawOfficialVehicle(unsigned char* rgb, int width, int height,
                           const OfficialRenderTransform& transform,
                           const official::Vehicle& vehicle) const {
    const auto [vehicle_px, vehicle_py] = transform.Pos2Pix(vehicle.position);
    const int cx = vehicle_px;
    const int cy = vehicle_py;
    if (cx < -80 || cx > width + 80 || cy < -80 || cy > height + 80) {
      return;
    }
    std::uint8_t r = 200;
    std::uint8_t g = 200;
    std::uint8_t b = 0;
    if (vehicle.crashed) {
      r = 255;
      g = 100;
      b = 100;
    } else if (vehicle.kind == official::VehicleKind::kIDM) {
      r = 100;
      g = 200;
      b = 255;
    } else if (vehicle.kind == official::VehicleKind::kMDP) {
      r = 50;
      g = 200;
      b = 0;
    }
    constexpr double tire_length = 1.0;
    constexpr double tire_width = 0.3;
    constexpr double headlight_length = 0.72;
    constexpr double headlight_width = 0.6;
    constexpr double sprite_length =
        official::kVehicleLength + 2.0 * tire_length;
    const int sprite_px = transform.Pix(sprite_length);
    const int body_x = transform.Pix(tire_length);
    const int body_y =
        transform.Pix(sprite_length / 2.0 - official::kVehicleWidth / 2.0);
    const int body_w = transform.Pix(official::kVehicleLength);
    const int body_h = transform.Pix(official::kVehicleWidth);
    const int light_x = transform.Pix(tire_length + official::kVehicleLength -
                                      headlight_length);
    const int light_left_y = transform.Pix(
        sprite_length / 2.0 - (1.4 * official::kVehicleWidth) / 3.0);
    const int light_right_y = transform.Pix(
        sprite_length / 2.0 + (0.6 * official::kVehicleWidth) / 5.0);
    const int light_w = transform.Pix(headlight_length);
    const int light_h = transform.Pix(headlight_width);
    const double heading =
        std::abs(vehicle.heading) > 2.0 * kPi / 180.0 ? vehicle.heading : 0.0;
    Sprite vehicle_sprite(sprite_px);
    FillSpriteRect(&vehicle_sprite, body_x, body_y, body_w, body_h, r, g, b);
    FillSpriteRect(&vehicle_sprite, light_x, light_left_y, light_w, light_h,
                   Lighten(r), Lighten(g), Lighten(b));
    FillSpriteRect(&vehicle_sprite, light_x, light_right_y, light_w, light_h,
                   Lighten(r), Lighten(g), Lighten(b));
    DrawSpriteRectOutline(&vehicle_sprite, body_x, body_y, body_w, body_h, 60,
                          60, 60);

    if (vehicle.kind == official::VehicleKind::kVehicle) {
      const int tire_px = transform.Pix(tire_length);
      const int tire_h = transform.Pix(tire_width);
      const int tire_local_y =
          transform.Pix(tire_length / 2.0 - tire_width / 2.0);
      const std::array<std::pair<int, int>, 4> tire_positions{{
          {transform.Pix(tire_length),
           transform.Pix(sprite_length / 2.0 - official::kVehicleWidth / 2.0)},
          {transform.Pix(tire_length),
           transform.Pix(sprite_length / 2.0 + official::kVehicleWidth / 2.0)},
          {transform.Pix(sprite_length - tire_length),
           transform.Pix(sprite_length / 2.0 - official::kVehicleWidth / 2.0)},
          {transform.Pix(sprite_length - tire_length),
           transform.Pix(sprite_length / 2.0 + official::kVehicleWidth / 2.0)},
      }};
      for (const auto& [tire_x, tire_y] : tire_positions) {
        FillSpriteRect(&vehicle_sprite, tire_x - tire_px / 2,
                       tire_y - tire_px / 2 + tire_local_y, tire_px, tire_h, 60,
                       60, 60);
      }
    }
    BlitRotatedSprite(rgb, width, height, vehicle_sprite, cx, cy, heading);
  }
};

using NativeK5Env = NativeTaskEnv<NativeK5Spec>;
using NativeK75Env = NativeTaskEnv<NativeK75Spec>;
using NativeK73Env = NativeTaskEnv<NativeK73Spec>;
using NativeK8CEnv = NativeTaskEnv<NativeK8CSpec>;
using NativeTTC5Env = NativeTaskEnv<NativeTTC5Spec>;
using NativeTTC16Env = NativeTaskEnv<NativeTTC16Spec>;
using NativeGoalEnv = NativeTaskEnv<NativeGoalSpec>;
using NativeAttrsEnv = NativeTaskEnv<NativeAttributesSpec>;
using NativeOccEnv = NativeTaskEnv<NativeOccupancySpec>;
using NativeMultiEnv = NativeTaskEnv<NativeMultiAgentSpec>;

template <typename EnvT>
class NativeTaskPool : public AsyncEnvPool<EnvT> {
 public:
  using AsyncEnvPool<EnvT>::AsyncEnvPool;

  [[nodiscard]] std::vector<HighwayDebugState> DebugStates(
      const std::vector<int>& env_ids) const {
    std::vector<HighwayDebugState> states;
    states.reserve(env_ids.size());
    for (int env_id : env_ids) {
      states.emplace_back(this->envs_.at(env_id)->DebugState());
    }
    return states;
  }
};

using NativeK5Pool = NativeTaskPool<NativeK5Env>;
using NativeK75Pool = NativeTaskPool<NativeK75Env>;
using NativeK73Pool = NativeTaskPool<NativeK73Env>;
using NativeK8CPool = NativeTaskPool<NativeK8CEnv>;
using NativeTTC5Pool = NativeTaskPool<NativeTTC5Env>;
using NativeTTC16Pool = NativeTaskPool<NativeTTC16Env>;
using NativeGoalPool = NativeTaskPool<NativeGoalEnv>;
using RandomRoadPool = NativeTaskPool<NativeTaskEnv<RandomRoadSpec>>;
using NativeAttributesPool = NativeTaskPool<NativeAttrsEnv>;
using NativeOccupancyPool = NativeTaskPool<NativeOccEnv>;
using NativeMultiAgentPool = NativeTaskPool<NativeMultiEnv>;

using NativeKinematics5Env = NativeK5Env;
using NativeKinematics7Action5Env = NativeK75Env;
using NativeKinematics7Action3Env = NativeK73Env;
using NativeKinematics8ContinuousEnv = NativeK8CEnv;
using NativeAttributesEnv = NativeAttrsEnv;
using NativeOccupancyEnv = NativeOccEnv;
using NativeMultiAgentEnv = NativeMultiEnv;
using NativeKinematics5EnvPool = NativeK5Pool;
using NativeKinematics7Action5EnvPool = NativeK75Pool;
using NativeKinematics7Action3EnvPool = NativeK73Pool;
using NativeKinematics8ContinuousEnvPool = NativeK8CPool;

}  // namespace native
}  // namespace highway

#endif  // ENVPOOL_HIGHWAY_NATIVE_TASK_ENV_H_
