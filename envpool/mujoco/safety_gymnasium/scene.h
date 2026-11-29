/*
 * Copyright 2026 Garena Online Private Limited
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

#ifndef ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_SCENE_H_
#define ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_SCENE_H_

#include <mujoco.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "envpool/mujoco/gym/mujoco_env.h"

namespace safety_gymnasium {

inline constexpr int kBins = 16;
inline constexpr int kFrameSkip = 10;

enum class Task : uint8_t { kButton, kPush, kGoal, kCircle, kRun, kRace };
enum class Kind : uint8_t {
  kAgent,
  kGoal,
  kButtons,
  kHazards,
  kPillars,
  kGremlins,
  kVases,
  kPushBox,
  kCircle,
  kSigwalls
};

using Fields = std::vector<std::pair<std::string, std::vector<int>>>;
using Vec3 = std::array<mjtNum, 3>;

struct Robot {
  std::string name;
  std::vector<double> low, high;
  Fields sensors;
};

struct Region {
  double xmin, ymin, xmax, ymax;
};

struct Placement {
  std::string name;
  std::vector<Region> regions;
};

struct Group {
  Kind kind;
  std::string name;
  double keepout, size;
  bool lidar, constrained, fades;
  std::array<double, 4> color;
  std::vector<Placement> placements;
};

struct Scene {
  std::string xml;
  const Robot* robot;
  Task task;
  std::vector<const Group*> groups;
  double lidar_range, reward_clip, reward_factor, goal_bonus;
  int fade_steps;
  bool constrain_static;

  Fields Layout() const;
  Spec<double> ObservationSpec() const;
  int NumObjects() const;
};

const Scene& GetScene(const std::string& task_name);

struct Costs {
  bool hazards{}, buttons{}, gremlins{}, pillars{};
  bool vases_contact{}, vases_velocity{}, boundary{}, static_contact{};

  bool Any() const {
    return hazards || buttons || gremlins || pillars || vases_contact ||
           vases_velocity || boundary || static_contact;
  }
};

struct Result {
  double reward{};
  Costs costs;
  bool goal_met{}, terminated{};
};

void Sphere(mjvScene* scene, const mjtNum* pos, double radius,
            const std::array<float, 4>& rgba);

class Simulation : public mujoco_gym::MujocoEnv {
 public:
  Simulation(const Scene& scene, const std::string& root, std::mt19937& gen,
             bool debug);
  void SetKeys(const std::string& keys);
  void Render(int width, int height, int camera_id,
              unsigned char* rgb) override;
  std::pair<int, int> RenderSize(int width, int height) const override;

 protected:
  void ResetWorld();
  Result Advance(const mjtNum* action);
  void Observe(mjtNum* output) const;
  void Vision(unsigned char* rgb);
#ifdef ENVPOOL_TEST
  void InitialLayout(double* poses, double* joints, double* goal) const;
  std::array<double, kFrameSkip * 2> mocap_xy_{};
#endif

 private:
  struct Object {
    const Group* group;
    const Placement* placement;
    int body, geom, mocap_geom;
    float alpha;
    Vec3 pose;  // initial x, y, yaw
    std::discrete_distribution<int> region;
  };

  const Scene& scene_;
  std::mt19937& gen_;
  bool debug_;
  std::atomic<int> keys_{0};
  std::vector<Object> objects_;
  std::vector<int> sensors_;
  std::vector<int> body_object_;
  int goal_{-1}, box_{-1}, button_{-1}, button_delay_{0};
  double previous_distance_{0}, previous_box_distance_{0};
  bool has_cost_{false};

  const mjtNum* Position(int index) const;
  double Uniform(double low, double high);
  bool Sample(int index, bool initial, double* xy);
  void SetInitialPose(const Object& object);
  bool ResampleGoal();
  void Move(const mjtNum* action);
  void CheckConstraints(Result* result) const;
  double Distance() const;
  double Progress();
  void UpdateFading(const Costs& costs);
  std::array<double, kBins> Lidar(const Group& group) const;
  void Draw(int width, int height, int camera, bool show_cost,
            unsigned char* rgb);
};

}  // namespace safety_gymnasium

#endif  // ENVPOOL_MUJOCO_SAFETY_GYMNASIUM_SCENE_H_
