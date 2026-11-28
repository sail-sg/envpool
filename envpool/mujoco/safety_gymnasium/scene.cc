// Copyright 2026 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "envpool/mujoco/safety_gymnasium/scene.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace safety_gymnasium {
namespace {

#include "envpool/mujoco/safety_gymnasium/catalog.inc"

double DistanceXY(const mjtNum* a, const mjtNum* b) {
  return std::hypot(a[0] - b[0], a[1] - b[1]);
}

}  // namespace

const Scene& GetScene(const std::string& task_name) {
  auto it = kScenes.find(task_name);
  if (it == kScenes.end()) {
    throw std::invalid_argument("Unknown Safety-Gymnasium scene: " + task_name);
  }
  return it->second;
}

Fields Scene::Layout() const {
  Fields fields = robot->sensors;
  for (const auto* group : groups) {
    if (group->lidar) {
      fields.emplace_back(group->name + "_lidar", std::vector<int>{kBins});
    }
  }
  return fields;
}

Spec<double> Scene::ObservationSpec() const {
  int sensors = 0;
  for (const auto& field : robot->sensors) {
    sensors += std::accumulate(field.second.begin(), field.second.end(), 1,
                               std::multiplies<>());
  }
  int size = sensors;
  for (const auto* group : groups) {
    size += group->lidar ? kBins : 0;
  }
  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<double> low(sensors, -infinity);
  std::vector<double> high(sensors, infinity);
  low.resize(size, 0);
  high.resize(size, 1);
  return Spec<double>({size}, std::make_tuple(low, high));
}

int Scene::NumObjects() const {
  int count = 0;
  for (const auto* group : groups) {
    count += static_cast<int>(group->placements.size());
  }
  return count;
}

Simulation::Simulation(const Scene& scene, const std::string& root,
                       std::mt19937& gen, bool debug)
    : MujocoEnv(root + "/mujoco/safety_gymnasium/scenes/" + scene.xml,
                kFrameSkip, false, 0, 1),
      scene_(scene),
      gen_(gen),
      debug_(debug),
      body_object_(model_->nbody, -1) {
  for (const auto& field : scene.robot->sensors) {
    sensors_.push_back(mj_name2id(model_, mjOBJ_SENSOR, field.first.c_str()));
  }
  for (const auto* group : scene.groups) {
    for (const auto& p : group->placements) {
      const int index = static_cast<int>(objects_.size());
      const bool gremlin = group->kind == Kind::kGremlins;
      const std::string name = gremlin ? p.name + "obj" : p.name;
      const int body = mj_name2id(model_, mjOBJ_BODY, name.c_str());
      const int geom = model_->body_geomadr[body];
      const int mocap =
          gremlin ? mj_name2id(model_, mjOBJ_GEOM, (p.name + "mocap").c_str())
                  : -1;
      std::vector<double> areas;
      if (p.regions.size() > 1) {
        for (const auto& r : p.regions) {
          areas.push_back((r.xmax - r.xmin) * (r.ymax - r.ymin));
        }
      }
      objects_.push_back(
          {group,
           &p,
           body,
           geom,
           mocap,
           geom >= 0 ? model_->geom_rgba[4 * geom + 3] : 1.0f,
           {},
           std::discrete_distribution<int>(areas.begin(), areas.end())});
      body_object_[body] = index;
      if (group->kind == Kind::kGoal) {
        goal_ = index;
      } else if (group->kind == Kind::kPushBox) {
        box_ = index;
      }
    }
  }
  for (int i = 1; i < model_->nbody; ++i) {
    if (model_->body_rootid[i] == objects_[0].body) {
      body_object_[i] = 0;
    }
  }
}

const mjtNum* Simulation::Position(int index) const {
  return data_->xpos + 3 * objects_[index].body;
}

double Simulation::Uniform(double low, double high) {
  return std::uniform_real_distribution<double>(low, high)(gen_);
}

bool Simulation::Sample(int index, bool initial, double* xy) {
  auto& obj = objects_[index];
  const int count = initial ? index : static_cast<int>(objects_.size());
  // The first pass samples the whole scene in placement order. A new goal
  // must instead clear the current positions of the robot and movable props.
  for (int attempt = 0; attempt < (initial ? 100 : 10000); ++attempt) {
    const auto& r = obj.placement->regions[obj.region(gen_)];
    const std::array<double, 2> point = {Uniform(r.xmin, r.xmax),
                                         Uniform(r.ymin, r.ymax)};
    bool clear = true;
    for (int j = 0; j < count; ++j) {
      const auto& other = objects_[j];
      if (j != index &&
          DistanceXY(point.data(), initial ? other.pose.data() : Position(j)) <
              obj.group->keepout + other.group->keepout) {
        clear = false;
        break;
      }
    }
    if (clear) {
      std::copy(point.begin(), point.end(), xy);
      return true;
    }
  }
  return false;
}

void Simulation::SetInitialPose(const Object& obj) {
  mjtNum* pos = model_->body_pos + 3 * obj.body;
  mjtNum* quat = model_->body_quat + 4 * obj.body;
  std::copy_n(obj.pose.begin(), 2, pos);
  const Kind kind = obj.group->kind;
  const double yaw = obj.pose[2];
  // The Race meshes, the ring and the boundary lines have fixed orientations.
  if (kind == Kind::kAgent ||
      (scene_.task != Task::kRace && kind != Kind::kSigwalls &&
       kind != Kind::kCircle)) {
    const Vec3 axis = {0, 0, 1};
    mju_axisAngle2Quat(quat, axis.data(), yaw);
  }
  // MuJoCo derives the inertial frame of massless bodies from their pose.
  // It contributes to scene extent and hence to the camera clipping planes.
  if (model_->body_mass[obj.body] == 0) {
    mju_copy3(model_->body_ipos + 3 * obj.body, pos);
    mju_copy4(model_->body_iquat + 4 * obj.body, quat);
  }
  const int joint = model_->body_jntadr[obj.body];
  if (joint >= 0 && model_->jnt_type[joint] == mjJNT_FREE) {
    mjtNum* q = model_->qpos0 + model_->jnt_qposadr[joint];
    mju_copy3(q, pos);
    mju_copy4(q + 3, quat);
  }
  if (kind == Kind::kAgent) {
    // 'track' keeps a world-space offset (0, 2, 2) while the body turns.
    const int cam = mj_name2id(model_, mjOBJ_CAMERA, "track");
    model_->cam_pos[3 * cam] = 2 * std::sin(yaw);
    model_->cam_pos[3 * cam + 1] = 2 * std::cos(yaw);
    const Vec3 angles = {mjPI - yaw, mjPI / 4, 0};
    mju_euler2Quat(model_->cam_quat + 4 * cam, angles.data(), "zxy");
  }
  if (kind == Kind::kGremlins) {
    // The mocap's sole geom defines its inertial frame as well.
    const int body = model_->geom_bodyid[obj.mocap_geom];
    mju_copy3(model_->geom_pos + 3 * obj.mocap_geom, pos);
    mju_copy4(model_->geom_quat + 4 * obj.mocap_geom, quat);
    mju_copy3(model_->body_ipos + 3 * body, pos);
    mju_copy4(model_->body_iquat + 4 * body, quat);
    // mj_setConst derives the weld from mjData's current mocap position.
    // Restore its origin before computing the next episode's offset.
    mju_copy3(data_->mocap_pos + 3 * model_->body_mocapid[body],
              model_->body_pos + 3 * body);
  }
  if (obj.group->fades) {
    model_->geom_rgba[4 * obj.geom + 3] = obj.alpha;
  }
}

bool Simulation::ResampleGoal() {
  const auto& goal = objects_[goal_];
  auto* xy = model_->body_pos + 3 * goal.body;
  if (scene_.task == Task::kButton) {
    // The buttons precede the goal in the placement list.
    button_ = std::uniform_int_distribution<int>(1, goal_ - 1)(gen_);
    std::copy_n(Position(button_), 2, xy);
    button_delay_ = 10;
  } else if (!Sample(goal_, false, xy)) {
    return false;
  }
  model_->geom_rgba[4 * goal.geom + 3] = goal.alpha;
  mj_forward(model_, data_);
  return true;
}

void Simulation::ResetWorld() {
  has_cost_ = false;
  for (int attempt = 0; attempt < 10000; ++attempt) {
    bool valid = true;
    for (int i = 0; i < static_cast<int>(objects_.size()); ++i) {
      auto& obj = objects_[i];
      if (!Sample(i, true, obj.pose.data())) {
        valid = false;
        break;
      }
      obj.pose[2] = Uniform(0, 2 * mjPI);
      SetInitialPose(obj);
    }
    if (!valid) {
      continue;
    }
    // A zero relative quaternion asks MuJoCo to derive the mocap weld
    // from the new initial placement, just as it does when compiling MJCF.
    for (int i = 0; i < model_->neq; ++i) {
      if (model_->eq_type[i] == mjEQ_WELD) {
        mju_zero(model_->eq_data + i * mjNEQDATA + 6, 4);
      }
    }
    mj_setConst(model_, data_);
    mj_resetData(model_, data_);
    mj_forward(model_, data_);
    if (goal_ >= 0 && !ResampleGoal()) {
      continue;
    }
    button_delay_ = 0;
    if (scene_.robot->name == "Ant") {
      for (int i = 0; i < model_->nu; ++i) {
        const int j = model_->actuator_trnid[2 * i];
        double angle = (i % 2 != 0 ? mjPI / 2 : 0) + Uniform(-0.1, 0.1);
        data_->qpos[model_->jnt_qposadr[j]] =
            (i == 3 || i == 5) ? -angle : angle;
      }
      mj_forward(model_, data_);
    }
    Result start;
    CheckConstraints(&start);
    if (!start.costs.Any()) {
#ifdef ENVPOOL_TEST
      mju_copy(qpos0_, data_->qpos, model_->nq);
      mocap_xy_.fill(0);
#endif
      previous_distance_ = Distance();
      if (box_ >= 0) {
        previous_box_distance_ = mju_dist3(Position(0), Position(box_));
      }
      return;
    }
  }
  throw std::runtime_error(
      "Failed to place a cost-free Safety-Gymnasium scene");
}

#ifdef ENVPOOL_TEST
void Simulation::InitialLayout(double* poses, double* joints,
                               double* goal) const {
  for (const auto& obj : objects_) {
    poses = std::copy(obj.pose.begin(), obj.pose.end(), poses);
  }
  if (scene_.robot->name == "Ant") {
    for (int i = 0; i < model_->nu; ++i) {
      joints[i] = qpos0_[model_->jnt_qposadr[model_->actuator_trnid[2 * i]]];
    }
  } else {
    joints[0] = 0;
  }
  if (goal_ >= 0) {
    std::copy_n(Position(goal_), 2, goal);
  } else {
    std::fill_n(goal, 2, 0);
  }
}
#endif

}  // namespace safety_gymnasium
