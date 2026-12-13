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

#include "envpool/mujoco/mjlab/hand.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace mjlab {

Hand::Hand(Simulation* sim)
    : Task(sim),
      robot_(sim_.entities.at("robot")),
      object_(sim_.entities.at("object")),
      action_cfg_(sim_.cfg.at("action").at("joint_pos").at("cfg")),
      command_cfg_(sim_.cfg.at("command").as_object().begin()->value()) {
  processed_.resize(sim_.action.size());
}

float Hand::Ramp(const Json& p, const char* full) const {
  const float elapsed = sim_.total_steps / Param(sim_.cfg, "training_steps");
  const float start = Param(p, "warmup_frac");
  return std::clamp((elapsed - start) / (Param(p, full) - start), 0.0F, 1.0F);
}

bool Hand::InvalidPhysics() const {
  for (const auto* key : {"data.qpos", "data.qvel", "data.qacc",
                          "data.qacc_warmstart", "data.sensordata"}) {
    const auto* begin = sim_.physics.Get(key);
    if (!std::all_of(begin, begin + sim_.physics.Count(key),
                     [](float v) { return std::isfinite(v); })) {
      return true;
    }
  }
  return false;
}

Vec3 Hand::ObjectVelocity() const {
  return sim_.LinearVelocity(object_.root, object_.root,
                             sim_.Position(object_.root));
}

bool Hand::Event(const std::string& fn, const Json& p) {
  auto& physics = sim_.physics;
  const auto& asset = sim_.Asset(p);
  if (fn == "pd_gains") {
    auto* gain = physics.Get("model.actuator_gainprm");
    auto* bias = physics.Get("model.actuator_biasprm");
    for (int id : asset.controls) {
      const float kp = sim_.Sample(p.at("kp_range"), p);
      gain[id * mjNGAIN] *= kp;
      bias[id * mjNBIAS + 1] *= kp;
      bias[id * mjNBIAS + 2] *= sim_.Sample(p.at("kd_range"), p);
    }
  } else if (fn == "joint_armature" || fn == "joint_friction") {
    bool armature = fn == "joint_armature";
    auto* field =
        physics.Get(armature ? "model.dof_armature" : "model.dof_frictionloss");
    for (int id : sim_.Select(asset, p, "joint")) {
      field[asset.vadr[id]] *= sim_.Sample(p.at("ranges"), p);
    }
    return armature;
  } else if (fn == "randomize_geom_size_uniform") {
    // One correlated scale for the whole selected set of primitive geoms.
    // A uniform scale also scales the bounding radius and AABB half extents.
    const float scale = sim_.Uniform(p.at("scale_range"));
    auto* size = physics.Get("model.geom_size");
    auto* bounds = physics.Get("model.geom_aabb");
    auto* radii = physics.Get("model.geom_rbound");
    for (int id : sim_.Select(asset, p, "geom")) {
      const int g = asset.geoms[id];
      for (int i = 0; i < 3; ++i) {
        size[3 * g + i] *= scale;
        bounds[6 * g + 3 + i] *= scale;
      }
      radii[g] *= scale;
    }
  } else if (fn == "randomize_contact_params" ||
             fn == "randomize_contact_params_independent_damping") {
    float time = sim_.Uniform(p.at("solref_timeconst_range"));
    const float damping = sim_.Uniform(p.at("solref_dampratio_range"));
    const float width = sim_.Uniform(p.at("solimp_width_range"));
    const float dmin = sim_.Uniform(p.at("solimp_dmin_range"));
    if (fn == "randomize_contact_params_independent_damping") {
      time /= damping;
    }
    auto* solref = physics.Get("model.geom_solref");
    auto* solimp = physics.Get("model.geom_solimp");
    for (int id : sim_.Select(robot_, p, "geom", "robot_cfg")) {
      const int g = robot_.geoms[id];
      solref[mjNREF * g] *= time;
      solref[mjNREF * g + 1] *= damping;
      solimp[mjNIMP * g + 2] *= width;
      solimp[mjNIMP * g] *= dmin;
    }
  } else {
    return Task::Event(fn, p);
  }
  return false;
}

}  // namespace mjlab
