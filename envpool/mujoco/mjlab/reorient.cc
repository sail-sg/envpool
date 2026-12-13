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

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "envpool/mujoco/mjlab/hand.h"

namespace mjlab {
namespace {

std::vector<float> LastRows(const Quat& q) {
  const auto m = Matrix(q);
  return {m.begin() + 3, m.end()};
}

// The two hands differ in geometry, control rate and manager parameters.
// All indexing and timing here come from the resolved upstream preset.
class Reorient : public Hand {
 public:
  explicit Reorient(Simulation* sim)
      : Hand(sim),
        palm_(robot_.bodies.at(Number(sim_.cfg.at("hand").at("palm")))),
        tag_(robot_.sites.at(Number(sim_.cfg.at("hand").at("tag")))),
        hold_steps_(Param(command_cfg_, "success_hold_steps")),
        switch_delay_(Param(command_cfg_, "goal_switch_delay")),
        warmup_(Param(sim_.cfg.at("action").at("joint_pos").at("state"),
                      "_warmup_steps")),
        delta_(processed_.size()) {
    const auto& ranges = sim_.cfg.at("event")
                             .at("reset_robot_joints")
                             .at("params")
                             .at("position_range");
    const auto& names = sim_.cfg.at("entities").at("robot").at("joint_names");
    offsets_.resize(names.as_array().size());
    for (const auto& entry : ranges.as_object()) {
      const std::regex pattern(std::string(entry.key()));
      for (std::size_t i = 0; i < offsets_.size(); ++i) {
        if (std::regex_match(String(names.at(i)), pattern)) {
          offsets_[i] = Read<2>(Floats(entry.value()).data());
        }
      }
    }
    const auto& reward = sim_.cfg.at("reward");
    tips_ = sim_.Select(robot_, reward.at("tip_slide").at("params"), "site",
                        "robot_cfg");
    for (const auto& group :
         sim_.cfg.at("hand").at("tip_contacts").as_array()) {
      tip_contacts_.push_back(Indices(group));
    }
    cage_ = sim_.Select(robot_, reward.at("cage_escape").at("params"), "body",
                        "robot_cfg");
  }

  bool Event(const std::string& fn, const Json& p) override {
    auto& physics = sim_.physics;
    auto& rng = sim_.random;
    const auto& asset = sim_.Asset(p);
    if (fn == "reset_root_pose_about_world_axes") {
      const auto d = sim_.SamplePose(p.at("pose_range"));
      const auto q = Read<4>(robot_.root_default.data() + 3);
      const auto tilt = Euler(d[3], d[4], d[5]);
      const auto pivot =
          Rotate(q, Read<3>(Floats(p.at("pivot_in_root")).data()));
      sim_.WritePose(robot_,
                     sim_.origin + Read<3>(robot_.root_default.data()) +
                         Read<3>(d.data()) + pivot - Rotate(tilt, pivot),
                     Multiply(tilt, q));
    } else if (fn == "reset_joints_within_limits_range") {
      auto* q = physics.Get("data.qpos");
      for (std::size_t j = 0; j < offsets_.size(); ++j) {
        const float offset = rng.Uniform(offsets_[j][0], offsets_[j][1]);
        q[robot_.qadr[j]] = Limit(j, robot_.joint_default[j] + offset);
      }
    } else if (fn == "reset_object_orientation") {
      auto pos = sim_.origin + Read<3>(object_.root_default.data());
      const float noise = Param(p, "pos_noise");
      for (auto& x : pos) {
        x += rng.Uniform(-noise, noise);
      }
      sim_.WritePose(object_, pos, rng.Direction<4>());
    } else if (fn == "randomize_geom_pos_uniform") {
      const float noise = Param(p, "max_offset");
      auto* pos = physics.Get("model.geom_pos");
      const auto& defaults = sim_.cfg.at("default_model_fields").at("geom_pos");
      for (int id : sim_.Select(asset, p, "geom")) {
        const int g = asset.geoms[id];
        for (int i = 0; i < 3; ++i) {
          pos[3 * g + i] =
              Number(defaults.at(g).at(i)) + rng.Uniform(-noise, noise);
        }
      }
    } else if (fn == "randomize_body_mass_and_inertia" ||
               fn == "randomize_body_inertia" || fn == "body_mass") {
      auto* mass = physics.Get("model.body_mass");
      auto* inertia = physics.Get("model.body_inertia");
      for (int id : sim_.Select(asset, p, "body")) {
        const int b = asset.bodies[id];
        if (fn == "body_mass") {
          mass[b] *= sim_.Uniform(p.at("ranges"));
        } else if (fn == "randomize_body_mass_and_inertia") {
          const float scale = sim_.Uniform(p.at("scale_range"));
          mass[b] *= scale;
          for (int i = 0; i < 3; ++i) {
            inertia[3 * b + i] *= scale;
          }
        } else {
          for (int i = 0; i < 3; ++i) {
            inertia[3 * b + i] *= sim_.Uniform(p.at("scale_range"));
          }
        }
      }
      return true;
    } else if (fn == "apply_velocity_disturbance") {
      if (sim_.steps * sim_.step_dt >= Param(p, "warmup_time_s")) {
        const float lo = Param(p, "min_speed");
        const float hi = lo + (Param(p, "max_speed") - lo) * adaptive_ *
                                  Ramp(p, "rampup_frac");
        direction_ = rng.Direction<3>();
        kick_ = direction_ * rng.Uniform(lo, hi);
        sim_.WriteVelocity(object_, ObjectVelocity() + kick_,
                           sim_.AngularVelocity(object_.root));
      }
    } else if (fn != "reset_disturbance_caches" &&
               fn != "reset_joint_acc_cache") {
      return Hand::Event(fn, p);
    }
    return false;
  }

  void Curriculum() override {
    const auto& p =
        sim_.cfg.at("curriculum").at("adaptive_episode").at("params");
    const float progress = sim_.steps / Param(p, "target_steps");
    if (progress >= 1) {
      adaptive_ += Param(p, "inc_rate");
    } else if (sim_.terminated) {
      adaptive_ -=
          Param(p, "dec_rate") * std::pow(1 - progress, Param(p, "drop_gamma"));
    }
    adaptive_ = std::clamp(adaptive_, Param(p, "min_scale"), 1.0F);
  }

  void Reset() override {
    processed_ = robot_.joint_default;
    std::fill(delta_.begin(), delta_.end(), 0);
    direction_ = kick_ = {};
    cage_count_ = 0;
    holds_ = window_ = successes_ = hold_bonus_ = 0;
    counter = 1;
    time_left = Number(command_cfg_.at("resampling_time_range").at(0));
    if (dr_.empty()) {
      dr_ = Dynamics();
    }
  }

  void ApplyAction() override {
    auto* ctrl = sim_.physics.Get("data.ctrl");
    const float scale = Param(action_cfg_, "action_scale");
    const float alpha = Param(action_cfg_, "ema_alpha");
    jerk_ = 0;
    for (std::size_t i = 0; i < processed_.size(); ++i) {
      const int j = sim_.action_joints[i];
      const float rest = robot_.joint_default[j];
      const float target =
          Limit(j, rest + std::clamp(sim_.action[i], -1.0F, 1.0F) * scale);
      const float next = sim_.steps < warmup_
                             ? rest
                             : alpha * target + (1 - alpha) * processed_[i];
      const float delta = next - processed_[i];
      if (sim_.steps >= 2) {
        jerk_ += Square(delta - delta_[i]);
      }
      delta_[i] = delta;
      processed_[i] = next;
      ctrl[sim_.action_controls[i]] = next - robot_.bias[j];
    }
  }

  void Update(bool resetting) override {
    if (resetting) {
      SampleGoal();
    } else {
      time_left -= sim_.step_dt;
    }
    within_ = Error() < Param(command_cfg_, "success_threshold");
    if (window_ == 0) {
      holds_ = within_ ? holds_ + 1 : 0;
      if (holds_ >= hold_steps_) {
        ++successes_;
        holds_ = 0;
        window_ = 1;
      }
    } else {
      ++window_;
      if (within_) {
        ++hold_bonus_;
      }
    }
    // The switch step reports the completed window with the new goal.
    observed_window_ = window_;
    if (window_ >= switch_delay_) {
      SampleGoal();
      window_ = hold_bonus_ = 0;
    }
  }

  bool Terminated(const std::string& fn, const Json& p) override {
    // The manager checks termination before the reward updates this counter.
    if (fn == "cage_drop") {
      return cage_count_ >= Param(p, "max_outside_steps");
    }
    if (fn == "nan_detection") {
      return InvalidPhysics();
    }
    return Task::Terminated(fn, p);
  }

  float Reward(const std::string& fn, const Json& p,
               const Json& term) override {
    if (fn == "orientation_alignment") {
      return std::clamp(1 - (Error() - Param(p, "bound")) / Param(p, "margin"),
                        0.0F, 1.0F);
    }
    if (fn == "hand_pose_penalty") {
      auto q = sim_.JointPositions(robot_);
      for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] -= robot_.joint_default[i];
      }
      return SquaredNorm(q);
    }
    if (fn == "ActionHighFreqPenalty") {
      return jerk_;
    }
    if (fn == "torque_penalty") {
      const auto* force = sim_.physics.Get("data.actuator_force");
      return Sum(robot_.controls, [&](int id) { return Square(force[id]); });
    }
    if (fn == "TipSlidePenalty") {
      const auto& contact = sim_.contacts.at("tip_object_contact").found;
      const auto center = ObjectVelocity();
      float penalty = 0;
      for (std::size_t i = 0; i < tips_.size(); ++i) {
        const auto& columns = tip_contacts_[i];
        if (std::any_of(columns.begin(), columns.end(), [&](int c) {
              return contact[c] > Param(p, "contact_threshold");
            })) {
          penalty += Norm(
              sim_.SiteVelocity(robot_.sites[tips_[i]], robot_.root) - center);
        }
      }
      return penalty;
    }
    if (fn == "CageEscapePenalty") {
      return CagePenalty(p);
    }
    if (fn == "finger_self_collision_penalty") {
      return Hits("finger_collision");
    }
    if (fn == "hold_escalation") {
      return within_ && window_ > 0 ? hold_bonus_ : 0;
    }
    if (fn == "palm_detach_reward") {
      return Hits("palm_object_found") == 0 &&
                     Hits("distal_finger_object_found") > 0
                 ? 1.0F
                 : 0.0F;
    }
    return Task::Reward(fn, p, term);
  }

  std::vector<float> Observation(const std::string& fn,
                                 const Json& p) override {
    if (fn == "joint_pos_limit_normalized" || fn == "joint_pos_target_error") {
      auto q = sim_.JointPositions(robot_);
      for (std::size_t i = 0; i < q.size(); ++i) {
        const float lo = robot_.limits[2 * i];
        const float hi = robot_.limits[2 * i + 1];
        auto normalized = [&](float v) {
          return std::clamp((v - 0.5F * (lo + hi)) / (0.5F * (hi - lo) + 1e-6F),
                            -1.0F, 1.0F);
        };
        q[i] = normalized(q[i]);
        if (fn == "joint_pos_target_error") {
          q[i] -= normalized(processed_[i]);
        }
      }
      return q;
    }
    if (fn == "cube_pos_in_tag") {
      auto pos =
          RotateInverse(sim_.SiteOrientation(tag_),
                        sim_.Position(object_.root) - sim_.SitePosition(tag_));
      return {pos.begin(), pos.end()};
    }
    if (fn == "goal_rot_err_6d") {
      auto tag_inv = Inverse(sim_.SiteOrientation(tag_));
      auto obj = Multiply(tag_inv, sim_.Orientation(object_.root));
      return LastRows(Multiply(obj, Inverse(Multiply(tag_inv, goal_))));
    }
    if (fn == "previous_raw_action") {
      return sim_.previous_action;
    }
    if (fn == "body_pos_rel") {
      auto origin = sim_.origin + Read<3>(Floats(p.at("offset")).data());
      std::vector<float> result;
      for (int id : sim_.Select(robot_, p, "body")) {
        auto pos = sim_.Position(robot_.bodies[id]) - origin;
        result.insert(result.end(), pos.begin(), pos.end());
      }
      return result;
    }
    if (fn == "root_lin_vel_w" || fn == "root_ang_vel_w") {
      auto vel = fn == "root_lin_vel_w" ? ObjectVelocity()
                                        : sim_.AngularVelocity(object_.root);
      return {vel.begin(), vel.end()};
    }
    if (fn == "perturbation_direction") {
      return {direction_.begin(), direction_.end()};
    }
    if (fn == "perturbation_velocity") {
      return {kick_[0], kick_[1], kick_[2], 0, 0, 0};
    }
    if (fn == "command_state_progress") {
      return {static_cast<float>(holds_) / hold_steps_,
              static_cast<float>(observed_window_) / switch_delay_,
              static_cast<float>(sim_.steps) / sim_.max_steps,
              static_cast<float>(successes_)};
    }
    if (fn == "cage_counter_progress") {
      return {std::min(cage_count_ / Param(p, "max_outside_steps", 10), 1.0F)};
    }
    if (fn == "dr_params_privileged") {
      return dr_;
    }
    if (fn == "palm_rot_6d_w") {
      return LastRows(sim_.Orientation(palm_));
    }
    return Task::Observation(fn, p);
  }

  void Corrupt(const Json& term, std::vector<float>* values) override {
    const float prob = Param(term.at("params"), "injection_prob");
    if (prob == 0 || sim_.random.Unit() >= prob) {
      return;
    }
    if (Function(term) == "cube_pos_in_tag") {
      for (auto& x : *values) {
        x = sim_.random.Uniform(-0.5F, 0.5F);
      }
    } else {
      *values = LastRows(sim_.random.Direction<4>());
    }
  }

  Json State() const override {
    auto result = Task::State();
    result.as_object()["goal_quat_w"] = ToJson(goal_);
    result.as_object()["direction"] = ToJson(direction_);
    result.as_object()["kick"] = ToJson(kick_);
    return result;
  }

 private:
  float Limit(int index, float v) const {
    return std::clamp(v, robot_.limits[2 * index],
                      robot_.limits[2 * index + 1]);
  }

  void SampleGoal() {
    goal_ = Multiply(sim_.SiteOrientation(tag_), sim_.random.Direction<4>());
    command.assign(goal_.begin(), goal_.end());
  }

  float Error() const {
    return RotationError(sim_.Orientation(object_.root), goal_);
  }

  int Hits(const char* name) const {
    const auto& found = sim_.contacts.at(name).found;
    return std::count_if(found.begin(), found.end(),
                         [](float x) { return x > 0; });
  }

  float CagePenalty(const Json& p) {
    const auto q = sim_.Orientation(palm_);
    const auto pos = sim_.Position(palm_);
    Vec3 lo{};
    Vec3 hi{};
    for (int id : cage_) {
      const auto local =
          RotateInverse(q, sim_.Position(robot_.bodies[id]) - pos);
      for (int i = 0; i < 3; ++i) {
        lo[i] = std::min(local[i], lo[i]);
        hi[i] = std::max(local[i], hi[i]);
      }
    }
    const auto cube = RotateInverse(q, sim_.Position(object_.root) - pos);
    const float margin = Param(p, "margin");
    const int up = Param(p, "up_axis");
    const bool positive = Param(p, "up_sign") > 0;
    bool outside = false;
    for (int i = 0; i < 3; ++i) {
      outside |= cube[i] < lo[i] - (i == up && !positive ? 0.03F : margin) ||
                 cube[i] > hi[i] + (i == up && positive ? 0.03F : margin);
    }
    if (!outside) {
      cage_count_ =
          std::max(0.0F, cage_count_ - Param(p, "counter_decay_rate", 0.5F));
      return 0;
    }
    cage_count_ = std::min(Param(p, "max_count", 15), cage_count_ + 1);
    return cage_count_ / Param(p, "max_outside_steps", 10) *
           Param(p, "drop_scale", 4);
  }

  std::vector<float> Dynamics() const {
    const auto& p =
        sim_.cfg.at("observation").at("critic").at("dr_params").at("params");
    const auto& fields = sim_.cfg.at("default_model_fields");
    auto ratio = [&](const char* field, int id, int stride, int col) {
      const auto& base = fields.at(field).at(id);
      const float nominal = Number(stride > 1 ? base.at(col) : base);
      const float actual =
          sim_.physics.Get(std::string("model.") + field)[id * stride + col];
      return nominal == 0 ? 0.0F : actual / nominal;
    };
    auto ids = sim_.Select(robot_, p, "geom", "robot_cfg");
    float friction = Sum(ids,
                         [&](int g) {
                           return ratio("geom_friction", robot_.geoms[g], 3, 0);
                         }) /
                     ids.size();
    float kp = 0;
    float kd = 0;
    float damp = 0;
    for (int id : robot_.controls) {
      kp += ratio("actuator_gainprm", id, mjNGAIN, 0);
      kd += ratio("actuator_biasprm", id, mjNBIAS, 2);
    }
    for (int id : robot_.vadr) {
      const float nominal = sim_.physics.Model()->dof_damping[id];
      damp += sim_.physics.Get("model.dof_damping")[id] /
              std::max(nominal, 1.0e-8F);
    }
    const int g =
        object_.geoms[sim_.Select(object_, p, "geom", "object_cfg")[0]];
    return {friction,
            ratio("body_mass", object_.root, 1, 0),
            kp / robot_.controls.size(),
            kd / robot_.controls.size(),
            damp / robot_.vadr.size(),
            ratio("geom_size", g, 3, 0)};
  }

  int palm_, tag_, hold_steps_, switch_delay_, warmup_;
  int holds_{0}, window_{0}, observed_window_{0}, successes_{0}, hold_bonus_{0};
  float cage_count_{0}, jerk_{0}, adaptive_{0};
  bool within_{false};
  Quat goal_{};
  Vec3 kick_{}, direction_{};
  std::vector<float> delta_, dr_;
  std::vector<std::array<float, 2>> offsets_;
  std::vector<int> tips_, cage_;
  std::vector<std::vector<int>> tip_contacts_;
};

}  // namespace

std::unique_ptr<Task> MakeReorient(Simulation* sim) {
  return std::make_unique<Reorient>(sim);
}

}  // namespace mjlab
