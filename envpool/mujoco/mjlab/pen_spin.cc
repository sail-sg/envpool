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
#include <deque>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "envpool/mujoco/mjlab/hand.h"
#include "envpool/mujoco/mjlab/motion.h"

namespace mjlab {
namespace {

struct Pose {
  Vec3 pos;
  Quat quat;
  Vec3 Local(const Vec3& world) const {
    return RotateInverse(quat, world - pos);
  }
  Pose Relative(const Pose& world) const {
    return {Local(world.pos), Multiply(Conjugate(quat), world.quat)};
  }
  Vec3 Axis() const { return Rotate(quat, {1, 0, 0}); }
};

Pose FramePose(const float* p) { return {Read<3>(p), Read<4>(p + 3)}; }

Quat AxisAngle(const Vec3& axis, float angle) {
  const auto v = axis * Sin(angle / 2);
  return {Cos(angle / 2), v[0], v[1], v[2]};
}

float Dot(const Vec3& a, const Vec3& b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.0F);
}

// The WUJI pseudo-inertia preset uses density and diagonal stretches only.
// Transform the central second moment directly, then recover the principal
// moments and their frame. No Cholesky decomposition of a 4x4 matrix is needed.
void StretchLink(Simulation& sim, int body, const Json& p) {
  auto& physics = sim.physics;
  const float density = Exp(2 * sim.Uniform(p.at("alpha_range")));
  physics.Get("model.body_mass")[body] *= density;
  auto* com = physics.Get("model.body_ipos") + 3 * body;
  const auto base =
      Floats(sim.cfg.at("default_model_fields").at("body_ipos").at(body));
  std::copy(base.begin(), base.end(), com);
  auto* inertia = physics.Get("model.body_inertia") + 3 * body;
  if (!p.as_object().contains("d_range")) {
    for (int i = 0; i < 3; ++i) {
      inertia[i] *= density;
    }
    return;
  }
  auto* quat = physics.Get("model.body_iquat") + 4 * body;
  auto rotation = Matrix(Read<4>(quat));
  for (int i = 0; i < 3; ++i) {
    const float scale = Exp(sim.Uniform(p.at("d_range")));
    com[i] *= scale;
    for (int j = 0; j < 3; ++j) {
      rotation[3 * i + j] *= scale;
    }
  }
  const double half_trace = 0.5 * Sum(Read<3>(inertia));
  std::array<mjtNum, 9> tensor{};
  std::array<mjtNum, 9> axes{};
  std::array<mjtNum, 3> moments{};
  std::array<mjtNum, 4> orientation{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        tensor[3 * i + j] -= rotation[3 * i + k] * rotation[3 * j + k] *
                             (1 - inertia[k] / half_trace);
      }
    }
  }
  const double trace = tensor[0] + tensor[4] + tensor[8];
  for (int i = 0; i < 3; ++i) {
    tensor[4 * i] -= trace;
  }
  mju_eig3(moments.data(), axes.data(), orientation.data(), tensor.data());
  for (int i = 0; i < 3; ++i) {
    inertia[i] = density * half_trace * moments[i];
  }
  std::copy(orientation.begin(), orientation.end(), quat);
}

// The shaft and two identical boxes have a common density. Moving the boxes
// changes the transverse moment about the pen's center.
void ResizePen(Simulation& sim, const Json& p) {
  auto& physics = sim.physics;
  const auto& pen = sim.Asset(p);
  const float radius = 0.5F * sim.Uniform(p.at("diameter_range_m"));
  const float length = sim.Uniform(p.at("total_length_range_m"));
  const float shaft = length - 0.072F;
  const float end = length * 0.5F - 0.018F;
  const int g = pen.geoms[0];
  const int b = pen.root;
  auto* size = physics.Get("model.geom_size") + g * 3;
  size[0] = radius;
  size[1] = shaft * 0.5F;
  auto* half = physics.Get("model.geom_aabb") + g * 6 + 3;
  half[0] = half[1] = radius;
  half[2] = size[1];
  physics.Get("model.geom_rbound")[g] = std::hypot(radius, size[1]);
  auto* pos = physics.Get("model.geom_pos");
  pos[3 * pen.geoms[1]] = -end;
  pos[3 * pen.geoms[2]] = end;

  const float shaft_volume = mjPI * Square(radius) * shaft;
  const float boxes_volume = 2 * Square(0.018F) * 0.036F;
  const float density =
      physics.Get("model.body_mass")[b] / (shaft_volume + boxes_volume);
  const float shaft_mass = shaft_volume * density;
  const float boxes_mass = boxes_volume * density;
  auto* inertia = physics.Get("model.body_inertia") + 3 * b;
  inertia[0] =
      shaft_mass * Square(radius) / 2 + boxes_mass * Square(0.018F) / 6;
  inertia[1] = inertia[2] =
      shaft_mass * (3 * Square(radius) + Square(shaft)) / 12 +
      boxes_mass * ((Square(0.018F) + Square(0.036F)) / 12 + Square(end));
  const Quat identity{1, 0, 0, 0};
  std::copy(identity.begin(), identity.end(),
            physics.Get("model.body_iquat") + 4 * b);
}

struct Bin {
  int clip, start, width, visits{0}, failures{0};
  float score{0};
};

struct Bump {
  int body;
  float scale, radius, remaining{0};
  bool active{false};
};

class PenSpin : public Hand {
 public:
  PenSpin(Simulation* sim, const std::string& motion_file)
      : Hand(sim),
        links_(sim_.Select(
            robot_,
            sim_.cfg.at("observation").at("critic").at("link_pos").at("params"),
            "body", "link_cfg")),
        clips_(LoadPenClips(motion_file, robot_.joints.size(), links_.size(),
                            sim_.step_dt)),
        wrist_(FramePose(Floats(command_cfg_.at("fixed_wrist_pose_w")).data())),
        camera_(sim_.cfg.at("observation")
                    .at("policy")
                    .at("object_pose")
                    .at("params")),
        charge_(processed_.size()),
        velocity_(processed_.size()),
        frozen_(processed_.size()) {
    for (int& id : links_) {
      id = robot_.bodies[id];
    }
    bin_size_ = std::lround(
        Param(command_cfg_, "adaptive_sampling_bin_seconds") / sim_.step_dt);
    for (int c = 0; c < static_cast<int>(clips_.size()); ++c) {
      offsets_.push_back(bins_.size());
      const int starts = std::max(1, clips_[c]->frames - 1);
      for (int f = 0; f < starts; f += bin_size_) {
        bins_.push_back({c, f, std::min(bin_size_, starts - f)});
      }
    }
    const auto& bump = sim_.cfg.at("event")
                           .at("fingertip_random_force")
                           .at("func")
                           .at("state");
    const auto body_ids = Indices(bump.at("_global_body_ids"));
    const auto scales = Floats(bump.at("_force_scale"));
    const auto radii = Floats(bump.at("_link_radius"));
    gravity_ = Param(bump, "_gravity_mag");
    for (std::size_t i = 0; i < body_ids.size(); ++i) {
      bumps_.push_back({body_ids[i], scales[i], radii[i]});
    }
    // Distal and tip-sensor contact on one finger counts as a single link.
    const auto& slots =
        sim_.cfg.at("sensors").at("finger_collision").at("state").at("slots");
    for (std::size_t i = 0; i < slots.as_array().size(); ++i) {
      auto name = Name(slots.at(i), "primary_name");
      if (name.find("_link1_") != std::string::npos) {
        continue;
      }
      const auto tip = name.find("_tip_sensor_col");
      if (tip != std::string::npos) {
        name.resize(tip);
        name += "_link4_col";
      }
      contact_columns_[name].push_back(i);
    }
  }

  void Curriculum() override {
    const auto& p =
        sim_.cfg.at("curriculum").at("disturbance_success_rate").at("params");
    curriculum_ = Ramp(p, "full_frac");
  }

  bool Event(const std::string& fn, const Json& p) override {
    if (fn == "pseudo_inertia") {
      const auto& entity = sim_.Asset(p);
      for (int id : sim_.Select(entity, p, "body")) {
        StretchLink(sim_, entity.bodies[id], p);
      }
      return true;
    }
    if (fn == "randomize_pen_dimensions") {
      ResizePen(sim_, p);
      return true;
    }
    if (fn == "effort_limits") {
      auto* limits = sim_.physics.Get("model.actuator_forcerange");
      for (int id : robot_.controls) {
        const float scale = sim_.Uniform(p.at("effort_limit_range"));
        limits[2 * id] *= scale;
        limits[2 * id + 1] *= scale;
      }
    } else if (fn == "reset_to_reference_state") {
      SampleFrame();
      Place(p);
    } else if (fn == "apply_object_disturbance_wrench") {
      ObjectPulse(p);
    } else if (fn == "apply_link_random_force") {
      FingertipBumps(p);
    } else {
      return Hand::Event(fn, p);
    }
    return false;
  }

  void Reset() override {
    counter = 1;
    time_left = Number(command_cfg_.at("resampling_time_range").at(0));
    for (auto* v : {&charge_, &velocity_, &processed_, &frozen_}) {
      std::fill(v->begin(), v->end(), 0);
    }
    mask_left_ = age_ = held_ = 0;
    previous_ = sim_.JointPositions(robot_);
    frames_.clear();
    bias_ = CameraNoise("bias_position_m", "bias_orientation_rad");
    pulse_left_ = 0;
    pulse_ = false;
    const auto& cooldown = sim_.cfg.at("event")
                               .at("fingertip_random_force")
                               .at("params")
                               .at("cooldown_s");
    for (auto& bump : bumps_) {
      bump.active = false;
      bump.remaining = sim_.random.Uniform(0, Number(cooldown.at(1)));
    }
  }

  void Update(bool resetting) override {
    // CommandManager advances on explicit reset too. Physics was placed on
    // start_, and the observation now requests the next frame.
    ++frame_;
    if (!resetting) {
      time_left -= sim_.step_dt;
      if (++score_steps_ >=
          Param(command_cfg_, "adaptive_sampling_update_steps")) {
        score_steps_ = 0;
        const float decay = Param(command_cfg_, "adaptive_sampling_ema_decay");
        for (auto& bin : bins_) {
          if (bin.visits == 0) {
            continue;
          }
          const float keep = std::pow(decay, bin.visits);
          bin.score = keep * bin.score + (1 - keep) * bin.failures / bin.visits;
          bin.visits = bin.failures = 0;
        }
      }
    }
    const int f = Frame();
    const auto& a = clips_[clip_]->arrays;
    const Pose wrist = FramePose(a.at("wrist_pose_w").Frame(f));
    reference_ = wrist.Relative(FramePose(a.at("object_pose_w").Frame(f)));
    const float* joints = a.at("reference_qpos").Frame(f);
    command.assign(joints, joints + robot_.joints.size());
    const auto points = Points(reference_);
    command.insert(command.end(), points.begin(), points.end());
    ref_links_.clear();
    const float* links = a.at("link_pos_w").Frame(f);
    for (std::size_t i = 0; i < links_.size(); ++i) {
      const auto pos = wrist.Local(Read<3>(links + 3 * i));
      ref_links_.push_back(pos);
      command.insert(command.end(), pos.begin(), pos.end());
    }
  }

  void ApplyAction() override {
    if (mask_left_ > 0) {
      if (--mask_left_ == 0) {
        std::fill(frozen_.begin(), frozen_.end(), 0.0F);
      }
    } else if (sim_.random.Unit() <
               Param(action_cfg_, "mask_prob") * curriculum_) {
      int count = Param(action_cfg_, "mask_num_dofs");
      while (count > 0) {
        const int j = sim_.random.Integer(frozen_.size());
        if (frozen_[j] == 0.0F) {
          frozen_[j] = 1.0F;
          --count;
        }
      }
      const int lo = Param(action_cfg_, "mask_duration_min");
      const int hi = std::nearbyint(
          lo + (Param(action_cfg_, "mask_duration_max") - lo) * curriculum_);
      mask_left_ = lo + sim_.random.Integer(hi - lo + 1);
    }
    auto* ctrl = sim_.physics.Get("data.ctrl");
    const auto& clip = action_cfg_.at("residual_clip");
    const float low = Number(clip.at(0));
    const float high = Number(clip.at(1));
    const float alpha = Param(action_cfg_, "alpha");
    for (std::size_t i = 0; i < processed_.size(); ++i) {
      const float residual =
          std::clamp(sim_.action[i] * sim_.action_scale[i], low, high);
      processed_[i] = alpha * residual + (1 - alpha) * processed_[i];
      if (frozen_[i] == 0.0F || sim_.steps == 0) {
        ctrl[sim_.action_controls[i]] =
            command[i] + processed_[i] - robot_.bias[sim_.action_joints[i]];
      }
    }
  }

  bool Terminated(const std::string& fn, const Json& p) override {
    if (fn == "reference_end") {
      return frame_ + 1 >= clips_[clip_]->frames;
    }
    if (fn == "object_position_error_exceeded") {
      return Norm(Object().pos - reference_.pos) > Param(p, "threshold");
    }
    if (fn == "object_shaft_direction_error_exceeded") {
      return Dot(Object().Axis(), reference_.Axis()) <=
             Cos(Param(p, "threshold_deg") * mjPI / 180);
    }
    if (fn == "numerical_instability") {
      auto exceeds = [](const auto& values, float max) {
        return std::any_of(values.begin(), values.end(),
                           [=](float v) { return std::abs(v) > max; });
      };
      const float max_vel = Param(p, "max_vel", 80);
      unstable_ = InvalidPhysics() ||
                  exceeds(sim_.Position(object_.root) - sim_.origin,
                          Param(p, "max_pos", 3)) ||
                  exceeds(ObjectVelocity(), max_vel) ||
                  exceeds(sim_.JointVelocities(robot_), max_vel);
      return unstable_;
    }
    return Task::Terminated(fn, p);
  }

  float Reward(const std::string& fn, const Json& p,
               const Json& term) override {
    if (fn == "object_position_tracking_reward") {
      return Exp(-SquaredNorm(Object().pos - reference_.pos) /
                 SquaredParam(p, "sigma"));
    }
    if (fn == "object_axis_point_tracking_reward") {
      const Pose pen = Object();
      const auto center = pen.pos - reference_.pos;
      const auto offset = (pen.Axis() - reference_.Axis()) *
                          Param(command_cfg_, "axis_point_radius_m");
      const float distance =
          0.5F * (Norm(center + offset) + Norm(center - offset));
      return Exp(-Square(distance / Param(p, "sigma")));
    }
    if (fn == "joint_position_tracking_reward") {
      const auto q = sim_.JointPositions(robot_);
      const auto* range = sim_.physics.Model()->jnt_range;
      float total = 0;
      for (std::size_t i = 0; i < q.size(); ++i) {
        const int j = robot_.joints[i];
        const float diff =
            (q[i] - command[i]) / (range[2 * j + 1] - range[2 * j]);
        total += Exp(-Square(diff / Param(p, "sigma", 0.1F)));
      }
      return total / q.size();
    }
    if (fn == "link_position_tracking_reward") {
      const Pose wrist = Palm();
      float total = 0;
      for (std::size_t i = 0; i < links_.size(); ++i) {
        const auto diff = wrist.Local(sim_.Position(links_[i])) - ref_links_[i];
        total += Exp(-SquaredNorm(diff) / Square(Param(p, "sigma", 0.025F)));
      }
      return total / links_.size();
    }
    if (fn == "normalized_joint_torques_l2") {
      const auto* force = sim_.physics.Get("data.actuator_force");
      const auto* nominal = sim_.physics.Model()->actuator_forcerange;
      return Sum(robot_.controls, [&](int id) {
        return Square(force[id] / nominal[2 * id + 1]);
      });
    }
    if (fn == "sustained_overcurrent") {
      const auto* force = sim_.physics.Get("data.actuator_force");
      const auto* limits = sim_.physics.Get("model.actuator_forcerange");
      const float threshold = Param(p, "threshold");
      float total = 0;
      for (std::size_t i = 0; i < charge_.size(); ++i) {
        const int id = robot_.controls[i];
        const float load =
            std::min(1.0F, std::abs(force[id]) / limits[2 * id + 1]);
        charge_[i] = std::clamp(
            charge_[i] + sim_.step_dt * (load / Param(p, "charge_s") -
                                         charge_[i] / Param(p, "leak_s")),
            0.0F, 1.0F);
        total += std::max(charge_[i] - threshold, 0.0F);
      }
      return total / (1 - threshold);
    }
    if (fn == "finger_self_collision_penalty") {
      const auto& found = sim_.contacts.at("finger_collision").found;
      return Sum(contact_columns_, [&](const auto& col) {
        return std::any_of(col.second.begin(), col.second.end(),
                           [&](int i) { return found[i] > 0; });
      });
    }
    return Task::Reward(fn, p, term);
  }

  std::vector<float> Observation(const std::string& fn,
                                 const Json& p) override {
    if (fn == "object_axis_points_wrist_local_bounded" ||
        fn == "ObjectPoseCameraModel") {
      return Points(Object());
    }
    if (fn == "JointVelFiniteDifference") {
      const auto pos = sim_.JointPositions(robot_);
      const float alpha =
          sim_.step_dt /
          (sim_.step_dt + 1 / (2 * mjPI * Param(p, "lowpass_cutoff_hz")));
      for (std::size_t i = 0; i < pos.size(); ++i) {
        velocity_[i] = (1 - alpha) * velocity_[i] +
                       (pos[i] - previous_[i]) * (alpha / sim_.step_dt);
      }
      previous_ = pos;
      return velocity_;
    }
    if (fn == "joint_position_error") {
      auto pos = sim_.JointPositions(robot_);
      for (std::size_t j = 0; j < pos.size(); ++j) {
        pos[j] -= command[j];
      }
      return pos;
    }
    if (fn == "link_pos_wrist_local" || fn == "link_position_error") {
      const auto wrist = Palm();
      std::vector<float> result;
      for (std::size_t i = 0; i < links_.size(); ++i) {
        auto pos = wrist.Local(sim_.Position(links_[i]));
        if (fn == "link_position_error") {
          pos = pos - ref_links_[i];
        }
        result.insert(result.end(), pos.begin(), pos.end());
      }
      return result;
    }
    return Task::Observation(fn, p);
  }

  void Corrupt(const Json& term, std::vector<float>* values) override {
    if (Function(term) != "ObjectPoseCameraModel") {
      return;
    }
    Pose pose = Object();
    const Pose jitter =
        CameraNoise("noise_position_m", "noise_orientation_rad");
    pose.pos = pose.pos + bias_.pos + jitter.pos;
    pose.quat = Multiply(jitter.quat, Multiply(bias_.quat, pose.quat));
    frames_.push_front(pose);
    const auto& lag = camera_.at("lag_ticks");
    const int low = Number(lag.at(0));
    const int high = Number(lag.at(1));
    const int limit = Param(camera_, "dropout_max_ticks");
    if (static_cast<int>(frames_.size()) > high + limit + 1) {
      frames_.pop_back();
    }
    const float prob = Param(
        camera_, held_ > 0 ? "dropout_continue_prob" : "dropout_enter_prob");
    held_ = held_ < limit && sim_.random.Unit() < prob ? held_ + 1 : 0;
    age_ = std::min(age_ + 1, static_cast<int>(frames_.size()) - 1);
    if (held_ == 0) {
      age_ = std::min(age_, low + sim_.random.Integer(high - low + 1));
    }
    *values = Points(frames_[age_]);
  }

  Json State() const override {
    auto result = Task::State();
    auto& fields = result.as_object();
    fields["trajectory_ids"] = clip_;
    fields["time_steps"] = frame_;
    fields["start_frame"] = start_;
    fields["age"] = age_;
    fields["mask"] = ToJson(frozen_);
#ifdef ENVPOOL_TEST
    if (pulse_) {
      fields["pulse_axis"] = ToJson(pulse_axis_);
    }
#endif
    return result;
  }

 private:
  Pose Palm() const {
    return {sim_.Position(links_[0]), sim_.Orientation(links_[0])};
  }

  Pose Object() const {
    return Palm().Relative(
        {sim_.Position(object_.root), sim_.Orientation(object_.root)});
  }

  std::vector<float> Points(const Pose& pose) const {
    const Vec3 half = pose.Axis() * Param(command_cfg_, "axis_point_radius_m");
    const float scale = Param(command_cfg_, "object_position_tanh_scale_m");
    std::vector<float> result;
    for (const auto& point : {pose.pos + half, pose.pos - half}) {
      for (float v : point) {
        result.push_back(scale * std::tanh(v / scale));
      }
    }
    return result;
  }

  Pose CameraNoise(const char* position, const char* angle) {
    Vec3 pos;
    for (auto& v : pos) {
      v = sim_.Uniform(camera_.at(position));
    }
    const auto axis = sim_.random.Direction<3>();
    return {pos, AxisAngle(axis, sim_.Uniform(camera_.at(angle)))};
  }

  int Frame() const { return std::clamp(frame_, 0, clips_[clip_]->frames - 1); }

  void SampleFrame() {
    if (sim_.steps > 0 && !unstable_ && (sim_.terminated || sim_.truncated)) {
      auto bin_at = [&](int f) {
        const int last = std::max(0, clips_[clip_]->frames - 2);
        return offsets_[clip_] + std::clamp(f, 0, last) / bin_size_;
      };
      const int end = bin_at(frame_);
      for (int i = bin_at(start_); i <= end; ++i) {
        ++bins_[i].visits;
      }
      if (sim_.terminated) {
        ++bins_[end].failures;
      }
    }
    const float mix = Param(command_cfg_, "adaptive_sampling_uniform_mix");
    const float total = Sum(bins_, [](const Bin& b) { return b.score; });
    std::vector<float> weights(bins_.size(), 1.0F);
    if (total > 0) {
      for (std::size_t i = 0; i < bins_.size(); ++i) {
        weights[i] = mix / bins_.size() + (1 - mix) * bins_[i].score / total;
      }
    }
    const auto& bin = bins_[sim_.random.Choice(weights)];
    clip_ = bin.clip;
    start_ = bin.start + sim_.random.Integer(bin.width);
    if (sim_.random.Unit() < Param(command_cfg_, "first_frame_hold_prob")) {
      const auto& duration = command_cfg_.at("first_frame_hold_s");
      const int lo = std::lround(Number(duration.at(0)) / sim_.step_dt);
      const int hi = std::lround(Number(duration.at(1)) / sim_.step_dt);
      start_ = -lo - sim_.random.Integer(hi - lo + 1);
    }
    frame_ = start_;
    unstable_ = false;
  }

  void Place(const Json& p) {
    const auto& clip = *clips_[clip_];
    sim_.WritePose(robot_, wrist_.pos, wrist_.quat);
    const int frame = Frame();
    // A negative start holds frame zero, with zero joint and object velocities.
    const int next = frame_ < 0 ? frame : std::min(frame + 1, clip.frames - 1);
    const auto& joints = clip.arrays.at("reference_qpos");
    const float* now = joints.Frame(frame);
    const float* later = joints.Frame(next);
    auto* q = sim_.physics.Get("data.qpos");
    auto* v = sim_.physics.Get("data.qvel");
    for (std::size_t i = 0; i < robot_.qadr.size(); ++i) {
      q[robot_.qadr[i]] = now[i];
      v[robot_.vadr[i]] = (later[i] - now[i]) / sim_.step_dt;
    }
    auto world = [&](int f) -> Pose {
      const auto measured = FramePose(clip.arrays.at("wrist_pose_w").Frame(f));
      const auto target = measured.Relative(
          FramePose(clip.arrays.at("object_pose_w").Frame(f)));
      return {wrist_.pos + Rotate(wrist_.quat, target.pos),
              Multiply(wrist_.quat, target.quat)};
    };
    const auto pen = world(frame);
    const auto slide =
        curriculum_ * sim_.Uniform(p.at("object_reset_axial_slide_range"));
    const auto roll =
        curriculum_ * sim_.Uniform(p.at("object_reset_roll_range"));
    auto quat = Multiply(pen.quat, AxisAngle({1, 0, 0}, roll));
    if (quat[0] < 0) {
      quat = quat * -1.0F;
    }
    sim_.WritePose(object_, pen.pos + pen.Axis() * slide, quat);
    if (next == frame) {
      return;
    }
    const auto future = world(next);
    auto delta = Multiply(future.quat, Conjugate(pen.quat));
    if (delta[0] < 0) {
      delta = delta * -1.0F;
    }
    const Vec3 axis = Read<3>(delta.data() + 1);
    const float norm = Norm(axis);
    const float speed = 2 * Atan2(norm, delta[0]) / sim_.step_dt;
    sim_.WriteVelocity(object_, (future.pos - pen.pos) * (1 / sim_.step_dt),
                       axis * (speed / std::max(norm, 1.0e-8F)));
  }

  void Wrench(int body, const Vec3& force, const Vec3& torque) {
    auto* x = sim_.physics.Get("data.xfrc_applied") + 6 * body;
    std::copy(force.begin(), force.end(), x);
    std::copy(torque.begin(), torque.end(), x + 3);
  }

  void ObjectPulse(const Json& p) {
    if (curriculum_ == 0 ||
        sim_.steps * sim_.step_dt < Param(p, "warmup_time_s")) {
      return;
    }
    const int b = object_.root;
    const auto rotation = sim_.Orientation(b);
    const auto inertia =
        Read<3>(sim_.physics.Get("model.body_inertia") + 3 * b);
    const float acceleration = Param(p, "angular_accel") * curriculum_;
    pulse_left_ -= sim_.step_dt;
    if (pulse_left_ <= 0) {
      pulse_ = !pulse_;
      if (!pulse_) {
        Wrench(b, {}, {});
        pulse_left_ = sim_.Uniform(p.at("silence_s_range"));
        return;
      }
      const auto& range = p.at("grav_mult_range");
      const float mult = sim_.Uniform(range);
      const float mass = sim_.physics.Get("model.body_mass")[b];
      force_ =
          sim_.random.Direction<3>() * (mult * mass * gravity_ * curriculum_);
      auto angular = RotateInverse(rotation, sim_.random.Direction<3>());
      for (int i = 0; i < 3; ++i) {
        angular[i] *= mult * acceleration * inertia[i] / Number(range.at(1));
      }
      torque_ = Rotate(rotation, angular);
      pulse_left_ = sim_.Uniform(p.at("active_s_range"));
      decay_ = std::pow(Param(p, "decay_to_frac"), sim_.step_dt / pulse_left_);
    } else if (pulse_) {
      force_ = force_ * decay_;
      torque_ = torque_ * decay_;
    }
    if (pulse_) {
      // A world-frame pulse may project onto the low-inertia shaft as it turns.
      const auto shaft = Rotate(rotation, {1, 0, 0});
#ifdef ENVPOOL_TEST
      // The following physics forward pass updates xquat after this event.
      pulse_axis_ = shaft;
#endif
      const float along = Dot(torque_, shaft);
      const float limit = acceleration * inertia[0];
      Wrench(b, force_,
             torque_ + shaft * (std::clamp(along, -limit, limit) - along));
    }
  }

  void FingertipBumps(const Json& p) {
    if (curriculum_ == 0) {
      return;
    }
    for (auto& bump : bumps_) {
      bump.remaining -= sim_.step_dt;
      if (bump.remaining > 0) {
        continue;
      }
      bump.active = !bump.active;
      const int b = bump.body;
      if (!bump.active) {
        Wrench(b, {}, {});
        bump.remaining = sim_.Uniform(p.at("cooldown_s")) - sim_.step_dt;
        continue;
      }
      const float mass = sim_.physics.Get("model.body_mass")[b];
      const float mult = sim_.Uniform(p.at("grav_mult_range"));
      const auto force = sim_.random.Direction<3>() *
                         (mult * mass * gravity_ * bump.scale * curriculum_);
      const float radius = bump.radius * std::cbrt(sim_.random.Unit());
      // An isotropic offset in the COM frame is also isotropic in world space.
      const auto offset = sim_.random.Direction<3>() * radius;
      Wrench(b, force, Cross(offset, force));
      bump.remaining = sim_.Uniform(p.at("duration_s"));
    }
  }

  std::vector<int> links_;
  Clips clips_;
  Pose wrist_, reference_{}, bias_{};
  const Json& camera_;
  std::vector<float> charge_, velocity_, frozen_, previous_;
  std::vector<Vec3> ref_links_;
  std::map<std::string, std::vector<int>> contact_columns_;
  std::deque<Pose> frames_;
  int mask_left_{0}, age_{0}, held_{0};
  int clip_{0}, start_{0}, frame_{0}, bin_size_, score_steps_{0};
  std::vector<int> offsets_;
  std::vector<Bin> bins_;
  std::vector<Bump> bumps_;
  float gravity_, curriculum_{0}, pulse_left_{0}, decay_{1};
  Vec3 force_{}, torque_{};
#ifdef ENVPOOL_TEST
  Vec3 pulse_axis_{};
#endif
  bool unstable_{false}, pulse_{false};
};

}  // namespace

std::unique_ptr<Task> MakePenSpin(Simulation* sim,
                                  const std::string& motion_file) {
  return std::make_unique<PenSpin>(sim, motion_file);
}

}  // namespace mjlab
