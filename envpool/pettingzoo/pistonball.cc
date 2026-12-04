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

#include "envpool/pettingzoo/pistonball.h"

#include <algorithm>
#include <cmath>

#include "envpool/pettingzoo/render.h"
#include "opencv2/imgproc.hpp"

namespace pettingzoo {
namespace {
constexpr double kDT = 1.0 / 20;
}  // namespace

cpBody* Pistons::AddBody(cpBody* body, cpVect position) {
  bodies_.emplace_back(body, cpBodyFree);
  cpBodySetPosition(body, position);
  return cpSpaceAddBody(space_.get(), body);
}

void Pistons::AddShape(cpShape* shape, double friction, double elasticity) {
  shapes_.emplace_back(shape, cpShapeFree);
  cpShapeSetFriction(shape, friction);
  cpShapeSetElasticity(shape, elasticity);
  cpSpaceAddShape(space_.get(), shape);
}

int Pistons::LeftEdge() const {
  return std::max(40, static_cast<int>(cpBodyGetPosition(Ball()).x - 40));
}

void Pistons::Reset() {
  space_.reset(cpSpaceNew());
  shapes_.clear();
  bodies_.clear();
  cpSpaceSetGravity(space_.get(), cpv(0, 750));
  cpSpaceSetCollisionBias(space_.get(), 0.0001);
  auto* wall = cpSpaceGetStaticBody(space_.get());
  auto tl = cpv(40, 40);
  auto tr = cpv(size.width - 40, 40);
  auto bl = cpv(40, 520);
  auto br = cpv(size.width - 40, 520);
  AddShape(cpSegmentShapeNew(wall, tl, tr, 1), 0.64);
  AddShape(cpSegmentShapeNew(wall, tl, bl, 1), 0.64);
  AddShape(cpSegmentShapeNew(wall, bl, br, 1), 0.64);
  AddShape(cpSegmentShapeNew(wall, tr, br, 1), 0.64);

  for (int i = 0; i < players; ++i) {
    auto* piston = AddBody(cpBodyNewKinematic(),
                           cpv(45 + i * 40, 491 - 4 * rng_.Integer(8)));
    AddShape(cpSegmentShapeNew(piston, cpvzero, cpv(30, 0), 5), 0.64);
  }
  int x = std::max(81, size.width - 110 + (drop_ ? rng_.Integer(61) - 30 : 0));
  int y = 410 + (drop_ ? rng_.Integer(31) - 15 : 0);
  double inertia = cpMomentForCircle(mass_, 0, 40, cpvzero);
  cpBody* ball = AddBody(cpBodyNew(mass_, inertia), cpv(x, y));
  if (rotate_) {
    cpBodySetAngularVelocity(ball, rng_.Uniform(-6 * CV_PI, 6 * CV_PI));
  }
  AddShape(cpCircleShapeNew(ball, 40, cpvzero), friction_, elasticity_);
  previous_ = LeftEdge();
  distance_ = previous_ - 40;
}

void Pistons::Move(int piston, float action) {
  auto* body = bodies_[piston].get();
  auto pos = cpBodyGetPosition(body);
  // The control is float32, while the physics solver uses doubles.
  pos.y = std::clamp(static_cast<float>(pos.y) - 4 * action, 427.0F, 491.0F);
  cpBodySetPosition(body, pos);
  // One physics tick per AEC action, including intermediate piston moves.
  cpSpaceStep(space_.get(), kDT);
}

void Pistons::Update() {
  int x = LeftEdge();
  if (x + cpBodyGetVelocity(Ball()).x * kDT <= 41) {
    Finish();
  }
  double reward =
      (previous_ - x) * 100.0 / distance_ + (terminated[0] ? 0 : penalty_);
  std::fill(rewards.begin(), rewards.end(), reward);
  previous_ = x;
}

void Pistons::Snapshot(double* out) const {
  auto pos = cpBodyGetPosition(Ball());
  *out++ = pos.x;
  *out++ = pos.y;
  *out++ = cpBodyGetAngularVelocity(Ball());
  for (int i = 0; i < players; ++i) {
    *out++ = cpBodyGetPosition(bodies_[i].get()).y;
  }
}

cv::Mat Pistons::Draw() const {
  using envpool::render::Blit;
  const cv::Scalar wall(58, 64, 65);
  const cv::Scalar blue(65, 159, 221);
  cv::Mat frame(size, CV_8UC3, wall);
  frame(cv::Rect(20, 20, size.width - 40, 520)).setTo(cv::Scalar(68, 76, 77));
  frame(cv::Rect(40, 40, size.width - 80, 457)).setTo(cv::Scalar::all(255));
  auto pos = cpBodyGetPosition(Ball());
  double angle = cpBodyGetAngle(Ball());
  cv::Point center(static_cast<int>(pos.x), static_cast<int>(pos.y));
  cv::circle(frame, center, 40, blue, -1);
  cv::line(frame, center,
           {static_cast<int>(center.x + 39 * std::cos(angle)),
            static_cast<int>(center.y + 39 * std::sin(angle))},
           wall, 2);
  const auto& piston = Sprite("piston");
  const auto& base = Sprite("piston_body");
  for (int i = 0; i < players; ++i) {
    int x = 40 * (i + 1);
    double y = cpBodyGetPosition(bodies_[i].get()).y;
    Blit(frame, piston, {x, static_cast<int>(y - 5)});
    Blit(frame, base, {x, 497});
    frame(cv::Rect(x + 11, static_cast<int>(y + 6), 18,
                   static_cast<int>(509 - y)))
        .setTo(blue);
  }
  return frame;
}

void Pistons::Observe(Obs* out) const {
  auto frame = Draw();
  for (int i = 0; i < players; ++i) {
    frame(cv::Rect(40 * i, 40, 120, 457))
        .copyTo(cv::Mat(457, 120, CV_8UC3, out));
    out += 457 * 120 * 3;
  }
}

}  // namespace pettingzoo
