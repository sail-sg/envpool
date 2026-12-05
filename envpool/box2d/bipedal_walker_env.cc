// Copyright 2022 Garena Online Private Limited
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

#include "envpool/box2d/bipedal_walker_env.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "envpool/box2d/utils.h"
#include "opencv2/opencv.hpp"

namespace box2d {

float BipedalWalkerLidarCallback::ReportFixture(b2Fixture* fixture,
                                                const b2Vec2& point,
                                                const b2Vec2& normal,
                                                float frac) {
  if ((fixture->GetFilterData().categoryBits & 1) == 0) {
    return -1;
  }
  fraction = frac;
  return frac;
}

BipedalWalkerContactDetector::BipedalWalkerContactDetector(
    BipedalWalkerBox2dEnv* env)
    : env_(env) {}

void BipedalWalkerContactDetector::BeginContact(b2Contact* contact) {
  b2Body* body_a = contact->GetFixtureA()->GetBody();
  b2Body* body_b = contact->GetFixtureB()->GetBody();
  if (env_->walker_.hull == body_a || env_->walker_.hull == body_b) {
    env_->done_ = true;
  }
  env_->walker_.Contact(body_a, body_b, true);
}

void BipedalWalkerContactDetector::EndContact(b2Contact* contact) {
  env_->walker_.Contact(contact->GetFixtureA()->GetBody(),
                        contact->GetFixtureB()->GetBody(), false);
}

void WalkerWorld::Walker::Contact(b2Body* a, b2Body* b, bool touching) {
  for (int i : {1, 3}) {
    if (legs[i] == a || legs[i] == b) {
      ground_contact[i] = touching ? 1.0F : 0.0F;
    }
  }
}

BipedalWalkerBox2dEnv::BipedalWalkerBox2dEnv(bool hardcore,
                                             int max_episode_steps)
    : max_episode_steps_(max_episode_steps),
      elapsed_step_(max_episode_steps + 1),
      hardcore_(hardcore) {
  world_ = std::make_unique<b2World>(b2Vec2(0, -10));
}

std::pair<int, int> BipedalWalkerBox2dEnv::RenderSize(int width,
                                                      int height) const {
  return {width > 0 ? width : static_cast<int>(kViewportW),
          height > 0 ? height : static_cast<int>(kViewportH)};
}

std::array<float, 7> BipedalWalkerBox2dEnv::BodyState(
    const b2Body* body) const {
  const auto pos = body->GetPosition();
  const auto vel = body->GetLinearVelocity();
  return {pos.x,
          pos.y,
          body->GetAngle(),
          vel.x,
          vel.y,
          body->GetAngularVelocity(),
          body->IsAwake() ? 1.0f : 0.0f};
}

std::vector<float> BipedalWalkerBox2dEnv::CloudPolyState() const {
  std::vector<float> data;
  data.reserve(cloud_poly_.size() * 5 * 2);
  for (const auto& cloud : cloud_poly_) {
    for (const auto& point : cloud.points) {
      data.emplace_back(point.x);
      data.emplace_back(point.y);
    }
  }
  return data;
}

void WalkerWorld::CreateTerrain(std::vector<b2Vec2> poly) {
  b2BodyDef bd;
  bd.type = b2_staticBody;

  b2PolygonShape shape;
  shape.Set(poly.data(), poly.size());

  b2FixtureDef fd;
  fd.shape = &shape;
  fd.friction = kFriction;

  auto* t = world_->CreateBody(&bd);
  t->CreateFixture(&fd);
  terrain_.emplace_back(t);
}

void BipedalWalkerBox2dEnv::ResetBox2d(std::mt19937* gen) {
  if (walker_.hull != nullptr) {
    world_->SetContactListener(nullptr);
    for (auto* body : terrain_) {
      world_->DestroyBody(body);
    }
    terrain_.clear();
    walker_.Destroy(world_.get());
  }
  scroll_ = 0;
  listener_ = std::make_unique<BipedalWalkerContactDetector>(this);
  world_->SetContactListener(listener_.get());
  GenerateTerrain(gen, kTerrainLength, hardcore_);
  b2Filter filter;
  filter.categoryBits = 0x0020;
  filter.maskBits = 0x0001;
  initial_force_ = RandUniform(-kInitialRandom, kInitialRandom)(*gen);
  walker_.Create(world_.get(), kTerrainStep * kTerrainStartpad / 2,
                 initial_force_, filter);
}

void WalkerWorld::GenerateTerrain(std::mt19937* gen, int length,
                                  bool hardcore) {
  // terrain
  {
    int state = kGrass;
    double velocity = 0.0;
    double y = kTerrainHeight;
    int counter = kTerrainStartpad;
    bool oneshot = false;
    std::vector<double> terrain_x;
    std::vector<double> terrain_y;
    double original_y = 0.0;
    int stair_steps = 0;
    int stair_width = 0;
    int stair_height = 0;
    for (int i = 0; i < length; ++i) {
      double x = i * kTerrainStep;
      terrain_x.emplace_back(x);
      if (state == kGrass && !oneshot) {
        velocity = 0.8 * velocity + 0.01 * Sign(kTerrainHeight - y);
        if (i > kTerrainStartpad) {
          velocity += RandUniform(-1, 1)(*gen) / kScaleDouble;
        }
        y += velocity;
      } else if (state == kPit && oneshot) {
        counter = RandInt(3, 4)(*gen);
        std::vector<b2Vec2> poly{Vec2(x, y), Vec2(x + kTerrainStep, y),
                                 Vec2(x + kTerrainStep, y - 4 * kTerrainStep),
                                 Vec2(x, y - 4 * kTerrainStep)};
        CreateTerrain(poly);
        for (auto& p : poly) {
          p = Vec2(p.x + kTerrainStep * counter, p.y);
        }
        CreateTerrain(poly);
        counter += 2;
        original_y = y;
      } else if (state == kPit && !oneshot) {
        y = original_y;
        if (counter > 1) {
          y -= 4 * kTerrainStep;
        }
      } else if (state == kStump && oneshot) {
        counter = RandInt(1, 2)(*gen);
        auto size = kTerrainStep * counter;
        std::vector<b2Vec2> poly{Vec2(x, y), Vec2(x + size, y),
                                 Vec2(x + size, y + size), Vec2(x, y + size)};
        CreateTerrain(poly);
      } else if (state == kStairs && oneshot) {
        stair_height = RandUniform(0, 1)(*gen) > 0.5 ? 1 : -1;
        stair_width = 4;
        stair_steps = RandInt(3, 4)(*gen);
        original_y = y;
        for (int s = 0; s < stair_steps; ++s) {
          std::vector<b2Vec2> poly{
              Vec2(x + kTerrainStep * s * stair_width,
                   y + kTerrainStep * s * stair_height),
              Vec2(x + kTerrainStep * (1 + s) * stair_width,
                   y + kTerrainStep * s * stair_height),
              Vec2(x + kTerrainStep * (1 + s) * stair_width,
                   y + kTerrainStep * (s * stair_height - 1)),
              Vec2(x + kTerrainStep * s * stair_width,
                   y + kTerrainStep * (s * stair_height - 1))};
          CreateTerrain(poly);
        }
        counter = stair_steps * stair_width;
      } else if (state == kStairs && !oneshot) {
        int s = stair_steps * stair_width - counter - stair_height;
        y = original_y + kTerrainStep * s / stair_width * stair_height;
      }
      oneshot = false;
      terrain_y.emplace_back(y);
      if (--counter == 0) {
        counter = RandInt(kTerrainGrass / 2, kTerrainGrass - 1)(*gen);
        if (state == kGrass && hardcore) {
          state = RandInt(1, kStates - 1)(*gen);
        } else {
          state = kGrass;
        }
        oneshot = true;
      }
    }
    for (std::size_t i = 0; i < terrain_x.size() - 1; ++i) {
      b2BodyDef bd;
      bd.type = b2_staticBody;

      b2EdgeShape shape;
      shape.Set(Vec2(terrain_x[i], terrain_y[i]),
                Vec2(terrain_x[i + 1], terrain_y[i + 1]));

      b2FixtureDef fd;
      fd.shape = &shape;
      fd.friction = kFriction;
      fd.filter.categoryBits = 0x0001;

      auto* t = world_->CreateBody(&bd);
      t->CreateFixture(&fd);
      terrain_.emplace_back(t);
    }
    std::reverse(terrain_.begin(), terrain_.end());
  }

  cloud_poly_.clear();
  for (int i = 0; i < length / 20; ++i) {
    float x = RandUniform(0, length)(*gen) * kTerrainStep;
    auto y = static_cast<float>(kViewportH / kScaleDouble * 3 / 4);
    BipedalWalkerCloudPoly cloud;
    cloud.x1 = x;
    cloud.x2 = x;
    for (int a = 0; a < 5; ++a) {
      float px = x + 15 * kTerrainStep * std::sin(3.14f * 2 * a / 5) +
                 RandUniform(0, 5 * kTerrainStep)(*gen);
      float py = y + 5 * kTerrainStep * std::cos(3.14f * 2 * a / 5) +
                 RandUniform(0, 5 * kTerrainStep)(*gen);
      cloud.points[a] = Vec2(px, py);
      cloud.x1 = std::min(cloud.x1, px);
      cloud.x2 = std::max(cloud.x2, px);
    }
    cloud_poly_.emplace_back(cloud);
  }
}

void WalkerWorld::Walker::Destroy(b2World* world) {
  world->DestroyBody(hull);
  hull = nullptr;
  for (auto* leg : legs) {
    world->DestroyBody(leg);
  }
}

void WalkerWorld::Walker::Create(b2World* world, double init_x, float force,
                                 const b2Filter& filter) {
  double init_y = kTerrainHeight + 2 * kLegH;
  {
    b2BodyDef bd;
    bd.type = b2_dynamicBody;
    bd.position = Vec2(init_x, init_y);

    b2PolygonShape shape;
    std::array<b2Vec2, kHullPoly.size()> vertices{};
    for (int i = 0; i < static_cast<int>(vertices.size()); ++i) {
      vertices[i] =
          Vec2(kHullPoly[i][0] / kScaleDouble, kHullPoly[i][1] / kScaleDouble);
    }
    shape.Set(vertices.data(), vertices.size());

    b2FixtureDef fd;
    fd.shape = &shape;
    fd.density = 5.0;
    fd.friction = 0.1;
    fd.filter = filter;
    fd.restitution = 0.0;

    hull = world->CreateBody(&bd);
    hull->CreateFixture(&fd);
    hull->ApplyForceToCenter(Vec2(force, 0), true);
  }

  // leg
  for (int index = 0; index < 2; ++index) {
    float sign = index == 0 ? -1 : 1;

    // upper leg
    b2BodyDef bd;
    bd.type = b2_dynamicBody;
    bd.position = Vec2(init_x, init_y - kLegH / 2 - kLegDown);
    bd.angle = sign * 0.05f;

    b2PolygonShape shape;
    shape.SetAsBox(static_cast<float>(kLegW / 2),
                   static_cast<float>(kLegH / 2));

    b2FixtureDef fd;
    fd.shape = &shape;
    fd.density = 1.0;
    fd.filter = filter;
    fd.restitution = 0.0;

    legs[index * 2] = world->CreateBody(&bd);
    legs[index * 2]->CreateFixture(&fd);
    ground_contact[index * 2] = 0;

    b2RevoluteJointDef rjd;
    rjd.bodyA = hull;
    rjd.bodyB = legs[index * 2];
    rjd.localAnchorA = Vec2(0, kLegDown);
    rjd.localAnchorB = Vec2(0, kLegH / 2);
    rjd.referenceAngle = rjd.bodyB->GetAngle() - rjd.bodyA->GetAngle();
    rjd.enableMotor = true;
    rjd.enableLimit = true;
    rjd.maxMotorTorque = kMotorsTorque;
    rjd.motorSpeed = sign;
    rjd.lowerAngle = -0.8;
    rjd.upperAngle = 1.1;
    rjd.type = b2JointType::e_revoluteJoint;
    joints[index * 2] = static_cast<b2RevoluteJoint*>(world->CreateJoint(&rjd));

    // lower leg
    bd.position = Vec2(init_x, init_y - kLegH * 3 / 2 - kLegDown);
    shape.SetAsBox(static_cast<float>(0.8 * kLegW / 2),
                   static_cast<float>(kLegH / 2));
    legs[index * 2 + 1] = world->CreateBody(&bd);
    legs[index * 2 + 1]->CreateFixture(&fd);
    ground_contact[index * 2 + 1] = 0;

    rjd.bodyA = legs[index * 2];
    rjd.bodyB = legs[index * 2 + 1];
    rjd.localAnchorA = Vec2(0, -kLegH / 2);
    rjd.localAnchorB = Vec2(0, kLegH / 2);
    rjd.referenceAngle = rjd.bodyB->GetAngle() - rjd.bodyA->GetAngle();
    rjd.motorSpeed = 1;
    rjd.lowerAngle = -1.6;
    rjd.upperAngle = -0.1;
    joints[index * 2 + 1] =
        static_cast<b2RevoluteJoint*>(world->CreateJoint(&rjd));
  }
}

float WalkerWorld::Walker::Control(const float* action) {
  float effort = 0;
  for (int i = 0; i < 4; ++i) {
    float clip = std::min(std::abs(action[i]), 1.0F);
    joints[i]->SetMotorSpeed((i % 2 == 0 ? kSpeedHip : kSpeedKnee) *
                             Sign(action[i]));
    joints[i]->SetMaxMotorTorque(kMotorsTorque * clip);
    effort += clip;
  }
  return effort;
}

b2Vec2 WalkerWorld::Walker::Ray(int i) const {
  auto pos = hull->GetPosition();
  return Vec2(pos.x + std::sin(1.5 * i / kLidarNum) * kLidarRange,
              pos.y - std::cos(1.5 * i / kLidarNum) * kLidarRange);
}

void WalkerWorld::Walker::Observe(b2World* world, float* out) {
  auto pos = hull->GetPosition();
  auto vel = hull->GetLinearVelocity();
  for (int i = 0; i < kLidarNum; ++i) {
    lidar[i].fraction = 1.0;
    world->RayCast(&lidar[i], pos, Ray(i));
  }
  out[0] = hull->GetAngle();
  out[1] = 2.0 * hull->GetAngularVelocity() / kFPS;
  out[2] = 0.3 * vel.x * kViewportW / kScaleDouble / kFPS;
  out[3] = 0.3 * vel.y * kViewportH / kScaleDouble / kFPS;
  out[4] = joints[0]->GetJointAngle();
  out[5] = joints[0]->GetJointSpeed() / kSpeedHip;
  out[6] = joints[1]->GetJointAngle() + 1.0;
  out[7] = joints[1]->GetJointSpeed() / kSpeedKnee;
  out[8] = ground_contact[1];
  out[9] = joints[2]->GetJointAngle();
  out[10] = joints[2]->GetJointSpeed() / kSpeedHip;
  out[11] = joints[3]->GetJointAngle() + 1.0;
  out[12] = joints[3]->GetJointSpeed() / kSpeedKnee;
  out[13] = ground_contact[3];
  for (int i = 0; i < kLidarNum; ++i) {
    out[14 + i] = lidar[i].fraction;
  }
}

void BipedalWalkerBox2dEnv::StepBox2d(std::mt19937* gen, float action0,
                                      float action1, float action2,
                                      float action3) {
  const std::array<float, 4> action{action0, action1, action2, action3};
  float effort = walker_.Control(action.data());
  world_->Step(1.0F / kFPS, 6 * 30, 2 * 30);
  walker_.Observe(world_.get(), obs_.data());
  auto pos = walker_.hull->GetPosition();

  auto shaping = 130 * pos.x / kScaleFloat - 5 * std::abs(obs_[0]);
  reward_ = 0;
  if (elapsed_step_ > 0) {
    reward_ = shaping - prev_shaping_;
  }
  prev_shaping_ = shaping;
  reward_ -= 0.00035f * kMotorsTorque * effort;

  if (done_ || pos.x < 0) {
    done_ = true;
    reward_ = -100;
  }
  if (pos.x > (kTerrainLength - kTerrainGrass) * kTerrainStep) {
    done_ = true;
  }
  if (elapsed_step_ >= max_episode_steps_) {
    done_ = true;
  }

  scroll_ = pos.x - static_cast<float>(kViewportW / kScaleDouble / 5);
#ifdef ENVPOOL_TEST
  // info
  terrain_edge_path2_.clear();
  terrain_poly_path4_.clear();
  leg_path4_.clear();
  hull_path5_.clear();
  // terrain
  for (auto* b : terrain_) {
    b2Fixture& f = b->GetFixtureList()[0];
    auto trans = f.GetBody()->GetTransform();
    if (f.GetShape()->GetType() == 1) {
      auto* shape = static_cast<b2EdgeShape*>(f.GetShape());
      b2Vec2 v1 = kScaleFloat * b2Mul(trans, shape->m_vertex1);
      b2Vec2 v2 = kScaleFloat * b2Mul(trans, shape->m_vertex2);
      terrain_edge_path2_.emplace_back(v1.x);
      terrain_edge_path2_.emplace_back(v1.y);
      terrain_edge_path2_.emplace_back(v2.x);
      terrain_edge_path2_.emplace_back(v2.y);
    } else {
      auto* shape = static_cast<b2PolygonShape*>(f.GetShape());
      for (int i = 0; i < shape->m_count; ++i) {
        b2Vec2 v = kScaleFloat * b2Mul(trans, shape->m_vertices[i]);
        terrain_poly_path4_.emplace_back(v.x);
        terrain_poly_path4_.emplace_back(v.y);
      }
    }
  }
  // legs
  for (auto* b : walker_.legs) {
    b2Fixture& f = b->GetFixtureList()[0];
    auto trans = f.GetBody()->GetTransform();
    auto* shape = static_cast<b2PolygonShape*>(f.GetShape());
    for (int i = 0; i < shape->m_count; ++i) {
      b2Vec2 v = kScaleFloat * b2Mul(trans, shape->m_vertices[i]);
      leg_path4_.emplace_back(v.x);
      leg_path4_.emplace_back(v.y);
    }
  }
  // hull
  b2Fixture& f = walker_.hull->GetFixtureList()[0];
  auto trans = f.GetBody()->GetTransform();
  auto* shape = static_cast<b2PolygonShape*>(f.GetShape());
  for (int i = 0; i < shape->m_count; ++i) {
    b2Vec2 v = kScaleFloat * b2Mul(trans, shape->m_vertices[i]);
    hull_path5_.emplace_back(v.x);
    hull_path5_.emplace_back(v.y);
  }
#endif
}

void BipedalWalkerBox2dEnv::BipedalWalkerReset(std::mt19937* gen) {
  elapsed_step_ = 0;
  done_ = false;
  ResetBox2d(gen);
  StepBox2d(gen, 0, 0, 0, 0);
}

void BipedalWalkerBox2dEnv::BipedalWalkerStep(std::mt19937* gen, float action0,
                                              float action1, float action2,
                                              float action3) {
  ++elapsed_step_;
  StepBox2d(gen, action0, action1, action2, action3);
}

cv::Mat WalkerWorld::DrawWorld(double scroll, const Walker* walkers, int count,
                               const b2Body* package, int ray) const {
  double scale =
      package == nullptr ? kScaleDouble : kScaleDouble * 1.75 / (0.75 * count);
  int start = static_cast<int>(scroll * scale);
  auto point = [&](double x, double y) {
    return cv::Point(static_cast<int>(x * scale) - start,
                     static_cast<int>(y * scale));
  };
  cv::Mat frame(static_cast<int>(kViewportH), static_cast<int>(kViewportW),
                CV_8UC3, cv::Scalar(215, 215, 255));
  std::vector<cv::Point> polygon;
  auto fill = [&](const cv::Scalar& color, const cv::Scalar& outline) {
    cv::fillConvexPoly(frame, polygon, color);
    cv::polylines(frame, polygon, true, outline, 1, cv::LINE_AA);
  };
  for (const auto& cloud : cloud_poly_) {
    if (cloud.x2 < scroll / 2 || cloud.x1 > scroll / 2 + kViewportW / scale) {
      continue;
    }
    polygon.clear();
    for (const auto& p : cloud.points) {
      polygon.push_back(point(p.x + scroll / 2, p.y));
    }
    fill(cv::Scalar::all(255), cv::Scalar::all(255));
  }
  auto body = [&](const b2Body* b, const cv::Scalar& color,
                  const cv::Scalar& outline) {
    const auto* shape =
        static_cast<const b2PolygonShape*>(b->GetFixtureList()->GetShape());
    polygon.clear();
    for (int j = 0; j < shape->m_count; ++j) {
      auto p = b->GetWorldPoint(shape->m_vertices[j]);
      polygon.push_back(point(p.x, p.y));
    }
    fill(color, outline);
  };
  int index = 0;
  for (const auto* piece : terrain_) {
    const auto* shape = piece->GetFixtureList()->GetShape();
    if (shape->GetType() == b2Shape::e_edge) {
      const auto* edge = static_cast<const b2EdgeShape*>(shape);
      auto a = edge->m_vertex1;
      auto b = edge->m_vertex2;
      polygon = {point(a.x, a.y), point(b.x, b.y), point(b.x, 0),
                 point(a.x, 0)};
      cv::fillConvexPoly(frame, polygon, cv::Scalar(102, 153, 76));
      cv::line(frame, polygon[0], polygon[1],
               cv::Scalar(76, index++ % 2 == 0 ? 255 : 204, 76), 1,
               cv::LINE_AA);
    } else {
      body(piece, cv::Scalar::all(255), cv::Scalar::all(153));
    }
  }
  if (package != nullptr) {
    body(package, {127, 102, 229}, {76, 76, 127});
  }
  for (int i = 0; i < count; ++i) {
    const auto& walker = walkers[i];
    if (walker.hull == nullptr) {
      continue;
    }
    if (ray >= 0) {
      auto a = walker.hull->GetPosition();
      auto b = a + walker.lidar[ray].fraction * (walker.Ray(ray) - a);
      cv::line(frame, point(a.x, a.y), point(b.x, b.y), cv::Scalar(255, 0, 0));
    }
    for (int j = 0; j < 4; ++j) {
      int s = j < 2 ? -25 : 25;
      body(walker.legs[j], cv::Scalar(153 - s, 76 - s, 127 - s),
           cv::Scalar(102 - s, 51 - s, 76 - s));
    }
    body(walker.hull, {127, 51, 229}, {76, 76, 127});
  }
  double x = 3 * kTerrainStep;
  double y = kTerrainHeight + 50 / kScaleDouble;
  cv::line(frame, point(x, kTerrainHeight), point(x, y), cv::Scalar(), 1,
           cv::LINE_AA);
  polygon = {point(x, y), point(x, y - 10 / kScaleDouble),
             point(x + 25 / kScaleDouble, y - 5 / kScaleDouble)};
  fill(cv::Scalar(230, 51, 0), cv::Scalar());
  cv::flip(frame, frame, 0);
  return frame;
}

void BipedalWalkerBox2dEnv::Render(int width, int height, int /*camera_id*/,
                                   unsigned char* rgb) {
  if (walker_.hull == nullptr) {
    throw std::runtime_error("render called before BipedalWalker reset");
  }
  auto frame = DrawWorld(scroll_, &walker_, 1);
  cv::Mat output(height, width, CV_8UC3, rgb);
  cv::resize(frame, output, output.size());
}

}  // namespace box2d
