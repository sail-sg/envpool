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

#include "envpool/pettingzoo/multiwalker.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>

namespace pettingzoo {
namespace {
constexpr int kSeparation = 10;
}  // namespace

void Multiwalker::BeginContact(b2Contact* contact) {
  auto* a = contact->GetFixtureA()->GetBody();
  auto* b = contact->GetFixtureB()->GetBody();
  bool load = a == package_ || b == package_;
  bool hull = false;
  for (int i = 0; i < players; ++i) {
    auto& w = walkers_[i];
    if (w.hull == nullptr) {
      continue;
    }
    if (w.hull == a || w.hull == b) {
      hull = true;
      if (!load) {
        fallen_[i] = true;
      }
    }
    w.Contact(a, b, true);
  }
  dropped_ |= load && !hull;
}

void Multiwalker::EndContact(b2Contact* contact) {
  for (auto& w : walkers_) {
    if (w.hull != nullptr) {
      w.Contact(contact->GetFixtureA()->GetBody(),
                contact->GetFixtureB()->GetBody(), false);
    }
  }
}

void Multiwalker::Reset() {
  world_ = std::make_unique<b2World>(b2Vec2(0, -10));
  world_->SetContactListener(this);
  terrain_.clear();
  dropped_ = false;
  scan_ = 0;
  std::fill(fallen_.begin(), fallen_.end(), false);

  double start = kTerrainStep * kTerrainStartpad / 2;
  double gap = kSeparation * kTerrainStep;
  b2BodyDef body;
  body.type = b2_dynamicBody;
  body.position =
      box2d::Vec2(start + (players - 1) * gap / 2, kTerrainHeight + 3 * kLegH);
  package_ = world_->CreateBody(&body);
  b2PolygonShape shape;
  double hw = package_length_ / 2;
  double hh = 5 / kScaleDouble;
  std::array<b2Vec2, 4> corners{box2d::Vec2(-hw, hh), box2d::Vec2(hw, hh),
                                box2d::Vec2(hw, -hh), box2d::Vec2(-hw, -hh)};
  shape.Set(corners.data(), corners.size());
  b2FixtureDef fixture;
  fixture.shape = &shape;
  fixture.density = 1;
  fixture.friction = 0.5F;
  fixture.filter.categoryBits = 4;
  package_->CreateFixture(&fixture);

  GenerateTerrain(&gen_, length_, false);
  for (int i = 0; i < players; ++i) {
    double x = start + i * gap;
    b2Filter filter;
    filter.groupIndex = -static_cast<int>(x);
    walkers_[i].Create(world_.get(), x, force_, filter);
  }
  Update(true);
}

void Multiwalker::Step(const float* actions) {
  for (int i = 0; i < players; ++i) {
    if (!terminated[i]) {
      walkers_[i].Control(actions + 4 * i);
    }
  }
  world_->Step(1.0F / kFPS, 6 * 30, 2 * 30);
  Update(false);
}

void Multiwalker::Update(bool reset) {
  auto package = package_->GetPosition();
  double progress = forward_ * 130 * (package.x - previous_x_) / kScaleDouble;
  previous_x_ = package.x;
  double total_x = 0;
#ifdef ENVPOOL_TEST
  noise_.clear();
#endif
  auto noisy = [&](double value, double scale) {
    double noise = scale * normal_(gen_);
#ifdef ENVPOOL_TEST
    noise_.push_back(noise);
#endif
    return value + noise;
  };
  for (int i = 0; i < players; ++i) {
    auto& w = walkers_[i];
    float* out = obs_.data() + 31 * i;
    std::fill_n(out, 31, 0);
    double shaping = 0;
    if (w.hull != nullptr) {
      w.Observe(world_.get(), out);
      auto pos = w.hull->GetPosition();
      total_x += pos.x;
      auto relative = [&](int offset, b2Vec2 p) {
        out[offset] = noisy((p.x - pos.x) / package_length_, position_noise_);
        out[offset + 1] =
            noisy((p.y - pos.y) / package_length_, position_noise_);
      };
      for (int j : {i - 1, i + 1}) {
        if (j >= 0 && j < players && walkers_[j].hull != nullptr) {
          relative(j < i ? 24 : 26, walkers_[j].hull->GetPosition());
        }
      }
      relative(28, package);
      out[30] = noisy(package_->GetAngle(), angle_noise_);
      shaping = -5.0 * std::abs(out[0]);
    }
    rewards[i] = reset ? 0 : progress + shaping - shaping_[i];
    shaping_[i] = shaping;
  }
  scroll_ = total_x / players - kViewportW / kScaleDouble / 5 -
            (players - 1) * kSeparation * kTerrainStep;
  if (reset) {
    return;
  }
  bool failed = dropped_ || package.x < 0;
  for (int i = 0; i < players; ++i) {
    if (fallen_[i]) {
      rewards[i] += fall_;
      if (remove_ && walkers_[i].hull != nullptr) {
        walkers_[i].Destroy(world_.get());
        shaping_[i] = 0;
      }
      if (stop_) {
        failed = true;
      } else {
        rewards[i] += terminate_;
      }
    }
  }
  bool finish = failed || package.x > (length_ - kTerrainGrass) * kTerrainStep;
  double mean = std::accumulate(rewards.begin(), rewards.end(), 0.0) / players;
  for (int i = 0; i < players; ++i) {
    rewards[i] = terminated[i] ? 0
                               : (shared_ ? mean : rewards[i]) +
                                     (failed ? terminate_ : 0);
    terminated[i] = fallen_[i] || finish;
  }
}

#ifdef ENVPOOL_TEST
void Multiwalker::Snapshot(double* out) const {
  *out++ = force_;
  // Edges are stored in reverse order for painting. The x grid is fixed.
  for (auto it = terrain_.rbegin(); it != terrain_.rend(); ++it) {
    const auto* edge =
        static_cast<const b2EdgeShape*>((*it)->GetFixtureList()->GetShape());
    *out++ = edge->m_vertex1.y;
    if (*it == terrain_.front()) {
      *out++ = edge->m_vertex2.y;
    }
  }
  for (const auto& cloud : cloud_poly_) {
    for (auto p : cloud.points) {
      *out++ = p.x;
      *out++ = p.y;
    }
  }
  std::fill_n(out, 7 * players, 0);
  std::copy(noise_.begin(), noise_.end(), out);
}
#endif

cv::Mat Multiwalker::Draw() {
  scan_ = (scan_ + 1) % 100;
  int ray = scan_ < kLidarNum ? scan_ : 2 * kLidarNum - scan_ - 1;
  return DrawWorld(scroll_, walkers_.data(), players, package_, ray);
}

}  // namespace pettingzoo
