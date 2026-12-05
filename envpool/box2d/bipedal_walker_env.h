/*
 * Copyright 2022 Garena Online Private Limited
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
// https://github.com/openai/gym/blob/0.23.1/gym/envs/box2d/bipedal_walker.py

#ifndef ENVPOOL_BOX2D_BIPEDAL_WALKER_ENV_H_
#define ENVPOOL_BOX2D_BIPEDAL_WALKER_ENV_H_

#include <Box2D/Box2D.h>

#include <array>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "envpool/core/env.h"
#include "opencv2/core.hpp"

namespace box2d {

class BipedalWalkerContactDetector;

struct BipedalWalkerCloudPoly {
  std::array<b2Vec2, 5> points;
  float x1;
  float x2;
};

class BipedalWalkerLidarCallback : public b2RayCastCallback {
 public:
  float fraction = 1.0F;

  float ReportFixture(b2Fixture* fixture, const b2Vec2& point,
                      const b2Vec2& normal, float fraction) override;
};

// The single walker and PettingZoo Multiwalker use the same terrain, body
// geometry, motor controller, contact sensors and 24-dimensional
// proprioception.
class WalkerWorld {
 protected:
  static constexpr float kFPS = 50;
  static constexpr float kScaleFloat = 30.0;
  static constexpr double kScaleDouble = 30.0;
  static constexpr float kMotorsTorque = 80;
  static constexpr float kSpeedHip = 4;
  static constexpr float kSpeedKnee = 6;
  static constexpr double kLidarRange = 160 / kScaleDouble;
  static constexpr double kInitialRandom = 5;
  static constexpr std::array<std::array<double, 2>, 5> kHullPoly = {{
      {-30, 9},
      {6, 9},
      {34, 1},
      {34, -8},
      {-30, -8},
  }};
  static constexpr double kLegDown = -8 / kScaleDouble;
  static constexpr double kLegW = 8 / kScaleDouble;
  static constexpr double kLegH = 34 / kScaleDouble;
  static constexpr double kViewportW = 600;
  static constexpr double kViewportH = 400;
  static constexpr double kTerrainStep = 14 / kScaleDouble;
  static constexpr double kTerrainHeight = kViewportH / kScaleDouble / 4;
  static constexpr float kFriction = 2.5;
  static constexpr int kTerrainLength = 200;
  static constexpr int kTerrainGrass = 10;
  static constexpr int kTerrainStartpad = 20;
  static constexpr int kLidarNum = 10;
  static constexpr int kGrass = 0;
  static constexpr int kStump = 1;
  static constexpr int kStairs = 2;
  static constexpr int kPit = 3;
  static constexpr int kStates = 4;

  struct Walker {
    b2Body* hull = nullptr;
    std::array<b2Body*, 4> legs{};
    std::array<float, 4> ground_contact{};
    std::array<b2RevoluteJoint*, 4> joints{};
    std::array<BipedalWalkerLidarCallback, kLidarNum> lidar{};

    void Create(b2World* world, double x, float force, const b2Filter& filter);
    void Destroy(b2World* world);
    void Contact(b2Body* a, b2Body* b, bool touching);
    float Control(const float* action);
    void Observe(b2World* world, float* out);
    b2Vec2 Ray(int i) const;
  };

  std::unique_ptr<b2World> world_;
  std::vector<b2Body*> terrain_;
  std::vector<BipedalWalkerCloudPoly> cloud_poly_;
  void GenerateTerrain(std::mt19937* gen, int length, bool hardcore);
  cv::Mat DrawWorld(double scroll, const Walker* walkers, int count,
                    const b2Body* package = nullptr, int ray = -1) const;

 private:
  void CreateTerrain(std::vector<b2Vec2> poly);
};

class BipedalWalkerBox2dEnv : public RenderableEnv, protected WalkerWorld {
  friend class BipedalWalkerContactDetector;

 protected:
  int max_episode_steps_, elapsed_step_;
  float reward_, prev_shaping_;
  bool hardcore_, done_{true};
  std::array<float, 24> obs_;
  // info
  float scroll_;
  float initial_force_{0.0f};
  std::vector<float> terrain_edge_path2_, terrain_poly_path4_, leg_path4_,
      hull_path5_;
  Walker walker_;
  std::unique_ptr<BipedalWalkerContactDetector> listener_;
  [[nodiscard]] std::array<float, 7> BodyState(const b2Body* body) const;
  [[nodiscard]] std::vector<float> CloudPolyState() const;

 public:
  BipedalWalkerBox2dEnv(bool hardcore, int max_episode_steps);
  void BipedalWalkerReset(std::mt19937* gen);
  void BipedalWalkerStep(std::mt19937* gen, float action0, float action1,
                         float action2, float action3);
  std::pair<int, int> RenderSize(int width, int height) const override;
  void Render(int width, int height, int camera_id,
              unsigned char* rgb) override;

 private:
  void ResetBox2d(std::mt19937* gen);
  void StepBox2d(std::mt19937* gen, float action0, float action1, float action2,
                 float action3);
};

class BipedalWalkerContactDetector : public b2ContactListener {
  BipedalWalkerBox2dEnv* env_;

 public:
  explicit BipedalWalkerContactDetector(BipedalWalkerBox2dEnv* env);
  void BeginContact(b2Contact* contact) override;
  void EndContact(b2Contact* contact) override;
};

}  // namespace box2d

#endif  // ENVPOOL_BOX2D_BIPEDAL_WALKER_ENV_H_
