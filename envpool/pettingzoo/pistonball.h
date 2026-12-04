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

#ifndef ENVPOOL_PETTINGZOO_PISTONBALL_H_
#define ENVPOOL_PETTINGZOO_PISTONBALL_H_

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "chipmunk/chipmunk.h"
#include "envpool/pettingzoo/game.h"
#include "envpool/utils/random.h"

namespace pettingzoo {

class Pistons : public Game {
 public:
  using Obs = std::uint8_t;
  static constexpr bool kSnapshot = true;
  template <class C>
  static int Configure(const C& c) {
    if (c["n_pistons"_] < 2 || !(c["ball_mass"_] > 0) ||
        !(c["ball_friction"_] >= 0) || !(c["ball_elasticity"_] >= 0)) {
      throw std::invalid_argument("Invalid Pistonball configuration");
    }
    return c["n_pistons"_];
  }
  template <class C>
  static int SnapshotSize(const C& c) {
    return 3 + c["n_pistons"_];
  }
  template <class C>
  static auto Observation(const C&) {
    return Spec<Obs>({-1, 457, 120, 3}, {0, 255});
  }

  template <class C>
  Pistons(const C& c, int seed)
      : Game(c["n_pistons"_], {80 + 40 * c["n_pistons"_], 560}),
        rng_(seed),
        drop_(c["random_drop"_]),
        rotate_(c["random_rotate"_]),
        penalty_(c["time_penalty"_]),
        mass_(c["ball_mass"_]),
        friction_(c["ball_friction"_]),
        elasticity_(c["ball_elasticity"_]) {}

  void Reset();
  void Observe(Obs* out) const;
  void Snapshot(double* out) const;
  cv::Mat Draw() const;

 protected:
  void Move(int piston, float action);
  void Update();

 private:
  cpBody* AddBody(cpBody* body, cpVect position);
  void AddShape(cpShape* shape, double friction, double elasticity = 0);
  cpBody* Ball() const { return bodies_.back().get(); }
  int LeftEdge() const;

  envpool::Random rng_;
  bool drop_, rotate_;
  double penalty_, mass_, friction_, elasticity_;
  int previous_ = 0, distance_ = 0;
  // Space indexes, but does not own, its bodies and shapes. Destroy it first.
  std::vector<std::unique_ptr<cpBody, decltype(&cpBodyFree)>> bodies_;
  std::vector<std::unique_ptr<cpShape, decltype(&cpShapeFree)>> shapes_;
  std::unique_ptr<cpSpace, decltype(&cpSpaceFree)> space_{nullptr, cpSpaceFree};
};

template <bool Continuous>
class Pistonball : public Pistons {
 public:
  using Pistons::Pistons;
  static constexpr bool kContinuous = Continuous;

  static auto DefaultConfig() {
    return MakeDict("n_pistons"_.Bind(20), "time_penalty"_.Bind(-0.1),
                    "continuous"_.Bind(Continuous), "random_drop"_.Bind(true),
                    "random_rotate"_.Bind(true), "ball_mass"_.Bind(0.75),
                    "ball_friction"_.Bind(0.3), "ball_elasticity"_.Bind(1.5));
  }
  template <class C>
  static int Actions(const C&) {
    return Continuous ? 1 : 3;
  }

  template <class T>
  void Step(const T* actions) {
    for (int i = 0; i < players; ++i) {
      Move(i,
           Continuous ? std::clamp<float>(actions[i], -1, 1) : actions[i] - 1);
    }
    Update();
  }
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_PISTONBALL_H_
