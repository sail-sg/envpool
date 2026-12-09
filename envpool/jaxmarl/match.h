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

#ifndef ENVPOOL_JAXMARL_MATCH_H_
#define ENVPOOL_JAXMARL_MATCH_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "envpool/core/async_envpool.h"
#include "envpool/core/py_envpool.h"
#include "envpool/utils/random.h"

namespace jaxmarl {

void RegisterSmax(py::module_& m);
void RegisterGames(py::module_& m);
void RegisterCooking(py::module_& m);
void RegisterStorm(py::module_& m);
void RegisterNav(py::module_& m);

template <class Config>
void LimitRounds(Config& c) {
  int inner = c["num_inner_steps"_];
  int outer = c["num_outer_steps"_];
  if (inner < 1 || outer < 1 ||
      outer > std::numeric_limits<int>::max() / inner) {
    throw std::invalid_argument("Invalid inner or outer episode length");
  }
  auto& steps = c["max_episode_steps"_];
  steps = std::min(steps, inner * outer);
}

template <class Config>
auto PlayerInfo(const Config& c) {
  return MakeDict(TerminationSpec(c), "info:players.id"_.Bind(Spec<int>({-1})));
}

// Keep the same player rows until the entire match ends, including dead units.
template <class Fns>
class Match : public Env<FixedPlayerSpec<Fns>> {
 public:
  using Base = Env<FixedPlayerSpec<Fns>>;
  using typename Base::Spec;

  Match(const Spec& spec, int id)
      : Base(spec, id), kPlayers(spec.fixed_num_players), rng_(this->seed_) {}

  bool IsDone() override { return done_; }

  bool IsValidAction(const std::vector<Array>& batch, int,
                     const std::vector<int>& rows) const override {
    const auto& action = this->spec_.action_spec["players.action"_];
    using T = typename std::decay_t<decltype(action)>::dtype;
    const auto* data = static_cast<const T*>(batch.back().Data());
    return std::all_of(rows.begin(), rows.end(), [&](int row) {
      if constexpr (std::is_integral_v<T>) {
        return data[row] >= std::get<0>(action.bounds) &&
               data[row] <= std::get<1>(action.bounds);
      } else {
        int width = action.shape.back();
        const T* first = data + row * width;
        return std::all_of(first, first + width,
                           [](T v) { return std::isfinite(v); });
      }
    });
  }

 protected:
  const int kPlayers;
  envpool::Random rng_;

  auto Transition(bool terminated) {
    done_ = terminated || this->CurrentStep() >= this->CurrentMaxEpisodeSteps();
    auto state = this->Allocate(kPlayers);
    state["terminated"_] = terminated;
    if (done_ && !terminated) {
      state["discount"_].Fill(1.0f);
    }
    for (int i = 0; i < kPlayers; ++i) {
      state["info:players.id"_][i] = i;
    }
    return state;
  }

 private:
  bool done_ = true;
};

#define REGISTER_MATCH(name, game)                           \
  using name##Game = game;                                   \
  using name##EnvSpec = PyEnvSpec<name##Game::Spec>;         \
  using name##EnvPool = PyEnvPool<AsyncEnvPool<name##Game>>; \
  REGISTER(m, name##EnvSpec, name##EnvPool)

}  // namespace jaxmarl

#endif  // ENVPOOL_JAXMARL_MATCH_H_
