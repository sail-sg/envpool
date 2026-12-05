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

// Bind OpenSpiel directly for PettingZoo's Hanabi oracle. All game state,
// observations, moves and scoring are computed by the upstream game.
#include <memory>
#include <stdexcept>
#include <string>

#include "open_spiel/python/pybind11/pybind11.h"

namespace py = pybind11;

PYBIND11_MODULE(pyspiel, m) {
  using open_spiel::Game;
  using open_spiel::GameType;
  using open_spiel::State;

  open_spiel::SetErrorHandler(
      [](const std::string& message) { throw std::runtime_error(message); });
  m.attr("SpielError") = py::reinterpret_borrow<py::object>(PyExc_RuntimeError);
  m.def(
      "load_game",
      py::overload_cast<const std::string&, const open_spiel::GameParameters&>(
          &open_spiel::LoadGame));
  py::class_<GameType>(m, "GameType")
      .def_readonly("short_name", &GameType::short_name)
      .def_readonly("provides_observation_tensor",
                    &GameType::provides_observation_tensor);
  py::class_<Game, std::shared_ptr<Game>>(m, "Game")
      .def("num_players", &Game::NumPlayers)
      .def("max_game_length", &Game::MaxGameLength)
      .def("get_type", &Game::GetType)
      .def("observation_tensor_shape", &Game::ObservationTensorShape)
      .def("num_distinct_actions", &Game::NumDistinctActions)
      .def("new_initial_state",
           py::overload_cast<>(&Game::NewInitialState, py::const_));
  py::class_<State>(m, "State")
      .def("__str__", &State::ToString)
      .def("is_terminal", &State::IsTerminal)
      .def("is_chance_node", &State::IsChanceNode)
      .def("is_simultaneous_node", &State::IsSimultaneousNode)
      .def("current_player", &State::CurrentPlayer)
      .def("chance_outcomes", &State::ChanceOutcomes)
      .def("apply_action", &State::ApplyAction)
      .def("rewards", &State::Rewards)
      .def("legal_actions",
           py::overload_cast<int>(&State::LegalActions, py::const_))
      .def("observation_tensor",
           py::overload_cast<int>(&State::ObservationTensor, py::const_));
}
