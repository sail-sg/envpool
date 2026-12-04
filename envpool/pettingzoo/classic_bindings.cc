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

#include "envpool/pettingzoo/bindings.h"
#include "envpool/pettingzoo/boards.h"
#include "envpool/pettingzoo/classic.h"
#include "envpool/pettingzoo/hanabi.h"
#include "envpool/pettingzoo/poker.h"

void pettingzoo::RegisterClassic(pybind11::module_& m) {
  REGISTER_GAME(TicTacToe, pettingzoo::LineGame<false>)
  REGISTER_GAME(ConnectFour, pettingzoo::LineGame<true>)
  REGISTER_GAME(RPS, pettingzoo::RPS)
  REGISTER_GAME(Go, pettingzoo::Go)
  REGISTER_GAME(Chess, pettingzoo::Chess)
  REGISTER_GAME(Poker, pettingzoo::Poker)
  REGISTER_GAME(Hanabi, pettingzoo::Hanabi)
}
