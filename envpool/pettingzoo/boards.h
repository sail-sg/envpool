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

#ifndef ENVPOOL_PETTINGZOO_BOARDS_H_
#define ENVPOOL_PETTINGZOO_BOARDS_H_

#include <array>
#include <stdexcept>

#include "envpool/pettingzoo/game.h"
#include "envpool/pgx/chess_games.h"
#include "envpool/pgx/go.h"

namespace pettingzoo {

class Go : public TurnBased, private pgx::GoBoard {
 public:
  using Obs = bool;

  static auto DefaultConfig() {
    return MakeDict("board_size"_.Bind(19), "komi"_.Bind(7.5),
                    "screen_height"_.Bind(800));
  }

  template <class C>
  static int Configure(const C& c) {
    int n = c["board_size"_];
    if (n < 2 || n > 361 || c["screen_height"_] < n * 2) {
      throw std::invalid_argument("Invalid Go board, screen size or komi");
    }
    return 2;
  }
  template <class C>
  static auto Observation(const C& c) {
    int n = c["board_size"_];
    return Spec<bool>({-1, n, n, 17});
  }
  template <class C>
  static int Actions(const C& c) {
    return c["board_size"_] * c["board_size"_] + 1;
  }

  template <class C>
  Go(const C& c, int)
      : TurnBased(2, {c["screen_height"_], c["screen_height"_]}, Actions(c)),
        GoBoard(c["board_size"_], c["komi"_], 8, 0, Rules::kSimpleKo),
        allow_draw_(c["task"_] != "classic/go-v5") {}

  void Reset();
  void Step(int action);
  void Observe(bool* out) const;
  cv::Mat Draw() const;

 private:
  bool allow_draw_;
};

class Chess : public TurnBased, private pgx::ChessBoard {
 public:
  using Obs = bool;

  static auto DefaultConfig() { return MakeDict("screen_height"_.Bind(800)); }
  template <class C>
  static int Configure(const C& c) {
    if (c["screen_height"_] < 8) {
      throw std::invalid_argument("Invalid chess screen size");
    }
    return 2;
  }
  template <class C>
  static auto Observation(const C&) {
    return Spec<bool>({-1, 8, 8, 111});
  }
  template <class C>
  static int Actions(const C&) {
    return pgx::chess::kActions;
  }

  template <class C>
  Chess(const C& c, int)
      : TurnBased(2, {c["screen_height"_], c["screen_height"_]}, Actions(c)) {}

  void Reset();
  void Step(int action);
  void Observe(bool* out) const;
  cv::Mat Draw() const;

 private:
  std::array<int, pgx::chess::kActions> moves_{};
  std::array<int, 8> ep_files_{};
  std::array<bool, 8> repeated_{};
  bool has_repeat_ = false;
  void UpdateMoves();
  bool CanClaimDraw() const;
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_BOARDS_H_
