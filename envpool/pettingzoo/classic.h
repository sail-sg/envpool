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

#ifndef ENVPOOL_PETTINGZOO_CLASSIC_H_
#define ENVPOOL_PETTINGZOO_CLASSIC_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "envpool/pettingzoo/game.h"
#include "envpool/pettingzoo/render.h"
#include "envpool/pgx/board_games.h"

namespace pettingzoo {

template <bool Gravity>
class LineGame : public TurnBased {
  using Board = pgx::board_games::LineBoard<Gravity>;
  Board board_;

 public:
  using Obs = std::int8_t;

  static auto DefaultConfig() {
    if constexpr (Gravity) {
      return MakeDict("screen_scaling"_.Bind(9));
    } else {
      return MakeDict("screen_height"_.Bind(1000));
    }
  }
  template <class C>
  static cv::Size Size(const C& c) {
    if constexpr (Gravity) {
      int scale = c["screen_scaling"_];
      if (scale < 1 || scale > 100) {
        throw std::invalid_argument("Invalid Connect Four screen scale");
      }
      return {99 * scale, 86 * scale};
    } else {
      int h = c["screen_height"_];
      if (h < 4) {
        throw std::invalid_argument("Invalid Tic Tac Toe screen height");
      }
      return {h, h};
    }
  }
  template <class C>
  static int Configure(const C& c) {
    Size(c);
    return 2;
  }
  template <class C>
  static auto Observation(const C&) {
    return Spec<Obs>({-1, Board::kRows, Board::kCols, 2}, {0, 1});
  }
  template <class C>
  static int Actions(const C&) {
    return Board::kActions;
  }

  template <class C>
  LineGame(const C& c, int) : TurnBased(2, Size(c), Board::kActions) {}

  void Reset() {
    board_.Reset();
    current = 0;
    std::fill(legal.begin(), legal.end(), true);
  }

  void Step(int move) {
    board_.Play(move);
    if (board_.won) {
      rewards[current] = 1;
      rewards[1 - current] = -1;
    }
    current = board_.turn;
    if (board_.Finished()) {
      Finish();
    }
    for (int a = 0; a < Board::kActions; ++a) {
      legal[a] = board_.Legal(a);
    }
  }

  void Observe(Obs* out) const {
    board_.Observe(0, out);
    board_.Observe(1, out + 2 * board_.cells.size());
  }

  cv::Mat Draw() const {
    cv::Mat frame = cv::Mat::zeros(size, CV_8UC3);
    Paint(frame, Gravity ? "Connect4Board" : "board", {}, size);
    for (int i = 0; i < static_cast<int>(board_.cells.size()); ++i) {
      int color = board_.cells[i];
      if (color < 0) {
        continue;
      }
      if constexpr (Gravity) {
        int s = size.width / 99;
        Paint(frame, color == 0 ? "C4RedPiece" : "C4BlackPiece",
              {(13 * (i % 7) + 6) * s, (13 * (i / 7) + 6) * s}, {9 * s, 9 * s});
      } else {
        // The first index of the Tic Tac Toe observation is the column.
        int h = size.height;
        int column = i / 3;
        Paint(frame, color == 0 ? "cross" : "circle",
              {static_cast<int>(h / 3.1 * column + h / 17.0),
               static_cast<int>(h / 3.145 * (i % 3) + h / 19.0)},
              {h / 4, h / 4});
      }
    }
    return frame;
  }
};

class RPS : public Game {
 public:
  using Obs = std::int64_t;

  static auto DefaultConfig() {
    return MakeDict("num_actions"_.Bind(3), "screen_height"_.Bind(800));
  }
  template <class C>
  static int Configure(const C& c) {
    if (Actions(c) < 3 || Actions(c) % 2 == 0 || c["screen_height"_] < 25) {
      throw std::invalid_argument("Invalid RPS action count or screen height");
    }
    return 2;
  }
  template <class C>
  static auto Observation(const C& c) {
    return Spec<Obs>({-1}, {0, Actions(c)});
  }
  template <class C>
  static int Actions(const C& c) {
    return c["num_actions"_];
  }

  template <class C>
  RPS(const C& c, int)
      : Game(2, {c["screen_height"_] * 5 / 14, c["screen_height"_]}),
        none_(Actions(c)) {}

  void Reset() { history_.fill(none_); }

  void Step(const int* moves) {
    std::move_backward(history_.begin(), history_.end() - 2, history_.end());
    std::copy_n(moves, 2, history_.begin());
    if (moves[0] != moves[1]) {
      bool odd = ((moves[0] ^ moves[1]) & 1) != 0;
      rewards[0] = (moves[0] > moves[1]) == odd ? 1 : -1;
      rewards[1] = -rewards[0];
    }
  }

  void Observe(Obs* out) const {
    out[0] = history_[1];
    out[1] = history_[0];
  }

  cv::Mat Draw() const;

 private:
  int none_;
  std::array<int, 10> history_{};
};

}  // namespace pettingzoo

#endif  // ENVPOOL_PETTINGZOO_CLASSIC_H_
