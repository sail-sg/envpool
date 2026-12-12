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

#include "envpool/pettingzoo/boards.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include "envpool/pettingzoo/render.h"

namespace pettingzoo {

void Go::Reset() {
  ResetBoard();
  current = 0;
  std::fill(legal.begin(), legal.end(), true);
}

void Go::Step(int action) {
  StepGame(action);
  current = Color();
  if (IsTerminal()) {
    auto score = ColorRewards(allow_draw_);
    std::copy(score.begin(), score.end(), rewards.begin());
    std::fill(legal.begin(), legal.end(), false);
    legal.back() = true;
    Finish();
  } else {
    UpdateLegalActionMask();
    std::copy(legal_action_mask_.begin(), legal_action_mask_.end(),
              legal.begin());
  }
}

void Go::Observe(bool* out) const {
  for (int player = 0; player < 2; ++player) {
    for (int i = 0; i < board_area_; ++i) {
      // Both observers see the same history. Each pair is relative to the
      // player who made that move, including passes.
      int sign = Color() == 1 ? 1 : -1;
      for (int h = 0; h < history_length_; ++h, sign = -sign) {
        int cell = board_history_[h * board_area_ + i];
        *out++ = cell == sign;
        *out++ = cell == -sign;
      }
      *out++ = player == 1;
    }
  }
}

cv::Mat Go::Draw() const {
  cv::Mat frame = cv::Mat::zeros(size, CV_8UC3);
  double step = static_cast<double>(size.width) / size_;
  const int tile = static_cast<int>(step * 7 / 6);
  const int stone = static_cast<int>(step * 5 / 6);
  const int last = size_ - 1;
  auto paint = [&](int type, int x, int y) {
    Paint(frame, "GO_Tile" + std::to_string(type),
          {static_cast<int>(x * step), static_cast<int>(y * step)},
          {tile, tile});
  };
  for (int x = 1; x < last; ++x) {
    for (int y = 1; y < last; ++y) {
      paint(0, x, y);
    }
  }
  for (int i = 1; i < last; ++i) {
    paint(1, 0, i);
    paint(2, i, 0);
    paint(3, last, i);
    paint(4, i, last);
  }
  paint(5, 0, 0);
  paint(6, last, 0);
  paint(7, last, last);
  paint(8, 0, last);
  for (int i = 0; i < board_area_; ++i) {
    if (board_[i] != 0) {
      int x = i / size_;
      Paint(frame, board_[i] > 0 ? "GoBlackPiece" : "GoWhitePiece",
            {static_cast<int>(x * step + step / 6),
             static_cast<int>((i % size_) * step + step / 6)},
            {stone, stone});
    }
  }
  return frame;
}

namespace {
namespace chess = pgx::chess;

// Both use 73 planes per source square, but order directions and promotions
// differently. Only translate moves the shared board found legal.
int ChessAction(int label) {
  auto a = chess::FromLabel(label);
  int dx = chess::Col(a.to) - chess::Col(a.from);
  int dy = chess::Row(a.to) - chess::Row(a.from);
  int base = a.from * chess::kPlanes;
  if (a.underpromotion >= 0) {
    return base + 64 + 3 * (dx + 1) + (2 - a.underpromotion);
  }
  if (std::abs(dx) + std::abs(dy) == 3 && dx != 0 && dy != 0) {
    return base + 56 + 2 * (dx + (dx > 0 ? 1 : 2)) + (dy > 0 ? 1 : 0);
  }
  int distance = std::max(std::abs(dx), std::abs(dy));
  int direction = (dx / distance + 1) * 3 + dy / distance + 1;
  return base + 8 * (distance - 1) + direction - (direction > 4 ? 1 : 0);
}
}  // namespace

void Chess::UpdateMoves() {
  current = color_;
  std::fill(legal.begin(), legal.end(), false);
  for (int i = 0; i < chess::kActions; ++i) {
    if (legal_action_mask_[i]) {
      int action = ChessAction(i);
      moves_[action] = i;
      legal[action] = true;
    }
  }
}

void Chess::Reset() {
  ResetBoard();
  // PettingZoo does not put the initial position in the history planes.
  board_history_[0].fill(0);
  ep_files_.fill(-1);
  repeated_.fill(false);
  has_repeat_ = false;
  UpdateMoves();
}

bool Chess::CanClaimDraw() const {
  if (halfmove_count_ >= 100 || RepetitionCount(seen_keys_[0]) >= 2) {
    return true;
  }
  if (!has_repeat_ && halfmove_count_ < 99) {
    return false;
  }
  // python-chess also accepts a claim for an intended legal move. A pawn
  // move or capture resets the clock and cannot recreate a previous position.
  for (int i = 0; i < chess::kActions; ++i) {
    if (!legal_action_mask_[i]) {
      continue;
    }
    auto a = chess::FromLabel(i);
    if (board_[a.from] == chess::kPawn || board_[a.to] != chess::kEmpty) {
      continue;
    }
    auto next = *this;
    next.Play(i);
    if (next.RepetitionCount(next.seen_keys_[0]) >= 2 ||
        (next.halfmove_count_ >= 100 && next.HasLegalMoves())) {
      return true;
    }
  }
  return false;
}

void Chess::Step(int action) {
  Play(moves_[action]);
  // For repetition a double pawn advance matters only if it allows capture.
  if (en_passant_ >= 0 &&
      !IsEnPassantLegal({en_passant_ - 9, en_passant_, -1}) &&
      !IsEnPassantLegal({en_passant_ + 7, en_passant_, -1})) {
    seen_keys_[0] = chess::BoardKey(board_, color_, castling_rights_, -1);
  }
  std::move_backward(ep_files_.begin(), ep_files_.end() - 1, ep_files_.end());
  std::move_backward(repeated_.begin(), repeated_.end() - 1, repeated_.end());
  ep_files_[0] = en_passant_ < 0 ? -1 : chess::Col(en_passant_);
  repeated_[0] = RepetitionCount(seen_keys_[0]) > 0;
  has_repeat_ = repeated_[0] || (has_repeat_ && halfmove_count_ > 0);
  UpdateMoves();
  if (!HasLegalMoves()) {
    if (IsChecked(board_)) {
      rewards[current] = -1;
      rewards[1 - current] = 1;
    }
    Finish();
  } else if (HasInsufficientPieces() || CanClaimDraw()) {
    Finish();
  }
}

void Chess::Observe(bool* out) const {
  // An illegal action selects the first dead agent without changing the
  // board's side to move. Orient history from the board itself.
  for (int player = 0; player < 2; ++player) {
    bool flip = color_ != player;
    for (int square = 0; square < 64; ++square) {
      int x = square % 8;
      int y = 7 - square / 8;
      for (int p : {0, 1}) {
        const auto& rights = castling_rights_[flip ? 1 - p : p];
        *out++ = rights[1];
        *out++ = rights[0];
      }
      *out++ = player != 0;
      *out++ = (player != 0 ? 7 - y : y) * 8 + x == halfmove_count_ / 2;
      *out++ = true;
      for (int h = 0; h < 8; ++h) {
        int piece = board_history_[h][chess::Pos(flip ? 7 - y : y, x)];
        if (flip) {
          piece = -piece;
        }
        std::fill_n(out, 12, false);
        if (piece != 0) {
          out[std::abs(piece) - 1 + (piece < 0 ? 6 : 0)] = true;
        }
        if (ep_files_[h] == x) {
          // A double push is encoded by moving just the pawn bit to the
          // back rank. Other pieces at that square remain visible.
          bool ours = (1 - color_) == (player ^ (h & 1));
          out[ours ? 0 : 6] =
              y == (ours ? 0 : 7) || (y != (ours ? 3 : 4) && out[ours ? 0 : 6]);
        }
        out[12] = repeated_[h];
        out += 13;
      }
    }
  }
}

cv::Mat Chess::Draw() const {
  static constexpr std::array<const char*, 7> names{
      "", "pawn", "knight", "bishop", "rook", "queen", "king"};
  cv::Mat frame = cv::Mat::zeros(size, CV_8UC3);
  Paint(frame, "chessboard", {}, size);
  auto board = color_ == 0 ? board_ : chess::FlipBoard(board_);
  double step = size.width / 8.0;
  for (int i = 0; i < 64; ++i) {
    int piece = board[i];
    if (piece != 0) {
      Paint(frame,
            std::string(names[std::abs(piece)]) +
                (piece > 0 ? "_white" : "_black"),
            {static_cast<int>(step * chess::Col(i)),
             static_cast<int>(step * (7 - chess::Row(i)))},
            {size.width / 8, size.height / 8});
    }
  }
  return frame;
}

}  // namespace pettingzoo
