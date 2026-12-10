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

#include "envpool/pettingzoo/hanabi.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <string>
#include <vector>

#include "envpool/pettingzoo/render.h"
#include "hanabi_lib/hanabi_observation.h"
#include "opencv2/imgproc.hpp"

namespace pettingzoo {
namespace hle = hanabi_learning_env;

void Hanabi::Reset() {
  state_ = hle::HanabiState(&rules_);
  Deal();
}

void Hanabi::Step(int action) {
  int score = state_.Score();
  state_.ApplyMove(rules_.GetMove(action));
  Deal();
  std::fill(rewards.begin(), rewards.end(), state_.Score() - score);
}

void Hanabi::Deal() {
  std::fill(legal.begin(), legal.end(), false);
  // JaxMARL draws a replacement even after a game-ending play.
  while (state_.CurPlayer() == hle::kChancePlayerId &&
         (kBelief || !state_.IsTerminal())) {
    state_.ApplyRandomChance();
  }
  if (state_.IsTerminal()) {
    current = 0;
    Finish();
    if (!kBelief) {
      // Shimmy leaves the preceding observation in place at a terminal node.
      return;
    }
  } else {
    current = state_.CurPlayer();
    for (const auto& move : state_.LegalMoves(current)) {
      legal[rules_.GetMoveUid(move)] = true;
    }
  }
  observation_.clear();
  for (int p = 0; p < players; ++p) {
    auto obs = encoder_.Encode(hle::HanabiObservation(state_, p));
    observation_.insert(observation_.end(), obs.begin(), obs.end());
  }
  if (kBelief) {
    WeightKnowledge();
  }
}

void Hanabi::WeightKnowledge() {
  const int colors = rules_.NumColors();
  const int ranks = rules_.NumRanks();
  const int kinds = colors * ranks;
  const int width = kinds + colors + ranks;
  std::vector<int> remaining(kinds);
  for (int i = 0; i < kinds; ++i) {
    int color = i / ranks;
    int rank = i % ranks;
    remaining[i] = rules_.NumberCardInstances(color, rank) -
                   static_cast<int>(state_.Fireworks()[color] > rank);
  }
  for (const auto& card : state_.DiscardPile()) {
    --remaining[card.Color() * ranks + card.Rank()];
  }
  // The canonical hand-knowledge section ends each seat's observation.
  // Weight possible cards by their public remaining counts, preserving hints.
  for (int p = 1; p <= players; ++p) {
    auto* end = observation_.data() + p * observation_.size() / players;
    for (auto* hand = end - players * rules_.HandSize() * width; hand != end;
         hand += width) {
      double total = 0;
      for (int i = 0; i < kinds; ++i) {
        hand[i] *= remaining[i];
        total += hand[i];
      }
      if (total > 0) {
        for (int i = 0; i < kinds; ++i) {
          hand[i] /= total;
        }
      }
    }
  }
}

void Hanabi::Observe(Obs* out) const {
  std::copy(observation_.begin(), observation_.end(), out);
}

void Hanabi::Snapshot(double* out) const {
  const auto& events = state_.MoveHistory();
  auto start = events.end();
  while (start != events.begin() &&
         (start - 1)->move.MoveType() == hle::HanabiMove::kDeal) {
    --start;
  }
  std::fill_n(out, players * rules_.HandSize(), -1);
  for (; start != events.end(); ++start) {
    *out++ = rules_.GetChanceOutcomeUid(start->move);
  }
}

cv::Mat Hanabi::Draw() const {
  constexpr std::array<const char*, 5> colors{"red_", "yellow_", "green_",
                                              "white_", "blue_"};
  constexpr std::array<std::array<int, 3>, 5> palette{{{214, 48, 49},
                                                       {240, 196, 25},
                                                       {46, 204, 90},
                                                       {232, 232, 238},
                                                       {52, 120, 232}}};
  constexpr std::array<int, 3> gold{255, 214, 92};
  constexpr std::array<int, 3> dim{150, 160, 185};
  const cv::Size large(102, 140);
  const cv::Size small(44, 61);
  const cv::Scalar panel(42, 50, 80);
  cv::Mat frame(size, CV_8UC3);
  for (int y = 0; y < size.height; ++y) {
    double t = static_cast<double>(y) / (size.height - 1);
    frame.row(y).setTo(cv::Scalar(static_cast<int>(18 - 8 * t),
                                  static_cast<int>(22 - 10 * t),
                                  static_cast<int>(40 - 16 * t)));
  }
  const auto& fireworks = state_.Fireworks();
  Label(frame, 29, "Hanabi", {74, 38}, {232, 236, 245});
  int score = std::accumulate(fireworks.begin(), fireworks.end(), 0);
  Label(frame, 18,
        "Score " + std::to_string(score) + " / " +
            std::to_string(5 * rules_.NumColors()),
        {79, 70}, gold);
  for (bool life : {false, true}) {
    int y = life ? 64 : 30;
    int n = life ? rules_.MaxLifeTokens() : rules_.MaxInformationTokens();
    int count = life ? state_.LifeTokens() : state_.InformationTokens();
    std::array<int, 3> ink =
        life ? std::array{232, 72, 88} : std::array{90, 170, 255};
    Label(frame, 14, life ? "Life" : "Info", {677, y}, dim);
    for (int i = 0; i < n; ++i) {
      cv::Point center(704 + i * 24, y);
      cv::circle(frame, center, 9,
                 i < count ? cv::Scalar(255, 255, 255) : panel, -1);
      if (i < count) {
        cv::circle(frame, center, 8, cv::Scalar(ink[0], ink[1], ink[2]), -1);
      }
    }
    Label(frame, 18, std::to_string(count), {714 + n * 24, y}, ink);
  }
  Paint(frame, "back", {914, 20}, small);
  Label(frame, 14, "x" + std::to_string(state_.Deck().Size()), {936, 93}, dim);
  Label(frame, 18, "Fireworks", {70, 108}, dim);
  for (int c = 0; c < rules_.NumColors(); ++c) {
    cv::Point xy(497 - 58 * rules_.NumColors() + c * 116, 124);
    if (fireworks[c] > 0) {
      Paint(frame, colors[c] + std::to_string(fireworks[c]), xy, large);
    } else {
      auto ink = palette[c];
      frame(cv::Rect(xy, large)).setTo(cv::Scalar(ink[0], ink[1], ink[2]));
      frame(cv::Rect(xy.x + 3, xy.y + 3, 96, 134)).setTo(cv::Scalar());
      Label(frame, 30, std::string(1, "RYGWB"[c]), xy + cv::Point(51, 70), ink);
    }
  }
  int y = 296;
  auto image = [&](const hle::HanabiCard& card) {
    return colors[card.Color()] + std::to_string(card.Rank() + 1);
  };
  for (int p = 0; p < players; ++p, y += 192) {
    bool active = p == std::max(0, state_.CurPlayer());
    if (active) {
      frame(cv::Rect(11, y, 958, 180)).setTo(cv::Scalar(255, 214, 92));
    }
    frame(active ? cv::Rect(14, y + 3, 952, 174) : cv::Rect(11, y, 958, 180))
        .setTo(active ? panel : cv::Scalar(30, 36, 60));
    Label(frame, 18,
          "Player " + std::to_string(p) + (active ? "  (current turn)" : ""),
          {active ? 130 : 63, y + 22},
          active ? gold : std::array{232, 236, 245});
    const auto& hand = state_.Hands()[p].Cards();
    int x = 972 - 116 * static_cast<int>(hand.size());
    for (const auto& card : hand) {
      Paint(frame, image(card), {x, y + 8}, large);
      x += 116;
    }
  }
  Label(frame, 18, "Discards", {66, y + 12}, dim);
  std::vector<int> discarded;
  for (const auto& card : state_.DiscardPile()) {
    discarded.push_back(card.Color() * 5 + card.Rank());
  }
  std::sort(discarded.begin(), discarded.end());
  if (discarded.empty()) {
    Label(frame, 14, "none", {40, y + 45}, dim);
  }
  int i = 0;
  for (int card : discarded) {
    Paint(frame, colors[card / 5] + std::to_string(1 + card % 5),
          {22 + i % 18 * 50, y + 28 + i / 18 * 67}, small);
    ++i;
  }
  return frame;
}

}  // namespace pettingzoo
