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

#include "envpool/pettingzoo/pursuit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "envpool/pettingzoo/render.h"
#include "opencv2/imgproc.hpp"

namespace pettingzoo {
namespace {
const std::array<cv::Point, 4> kMoves{{{-1, 0}, {1, 0}, {0, 1}, {0, -1}}};
}  // namespace

cv::Rect Pursuit::Building(int w, int h, const BoxSize& box) {
  if (box) {
    auto [width, height] = *box;
    return {(w - width) / 2, (h - height) / 2, width, height};
  }
  // Open rectangle (30%, 70%) x (20%, 80%) in cell coordinates.
  int x = w * 3 / 10 + 1;
  int y = h / 5 + 1;
  return {x, y, w + 1 - 2 * x, h + 1 - 2 * y};
}

void Pursuit::Place(std::vector<cv::Point>& team, int n, int layer,
                    cv::Rect window) {
  std::vector<cv::Point> choices;
  for (int y = window.y; y < window.br().y; ++y) {
    for (int x = window.x; x < window.br().x; ++x) {
      if (Open({x, y})) {
        choices.emplace_back(x, y);
      }
    }
  }
  // Taking the next available square in a random permutation is uniform
  // over feasible cells, without retrying blocked squares indefinitely.
  rng_.Shuffle(&choices);
  team.clear();
  std::vector<bool> blocked(cells_.size());
  for (auto p : choices) {
    if (!blocked[Index(p)]) {
      team.push_back(p);
      for (auto d : kMoves) {
        if (bounds_.contains(p + d)) {
          blocked[Index(p + d)] = true;
        }
      }
      if (static_cast<int>(team.size()) == n) {
        break;
      }
    }
  }
  if (static_cast<int>(team.size()) < n) {
    // Dense custom windows can exhaust the greedy placements. Either
    // checkerboard color is independent; the larger one is guaranteed to fit.
    auto even = [](cv::Point p) { return (p.x + p.y) % 2 == 0; };
    auto majority = 2 * std::count_if(choices.begin(), choices.end(), even) >=
                    static_cast<int>(choices.size());
    team.clear();
    for (auto p : choices) {
      if (even(p) == majority) {
        team.push_back(p);
        if (static_cast<int>(team.size()) == n) {
          break;
        }
      }
    }
  }
  for (auto p : team) {
    ++cells_[Index(p)][layer];
  }
}

void Pursuit::Reset() {
  std::fill(cells_.begin(), cells_.end(), cv::Vec2i(0, 0));
  double x = rng_.Uniform(0, 1 - window_);
  double y = rng_.Uniform(0, 1 - window_);
  cv::Point start(static_cast<int>(x * bounds_.width),
                  static_cast<int>(y * bounds_.height));
  cv::Point end(static_cast<int>((x + window_) * bounds_.width),
                static_cast<int>((y + window_) * bounds_.height));
  Place(pursuers_, players, 0, {start, end});
  Place(evaders_, count_, 1, {start, end});
#ifdef ENVPOOL_TEST
  moves_.clear();
#endif
}

void Pursuit::Move(cv::Point& p, int action, int layer) {
  if (action >= 0 && action < 4 && Open(p + kMoves[action])) {
    --cells_[Index(p)][layer];
    p += kMoves[action];
    ++cells_[Index(p)][layer];
  }
}

int Pursuit::Neighbors(cv::Point p) const {
  int n = 0;
  for (auto d : kMoves) {
    // PettingZoo clips tag probes to the border, even at a corner.
    n += cells_[Index(bounds_.contains(p + d) ? p + d : p)][1];
  }
  return n;
}

bool Pursuit::Caught(cv::Point p) const {
  if (!surround_) {
    return cells_[Index(p)][0] >= needed_;
  }
  return std::all_of(kMoves.begin(), kMoves.end(), [&](cv::Point d) {
    return !Open(p + d) || cells_[Index(p + d)][0] != 0;
  });
}

void Pursuit::Step(const int* actions) {
  for (int i = 0; i < players; ++i) {
    auto& p = pursuers_[i];
    // AEC awards tags after every action. This pursuer occupies its old
    // square for the first i actions and its new square for the rest.
    int before = Neighbors(p);
    Move(p, actions[i], 0);
    rewards[i] =
        urgency_ + tag_ * (i * before + (players - i) * Neighbors(p)) / players;
  }
  std::vector<bool> credited(players);
  auto captured = [&](cv::Point e) {
    if (!Caught(e)) {
      return false;
    }
    --cells_[Index(e)][1];
    for (int i = 0; i < players; ++i) {
      auto delta = e - pursuers_[i];
      if (std::abs(delta.x) + std::abs(delta.y) == (surround_ ? 1 : 0)) {
        credited[i] = true;
      }
    }
    return true;
  };
  evaders_.erase(std::remove_if(evaders_.begin(), evaders_.end(), captured),
                 evaders_.end());
  for (int i = 0; i < players; ++i) {
    if (credited[i]) {
      rewards[i] += capture_;
    }
  }
  if (share_) {
    double mean =
        std::accumulate(rewards.begin(), rewards.end(), 0.0) / players;
    std::fill(rewards.begin(), rewards.end(), mean);
  }
#ifdef ENVPOOL_TEST
  moves_.clear();
#endif
  for (auto& e : evaders_) {
    int action = freeze_ ? 4 : rng_.Integer(5);
#ifdef ENVPOOL_TEST
    moves_.push_back(action);
#endif
    Move(e, action, 1);
  }
  if (evaders_.empty()) {
    Finish();
  }
}

void Pursuit::Observe(Obs* out) const {
  int radius = (side_ - 1) / 2;
  for (auto p : pursuers_) {
    for (int y = -radius; y < side_ - radius; ++y) {
      for (int x = -radius; x < side_ - radius; ++x) {
        auto pos = p + cv::Point(x, y);
        bool open = x <= radius && y <= radius && Open(pos);
        auto counts = open ? cells_[Index(pos)] : cv::Vec2i(0, 0);
        *out++ = open ? 0 : 1;
        *out++ = counts[0];
        *out++ = counts[1];
      }
    }
  }
}

#ifdef ENVPOOL_TEST
void Pursuit::Snapshot(double* out) const {
  std::fill_n(out, 2 * players + 3 * count_, -1);
  auto* actions = out + 2 * (players + count_);
  for (const auto* group : {&pursuers_, &evaders_}) {
    for (auto p : *group) {
      *out++ = p.x;
      *out++ = p.y;
    }
  }
  std::copy(moves_.begin(), moves_.end(), actions);
}
#endif

cv::Mat Pursuit::Draw() const {
  cv::Mat frame(size, CV_8UC3, cv::Scalar());
  frame(cv::Rect(building_.tl() * 30, building_.size() * 30))
      .setTo(cv::Scalar::all(255));
  cv::Mat tint(30 * side_, 30 * side_, CV_8UC3, cv::Scalar(255, 152, 72));
  for (auto p : pursuers_) {
    cv::Rect box(p * 30 - cv::Point(15, 15) * (side_ - 1), tint.size());
    auto patch = frame(box & cv::Rect({}, size));
    cv::addWeighted(patch, 0.5, tint(cv::Rect({}, patch.size())), 0.5, 0,
                    patch);
  }
  for (int layer : {1, 0}) {
    const cv::Scalar color =
        layer != 0 ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 0, 0);
    for (auto p : layer != 0 ? evaders_ : pursuers_) {
      if (squares_) {
        frame(cv::Rect(p * 30 + cv::Point(3, 3), cv::Size(24, 24)))
            .setTo(color);
      } else {
        cv::circle(frame, p * 30 + cv::Point(15, 15), 10, color, -1);
      }
    }
  }
  for (int layer : {1, 0}) {
    for (auto p : layer != 0 ? evaders_ : pursuers_) {
      int count = cells_[Index(p)][layer];
      const auto text = count < 10 ? std::to_string(count) : "+";
      if (squares_) {
        // The digit ink covers 15 pixels of the 20-pixel font height.
        Label(frame, 20, text, p * 30 + cv::Point(15, 18), {255, 255, 255});
      } else {
        Label(frame, 15, text, p * 30 + cv::Point(20, layer != 0 ? 23 : 8),
              layer != 0 ? std::array{0, 255, 255} : std::array{255, 255, 0});
      }
    }
  }
  return frame;
}

}  // namespace pettingzoo
