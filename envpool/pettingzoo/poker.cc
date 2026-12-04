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

#include "envpool/pettingzoo/poker.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "envpool/pettingzoo/render.h"
#include "envpool/pgx/card_games.h"

namespace pettingzoo {
namespace {

// Category followed by ranks in tie-break order. Cards are suit-major, ace
// first, as in RLCard's 52-bit observation.
using Hand = std::array<int, 6>;

Hand RankFive(const std::array<int, 5>& cards) {
  std::array<int, 15> count{};
  Hand value{};
  bool flush = true;
  for (int i = 0; i < 5; ++i) {
    int rank = cards[i] % 13 == 0 ? 14 : cards[i] % 13 + 1;
    ++count[rank];
    value[i + 1] = rank;
    flush &= cards[i] / 13 == cards[0] / 13;
  }
  std::sort(value.begin() + 1, value.end(), [&](int a, int b) {
    return std::pair{count[a], a} > std::pair{count[b], b};
  });
  int same = count[value[1]];
  if (same == 4) {
    value[0] = 7;
  } else if (same == 3) {
    value[0] = count[value[4]] == 2 ? 6 : 3;
  } else if (same == 2) {
    value[0] = count[value[3]] == 2 ? 2 : 1;
  } else {
    if (value[1] == 14 && value[2] == 5) {
      value = {0, 5, 4, 3, 2, 1};
    }
    bool straight = value[1] - value[5] == 4;
    if (straight) {
      value[0] = flush ? 8 : 4;
    } else if (flush) {
      value[0] = 5;
    }
  }
  return value;
}

Hand BestHand(const std::array<int, 7>& cards) {
  Hand best{};
  for (int i = 0; i < 6; ++i) {
    for (int j = i + 1; j < 7; ++j) {
      std::array<int, 5> five{};
      int n = 0;
      for (int k = 0; k < 7; ++k) {
        if (k != i && k != j) {
          five[n++] = cards[k];
        }
      }
      best = std::max(best, RankFive(five));
    }
  }
  return best;
}

}  // namespace

void Poker::Reset() {
#ifdef ENVPOOL_TEST
  odd_chips_.clear();
#endif
  std::iota(deck_.begin(), deck_.end(), 0);
  rng_.Shuffle(&deck_);
  // RLCard keeps the dealer for successive no-limit hands, but resamples
  // the small blind for limit and Leduc.
  if (!NoLimit() || small_blind_ < 0) {
    small_blind_ = rng_.Integer(players);
  }
  std::fill(chips_.begin(), chips_.end(), 0);
  chips_[small_blind_] = 1;
  chips_[(small_blind_ + 1) % players] = 2;
  bets_ = chips_;
  current = (small_blind_ + 2) % players;
  std::fill(folded_.begin(), folded_.end(), false);
  round_ = matched_ = bypass_ = 0;
  raises_.fill(0);
  UpdateMask();
}

int Poker::PublicCount() const {
  if (round_ == 0) {
    return 0;
  }
  return Leduc() ? 1 : std::min(round_ + 2, 5);
}

int Poker::CallAmount() const {
  return *std::max_element(bets_.begin(), bets_.end()) - bets_[current];
}

int Poker::Pot() const {
  return std::accumulate(chips_.begin(), chips_.end(), 0);
}

void Poker::UpdateMask() {
  int diff = CallAmount();
  if (NoLimit()) {
    int left = kStack - chips_[current];
    int pot = Pot();
    bool can_raise = diff == 0 || diff < left;
    legal[0] = legal[1] = true;
    legal[2] = can_raise && pot / 2 <= left && pot / 2 > diff;
    legal[3] = can_raise && pot <= left;
    legal[4] = can_raise;
  } else {
    legal[0] = diff > 0;
    legal[1] = raises_[round_] < (Leduc() ? 2 : 4);
    legal[2] = true;
    legal[3] = diff == 0;
  }
}

void Poker::Step(int action) {
  bool fold = action == (NoLimit() ? 0 : 2);
  bool raise = NoLimit() ? action >= 2 : action == 1;
  if (fold) {
    folded_[current] = true;
    if (NoLimit()) {
      ++bypass_;
    }
  } else {
    int amount = CallAmount();
    if (raise) {
      ++raises_[round_];
      matched_ = 0;
      if (NoLimit()) {
        amount = action == 4 ? kStack - chips_[current]
                             : Pot() / (action == 2 ? 2 : 1);
      } else {
        amount += round_ < (Leduc() ? 1 : 2) ? 2 : 4;
      }
    }
    bets_[current] += amount;
    chips_[current] +=
        NoLimit() ? std::min(amount, kStack - chips_[current]) : amount;
    if (NoLimit() && chips_[current] == kStack) {
      ++bypass_;
    } else {
      ++matched_;
    }
  }
  do {
    current = (current + 1) % players;
  } while (folded_[current]);

  if (matched_ + bypass_ >= players) {
    NextRound();
  }
  if (round_ >= (Leduc() ? 2 : 4) ||
      std::count(folded_.begin(), folded_.end(), false) == 1) {
    Score();
    Finish();
    current = 0;
    std::fill(legal.begin(), legal.end(), 0);
  } else {
    UpdateMask();
  }
}

void Poker::NextRound() {
  ++round_;
  if (NoLimit()) {
    current = small_blind_;
    if (bypass_ < players) {
      while (folded_[current] || chips_[current] == kStack) {
        current = (current + 1) % players;
      }
    }
    if (bypass_ == players || (bypass_ + 1 == players && CallAmount() == 0)) {
      round_ = 4;
    }
  }
  matched_ = 0;
  std::fill(bets_.begin(), bets_.end(), 0);
}

void Poker::Score() {
  if (Leduc()) {
    auto result = pgx::LeducShowdown(deck_[0] / 2, deck_[1] / 2, deck_[2] / 2);
    if (folded_[0] || folded_[1]) {
      result[0] = folded_[0] ? -1 : 1;
      result[1] = -result[0];
    }
    for (int p = 0; p < players; ++p) {
      rewards[p] = result[p] * (std::min(chips_[0], chips_[1]) / 2.0F);
    }
    return;
  }
  std::vector<Hand> hands(players, Hand{-1});
  for (int p = 0; p < players; ++p) {
    if (!folded_[p]) {
      std::array<int, 7> cards{deck_[p], deck_[players + p]};
      std::copy_n(deck_.begin() + 2 * players, 5, cards.begin() + 2);
      hands[p] = BestHand(cards);
    }
    rewards[p] = -chips_[p];
  }
  const Hand best = *std::max_element(hands.begin(), hands.end());
  // Split successive contribution levels like RLCard, refunding unmatched
  // chips and assigning an indivisible remainder to a random tied winner.
  std::vector<int> left = chips_;
  for (;;) {
    int level = kStack;
    std::vector<int> winners;
    int count = 0;
    for (int i = 0; i < players; ++i) {
      if (left[i] > 0) {
        level = std::min(level, left[i]);
        ++count;
        if (hands[i] == best) {
          winners.push_back(i);
        }
      }
    }
    int n = static_cast<int>(winners.size());
    if (n == 0 || n == count) {
      for (int i = 0; i < players; ++i) {
        rewards[i] += left[i];
      }
      break;
    }
    for (int& chips : left) {
      chips = std::max(0, chips - level);
    }
    int share = count * level / n;
    for (int winner : winners) {
      rewards[winner] += share;
    }
    if (int remainder = count * level % n; remainder > 0) {
      int winner = winners[rng_.Integer(n)];
      rewards[winner] += remainder;
#ifdef ENVPOOL_TEST
      odd_chips_.push_back(winner);
#endif
    }
  }
  if (!NoLimit()) {
    for (float& r : rewards) {
      r /= 2;
    }
  }
}

void Poker::Observe(Obs* out) const {
  const int length = Features(variant_);
  std::fill_n(out, players * length, 0);
  for (int p = 0; p < players; ++p, out += length) {
    if (Leduc()) {
      out[deck_[p] / 2] = 1;
      if (round_ > 0) {
        out[3 + deck_[2] / 2] = 1;
      }
      out[6 + chips_[p]] = 1;
      out[21 + chips_[1 - p]] = 1;
    } else {
      for (int j : {p, players + p}) {
        out[deck_[j]] = 1;
      }
      for (int j = 0; j < PublicCount(); ++j) {
        out[deck_[2 * players + j]] = 1;
      }
      if (NoLimit()) {
        out[52] = chips_[p];
        out[53] = *std::max_element(chips_.begin(), chips_.end());
      } else {
        for (int j = 0; j < 4; ++j) {
          out[52 + 5 * j + raises_[j]] = 1;
        }
      }
    }
  }
}

#ifdef ENVPOOL_TEST
void Poker::Snapshot(double* out) const {
  int size = DealSize(variant_, players);
  if (terminated[0]) {
    // At showdown the only new chance events are the odd-chip draws.
    std::fill_n(out, size, -1);
    std::copy(odd_chips_.begin(), odd_chips_.end(), out);
  } else {
    std::copy_n(deck_.begin(), size, out);
  }
}
#endif

cv::Mat Poker::Draw() const {
  cv::Mat frame(size, CV_8UC3, cv::Scalar(7, 99, 36));
  const double tile = size.height / 5.0;
  const int groups = (players + 1) / 2;
  auto card = [&](int id, double x, double y) {
    std::string name;
    name += "SHDC"[Leduc() ? id % 2 : id / 13];
    name += Leduc() ? "JQK"[id / 2] : "A23456789TJQK"[id % 13];
    Paint(frame, name, {static_cast<int>(x), static_cast<int>(y)},
          {static_cast<int>(tile * 142 / 197), static_cast<int>(tile)});
  };
  auto offset = [&](int n, int i) {
    return static_cast<int>((n - 2 * i) * tile * 23 / 56);
  };
  for (int p = 0; p < players; ++p) {
    int column = p / 2;
    double center =
        static_cast<double>(size.width) / (groups + 1) * (column + 1);
    int base = static_cast<int>(center + tile * (Leduc() ? 31 : 33) / 616);
    double shift = players == 2 ? 0 : tile * 0.8 * (column - 1);
    double y = size.height * (p % 2 == 0 ? 0.25 : 0.75);
    for (int j = 0; j < (Leduc() ? 1 : 2); ++j) {
      card(deck_[p + j * players], base - offset(2, j) + shift,
           y - (p % 2 == 0 ? tile : 0));
    }
    Label(frame, 36, "Player " + std::to_string(p + 1),
          {static_cast<int>(center + shift - (Leduc() ? 0.4 * tile : 0)),
           static_cast<int>(y + tile * (p % 2 == 0 ? -1.1 : 1.15))},
          {255, 255, 255});

    double cx = base + shift + tile * (Leduc() ? 0.2 : 0.8);
    double cy = y + tile * (p % 2 == 0 ? -0.5 : 0.5);
    int total = chips_[p];
    for (auto [value, name] :
         std::array<std::pair<int, const char*>, 6>{{{100, "ChipBlack"},
                                                     {50, "ChipBlue"},
                                                     {25, "ChipGreen"},
                                                     {10, "ChipLightBlue"},
                                                     {5, "ChipRed"},
                                                     {1, "ChipWhite"}}}) {
      for (; total >= value; total -= value) {
        Paint(frame, name, {static_cast<int>(cx), static_cast<int>(cy)},
              {static_cast<int>(tile / 2), static_cast<int>(tile * 16 / 45)});
        cy -= tile / 15;
      }
    }
    Label(frame, 24, std::to_string(chips_[p]),
          {static_cast<int>(cx + tile / 4), static_cast<int>(cy - tile / 15)},
          {255, 255, 255});
  }
  for (int j = 0; j < PublicCount(); ++j) {
    auto x = size.width / 2.0 + tile * 31 / 616;
    auto y = size.height / 2.0 - tile / 2;
    if (Leduc()) {
      x += tile / 2 - offset(2, 0);
    } else {
      // The turn and river form a second row below the flop.
      x -= j < 3 ? offset(3, j) : offset(PublicCount() - 3, j - 3);
      if (PublicCount() > 3) {
        y += (j < 3 ? -0.55 : 0.55) * tile;
      }
    }
    card(deck_[(Leduc() ? 2 : 2 * players) + j], x, y);
  }
  return frame;
}

}  // namespace pettingzoo
