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

#include "envpool/pettingzoo/knights_archers_zombies.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "envpool/pettingzoo/render.h"

namespace pettingzoo {
namespace {

cv::Point Center(cv::Rect box) {
  return box.tl() + cv::Point(box.width / 2, box.height / 2);
}

cv::Rect Square(cv::Point center, int width) {
  return {center - cv::Point(width / 2, width / 2), cv::Size(width, width)};
}

cv::Point2d Rotate(cv::Point2d v, int degrees) {
  double angle = (degrees < 0 ? degrees + 360 : degrees) * (CV_PI / 180);
  double s = std::sin(angle);
  double c = std::cos(angle);
  return {c * v.x - s * v.y, s * v.x + c * v.y};
}

int Extent(cv::Point2d dir, int side) {
  // A full turn must retain the unrotated sprite's integer width.
  return static_cast<int>(side * (std::abs(dir.x) + std::abs(dir.y)) + 1e-10);
}

}  // namespace

void Castle::Reset() {
  agents_.assign(players, Player{});
  for (int i = 0; i < players; ++i) {
    int base = i < archers_ ? 400 : 800;
    int index = i < archers_ ? i : i - archers_;
    agents_[i].rect = Square({base + 50 * (index % 10), 610}, 32);
  }
  // PettingZoo's spawn interval persists across resets.
  zombies_.clear();
#ifdef ENVPOOL_TEST
  draws_.clear();
#endif
}

void Castle::Kill(int i) {
  auto& p = agents_[i];
  p.visible = p.alive = false;
  if (i >= archers_) {
    p.weapons.clear();
  }
}

void Castle::Act(int i, int action) {
  auto& p = agents_[i];
  bool archer = i < archers_;
  if (archer && action == 4) {
    int n = 0;
    for (int j = 0; j < archers_; ++j) {
      n += agents_[j].weapons.size();
    }
    if (n >= arrows_) {
      action = 5;
    }
  }
  // Archer cooldown advances on attack attempts. Knights are locked for
  // the duration of their swing, including movement and turning.
  if ((!archer || action == 4) && p.age > 0) {
    --p.age;
    if (p.age > 0) {
      return;
    }
  }
  auto center = Center(p.rect);
  int side = p.rect.width;
  if (action == 0 || action == 1) {
    int speed = action == 0 ? 25 : -25;
    center.x += static_cast<int>(std::nearbyint(speed * p.direction.x));
    center.y += static_cast<int>(std::nearbyint(speed * p.direction.y));
  } else if (action == 2 || action == 3) {
    p.direction = Rotate(p.direction, action == 2 ? -10 : 10);
    side = Extent(p.direction, 32);
  } else if (action == 4) {
    p.weapons.push_back({Square(center, archer ? 46 : 32), p.direction});
    p.age = archer ? 4 : 7;
  }
  if (line_death_ && (center.y < 16 || center.y > 704)) {
    Kill(i);
  }
  p.rect = Square(
      {std::clamp(center.x, 116, 1164), std::clamp(center.y, 16, 704)}, side);
}

void Castle::Attack(int i) {
  auto& p = agents_[i];
  bool archer = i < archers_;
  auto expired = [&](Object& weapon) {
    auto& box = weapon.rect;
    if (archer) {
      auto next = cv::Point2d(Center(box)) + 45 * weapon.direction;
      box = Square({static_cast<int>(next.x), static_cast<int>(next.y)}, 46);
      if (box.x < 0 || box.x > size.width || box.y < 0 || box.y > size.height) {
        return true;
      }
    } else {
      if (weapon.age >= 6) {
        return true;
      }
      auto delta = Rotate(p.direction, 40 - 20 * weapon.age++) *
                   ((32 + p.rect.width) / 2.0);
      box = Square(Center(p.rect) + cv::Point(static_cast<int>(delta.x),
                                              static_cast<int>(delta.y)),
                   32);
    }
    auto end = std::remove_if(
        zombies_.begin(), zombies_.end(),
        [&](const Object& z) { return !(box & z.rect).empty(); });
    int hits = static_cast<int>(zombies_.end() - end);
    p.score += hits;
    zombies_.erase(end, zombies_.end());
    return archer && hits != 0;
  };
  p.weapons.erase(std::remove_if(p.weapons.begin(), p.weapons.end(), expired),
                  p.weapons.end());
}

int Castle::Sample(int low, int high) {
  int value = low + rng_.Integer(high - low);
#ifdef ENVPOOL_TEST
  draws_.push_back(value);
#endif
  return value;
}

void Castle::AdvanceZombies() {
  for (auto& z : zombies_) {
    for (int i = 0; i < players; ++i) {
      auto& p = agents_[i];
      if (p.visible && !(p.rect & z.rect).empty()) {
        // spritecollide removes the sprite even when the agent is invulnerable.
        p.visible = false;
        if (i < archers_ ? kill_archers_ : kill_knights_) {
          Kill(i);
        }
      }
    }
    z.rect.y += 5;
    if (++z.age % 3 == 0) {
      int roll = Sample(0, 10);
      int x = z.rect.x;
      if (roll == 1 || roll == 3 || roll == 6) {
        x += 30;
      } else if (roll == 2 || roll == 4 || roll == 5 || roll == 8) {
        x -= 30;
      }
      if (x >= 69 && x <= 1151) {
        z.rect.x = x;
      }
    }
  }
  if (static_cast<int>(zombies_.size()) < capacity_ &&
      ++spawn_clock_ == delay_) {
    spawn_clock_ = 0;
    zombies_.push_back({{Sample(69, 1151), 5, 29, 31}, {0, 1}});
  }
}

void Castle::Step(const int* actions) {
#ifdef ENVPOOL_TEST
  draws_.clear();
#endif
  // Each AEC step credits the next agent's pending score. Only the first
  // live player sees the result of this cycle's attacks immediately.
  int last = -1;
  for (int i = 0; i < players; ++i) {
    auto& p = agents_[i];
    if (p.alive) {
      if (last >= 0) {
        rewards[i] = p.score;
      }
      last = i;
      p.score = 0;
      Act(i, actions[i]);
    }
  }
  for (int i = 0; i < players; ++i) {
    Attack(i);
  }
  AdvanceZombies();
  bool visible = false;
  int next = last;
  for (int i = players - 1; i >= 0; --i) {
    visible |= agents_[i].visible;
    terminated[i] = !agents_[i].alive;
    if (!terminated[i]) {
      next = i;
    }
  }
  rewards[next] += agents_[next].score;
  if (!visible || std::any_of(zombies_.begin(), zombies_.end(),
                              [](const Object& z) { return z.rect.y > 689; })) {
    Finish();
  }
}

#ifdef ENVPOOL_TEST
void Castle::Snapshot(double* out) const {
  std::fill_n(out, capacity_ + 1, -1);
  std::copy(draws_.begin(), draws_.end(), out);
}
#endif

void Castle::Observe(double* out) const {
  int rows = 1 + 2 * players - archers_ + capacity_ + arrows_;
  int width = masked_ ? 11 : 5;
  for (const auto& self : agents_) {
    std::fill_n(out, rows * width, 0);
    int row = 0;
    auto append = [&](const Object& obj, int kind) {
      double* data = out + row++ * width;
      if (masked_) {
        data[kind] = 1;
        data += 6;
      }
      cv::Point delta = obj.rect.tl();
      if (kind != 5) {
        delta -= self.rect.tl();
      }
      data[1] = delta.x / 1280.0;
      data[2] = delta.y / 720.0;
      data[0] = kind == 5 ? 0 : std::hypot(data[1], data[2]) / std::sqrt(2.0);
      data[3] = obj.direction.x;
      data[4] = obj.direction.y;
    };
    // TODO(core): EnvPool pads vector-sequence at the end to keep a
    // dense batch.
    append(self, 5);
    for (int i = 0; i < players; ++i) {
      if (agents_[i].alive) {
        append(agents_[i], i < archers_ ? 1 : 2);
      } else if (!sequence_) {
        ++row;
      }
    }
    for (int i = archers_; i < players; ++i) {
      for (const auto& weapon : agents_[i].weapons) {
        append(weapon, 3);
      }
    }
    if (!sequence_) {
      row = 1 + 2 * players - archers_;
    }
    for (int i = 0; i < archers_; ++i) {
      for (const auto& weapon : agents_[i].weapons) {
        append(weapon, 4);
      }
    }
    if (!sequence_) {
      row = rows - capacity_;
    }
    for (const auto& z : zombies_) {
      append(z, 0);
    }
    out += rows * width;
  }
}

cv::Mat Castle::Draw() const {
  using envpool::render::Blit;
  static const cv::Mat background = [] {
    cv::Mat canvas(720, 1280, CV_8UC3, cv::Scalar(66, 40, 53));
    Blit(canvas, Sprite("left_wall"), {0, 0});
    Blit(canvas, Sprite("right_wall"), {1180, 0});
    Blit(canvas, Sprite("patch1"), {500, 500});
    Blit(canvas, Sprite("patch2"), {900, 30});
    Blit(canvas, Sprite("patch3"), {150, 430});
    Blit(canvas, Sprite("patch4"), {300, 50});
    Blit(canvas, Sprite("patch1"), {1000, 250});
    return canvas;
  }();
  auto frame = background.clone();
  auto draw = [&](const Object& obj, const char* name) {
    const auto& image = Sprite(name);
    auto dir = obj.direction;
    double degrees = -std::atan2(dir.x, -dir.y) * 180 / CV_PI;
    int width = Extent(dir, image.cols);
    envpool::render::RotateAt(frame, image,
                              obj.rect.tl() + cv::Point(width / 2, width / 2),
                              degrees, width);
  };
  for (const auto& z : zombies_) {
    Blit(frame, Sprite("zombie"), z.rect.tl());
  }
  for (int i = 0; i < players; ++i) {
    for (const auto& weapon : agents_[i].weapons) {
      if (i < archers_) {
        draw(weapon, "arrow");
      } else {
        Blit(frame, Sprite("mace"), weapon.rect.tl());
      }
    }
  }
  for (int i = 0; i < players; ++i) {
    if (agents_[i].visible) {
      draw(agents_[i], i < archers_ ? "archer" : "knight");
    }
  }
  return frame;
}

void Castle::Observe(std::uint8_t* out) const {
  auto frame = Draw();
  for (const auto& p : agents_) {
    cv::Mat crop(512, 512, CV_8UC3, out);
    crop.setTo(cv::Scalar());
    if (p.alive) {
      auto corner = p.rect.tl() - cv::Point(256, 256);
      auto roi = cv::Rect(corner, crop.size()) & cv::Rect({}, size);
      frame(roi).copyTo(crop(cv::Rect(roi.tl() - corner, roi.size())));
    }
    out += 512 * 512 * 3;
  }
}

}  // namespace pettingzoo
