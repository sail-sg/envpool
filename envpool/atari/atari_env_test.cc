// Copyright 2021 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "envpool/atari/atari_env.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

#include "ale_interface.hpp"
#include "opencv2/imgproc.hpp"

using AtariState = atari::AtariEnv::State;
using AtariAction = atari::AtariEnv::Action;

// One ALE trajectory, observed both ways. Seaquest's yellow submarine
// moving over blue water distinguishes max-pooling before and after the
// grayscale conversion.
void CheckObservations(const std::string& task, int frames) {
  SCOPED_TRACE(task);
  auto conf = atari::AtariEnvSpec::kDefaultConfig;
  conf["task"_] = task;
  conf["full_action_space"_] = true;
  conf["noop_max"_] = 0;
  conf["use_fire_reset"_] = false;

  ale::ALEInterface game;
  game.setFloat("repeat_action_probability", 0);
  game.setInt("random_seed", conf["seed"_]);
  atari::LoadRom(&game, conf);
  game.reset_game();
  cv::Size size(game.getScreen().width(), game.getScreen().height());

  atari::AtariEnvPool stacked{atari::AtariEnvSpec(conf)};
  conf["stack_num"_] = conf["frame_skip"_] = 1;
  conf["img_width"_] = size.width;
  conf["img_height"_] = size.height;
  conf["gray_scale"_] = false;
  atari::AtariEnvPool raw{atari::AtariEnvSpec(conf)};

  TArray id(Spec<int>({1}));
  id[0] = 0;
  stacked.Reset(id);
  raw.Reset(id);

  auto check = [](const AtariState& state, int reward,
                  const std::vector<cv::Mat>& planes) {
    const auto& obs = state["obs"_];
    cv::Mat expected;
    cv::vconcat(planes, expected);
    ASSERT_EQ(obs.size, expected.total());
    cv::Mat actual(expected.size(), CV_8U, obs.Data());
    ASSERT_EQ(cv::countNonZero(actual != expected), 0);
    EXPECT_EQ(static_cast<float>(state["reward"_][0]), reward);
  };

  AtariAction action;
  action["env_id"_] = action["players.env_id"_] = id;
  action["action"_] = TArray(Spec<int>({1}));
  auto button = ale::PLAYER_A_DOWNFIRE;
  int sum = 0;
  std::vector<unsigned char> rgb;
  std::vector<unsigned char> gray;
  std::vector<unsigned char> previous;
  std::vector<cv::Mat> channels;
  std::vector<cv::Mat> stack;
  for (int f = 0; f <= frames; ++f) {
    SCOPED_TRACE(f);
    int reward = 0;
    if (f != 0) {
      if (f % 4 == 1) {
        // Dive to the shipping lane, then fire at the approaching sharks.
        if (f == 193) {
          button = ale::PLAYER_A_LEFTFIRE;
        }
        action["action"_][0] = static_cast<int>(button);
        stacked.Send(action);
      }
      raw.Send(action);
      reward = game.act(button);
      sum += reward;
    }
    game.getScreenRGB(rgb);
    cv::split(cv::Mat(size, CV_8UC3, rgb.data()), channels);
    ASSERT_NO_FATAL_FAILURE(check(AtariState(raw.Recv()), reward, channels));

    if (f % 4 == 3) {
      game.getScreenGrayscale(previous);
    }
    if (f % 4 == 0) {
      game.getScreenGrayscale(gray);
      cv::Mat screen(size, CV_8U, gray.data());
      if (f != 0) {
        cv::max(screen, cv::Mat(size, CV_8U, previous.data()), screen);
      }
      cv::Mat plane;
      cv::resize(screen, plane, {84, 84}, 0, 0, cv::INTER_AREA);
      if (f == 0) {
        stack.assign(4, plane);
      } else {
        stack.erase(stack.begin());
        stack.push_back(plane);
      }
      ASSERT_NO_FATAL_FAILURE(check(AtariState(stacked.Recv()), sum, stack));
      sum = 0;
    }
  }
}

TEST(AtariEnvTest, RawAndStackedObservations) {
  CheckObservations("seaquest", 512);
  // Walk to the bottom of Adventure's 250-line screen and leave the room.
  CheckObservations("adventure", 24);
}

TEST(AtariEnvTest, MaxEpisodeSteps) {
  auto config = atari::AtariEnvSpec::kDefaultConfig;
  int batch = 4;
  int max_episode_steps = 10;
  config["num_envs"_] = batch;
  config["batch_size"_] = batch;
  config["seed"_] = 0;
  config["max_episode_steps"_] = max_episode_steps;
  config["repeat_action_probability"_] = 0.2f;
  int total_iter = 100;
  atari::AtariEnvSpec spec(config);
  atari::AtariEnvPool envpool(spec);
  TArray all_env_ids(Spec<int>({batch}));
  for (int i = 0; i < batch; ++i) {
    all_env_ids[i] = i;
  }
  envpool.Reset(all_env_ids);
  AtariAction action;
  int count = 0;
  for (int i = 0; i < total_iter; ++i) {
    AtariState state(envpool.Recv());
    auto elapsed_step = state["elapsed_step"_];
    for (int j = 0; j < batch; ++j) {
      EXPECT_EQ(count, static_cast<int>(elapsed_step[j]));
    }
    if (count++ == max_episode_steps) {
      count = 0;
    }
    action["env_id"_] = state["info:env_id"_];
    action["players.env_id"_] = state["info:env_id"_];
    action["action"_] = TArray(Spec<int>({batch}));
    for (int j = 0; j < batch; ++j) {
      action["action"_][j] = 0;
    }
    envpool.Send(action);
  }
}

TEST(AtariEnvTest, EpisodicLife) {
  std::srand(std::time(nullptr));
  int batch = 4;
  int total_iter = 3000;
  auto config = atari::AtariEnvSpec::kDefaultConfig;
  config["num_envs"_] = batch;
  config["batch_size"_] = batch;
  config["episodic_life"_] = true;
  config["task"_] = "pong";
  atari::AtariEnvSpec spec(config);
  atari::AtariEnvPool envpool(spec);
  TArray all_env_ids(Spec<int>({batch}));
  for (int i = 0; i < batch; ++i) {
    all_env_ids[i] = i;
  }
  envpool.Reset(all_env_ids);
  AtariAction action;
  std::vector<bool> last_done(batch);
  std::vector<int> last_lives(batch);
  for (int i = 0; i < total_iter; ++i) {
    AtariState state(envpool.Recv());
    auto done = state["done"_];
    auto lives = state["info:lives"_];
    for (int j = 0; j < batch; ++j) {
      int live = lives[j];
      bool d = done[j];
      EXPECT_EQ(live, 0);
      last_lives[j] = live;
      last_done[j] = d;
    }
    action["env_id"_] = state["info:env_id"_];
    action["players.env_id"_] = state["info:env_id"_];
    action["action"_] = TArray(Spec<int>({batch}));
    for (int j = 0; j < batch; ++j) {
      action["action"_][j] = std::rand() % 6;
    }
    envpool.Send(action);
  }

  config["task"_] = "breakout";
  atari::AtariEnvSpec spec2(config);
  atari::AtariEnvPool envpool2(spec2);
  envpool2.Reset(all_env_ids);
  last_lives = std::vector<int>(4);
  last_done = std::vector<bool>(4, true);
  for (int i = 0; i < total_iter; ++i) {
    AtariState state(envpool2.Recv());
    auto done = state["done"_];
    auto lives = state["info:lives"_];
    for (int j = 0; j < batch; ++j) {
      int live = lives[j];
      bool d = done[j];
      if (live == last_lives[j]) {
        EXPECT_FALSE(d);
        EXPECT_GT(live, 0);
      } else if (live == 5) {
        // init of episode
        EXPECT_EQ(last_lives[j], 0);
        EXPECT_FALSE(d);
        EXPECT_TRUE(last_done[j]);
      } else {
        EXPECT_EQ(last_lives[j], live + 1);
        EXPECT_TRUE(d);
        EXPECT_FALSE(last_done[j]);
      }
      last_lives[j] = live;
      last_done[j] = d;
    }
    action["env_id"_] = state["info:env_id"_];
    action["players.env_id"_] = state["info:env_id"_];
    action["action"_] = TArray(Spec<int>({batch}));
    for (int j = 0; j < batch; ++j) {
      action["action"_][j] = i % 4;
    }
    envpool2.Send(action);
  }
}

TEST(AtariEnvTest, ExplicitResetWithEpisodicLife) {
  auto config = atari::AtariEnvSpec::kDefaultConfig;
  config["num_envs"_] = 1;
  config["batch_size"_] = 1;
  config["seed"_] = 42;
  config["episodic_life"_] = true;
  config["task"_] = "breakout";
  atari::AtariEnvSpec spec(config);
  atari::AtariEnvPool envpool(spec);
  TArray all_env_ids(Spec<int>({1}));
  all_env_ids[0] = 0;
  for (int i = 0; i < 20; ++i) {
    envpool.Reset(all_env_ids);
    AtariState state(envpool.Recv());
    auto lives = state["info:lives"_];
    int live = lives[0];
    EXPECT_EQ(live, 5) << "reset #" << i;
  }
}

TEST(AtariEnvTest, ZeroDiscountOnLifeLoss) {
  std::srand(std::time(nullptr));
  int batch = 4;
  int total_iter = 3000;
  auto config = atari::AtariEnvSpec::kDefaultConfig;
  config["num_envs"_] = batch;
  config["batch_size"_] = batch;
  config["task"_] = "breakout";
  atari::AtariEnvSpec spec(config);
  atari::AtariEnvPool envpool(spec);
  config["zero_discount_on_life_loss"_] = true;
  atari::AtariEnvSpec spec2(config);
  atari::AtariEnvPool envpool2(spec2);
  TArray all_env_ids(Spec<int>({batch}));
  for (int i = 0; i < batch; ++i) {
    all_env_ids[i] = i;
  }
  envpool.Reset(all_env_ids);
  envpool2.Reset(all_env_ids);
  AtariAction action;
  std::vector<bool> last_done(batch, true);
  std::vector<int> last_lives(batch);
  for (int i = 0; i < total_iter; ++i) {
    AtariState state(envpool.Recv());
    AtariState state2(envpool2.Recv());
    auto done = state["done"_];
    auto lives = state["info:lives"_];
    auto discount = state["discount"_];
    auto done2 = state2["done"_];
    auto lives2 = state2["info:lives"_];
    auto discount2 = state2["discount"_];
    for (int j = 0; j < batch; ++j) {
      int live = lives[j];
      int live2 = lives2[j];
      bool d = done[j];
      bool d2 = done2[j];
      float disc = discount[j];
      float disc2 = discount2[j];
      EXPECT_EQ(d, d2);
      EXPECT_EQ(live, live2);
      if (live == last_lives[j]) {
        EXPECT_FALSE(d);
        EXPECT_GT(live, 0);
        EXPECT_EQ(disc, 1.0f);
        EXPECT_EQ(disc2, 1.0f);
      } else if (live == 5) {
        // init of episode
        EXPECT_EQ(last_lives[j], 0);
        EXPECT_FALSE(d);
        EXPECT_TRUE(last_done[j]);
        EXPECT_EQ(disc, 1.0f);
        EXPECT_EQ(disc2, 1.0f);
      } else {
        EXPECT_EQ(last_lives[j], live + 1);
        EXPECT_EQ(d, live == 0);
        EXPECT_FALSE(last_done[j]);
        EXPECT_EQ(disc, live > 0);
        EXPECT_EQ(disc2, 0.0f);
      }
      last_lives[j] = live;
      last_done[j] = d;
    }
    action["env_id"_] = state["info:env_id"_];
    action["players.env_id"_] = state["info:env_id"_];
    action["action"_] = TArray(Spec<int>({batch}));
    for (int j = 0; j < batch; ++j) {
      action["action"_][j] = i % 4;
    }
    envpool.Send(action);
    envpool2.Send(action);
  }
}
