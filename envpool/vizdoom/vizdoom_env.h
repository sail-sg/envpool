/*
 * Copyright 2021 Garena Online Private Limited
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ENVPOOL_VIZDOOM_VIZDOOM_ENV_H_
#define ENVPOOL_VIZDOOM_VIZDOOM_ENV_H_

#include <algorithm>
#include <array>
#include <cctype>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/utils/image_process.h"
#include "utils.h"

namespace vizdoom {

inline bool IsAbsolutePath(const std::string& file_path) {
  if (file_path.empty()) {
    return false;
  }
#if defined(_WIN32)
  if (file_path[0] == '/' || file_path[0] == '\\') {
    return true;
  }
  return file_path.size() >= 3 &&
         std::isalpha(static_cast<unsigned char>(file_path[0])) &&
         file_path[1] == ':' && (file_path[2] == '/' || file_path[2] == '\\');
#else
  return file_path[0] == '/';
#endif
}

inline std::string MergePath(const std::string& base_path,
                             const std::string& file_path) {
  if (file_path.empty() || IsAbsolutePath(file_path)) {
    return file_path;
  }
  return base_path + "/" + file_path;
}

class VizdoomEnvFns {
 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict(
        "img_height"_.Bind(84), "img_width"_.Bind(84), "stack_num"_.Bind(4),
        "frame_skip"_.Bind(4), "lmp_save_dir"_.Bind(std::string("")),
        "episodic_life"_.Bind(false), "force_speed"_.Bind(false),
        "use_combined_action"_.Bind(false), "use_inter_area_resize"_.Bind(true),
        "weapon_duration"_.Bind(5),
        "reward_config"_.Bind(std::map<std::string, std::tuple<float, float>>(
            {{"FRAGCOUNT", {1, -1.5}},         {"KILLCOUNT", {1, 0}},
             {"DEATHCOUNT", {-0.75, 0.75}},    {"HITCOUNT", {0.01, -0.01}},
             {"DAMAGECOUNT", {0.003, -0.003}}, {"HEALTH", {0.005, -0.003}},
             {"ARMOR", {0.005, -0.001}},       {"WEAPON0", {0.02, -0.01}},
             {"AMMO0", {0.0002, -0.0001}},     {"WEAPON1", {0.02, -0.01}},
             {"AMMO1", {0.0002, -0.0001}},     {"WEAPON2", {0.02, -0.01}},
             {"AMMO2", {0.0002, -0.0001}},     {"WEAPON3", {0.1, -0.05}},
             {"AMMO3", {0.001, -0.0005}},      {"WEAPON4", {0.1, -0.05}},
             {"AMMO4", {0.001, -0.0005}},      {"WEAPON5", {0.1, -0.05}},
             {"AMMO5", {0.001, -0.0005}},      {"WEAPON6", {0.2, -0.1}},
             {"AMMO6", {0.002, -0.001}},       {"WEAPON7", {0.2, -0.1}},
             {"AMMO7", {0.002, -0.001}}})),
        "selected_weapon_reward_config"_.Bind(
            std::map<int, float>({{0, 0.0002},
                                  {1, 0.0002},
                                  {2, 0.0002},
                                  {3, 0.001},
                                  {4, 0.001},
                                  {5, 0.001},
                                  {6, 0.002},
                                  {7, 0.002}})),
        "delta_button_config"_.Bind(
            std::map<std::string, std::tuple<int, float, float>>()),
        "cfg_path"_.Bind(std::string("")), "wad_path"_.Bind(std::string("")),
        "vzd_path"_.Bind(std::string("vizdoom/bin/vizdoom")),
        "iwad_path"_.Bind(std::string("vizdoom/bin/freedoom2")),
        "game_args"_.Bind(std::string("")),
        "map_id"_.Bind(std::string("map01")));
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    DoomGame dg;
    dg.loadConfig(conf["cfg_path"_]);
    return MakeDict(
        TerminationSpec(conf),
        "obs"_.Bind(Spec<uint8_t>({conf["stack_num"_] * dg.getScreenChannels(),
                                   conf["img_height"_], conf["img_width"_]},
                                  {0, 255})),
        "info:AMMO2"_.Bind(Spec<double>({-1})),
        "info:AMMO3"_.Bind(Spec<double>({-1})),
        "info:AMMO4"_.Bind(Spec<double>({-1})),
        "info:AMMO5"_.Bind(Spec<double>({-1})),
        "info:AMMO6"_.Bind(Spec<double>({-1})),
        "info:AMMO7"_.Bind(Spec<double>({-1})),
        "info:ARMOR"_.Bind(Spec<double>({-1})),
        "info:DAMAGECOUNT"_.Bind(Spec<double>({-1})),
        "info:DEATHCOUNT"_.Bind(Spec<double>({-1})),
        "info:FRAGCOUNT"_.Bind(Spec<double>({-1})),
        "info:HEALTH"_.Bind(Spec<double>({-1})),
        "info:HITCOUNT"_.Bind(Spec<double>({-1})),
        "info:KILLCOUNT"_.Bind(Spec<double>({-1})),
        "info:SELECTED_WEAPON"_.Bind(Spec<double>({-1})),
        "info:SELECTED_WEAPON_AMMO"_.Bind(Spec<double>({-1})),
#ifdef ENVPOOL_TEST
        "info:POSITION_Y"_.Bind(Spec<double>({-1})),
#endif
        "info:USER2"_.Bind(Spec<double>({-1})));
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    DoomGame dg;
    dg.loadConfig(conf["cfg_path"_]);
    if (!conf["use_combined_action"_]) {
      return MakeDict("action"_.Bind(Spec<double>(
          {-1, static_cast<int>(dg.getAvailableButtons().size())})));
    }
    auto button_list = dg.getAvailableButtons();
    std::vector<std::tuple<int, float, float>> delta_config(
        button_string_list.size());
    for (auto& i : conf["delta_button_config"_]) {
      int button_index = Str2Button(i.first);
      if (button_index != -1) {
        delta_config[button_index] = i.second;
      }
    }
    auto action_set =
        BuildActionSet(button_list, conf["force_speed"_], delta_config);
    return MakeDict("action"_.Bind(
        MarkDiscrete(Spec<double>({-1}, {0.0, action_set.size() - 1.0}))));
  }
};

using VizdoomEnvSpec = EnvSpec<VizdoomEnvFns>;
using FrameSpec = Spec<uint8_t>;

class VizdoomEnv : public TimeLimitEnv<VizdoomEnvSpec>, public RenderableEnv {
 protected:
  std::unique_ptr<DoomGame> dg_;
  Array raw_buf_;
  Array native_buf_;
  Array render_img_;
  std::deque<Array> stack_buf_;
  std::string lmp_dir_;
  bool save_lmp_, episodic_life_, use_combined_action_, use_inter_area_resize_;
  bool resize_screen_buffer_{false};
  int elapsed_step_, stack_num_, frame_skip_, episode_count_{0}, channel_;
  int native_screen_height_{0}, native_screen_width_{0};
  int selected_weapon_, selected_weapon_count_, weapon_duration_;
  std::vector<VzdActT> action_set_;
  std::vector<Button> button_list_;
  std::vector<GameVariable> gv_list_;
  std::vector<int> gv_info_index_;
  std::vector<double> gvs_, last_gvs_, initial_gvs_;
  std::vector<double> pos_reward_, neg_reward_, weapon_reward_;

 public:
  VizdoomEnv(const Spec& spec, int env_id)
      : TimeLimitEnv(spec, env_id),
        dg_(new DoomGame()),
        lmp_dir_(spec.config["lmp_save_dir"_]),
        save_lmp_(!lmp_dir_.empty()),
        episodic_life_(spec.config["episodic_life"_]),
        use_combined_action_(spec.config["use_combined_action"_]),
        use_inter_area_resize_(spec.config["use_inter_area_resize"_]),
        elapsed_step_(spec.config["max_episode_steps"_]),
        stack_num_(spec.config["stack_num"_]),
        frame_skip_(spec.config["frame_skip"_]),
        weapon_duration_(spec.config["weapon_duration"_]),
        weapon_reward_(10) {
    if (save_lmp_) {
      lmp_dir_ =
          spec.config["lmp_save_dir"_] + "/env_" + std::to_string(env_id) + "_";
    }
    dg_->setViZDoomPath(
        MergePath(spec.config["base_path"_], spec.config["vzd_path"_]));
    dg_->setDoomGamePath(
        MergePath(spec.config["base_path"_], spec.config["iwad_path"_]));
    dg_->loadConfig(spec.config["cfg_path"_]);
    native_screen_width_ = dg_->getScreenWidth();
    native_screen_height_ = dg_->getScreenHeight();
    // Recent ViZDoom builds assert that the clean width is at least 320.
    // Keep the engine at a supported resolution, then downsample back to the
    // config-defined screen size for observations and native renders.
    if (native_screen_width_ < 320) {
      dg_->setScreenResolution(RES_320X240);
    }
    dg_->setWindowVisible(false);
    // EnvPool exposes screen and game variables. Capturing unused audio
    // would require an OpenAL device even on headless machines.
    dg_->setAudioBufferEnabled(false);
    dg_->addGameArgs(spec.config["game_args"_]);
    dg_->setMode(PLAYER);
    // EnvPool applies the limit in policy steps and keeps the last frame.
    dg_->setEpisodeTimeout(0);
    if (!spec.config["wad_path"_].empty()) {
      dg_->setDoomScenarioPath(spec.config["wad_path"_]);
    }
    dg_->setSeed(seed_);
    dg_->setDoomMap(spec.config["map_id"_]);

    channel_ = dg_->getScreenChannels();
    raw_buf_ =
        Array(FrameSpec({dg_->getScreenHeight(), dg_->getScreenWidth(), 1}));
    resize_screen_buffer_ = native_screen_width_ != dg_->getScreenWidth() ||
                            native_screen_height_ != dg_->getScreenHeight();
    native_buf_ =
        Array(FrameSpec({native_screen_height_, native_screen_width_, 1}));
    render_img_ =
        Array(FrameSpec({native_screen_height_, native_screen_width_, 3}));
    for (int i = 0; i < stack_num_; ++i) {
      stack_buf_.emplace_back(FrameSpec(
          {channel_, spec.config["img_height"_], spec.config["img_width"_]}));
    }
    // Same order as the info fields in StateSpec.
    constexpr std::array vars{AMMO2,      AMMO3,           AMMO4,
                              AMMO5,      AMMO6,           AMMO7,
                              ARMOR,      DAMAGECOUNT,     DEATHCOUNT,
                              FRAGCOUNT,  HEALTH,          HITCOUNT,
                              KILLCOUNT,  SELECTED_WEAPON, SELECTED_WEAPON_AMMO,
#ifdef ENVPOOL_TEST
                              POSITION_Y,
#endif
                              USER2};
    for (auto variable : vars) {
      dg_->addAvailableGameVariable(variable);
    }

    gv_list_ = dg_->getAvailableGameVariables();
    for (auto variable : vars) {
      auto it = std::find(gv_list_.begin(), gv_list_.end(), variable);
      gv_info_index_.push_back(it - gv_list_.begin());
    }

    button_list_ = dg_->getAvailableButtons();
    std::vector<std::tuple<int, float, float>> delta_config(
        button_string_list.size());
    for (const auto& i : spec.config["delta_button_config"_]) {
      int button_index = Str2Button(i.first);
      if (button_index != -1) {
        delta_config[button_index] = i.second;
      }
    }
    action_set_ =
        BuildActionSet(button_list_, spec.config["force_speed"_], delta_config);

    // reward config
    pos_reward_.resize(gv_list_.size(), 0.0);
    neg_reward_.resize(gv_list_.size(), 0.0);
    for (const auto& i : spec.config["reward_config"_]) {
      int gv_index = Str2GV(i.first);
      if (gv_index == -1) {
        continue;
      }
      auto result = std::find(gv_list_.begin(), gv_list_.end(), gv_index);
      if (result == gv_list_.end()) {
        continue;
      }
      int index = result - gv_list_.begin();
      pos_reward_[index] = std::get<0>(i.second);
      neg_reward_[index] = std::get<1>(i.second);
    }
    // weapon reward config
    const auto& weapon_config = spec.config["selected_weapon_reward_config"_];
    for (int i = 0; i < 8; ++i) {
      auto it = weapon_config.find(i);
      if (it != weapon_config.end()) {
        weapon_reward_[i] = it->second;
      }
    }
    dg_->init();
  }

  ~VizdoomEnv() override { dg_->close(); }

  std::pair<int, int> RenderSize(int width, int height) const override {
    return {width > 0 ? width : static_cast<int>(render_img_.Shape(1)),
            height > 0 ? height : static_cast<int>(render_img_.Shape(0))};
  }

  void Render(int width, int height, int /*camera_id*/,
              unsigned char* rgb) override {
    Array output(FrameSpec({height, width, 3}), reinterpret_cast<char*>(rgb));
    if (width == static_cast<int>(render_img_.Shape(1)) &&
        height == static_cast<int>(render_img_.Shape(0))) {
      output.Assign(render_img_);
    } else {
      Resize(render_img_, &output, use_inter_area_resize_);
    }
  }

  void Reset() override {
    bool restart = force_reset_ || dg_->isEpisodeFinished() ||
                   elapsed_step_ >= CurrentMaxEpisodeSteps();
    if (!restart) {
      // Advance through the respawn without charging an agent decision.
      dg_->makeAction(action_set_[0], frame_skip_);
      restart = dg_->isEpisodeFinished();
    }
    if (restart) {
      elapsed_step_ = 0;
      if (episode_count_ > 0) {  // NewEpisode at beginning may hang on MAEnv
        if (save_lmp_) {
          dg_->newEpisode(lmp_dir_ + std::to_string(episode_count_) + ".lmp");
        } else {
          dg_->newEpisode();
        }
      }
    }
    ++episode_count_;
    GetState(true);
  }

  void Step(const Action& action) override {
    double* ptr = static_cast<double*>(action["action"_].Data());
    if (use_combined_action_) {
      dg_->setAction(action_set_[static_cast<int>(ptr[0])]);
    } else {
      dg_->setAction(std::vector<double>(ptr, ptr + button_list_.size()));
    }
    dg_->advanceAction(frame_skip_, true);
    ++elapsed_step_;
    GetState(false);
  }

  void GetState(bool is_reset) {
    GameStatePtr gamestate = dg_->getState();
    gvs_.swap(last_gvs_);
    if (gamestate) {
      gvs_ = gamestate->gameVariables;
    } else {
      // ViZDoom stops producing frames at episode end. The controller still
      // exposes the final counters, including deaths and kills.
      gvs_.clear();
      for (auto variable : gv_list_) {
        gvs_.push_back(dg_->getGameVariable(variable));
      }
    }
    if (is_reset) {
      initial_gvs_ = gvs_;
      selected_weapon_ = -1;
      selected_weapon_count_ = 0;
    }

    int curr_weapon = -1;
    int curr_weapon_ammo = 0;
    float reward = 0.0;

    for (std::size_t i = 0; i < gvs_.size(); ++i) {
      // A fatal hit can leave the actor with negative health. Charge
      // only the health that was left and report zero on death.
      if (gv_list_[i] == HEALTH) {
        gvs_[i] = std::max(0.0, gvs_[i]);
      }
      double delta = is_reset ? 0.0 : gvs_[i] - last_gvs_[i];
      // without this we reward using BFG and shotguns too much
      if (gv_list_[i] == DAMAGECOUNT && delta >= 200) {
        delta = 200;
      } else if (gv_list_[i] == HITCOUNT && delta >= 5) {
        delta = 5;
      } else if (gv_list_[i] == SELECTED_WEAPON) {
        curr_weapon = gvs_[i];
      } else if (gv_list_[i] == SELECTED_WEAPON_AMMO) {
        curr_weapon_ammo = gvs_[i];
      }
      if (delta >= 0) {
        reward += static_cast<float>(delta * pos_reward_[i]);
      } else {
        reward -= static_cast<float>(delta * neg_reward_[i]);
      }
    }

    // update weapon counter
    if (curr_weapon == selected_weapon_) {
      ++selected_weapon_count_;
    } else {
      selected_weapon_ = curr_weapon;
      selected_weapon_count_ = 1;
    }
    if (!is_reset && curr_weapon >= 0 &&
        selected_weapon_count_ >= weapon_duration_ && curr_weapon_ammo > 0) {
      reward += weapon_reward_[selected_weapon_];
    }

    if (!gamestate) {
      WriteState(reward);
      return;
    }
    Array tgt = std::move(*stack_buf_.begin());
    auto* ptr = static_cast<uint8_t*>(tgt.Data());
    stack_buf_.pop_front();

    // get screen
    auto* raw_ptr = static_cast<uint8_t*>(raw_buf_.Data());
    auto* native_ptr = static_cast<uint8_t*>(native_buf_.Data());
    auto* render_ptr = static_cast<uint8_t*>(render_img_.Data());
    int render_width = render_img_.Shape(1);
    int render_height = render_img_.Shape(0);
    std::size_t size = raw_buf_.size;
    for (int c = 0; c < channel_; ++c) {
      // gamestate->screenBuffer is channel-first image
      std::memcpy(raw_ptr, gamestate->screenBuffer->data() + c * size, size);
      Array& screen = resize_screen_buffer_ ? native_buf_ : raw_buf_;
      uint8_t* screen_ptr = resize_screen_buffer_ ? native_ptr : raw_ptr;
      if (resize_screen_buffer_) {
        Resize(raw_buf_, &native_buf_, use_inter_area_resize_);
      }
      auto slice = tgt[c];
      Resize(screen, &slice, use_inter_area_resize_);
      if (channel_ == 1) {
        for (int i = 0; i < render_width * render_height; ++i) {
          uint8_t value = screen_ptr[i];
          render_ptr[i * 3 + 0] = value;
          render_ptr[i * 3 + 1] = value;
          render_ptr[i * 3 + 2] = value;
        }
      } else if (channel_ == 3) {
        for (int i = 0; i < render_width * render_height; ++i) {
          render_ptr[i * 3 + c] = screen_ptr[i];
        }
      }
    }
    size = tgt.size;
    stack_buf_.emplace_back(tgt);
    if (is_reset) {
      for (auto& s : stack_buf_) {
        auto* ptr_s = static_cast<uint8_t*>(s.Data());
        if (ptr != ptr_s) {
          std::memcpy(ptr_s, ptr, size);
        }
      }
    }
    WriteState(reward);
  }

  void WriteState(float reward) {
    const bool terminated =
        CurrentStep() > 0 &&
        (dg_->isEpisodeFinished() || (episodic_life_ && dg_->isPlayerDead()));
    auto state = TransitionAtStep(elapsed_step_, reward, terminated);
    auto state_array = state.AllValues<Array>();
    for (int i = 0; i < stack_num_; ++i) {
      state["obs"_]
          .Slice(i * channel_, (i + 1) * channel_)
          .Assign(stack_buf_[i]);
    }
    // info
    std::size_t offset = state_array.size() - gv_info_index_.size();
    for (std::size_t i = 0; i < gv_info_index_.size(); ++i) {
      auto index = gv_info_index_[i];
      auto var = gv_list_[index];
      // A life can end without a map reload. Report combat since reset.
      double value = gvs_[index];
      if (var == HITCOUNT || var == DAMAGECOUNT || var == DEATHCOUNT) {
        value -= initial_gvs_[index];
      }
      state_array[i + offset][0] = value;
    }
  }
};

using VizdoomEnvPool = AsyncEnvPool<VizdoomEnv>;

}  // namespace vizdoom

#endif  // ENVPOOL_VIZDOOM_VIZDOOM_ENV_H_
