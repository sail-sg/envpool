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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "dmlab2d/lib/dmlab2d.h"
#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "envpool/core/py_envpool.h"
#include "envpool/utils/resize_nearest.h"

namespace lab2d {

using Settings = std::map<std::string, std::string>;
using Observations = std::map<std::string, bool>;
using Actions = std::vector<std::map<std::string, int>>;
using Bots = std::vector<std::vector<std::string>>;

// Each match owns a separate Lua VM. Pointers returned by observation() are
// borrowed and must be consumed before the next call to the C API.
class Engine {
 public:
  EnvCApi api{};
  std::unique_ptr<void, void (*)(void*)> ctx{nullptr, nullptr};
  std::map<std::string, int> observations;

  Engine(const std::string& root, const Settings& settings,
         const std::string& map, std::uint32_t seed) {
    DeepMindLab2DLaunchParams params{root.c_str()};
    void* handle = nullptr;
    if (dmlab2d_connect(&params, &api, &handle) != 0) {
      throw std::runtime_error("Cannot create Lab2D context");
    }
    ctx = {handle, api.release_context};
    for (const auto& [key, value] : settings) {
      Check(api.setting(handle, key.c_str(), value.c_str()));
    }
    if (!map.empty()) {
      Check(api.setting(handle, "simulation.map", map.c_str()));
    }
    if (settings.count("levelDirectory") != 0) {
      Check(api.setting(handle, "env_seed", std::to_string(seed).c_str()));
    }
    Check(api.init(handle));
    for (int i = 0; i < api.observation_count(handle); ++i) {
      observations.emplace(api.observation_name(handle, i), i);
    }
  }

  void Check(int error) const {
    if (error != 0) {
      throw std::runtime_error(api.error_message(ctx.get()));
    }
  }

  EnvCApi_Observation Observe(int index) const {
    EnvCApi_Observation result{};
    api.observation(ctx.get(), index, &result);
    return result;
  }

  EnvCApi_ObservationSpec Describe(const std::string& name) const {
    EnvCApi_ObservationSpec spec{};
    api.observation_spec(ctx.get(), observations.at(name), &spec);
    return spec;
  }
};

struct Field {
  std::string name;
  std::string dtype;
  std::vector<int> shape;
  int offset, bytes;
  EnvCApi_ObservationType type;
  bool permitted;
};

const void* Payload(const EnvCApi_Observation& obs, const Field& field) {
  if (obs.spec.type != field.type ||
      static_cast<int>(field.shape.size()) != obs.spec.dims ||
      !std::equal(field.shape.begin(), field.shape.end(), obs.spec.shape)) {
    throw std::runtime_error("Lab2D observation changed shape: " + field.name);
  }
  switch (obs.spec.type) {
    case EnvCApi_ObservationBytes:
      return obs.payload.bytes;
    case EnvCApi_ObservationString:
      return obs.payload.string;
    case EnvCApi_ObservationInt32s:
      return obs.payload.int32s;
    case EnvCApi_ObservationInt64s:
      return obs.payload.int64s;
    case EnvCApi_ObservationDoubles:
      return obs.payload.doubles;
  }
  throw std::runtime_error("Unknown Lab2D observation type");
}

struct ImageSize {
  int width, height;

  const std::uint8_t* Data(const EnvCApi_Observation& obs) const {
    if (obs.spec.type != EnvCApi_ObservationBytes || obs.spec.dims != 3 ||
        obs.spec.shape[0] != height || obs.spec.shape[1] != width ||
        obs.spec.shape[2] != 3) {
      throw std::runtime_error("Lab2D image changed shape");
    }
    return obs.payload.bytes;
  }
};

// Query the engine for the actual dimensions and channel order. This also
// handles the different view and inventory sizes of individual role presets.
struct Level {
  std::string root;
  std::vector<Settings> variants;
  std::vector<std::string> maps, controls;
  std::vector<int> low, high;
  std::vector<std::vector<int>> table;
  std::vector<Field> fields;
  ImageSize view, world;
  int players, horizon, bytes = 0, alignment = 1;
  bool numbered;

  Level(std::string path, int count, std::vector<Settings> settings,
        std::vector<std::string> layouts, const Actions& actions,
        const Observations& individual)
      : root(std::move(path)),
        variants(std::move(settings)),
        maps(std::move(layouts)),
        players(count) {
    Engine engine(root, variants.at(0), maps.empty() ? "" : maps.front(), 1);
    auto* ctx = engine.ctx.get();
    const auto& api = engine.api;
    numbered = engine.observations.count("1.RGB") != 0;
    const char* limit = nullptr;
    engine.Check(api.read_property(ctx,
                                   actions.empty()
                                       ? "settings.episodeLengthFrames"
                                       : "settings.maxEpisodeLengthFrames",
                                   &limit));
    horizon = std::stoi(limit);
    auto size = [&](const char* name) {
      auto spec = engine.Describe(name);
      if (spec.dims != 3 || spec.shape[2] != 3 ||
          spec.type != EnvCApi_ObservationBytes) {
        throw std::invalid_argument("Expected an RGB image from Lab2D");
      }
      return ImageSize{spec.shape[1], spec.shape[0]};
    };
    world = size("WORLD.RGB");
    view = numbered ? size("1.RGB") : world;
    for (int i = 0; i < api.action_discrete_count(ctx); ++i) {
      std::string name = api.action_discrete_name(ctx, i);
      if (!numbered || name.rfind("1.", 0) == 0) {
        controls.push_back(numbered ? name.substr(2) : name);
        api.action_discrete_bounds(ctx, i, &low.emplace_back(),
                                   &high.emplace_back());
      }
    }
    if (controls.empty() || players * static_cast<int>(controls.size()) !=
                                api.action_discrete_count(ctx)) {
      throw std::invalid_argument("Invalid Lab2D player count");
    }
    for (const auto& action : actions) {
      auto& row = table.emplace_back();
      for (const auto& control : controls) {
        row.push_back(action.at(control));
      }
    }
    if (table.empty()) {
      // The C API declares TEXT variable-length. These tile maps have a
      // fixed number of rows, each ending in a newline.
      engine.Check(api.start(ctx, 0, 1));
      for (const auto& [name, id] : engine.observations) {
        if (name == "WORLD.RGB" || name == "1.RGB" || name == "1.REWARD") {
          continue;
        }
        if (name.rfind("1.", 0) == 0 || name.rfind("WORLD.", 0) == 0 ||
            name.rfind("GLOBAL.", 0) == 0) {
          AddField(name, engine.Observe(id).spec);
        }
      }
    } else {
      for (const auto& [name, permitted] : individual) {
        if (name != "RGB") {
          AddField("1." + name, engine.Describe("1." + name), permitted);
        }
      }
      alignment = sizeof(double);
    }
    bytes = Align(bytes, alignment);
    if (!table.empty()) {
      bytes += sizeof(double);  // COLLECTIVE_REWARD
    }
  }

  // Match numpy.dtype(..., align=True), including the stride between seats.
  static int Align(int offset, int unit) {
    return (offset + unit - 1) / unit * unit;
  }

  void AddField(const std::string& name, const EnvCApi_ObservationSpec& spec,
                bool permitted = true) {
    constexpr std::array types{"f8", "u1", "u1", "i4", "i8"};
    std::string dtype = types[spec.type];
    int size = dtype[1] - '0';
    alignment = std::max(alignment, size);
    int offset = Align(bytes, size);
    std::vector<int> shape;
    for (int i = 0; i < spec.dims; ++i) {
      shape.push_back(spec.shape[i]);
      size *= spec.shape[i];
    }
    bytes = offset + size;
    fields.push_back(
        {name, dtype, std::move(shape), offset, size, spec.type, permitted});
  }
};

struct EnvFns {
  static auto DefaultConfig() {
    return MakeDict("task"_.Bind(std::string()), "num_players"_.Bind(1),
                    "level"_.Bind(std::shared_ptr<Level>()),
                    "roles"_.Bind(std::vector<std::string>()),
                    "bots"_.Bind(Bots()));
  }

  template <typename Config>
  static auto StateSpec(const Config& c) {
    if (!c["level"_]) {
      throw std::invalid_argument("Expected a Lab2D level");
    }
    const auto& l = *c["level"_];
    return MakeDict(TerminationSpec(c),
                    "info:players.id"_.Bind(Spec<int>({-1})),
                    "info:players.bot_id"_.Bind(Spec<int>({-1})),
#ifdef ENVPOOL_TEST
                    "info:seeds"_.Bind(Spec<std::uint32_t>({2})),
                    "info:variant"_.Bind(Spec<int>({2})),
#endif
                    "obs:RGB"_.Bind(Spec<std::uint8_t>(
                        {-1, l.view.height, l.view.width, 3}, {0, 255})),
                    "features"_.Bind(Spec<std::uint8_t>({-1, l.bytes})));
  }

  template <typename Config>
  static auto ActionSpec(const Config& c) {
    const auto& l = *c["level"_];
    Spec<int> action({-1}, {l.low.front(), l.high.front()});
    if (!l.table.empty()) {
      action.bounds = {0, static_cast<int>(l.table.size()) - 1};
    } else if (l.controls.size() > 1) {
      action = Spec<int>({-1, static_cast<int>(l.controls.size())},
                         std::make_tuple(l.low, l.high));
    }
    return MakeDict("players.action"_.Bind(action));
  }
};

class LabSpec : public EnvSpec<EnvFns> {
 public:
  explicit LabSpec(const ConfigValues& conf)
      : EnvSpec<EnvFns>(conf, Config(conf)["num_players"_]) {}
};

class LabEnv : public Env<LabSpec>, public RenderableEnv {
 public:
  LabEnv(const Spec& spec, int id)
      : Env(spec, id),
        level_(*spec.config["level"_]),
        init_seed_(std::uniform_int_distribution<std::uint32_t>(1)(gen_)),
        variant_(Choose(level_.variants.size())),
        map_(Choose(level_.maps.size())),
        seats_(level_.players) {
    Build();
  }

  bool IsDone() override { return done_; }

  bool IsValidAction(const std::vector<Array>& batch, int,
                     const std::vector<int>& rows) const override {
    if (done_) {
      return true;
    }
    const auto* action = static_cast<const int*>(batch.back().Data());
    for (int row : rows) {
      if (level_.table.empty()) {
        for (std::size_t i = 0; i < level_.controls.size(); ++i) {
          int value = action[row * level_.controls.size() + i];
          if (value < level_.low[i] || value > level_.high[i]) {
            return false;
          }
        }
      } else if (static_cast<std::size_t>(action[row]) >= level_.table.size()) {
        return false;
      }
    }
    return true;
  }

  void Reset() override {
    // Melting Pot's ResetWrapper rebuilds the simulation with a new init
    // seed. start() alone misses map choices made during Lua initialization.
    if (episode_ > 0 && !level_.table.empty()) {
      ++init_seed_;
      Build();
    }
    start_seed_ = static_cast<int>(gen_() >> 1);
    engine_->Check(engine_->api.start(
        engine_->ctx.get(), level_.table.empty() ? episode_ : 0, start_seed_));
    ++episode_;
    const auto& bots = spec_.config["bots"_];
    for (std::size_t p = 0; p < bots.size(); ++p) {
      seats_[p].bot = bots[p].empty() ? -1 : Choose(bots[p].size());
    }
    Write(0, false);
  }

  void Step(const Action& action) override {
    const auto* input =
        static_cast<const int*>(action["players.action"_].Data());
    for (int p = 0; p < level_.players; ++p) {
      const int* values = level_.table.empty()
                              ? input + p * level_.controls.size()
                              : level_.table[input[p]].data();
      const auto& indices = seats_[p].actions;
      for (std::size_t i = 0; i < indices.size(); ++i) {
        commands_[indices[i]] = values[i];
      }
    }
    auto* ctx = engine_->ctx.get();
    engine_->api.act_discrete(ctx, commands_.data());
    double reward = 0;
    auto status = engine_->api.advance(ctx, 1, &reward);
    if (status == EnvCApi_EnvironmentStatus_Error) {
      throw std::runtime_error(engine_->api.error_message(ctx));
    }
    Write(reward, status == EnvCApi_EnvironmentStatus_Terminated,
          status == EnvCApi_EnvironmentStatus_Interrupted);
  }

  std::pair<int, int> RenderSize(int width, int height) const override {
    return {width > 0 ? width : level_.world.width,
            height > 0 ? height : level_.world.height};
  }

  void Render(int width, int height, int, unsigned char* rgb) override {
    if (CurrentStep() < 0) {
      throw std::runtime_error("reset before rendering");
    }
    const auto* data = level_.world.Data(engine_->Observe(world_));
    auto [w, h] = RenderSize(width, height);
    ResizeNearest(data, level_.world.width, level_.world.height, rgb, w, h);
  }

 private:
  struct Seat {
    int rgb, reward, bot = -1;
    std::vector<int> actions, fields;
  };

  const Level& level_;
  std::uint32_t init_seed_;
  int variant_, map_, world_, start_seed_, episode_ = 0;
  bool done_ = true;
  std::unique_ptr<Engine> engine_;
  std::vector<Seat> seats_;
  std::vector<int> commands_;

  int Choose(std::size_t count) {
    if (count <= 1) {
      return 0;
    }
    return std::uniform_int_distribution<int>(
        0, static_cast<int>(count) - 1)(gen_);
  }

  void Build() {
    engine_ = std::make_unique<Engine>(
        level_.root, level_.variants[variant_],
        level_.maps.empty() ? "" : level_.maps[map_], init_seed_);
    auto* ctx = engine_->ctx.get();
    std::map<std::string, int> controls;
    for (int i = 0; i < engine_->api.action_discrete_count(ctx); ++i) {
      controls.emplace(engine_->api.action_discrete_name(ctx, i), i);
    }
    commands_.resize(controls.size());
    const auto& obs = engine_->observations;
    world_ = obs.at("WORLD.RGB");
    // Object creation can permute both channels and seats on every reset.
    for (int p = 0; p < level_.players; ++p) {
      auto& seat = seats_[p];
      std::string prefix = level_.numbered ? std::to_string(p + 1) + "." : "";
      seat.rgb = level_.numbered ? obs.at(prefix + "RGB") : world_;
      seat.reward = level_.numbered ? obs.at(prefix + "REWARD") : -1;
      seat.actions.clear();
      for (const auto& name : level_.controls) {
        seat.actions.push_back(controls.at(prefix + name));
      }
      seat.fields.clear();
      for (const auto& field : level_.fields) {
        seat.fields.push_back(obs.at(field.name.rfind("1.", 0) == 0
                                         ? prefix + field.name.substr(2)
                                         : field.name));
      }
    }
  }

  void Write(double reward, bool terminal, bool interrupted = false) {
    const bool timeout =
        interrupted || (CurrentStep() >= CurrentMaxEpisodeSteps() && !terminal);
    done_ = terminal || timeout;
    auto state = Allocate(level_.players);
    state["terminated"_] = terminal;
    state["trunc"_] = timeout;
    state["discount"_].Fill(terminal || CurrentStep() == 0 ? 0.0f : 1.0f);
#ifdef ENVPOOL_TEST
    state["info:seeds"_][0] = init_seed_;
    state["info:seeds"_][1] = static_cast<std::uint32_t>(start_seed_);
    state["info:variant"_][0] = variant_;
    state["info:variant"_][1] = map_;
#endif
    double total = 0;
    for (int p = 0; p < level_.players; ++p) {
      int index = seats_[p].reward;
      double r = index < 0 ? reward : *engine_->Observe(index).payload.doubles;
      total += r;
      state["reward"_][p] = static_cast<float>(r);
    }
    for (int p = 0; p < level_.players; ++p) {
      const auto& seat = seats_[p];
      state["info:players.id"_][p] = p;
      state["info:players.bot_id"_][p] = seat.bot;
      auto image = state["obs:RGB"_][p];
      std::memcpy(image.Data(), level_.view.Data(engine_->Observe(seat.rgb)),
                  image.size);
      auto* record = static_cast<std::uint8_t*>(state["features"_][p].Data());
      for (std::size_t i = 0; i < seat.fields.size(); ++i) {
        const auto& field = level_.fields[i];
        if (!field.permitted && !spec_.config["bots"_].empty() &&
            seat.bot < 0) {
          std::memset(record + field.offset, 0, field.bytes);
        } else {
          auto obs = engine_->Observe(seat.fields[i]);
          std::memcpy(record + field.offset, Payload(obs, field), field.bytes);
        }
      }
      if (!level_.table.empty()) {
        std::memcpy(record + level_.bytes - sizeof(total), &total,
                    sizeof(total));
      }
    }
  }
};

}  // namespace lab2d

using Lab2DEnvSpec = PyEnvSpec<lab2d::LabSpec>;
using Lab2DEnvPool = PyEnvPool<AsyncEnvPool<lab2d::LabEnv>>;

PYBIND11_MODULE(lab2d_envpool, m) {
  using lab2d::Level;
  py::class_<Level, std::shared_ptr<Level>>(m, "Level")
      .def(py::init<std::string, int, std::vector<lab2d::Settings>,
                    std::vector<std::string>, const lab2d::Actions&,
                    const lab2d::Observations&>())
      .def_readonly("controls", &Level::controls)
      .def_readonly("horizon", &Level::horizon)
      .def_property_readonly("fields", [](const Level& level) {
        py::list fields;
        for (const auto& field : level.fields) {
          fields.append(py::make_tuple(field.name, field.dtype, field.shape,
                                       field.permitted));
        }
        return fields;
      });
  REGISTER(m, Lab2DEnvSpec, Lab2DEnvPool)
}
