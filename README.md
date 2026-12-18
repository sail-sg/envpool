<div align="center">
  <a href="http://envpool.readthedocs.io"><img width="666px" height="auto" src="https://envpool.readthedocs.io/en/latest/_static/envpool-logo.png"></a>
</div>

---

[![PyPI](https://img.shields.io/pypi/v/envpool)](https://pypi.org/project/envpool/) [![Downloads](https://static.pepy.tech/personalized-badge/envpool?period=total&units=international_system&left_color=grey&right_color=orange&left_text=PyPI%20Download)](https://pepy.tech/project/envpool) [![arXiv](https://img.shields.io/badge/arXiv-2206.10558-b31b1b.svg)](https://arxiv.org/abs/2206.10558) [![Read the Docs](https://img.shields.io/readthedocs/envpool)](https://envpool.readthedocs.io/) [![Unittest](https://github.com/sail-sg/envpool/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/sail-sg/envpool/actions/workflows/test.yml) [![Coverage](https://sail-sg.github.io/envpool/coverage-badge.svg)](https://sail-sg.github.io/envpool/) [![GitHub issues](https://img.shields.io/github/issues/sail-sg/envpool)](https://github.com/sail-sg/envpool/issues) [![GitHub stars](https://img.shields.io/github/stars/sail-sg/envpool)](https://github.com/sail-sg/envpool/stargazers) [![GitHub forks](https://img.shields.io/github/forks/sail-sg/envpool)](https://github.com/sail-sg/envpool/network) [![GitHub license](https://img.shields.io/github/license/sail-sg/envpool)](https://github.com/sail-sg/envpool/blob/main/LICENSE)

**EnvPool** is a C++-based batched environment pool with pybind11 and thread pool. It has high performance (\~1M raw FPS with Atari games, \~3M raw FPS with MuJoCo simulator on DGX-A100) and compatible APIs (supports Gymnasium and dm\_env, both sync and async, both single and multi player environment). Currently it supports:

- [x] [Atari games](https://envpool.readthedocs.io/en/latest/env/atari.html)
- [x] [MuJoCo (Gymnasium)](https://envpool.readthedocs.io/en/latest/env/mujoco_gym.html)
- [x] [Classic control RL envs](https://envpool.readthedocs.io/en/latest/env/classic_control.html): CartPole, MountainCar, Pendulum, Acrobot
- [x] [Toy text RL envs](https://envpool.readthedocs.io/en/latest/env/toy_text.html): Catch, FrozenLake, Taxi, NChain, CliffWalking, Blackjack
- [x] [ViZDoom single player](https://envpool.readthedocs.io/en/latest/env/vizdoom.html)
- [x] [DeepMind Control Suite](https://envpool.readthedocs.io/en/latest/env/dm_control.html)
- [x] [DeepMind Control Locomotion and Soccer](https://envpool.readthedocs.io/en/latest/env/dm_control_locomotion.html)
- [x] [Box2D](https://envpool.readthedocs.io/en/latest/env/box2d.html)
- [x] [Procgen](https://envpool.readthedocs.io/en/latest/env/procgen.html)
- [x] [Minigrid](https://envpool.readthedocs.io/en/latest/env/minigrid.html)
- [x] [Gymnasium-Robotics](https://envpool.readthedocs.io/en/latest/env/gymnasium_robotics.html)
- [x] [Highway](https://envpool.readthedocs.io/en/latest/env/highway.html)
- [x] [Google Research Football](https://envpool.readthedocs.io/en/latest/env/gfootball.html)
- [x] [MetaWorld](https://envpool.readthedocs.io/en/latest/env/metaworld.html)
- [x] [MyoSuite](https://envpool.readthedocs.io/en/latest/env/myosuite.html)
- [x] [PGX](https://envpool.readthedocs.io/en/latest/env/pgx.html)
- [x] [Jumanji](https://envpool.readthedocs.io/en/latest/env/jumanji.html)
- [x] [MuJoCo Playground](https://envpool.readthedocs.io/en/latest/env/mujoco_playground.html)
- [x] [MarlGrid](https://envpool.readthedocs.io/en/latest/env/marlgrid.html)
- [x] [Craftax and Craftax Classic](https://envpool.readthedocs.io/en/latest/env/craftax.html)
- [x] [MJLab](https://envpool.readthedocs.io/en/latest/env/mjlab.html)
- [x] [MPE2](https://envpool.readthedocs.io/en/latest/env/mpe2.html): all 12 particle-world scenarios
- [x] [XLand-MiniGrid](https://envpool.readthedocs.io/en/latest/env/xminigrid.html)
- [x] [Gymnax](https://envpool.readthedocs.io/en/latest/env/gymnax.html)
- [x] [Safety-Gymnasium](https://envpool.readthedocs.io/en/latest/env/safety_gymnasium.html)
- [x] [MO-Gymnasium](https://envpool.readthedocs.io/en/latest/env/mo_gymnasium.html)
- [x] [Crafter](https://envpool.readthedocs.io/en/latest/env/crafter.html)
- [x] [PettingZoo](https://envpool.readthedocs.io/en/latest/env/pettingzoo.html)
- [x] [DeepMind Lab2D](https://envpool.readthedocs.io/en/latest/env/lab2d.html)
- [x] [Melting Pot](https://envpool.readthedocs.io/en/latest/env/meltingpot.html)
- [x] [JaxMARL](https://envpool.readthedocs.io/en/latest/env/jaxmarl.html)
- [x] [WujiHand](https://envpool.readthedocs.io/en/latest/env/wujihand.html)

Here are EnvPool's several highlights:

- **All-platform support: Linux, macOS, and Windows** wheels for Python 3.12-3.15;
- **Built-in rendering** with batched `rgb_array` output and `human` display mode;
- Compatible with [`gymnasium`](https://github.com/Farama-Foundation/Gymnasium) APIs and DeepMind `dm_env` APIs;
- Manage a pool of envs, interact with the envs in batched APIs by default;
- Support both synchronous execution and asynchronous execution;
- Support both single player and multi-player environment;
- Easy C++ developer API to add new envs: [Customized C++ environment integration](https://envpool.readthedocs.io/en/latest/content/new_env.html);
- Free **\~2x** speedup with only single environment;
- **1 Million** Atari frames / **3 Million** MuJoCo steps per second simulation with 256 CPU cores, **~20x** throughput of Python subprocess-based vector env;
- **~3x** throughput of Python subprocess-based vector env on low resource setup like 12 CPU cores;
- Comparing with existing GPU-based solution ([Brax](https://github.com/google/brax) / [Isaac-gym](https://developer.nvidia.com/isaac-gym)), EnvPool is a **general** solution for various kinds of speeding-up RL environment parallelization;
- XLA support with JAX jit function: [XLA Interface](https://envpool.readthedocs.io/en/latest/content/xla_interface.html);
- Compatible with some existing RL libraries, e.g., [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), [Tianshou](https://github.com/thu-ml/tianshou), [ACME](https://github.com/deepmind/acme), [CleanRL](https://github.com/vwxyzjn/cleanrl), or [rl\_games](https://github.com/Denys88/rl_games).
  - Stable-Baselines3 [`Pendulum-v1` example](https://github.com/sail-sg/envpool/blob/main/examples/sb3_examples/ppo.py);
  - Tianshou [`CartPole` example](https://github.com/sail-sg/envpool/blob/main/examples/tianshou_examples/cartpole_ppo.py), [`Pendulum-v1` example](https://github.com/sail-sg/envpool/blob/main/examples/tianshou_examples/pendulum_ppo.py), [Atari example](https://github.com/thu-ml/tianshou/tree/master/examples/atari#envpool), [MuJoCo example](https://github.com/thu-ml/tianshou/tree/master/examples/mujoco#envpool), and [integration guideline](https://tianshou.readthedocs.io/en/master/tutorials/cheatsheet.html#envpool-integration);
  - ACME [`HalfCheetah` example](https://github.com/sail-sg/envpool/blob/main/examples/acme_examples/ppo_continuous.py);
  - CleanRL [`Pong-v5` example](https://github.com/sail-sg/envpool/blob/main/examples/cleanrl_examples/ppo_atari_envpool.py) ([Solving Pong in 5 mins](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/#solving-pong-in-5-minutes-with-ppo--envpool) ([tracked experiment](https://wandb.ai/costa-huang/cleanRL/runs/opk2dmta)));
  - rl\_games [Atari example](https://github.com/Denys88/rl_games/blob/master/docs/ATARI_ENVPOOL.md) ([2 mins Pong](https://github.com/sail-sg/envpool/blob/main/demo/envpool_demo_pong.ipynb) and [15 mins Breakout](https://github.com/sail-sg/envpool/blob/main/demo/envpool_demo_breakout.ipynb)) and [MuJoCo example](https://github.com/Denys88/rl_games/blob/master/docs/MUJOCO_ENVPOOL.md) (5 mins [Ant](https://github.com/sail-sg/envpool/blob/main/demo/envpool_demo_ant.ipynb) and [HalfCheetah](https://github.com/sail-sg/envpool/blob/main/demo/envpool_demo_halfcheetah.ipynb)).

Check out our [arXiv paper](https://arxiv.org/abs/2206.10558) for more details!

## Installation

### PyPI

EnvPool is currently hosted on [PyPI](https://pypi.org/project/envpool/). It supports Python 3.12-3.15 on Linux, macOS, and Windows.

You can simply install EnvPool with the following command:

```bash
$ pip install envpool
```

After installation, open a Python console and type

```python
import envpool
print(envpool.__version__)
```

If no error occurs, you have successfully installed EnvPool.

Platform notes:

- Linux MuJoCo wheels use the system EGL/OpenGL runtime. For Mesa on Ubuntu,
  install `libegl1 libopengl0 libgl1-mesa-dri`.
- Windows source/release CI validates MuJoCo rendering with Mesa software
  OpenGL. To reproduce that setup locally, point `ENVPOOL_DLL_DIR` at a Mesa
  DLL directory and set `GALLIUM_DRIVER=llvmpipe` plus
  `MESA_GL_VERSION_OVERRIDE=4.5COMPAT`.
- Linux and Windows wheels bundle the Qt 6 runtime for Procgen. On macOS,
  Procgen needs Homebrew Qt 6. Run `brew install qtbase` or `brew upgrade qtbase`.

### From Source

See [Build From Source](https://envpool.readthedocs.io/en/latest/content/build.html) for platform-specific dependencies and build instructions.

## Documentation

The tutorials and API documentation are hosted on [envpool.readthedocs.io](https://envpool.readthedocs.io).

The [examples](https://github.com/sail-sg/envpool/tree/main/examples) include
[tested rule-based controllers](https://github.com/sail-sg/envpool/tree/main/examples/heuristic)
for Classic Control, Toy Text, Box2D and all eleven Gymnasium MuJoCo v5 tasks.
The benchmark scripts are in [benchmark/](https://github.com/sail-sg/envpool/tree/main/benchmark).

## Benchmark Results

The historical benchmark tables below were produced with ALE Atari environment
`PongNoFrameskip-v4` (with environment wrappers from [OpenAI
Baselines](https://github.com/openai/baselines/blob/master/baselines/common/atari_wrappers.py))
and MuJoCo environment `Ant-v3` on different hardware setups, including a
TPUv3-8 virtual machine (VM) of 96 CPU cores and 2 NUMA nodes, and an NVIDIA
DGX-A100 of 256 CPU cores with 8 NUMA nodes. The current scripts under
[`benchmark/`](https://github.com/sail-sg/envpool/tree/main/benchmark) use
Gymnasium's `ALE/Pong-v5` and `Ant-v5`. Baselines include 1) naive Python
for-loop; 2) the most popular RL environment parallelization execution by
Python subprocess, e.g.,
[gym.vector_env](https://github.com/openai/gym/blob/master/gym/vector/vector_env.py);
3) to our knowledge, the fastest RL environment executor [Sample
Factory](https://github.com/alex-petrenko/sample-factory) before EnvPool.

We report EnvPool performance with sync mode, async mode, and NUMA + async mode, compared with the baselines on different number of workers (i.e., number of CPU cores). As we can see from the results, EnvPool achieves significant improvements over the baselines on all settings. On the high-end setup, EnvPool achieves 1 Million frames per second with Atari and 3 Million frames per second with MuJoCo on 256 CPU cores, which is 14.9x / 19.6x of the `gym.vector_env` baseline. On a typical PC setup with 12 CPU cores, EnvPool's throughput is 3.1x / 2.9x of `gym.vector_env`.

|  Atari Highest FPS   | Laptop (12) | Workstation (32) | TPU-VM (96) | DGX-A100 (256) |
| :------------------: | :---------: | :--------------: | :---------: | :------------: |
|       For-loop       |    4,893    |      7,914       |    3,993    |     4,640      |
|      Subprocess      |   15,863    |      47,699      |   46,910    |     71,943     |
|    Sample-Factory    |   28,216    |     138,847      |   222,327   |    707,494     |
|    EnvPool (sync)    |   37,396    |     133,824      |   170,380   |    427,851     |
|   EnvPool (async)    | **49,439**  |   **200,428**    |   359,559   |    891,286     |
| EnvPool (numa+async) |      /      |        /         | **373,169** | **1,069,922**  |

|  MuJoCo Highest FPS  | Laptop (12) | Workstation (32) | TPU-VM (96) | DGX-A100 (256) |
| :------------------: | :---------: | :--------------: | :---------: | :------------: |
|       For-loop       |   12,861    |      20,298      |   10,474    |     11,569     |
|      Subprocess      |   36,586    |     105,432      |   87,403    |    163,656     |
|    Sample-Factory    |   62,510    |     309,264      |   461,515   |   1,573,262    |
|    EnvPool (sync)    |   66,622    |     380,950      |   296,681   |    949,787     |
|   EnvPool (async)    | **105,126** |   **582,446**    |   887,540   |   2,363,864    |
| EnvPool (numa+async) |      /      |        /         | **896,830** | **3,134,287**  |

![](https://envpool.readthedocs.io/en/latest/_images/throughput.png)


Please refer to the [benchmark](https://envpool.readthedocs.io/en/latest/content/benchmark.html) page for more details.

## API Usage

The following content shows both synchronous and asynchronous API usage of EnvPool. You can also run the full script at [examples/env_step.py](https://github.com/sail-sg/envpool/blob/main/examples/env_step.py)

### Synchronous API

```python
import envpool
import numpy as np

# make Gymnasium env
env = envpool.make("Pong-v5", env_type="gymnasium", num_envs=100)
# or use envpool.make_gymnasium(...)
obs = env.reset()  # should be (100, 4, 84, 84)
act = np.zeros(100, dtype=int)
obs, rew, term, trunc, info = env.step(act)
```

Under the synchronous mode, `envpool` closely resembles Gymnasium and `dm_env`. It has the `reset` and `step` functions with the same meaning. However, there is one exception in `envpool`: batch interaction is the default. Therefore, during the creation of the envpool, there is a `num_envs` argument that denotes how many envs you like to run in parallel.

```python
env = envpool.make("Pong-v5", env_type="gymnasium", num_envs=100)
```

The first dimension of `action` passed to the step function should equal `num_envs`.

```python
act = np.zeros(100, dtype=int)
```

You don't need to manually reset one environment when any of `done` is true; instead, all envs in `envpool` have enabled auto-reset by default.

### Asynchronous API

```python
import envpool
import numpy as np

# make asynchronous
num_envs = 64
batch_size = 16
env = envpool.make(
    "Pong-v5", env_type="gymnasium", num_envs=num_envs, batch_size=batch_size
)
action_num = env.action_space.n
env.async_reset()  # send the initial reset signal to all envs
while True:
    obs, rew, term, trunc, info = env.recv()
    env_id = info["env_id"]
    action = np.random.randint(action_num, size=batch_size)
    env.send(action, env_id)
```

In the asynchronous mode, the `step` function is split into two parts: the `send`/`recv` functions. `send` takes two arguments, a batch of action, and the corresponding `env_id` that each action should be sent to. Unlike `step`, `send` does not wait for the envs to execute and return the next state, it returns immediately after the actions are fed to the envs. (The reason why it is called async mode).

```python
env.send(action, env_id)
```
To get the "next states", we need to call the `recv` function. However, `recv` does not guarantee that you will get back the "next states" of the envs you just called `send` on. Instead, whatever envs finishes execution gets `recv`ed first.

```python
state = env.recv()
```

Besides `num_envs`, there is one more argument `batch_size`. While `num_envs` defines how many envs in total are managed by the `envpool`, `batch_size` specifies the number of envs involved each time we interact with `envpool`. e.g. There are 64 envs executing in the `envpool`, `send` and `recv` each time interacts with a batch of 16 envs.

```python
envpool.make("Pong-v5", env_type="gymnasium", num_envs=64, batch_size=16)
```

There are other configurable arguments with `envpool.make`; please check out [EnvPool Python interface introduction](https://envpool.readthedocs.io/en/latest/content/python_interface.html).

### Rendering

EnvPool exposes rendering through the Python wrapper. Create the env with
`render_mode="rgb_array"` to get batched RGB output, or
`render_mode="human"` to display a single env through OpenCV.

```python
import envpool

env = envpool.make(
    "Ant-v5",
    env_type="gymnasium",
    num_envs=4,
    render_mode="rgb_array",
    render_width=480,
    render_height=480,
)
env.reset()
frames = env.render(env_ids=[0, 2])
assert frames.shape == (2, 480, 480, 3)
```

`render()` is batch-first, so even a single render keeps the batch dimension:
`env.render().shape == (1, H, W, 3)`. If `env_ids` is omitted, EnvPool renders
`render_env_id` (default `0`). `camera_id` can be overridden per call, while
the output size is fixed at env creation time via `render_width` and
`render_height`.

The repo test suite also exercises rendering. `make bazel-test` runs repeated
render checks for every render-capable env family, and `make release-test`
includes a wheel smoke that calls `render()` after `reset()`. On Windows, the
MuJoCo render tests use the same `ENVPOOL_DLL_DIR` Mesa preload hook described
above when you want software OpenGL instead of the system driver.

```python
viewer = envpool.make(
    "WalkerWalk-v1",
    env_type="gymnasium",
    num_envs=1,
    render_mode="human",
    render_env_id=0,
)
viewer.reset()
viewer.render()
```

`render_mode="human"` returns `None` and currently supports a single env id per
call. It also requires `opencv-python` to be installed.

### Pixel Observations

For MuJoCo tasks, pixel observations can also be exposed directly through the
regular observation API by passing `from_pixels=True`. This path is produced
natively in C++, without routing through Python-side `render()`.

```python
pixels = envpool.make(
    "WalkerWalk-v1",
    env_type="gymnasium",
    num_envs=2,
    from_pixels=True,
    frame_stack=3,
    render_width=84,
    render_height=84,
)
obs, info = pixels.reset()
assert obs.shape == (2, 9, 84, 84)
```

Pixel observations use channel-first layout. With `frame_stack=1`, each
environment returns `(3, H, W)`; with `frame_stack=3`, EnvPool stacks frames on
the channel dimension and returns `(9, H, W)`. This matches the usual PyTorch
`BCHW` convention directly. If `render_width` / `render_height` are omitted,
EnvPool defaults them to `84`.

## Contributing

EnvPool is still under development. More environments will be added, and we always welcome contributions to help EnvPool better. If you would like to contribute, please check out our [contribution guideline](https://envpool.readthedocs.io/en/latest/content/contributing.html).

## License

EnvPool is under Apache2 license.

Other third-party source-code and data are under their corresponding licenses.

We do not include their source code and data in this repo.

## Citing EnvPool

If you find EnvPool useful, please cite it in your publications.

```latex
@inproceedings{weng2022envpool,
 author = {Weng, Jiayi and Lin, Min and Huang, Shengyi and Liu, Bo and Makoviichuk, Denys and Makoviychuk, Viktor and Liu, Zichen and Song, Yufan and Luo, Ting and Jiang, Yukun and Xu, Zhongwen and Yan, Shuicheng},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {S. Koyejo and S. Mohamed and A. Agarwal and D. Belgrave and K. Cho and A. Oh},
 pages = {22409--22421},
 publisher = {Curran Associates, Inc.},
 title = {Env{P}ool: A Highly Parallel Reinforcement Learning Environment Execution Engine},
 url = {https://proceedings.neurips.cc/paper_files/paper/2022/file/8caaf08e49ddbad6694fae067442ee21-Paper-Datasets_and_Benchmarks.pdf},
 volume = {35},
 year = {2022}
}
```

## Disclaimer

This is not an official Sea Limited or Garena Online Private Limited product.
