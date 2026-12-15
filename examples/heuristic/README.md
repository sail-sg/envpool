# Rule-based policies

Install a wheel built from this revision or a release that includes the
controllers. The original PyPI 1.3.0 wheel predates these modules. From the
repository root, run all five tasks or select one by ID.

```sh
python examples/heuristic
python examples/heuristic Humanoid-v5 --seed 12 --episodes 8
```

The [example](__main__.py) imports the same policies as the regular family
tests. To use one from Python, import it directly.

```python
from envpool.classic_control.heuristic import MountainCar

agent = MountainCar()
episodes = agent.evaluate(range(4))
```

`agent(obs, step)` returns one action per observation. All
five policies take only the public observation batch and the zero-based
step within the episode. They use NumPy and fixed parameters with no
model files, simulator calls or training dependencies.

- [**CartPole and MountainCar**](../../envpool/classic_control/heuristic.py)
  both use position and velocity. CartPole balances the pole while centering
  the cart. MountainCar reverses thrust before each turning point.
- [**LunarLander**](../../envpool/box2d/heuristic.py) steers toward the
  pad, slows the descent and uses side thrust to stop sliding near the center.
  Both modes share the control law. The discrete mode chooses one engine at a time.
- [**Humanoid**](../../envpool/mujoco/gym/heuristic.py) alternates the
  supporting leg, moves the swing foot to catch excess velocity and
  counteracts torso tilt. A gait clock sets joint angle targets, and
  proportional–derivative controllers convert them to torques. The default
  15 ms step and the ordering of the 17 motors matter.

[The evaluator](../../envpool/heuristic.py) starts one episode per seed,
removes finished slots before the next step and includes the final reward in
the total. It returns one `Episode` per seed in order, including failures.
Each policy class defines its task's outcomes and any extra measurements.
For example, `Humanoid` reports mean forward speed in
`episode.metrics["speed_m_s"]`. To compare another controller under the
same scoring rules, pass it to `agent.evaluate(seeds, policy)`.

## Regression tests

The regular [classic control](../../envpool/classic_control/classic_control_test.py),
[Box2D](../../envpool/box2d/box2d_align_test.py) and
[MuJoCo](../../envpool/mujoco/gym/mujoco_gym_align_test.py) tests score
one episode per seed and include the final reward. They check the following
outcomes and returns under default settings.

| Task | Scored seeds | Required outcome | Return |
|---|---|---|---|
| CartPole | 0–3 | Balanced for 500 steps in every episode | Exactly 500 |
| MountainCar | 0–63 | Summit in every episode | Exactly −steps, mean ≥ −100 |
| LunarLander, each mode | 0–63 | At least 62 on the pad | Mean ≥ 280 |
| Humanoid | 0–31 | At least 30 healthy finishes, mean speed ≥ 3.8 m/s | Mean ≥ 9,200 |

The [shared test](../../envpool/heuristic_test_utils.py) adds a second copy of
seed 0. Both copies must agree through the first step of the next episode,
even when one resets explicitly and the other automatically. Only one counts
toward the score. Gymnasium replays its actions to episode end. Each step
checks observations, reward, termination and truncation. A separate
`dm_env` pool replays the start of seed 1 with an eight-step time limit.

The reference starts from EnvPool's state or random inputs. LunarLander
replays the thrust dispersion at each step. Humanoid runs the two task
implementations with the same MuJoCo library. CartPole amplifies rounding
in its float32 observations, so every 50 steps the test compares the
transition before resynchronizing Gymnasium. EnvPool runs uninterrupted.
Separate tests cover seed variation, rendering, failure paths and controls
the policies rarely use.

## Evaluation

We tuned the MountainCar, LunarLander and Humanoid parameters offline with
CMA-ES and checked reliability on additional development seeds. We froze all
five controllers before testing on 2,048 fresh seeds with EnvPool 1.3.0,
NumPy 2.3.5 and Python 3.12 on Linux x86-64. To evaluate the installed
controllers on those seeds, run the following command.

```sh
python examples/heuristic --seed 20000000 --episodes 2048
```

| Task | Mean return ± SD | Outcome / 2,048 | Reference mean | Difference [95% interval] |
|---|---:|---|---:|---:|
| `CartPole-v1` | 500 ± 0 | 500 steps balanced (2,048) | Upper bound 500 | 0 |
| `MountainCar-v0` | -97.70 ± 7.28 | Summit (2,048) | [PPO](https://huggingface.co/agercas/ppo-MountainCar-v0/tree/47c9a6729130fe728518362bbdd417d73cdccffa) -97.83 | +0.13 [+0.12, +0.15] |
| `LunarLander-v3` | 292.76 ± 27.60 | On pad (2,040) | [PPO][lander-ppo] 293.21 | -0.45 [-1.54, +0.55] |
| `LunarLanderContinuous-v3` | 294.46 ± 20.31 | On pad (2,047) | [Mapped PPO][lander-ppo] 293.21 | +1.25 [+0.53, +2.05] |
| `Humanoid-v5` | 9,675.96 ± 649.80 | 1,000 healthy steps (2,027) | [TQC](https://huggingface.co/farama-minari/Humanoid-v5-TQC-expert/tree/e5a86ffdb70e6f4750f39c0464ac026a8437001a) 10,400.08 | -724.11 [-790.45, -653.85] |

Each return is the undiscounted episode sum under the default task settings.
The reference column uses the CartPole ceiling or a public checkpoint
replayed with deterministic actions on the same seeds. The last column is
the mean of per-seed differences (heuristic minus reference). Its 95% interval
uses 10,000 bootstrap resamples of those pairs. Results can vary by platform.

- MountainCar's reward is −1 per step. Its best return on these starts was
  −83 and its worst was −104. On seed 20000011, the car starts at
  `x ≈ −0.403`, pushes left for 33 steps, then right for 50 to reach the goal.
  [DQN](https://huggingface.co/sb3/dqn-MountainCar-v0/tree/fef256e4b7d9baea57241ddc2a048a970e4c3f21) averaged −101.46 on the same starts.
- A landing counts if the body comes to rest with terminal reward +100
  and its center is inside the pad (`abs(x) <= 0.2`). The discrete rule had
  seven crashes or exits and one off-pad landing. The continuous rule had
  one crash or exit.
- The discrete PPO's actions 0–3 map to `(0, 0)`, `(0, -1)`, `(1, 0)` and
  `(0, 1)` in the continuous task. A [continuous SAC checkpoint](https://huggingface.co/kuds/lunar-lander-sac/blob/7e34f0dd25c3a677c19b29206392c7c30f5f9398/best_model.zip)
  averaged 283.29. [Gymnasium's controller](https://github.com/Farama-Foundation/Gymnasium/blob/v1.2.3/gymnasium/envs/box2d/lunar_lander.py#L794-L845)
  averaged 237.65 (discrete) and 282.97 (continuous).
- Humanoid's mean forward speed was 4.05 m/s versus 4.95 m/s for TQC.
  TQC finished 1,974 episodes. We average the forward velocity of the center
  of mass (`info["x_velocity"]`) within each episode, then across episodes,
  including early falls.

For the checkpoint comparisons, we used the policy weights with
Stable-Baselines3 and SB3 Contrib 2.7.0 and called
`policy.predict(obs, deterministic=True)[0]`.

[lander-ppo]: https://huggingface.co/AllIllusion/LunarLander-v3/tree/cce7f6cd47aeb794d3c3b49232b4ec025deb16dd/LunarLander-v3_PPO_ne256_ns4096_b64_e4_cpu_TotalStep20000K
