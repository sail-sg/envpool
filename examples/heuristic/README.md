# Rule-based policies

From the repository root, run all policies or select one by task ID. Use a
wheel built from this revision or a newer release. The original PyPI 1.3.0
wheel predates these policies.

```sh
python examples/heuristic --list
python examples/heuristic Pong-v5 --raw --continuous --episodes 1
python examples/heuristic BipedalWalkerHardcore-v3 --seed 12 --episodes 8
python examples/heuristic HumanoidStandup-v5 --seed 0 --episodes 8
```

The [example](__main__.py) and the regular family tests import the same
classes. To use one directly, pass a batch of observations and the zero-based
episode step.

```python
from contextlib import closing

import envpool
from envpool.toy_text.heuristic import Taxi

agent = Taxi()
with closing(envpool.make_gymnasium(agent.task, num_envs=4)) as pool:
    obs, _ = pool.reset()
    actions = agent(obs, 0)
    obs, reward, terminated, truncated, _ = pool.step(actions)

episodes = agent.evaluate(range(4))
```

[The evaluator](../../envpool/heuristic.py) retires finished slots and
returns one `Episode` per seed in the input order, including failures and
the final reward. Controllers receive no `info`, seeds, slot IDs or
environment handles. Taxi decodes the observation and follows the fixed
roads on the default map. To compare another controller accepting the same
inputs, use `agent.evaluate(seeds, policy)`.

## Controllers

All use NumPy and fixed rules with no model files or training dependencies.
They target the default settings of the latest registered version of each
task. Distinct scenarios and action modes have their own solutions.

- [Atari](../../envpool/atari/heuristic.py) tracks sprites from pixels.
  Pong predicts wall bounces. Breakout also picks a rebound angle to
  reach the remaining bricks. Both account for the lag between turning
  the paddle and seeing it move. Basic Math and Human Cannonball read
  seven-segment digits. Bowling watches the ball to time later throws.
  Montezuma's Revenge navigates by the player's feet, using the brim of
  his hat to time the two snake jumps.
  To try single RGB frames, add `--raw`.
  Use `--raw --list` to see which games support it.
- [Classic Control](../../envpool/classic_control/heuristic.py) balances
  CartPole, pumps the elbow to raise Acrobot and uses swing energy to
  brake Pendulum near upright. Discrete MountainCar reverses early for a
  short climb. Continuous MountainCar takes longer to save energy.
- [Toy Text](../../envpool/toy_text/heuristic.py) uses shortest paths,
  hit-or-stand thresholds and finite-horizon decisions. FrozenLake
  works backward from the time limit on each default map.
- [Box2D](../../envpool/box2d/heuristic.py) adjusts hip and knee torques
  using joint angles, velocities, ground contacts and lidar. CarRacing
  sees only road pixels and the dashboard in the 96 × 96 RGB observation.
  Both LunarLander modes share steering and braking.
- [Gymnasium MuJoCo](../../envpool/mujoco/gym/heuristic.py) has one class
  for each of the eleven v5 tasks, such as `Walker2d()`.
  The arms use inverse kinematics, the pendulums use balance feedback and
  the locomotion controllers time their strokes and strides from joint
  motion or a gait clock. HumanoidStandup rocks onto its feet and uses
  Humanoid's hip torque correction to keep its balance.

## Regression tests

The [shared test](../../envpool/heuristic_test_utils.py) scores a batch
with seeds `[a, a, b, …]` and counts `a` once. Its two copies must
agree on actions and transitions through the first step after reset.
Seed `b` replays in `dm_env` with an eight-step time limit. The tests keep
per-ID reset checks and additional action sequences for failure paths and
controls that a successful policy rarely uses.

- [Atari](../../envpool/atari/heuristic_test.py) plays to game over and
  checks the final return, outcome and number of frames. With startup
  actions and sticky controls off, both paddle games have a single raw
  start to test. A [native test](../../envpool/atari/atari_env_test.cc)
  checks the RGB frames and each plane of the gray stack against one
  trajectory in ALE.
- [Classic Control](../../envpool/classic_control/classic_control_test.py)
  checks terminal heights, episode lengths, exact scores where applicable
  and the last 50 steps of balance in Pendulum-v1. Gymnasium replays seed 0.
  To bound drift from float32 observations, it resynchronizes CartPole every
  50 steps and Pendulum every 10, after checking the transition.
- [Toy Text](../../envpool/toy_text/toy_text_test.py) uses Gymnasium's
  transition tables to check individual stochastic moves and expected
  scores, and replays Blackjack with the same cards. Catch and NChain
  are checked against their game rules.
- [Box2D](../../envpool/box2d/box2d_align_test.py) checks full episodes,
  course completion, tile coverage and landings on the pad. Each Walker
  test counts finishes worth at least 300 points and also checks the mean
  across all episodes. Gymnasium builds the walkers on the native terrain
  and replays LunarLander's random draws. For CarRacing, it checks the
  bodies, wheel controls and tile count before resynchronizing the bodies
  and wheels every 20 steps. Tile visits, rewards and lap state remain
  independent.
- [MuJoCo](../../envpool/mujoco/gym/mujoco_gym_align_test.py) copies the
  initial positions and velocities to Gymnasium, then steps both to the end
  with the same MuJoCo library. It checks full returns, outcomes and forward
  speed. The speed check averages `info["x_velocity"]` within each episode,
  then across distinct seeds, including falls. Humanoid must still average
  3.8 m/s over 32 starts. Separate compatibility tests check where older
  versions differ, including rewards on falls and Ant's optional contact
  forces. Gymnasium 1.4 has no runnable v2/v3 oracle. For the three tasks
  with contact-force changes, the tests send the same actions to the
  historical EnvPool ID, EnvPool v4 and Gymnasium v4 through episode end.
  Per-ID reset and render checks still cover all 33 IDs.
- [Pusher-v4 is unavailable in Gymnasium on MuJoCo 3](https://github.com/Farama-Foundation/Gymnasium/issues/950).
  The v4 test gives Gymnasium v5 the `pusher.xml` shared by v2 and v4
  and evaluates its reward before the step. It checks the arm's approach
  on this engine. The v5 score test also checks that the puck reaches
  the goal.

## Evaluation

Each return is the undiscounted episode sum. Seed ranges are inclusive.
Scores and outcomes can vary by platform.

### Atari

#### Playing from raw frames

| Game | Controls | Default return | Raw return | Mean time to full score, default → raw (matched starts) |
|---|---|---:|---:|---:|
| Pong | Discrete | +21 | +21 | 178.8 → 152.3 s |
| Pong | Continuous | +21 | +21 | 161.9 → 152.3 s |
| Breakout | Discrete | 864 | 864 | 382.6 → 324.7 s |
| Breakout | Continuous | 864 | 864 | 292.3 → 320.8 s |

The policies reach both score ceilings.
[Pong](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.12.1/src/ale/games/supported/Pong.cpp#L28-L38)
wins 21–0. In Breakout,
[clearing both walls](https://atariage.com/manual_html_page.php?SoftwareLabelID=52)
gives 864 points. The policy serves any remaining balls to finish the game.

The default controller sees four stacked gray images and acts every
fourth frame. The raw controller sees the current RGB screen every frame,
starting before the first serve. Both have 108,000 game frames, whole-game
episodes, unclipped rewards and no sticky actions.

To compare times from the same position, we also gave the raw controller
the default startup actions. In ALE 0.12.1 we tested every possible
opening (0–29 no-ops followed by FIRE) once per controller. The last
column measures game time from the end of that opening. Every run,
including the bare starts with no startup actions, earned the full score.

Use `Pong().evaluate(seeds)` to play a batch. Each episode has its own
paddle history, even when games finish on different steps. To write your
own loop, call `agent(obs, step)` with a fixed batch order from step zero,
or use `agent.start()` to get a player for a single unbatched stream.

#### Other default games

| Game | Return | Outcome across all 30 openings in each action mode |
|---|---:|---|
| Basic Math | 9 | Answers every problem it gets to play |
| Human Cannonball | 7 | Hits every shot it gets to aim |
| Bowling | 257 or 267 | Reaches the highest return for each opening roll |
| 3D Tic-Tac-Toe | +1 | Completes a line of four X's before the computer |

In Basic Math, reset presses FIRE and submits a blank answer to the first
of ten problems. Turning off `use_fire_reset` lets the same policy answer
all ten.

In Human Cannonball the policy reads the muzzle speed, aims a high arc
and adjusts the cannon one or ten degrees at a time. It wins 7–0 when
FIRE is the first input after reset. With any preceding no-ops, reset
fires the opening shot at 43 mph and 30°. It flies past the tank, and
the policy hits all seven remaining shots for 7–1.

Why aim for nine pins in the tenth frame of Bowling?
[ALE ends the game](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.12.1/src/ale/games/supported/Bowling.cpp)
before any bonus rolls. Ten strikes return 240. With nine strikes, then an
open frame of nine, both pending bonuses count and the return is 267.
The reset also releases the first ball. In 16 of the 30 openings a spare
is the best possible first frame, lowering the ceiling by ten.

In 3D Tic-Tac-Toe, the player looks for a square that threatens to
complete two lines at once. The test checks both the game's winner
and the return.
[ALE 0.12.1](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.12.1/src/ale/games/supported/TicTacToe3d.cpp#L38-L53)
reads a mark that blinks during the victory animation. It can report
a loss if that mark is blank when the game ends.

#### Raw screen or four-frame stack?

```sh
python examples/heuristic MontezumaRevenge-v5 --episodes 1
python examples/heuristic MontezumaRevenge-v5 --episodes 1 --raw
```

**Both cleared 23 pyramids without losing a life.** Starting both at
the same point, the raw controller collected an extra 11.3 jewels per
game on average. Each is worth a thousand points.

| Policy input | Startup | Mean return ± SD | Range |
|---|---|---:|---:|
| Four gray frames | Default | 297,057 ± 8,265 | 282,500–314,500 |
| One RGB frame | Same as default | 307,900 ± 7,953 | 293,400–327,400 |
| One RGB frame | No startup actions (`--raw`) | 289,400 | One deterministic start |

These are full 108,000-frame games. Each of the 30 possible default
openings counted once. Discrete and continuous joysticks gave identical
results, including for the bare start. We haven't established a score
ceiling for this game.

After the third pyramid the layout repeats. To keep CI short, the
regular test plays through the three distinct layouts. Within 15,000
frames it must leave all three treasure rooms, earn at least 50,000
points and keep every life.

### Gymnasium MuJoCo

We ran each v5 task for 256 complete episodes on Linux x86-64, using
seeds 60,040,000–60,040,255. The table includes every start.
SD is the population standard deviation across starts. The last column
subtracts the mean of a deterministic Minari checkpoint run on the same
starts. Reproduce the heuristic column with

```sh
python examples/heuristic Walker2d-v5 --seed 60040000 --episodes 256
```

| Task | Mean return ± SD | Outcome / 256 | Minari mean | Difference |
|---|---:|---|---:|---:|
| Ant | 6,572.79 ± 646.53 | Upright 250 | [SAC medium](https://huggingface.co/farama-minari/Ant-v5-SAC-medium/tree/de5978d34b0118341df2b0a30232c5d2bfcb148e) 5,828.89 | +743.90 |
| HalfCheetah | 14,720.18 ± 488.48 | Running 256 | [TQC](https://huggingface.co/farama-minari/HalfCheetah-v5-TQC-expert/tree/995505ac89e1a96bec541dfe9ec8bd86b7e46fda) 17,633.86 | −2,913.67 |
| Hopper | 3,793.77 ± 3.76 | Healthy 256 | [SAC](https://huggingface.co/farama-minari/Hopper-v5-SAC-expert/tree/bff2655df9e6bfcafa9edb1aa88cf1541f9ee3af) 4,107.71 | −313.95 |
| Humanoid | 9,716.81 ± 318.14 | Healthy 255 | [TQC](https://huggingface.co/farama-minari/Humanoid-v5-TQC-expert/tree/e5a86ffdb70e6f4750f39c0464ac026a8437001a) 10,370.10 | −653.29 |
| HumanoidStandup | 393,579.08 ± 169.66 | Standing 256 | [SAC](https://huggingface.co/farama-minari/HumanoidStandup-v5-SAC-expert/tree/a8a03edfc28ef8713f73b3d25445eedd4bbb776d) 391,701.56 | +1,877.52 |
| InvertedDoublePendulum | 9,359.875 ± 0.141 | Balanced 256 | [SAC](https://huggingface.co/farama-minari/InvertedDoublePendulum-v5-SAC-expert/tree/8e4db31851f6572d16c79f835687b666fdccb9c8) 9,355.980 | +3.895 |
| InvertedPendulum | 1,000 ± 0 | Balanced 256 | [SAC](https://huggingface.co/farama-minari/InvertedPendulum-v5-SAC-expert/tree/d67981f53073e6d22908e8a3c793931533ca0bcd) 1,000 | 0 |
| Pusher | −24.747 ± 3.408 | Pushed 237 | [SAC](https://huggingface.co/farama-minari/Pusher-v5-SAC-expert/tree/3e103602f3fba3500ee6f21d762c0ff3e94892ff) −24.847 | +0.100 |
| Reacher | −3.290 ± 1.346 | Reached 256 | [SAC](https://huggingface.co/farama-minari/Reacher-v5-SAC-expert/tree/ad8fadfbe3ab40ce9c1bae5b33641041056b3090) −3.297 | +0.007 |
| Swimmer | 378.99 ± 0.93 | Finished 256 | [SAC](https://huggingface.co/farama-minari/Swimmer-v5-SAC-expert/tree/29200dad4d84ac9dabeff7e329f5b0f2aed19f86) 316.08 | +62.90 |
| Walker2d | 7,406.50 ± 30.90 | Healthy 256 | [SAC](https://huggingface.co/farama-minari/Walker2d-v5-SAC-expert/tree/2b0ab400beed313a86d84bd82a6e120aa89a61e3) 6,955.86 | +450.64 |

Every counted outcome reached the time limit. Ant must finish tilted less
than 60° from upright. HalfCheetah must finish within 60° of upright
and moving forward faster than 1 m/s. It can recover from a tumble.
HumanoidStandup must finish above 1.05 m with an upward component above
0.8 along the torso's long axis. Reacher must finish within 2 cm of the
target, and Pusher with the puck center within the 8 cm goal disk. The
tests also check forward speed for the six locomotion tasks.

The single pendulum attains the maximum of 1,000. The double pendulum
has an upper bound of 9,360. Even upright, its 1.2 m tip height leaves
a penalty of `(2 − 1.2)²` each step.

- HalfCheetah alternates support over six 50 ms phases. It uses hip
  compression and predicted pitch to catch a bad landing. It averaged
  15.06 m/s, about 3 m/s slower than TQC. Seven episodes included a tilt
  beyond 90° and recovered.
- Walker2d estimates support from heel and toe clearance and times each
  stride from leg motion.
- Ant estimates foot clearance and reduces thrust on hard landings.
  Five episodes ended early and one reached the time limit without
  finishing upright.
- HumanoidStandup braces for the initial bounce and gradually straightens
  its legs after regaining balance. SAC scored higher on all 248 starts
  where it finished standing. Its eight failures lowered its mean below
  the heuristic's.

The controllers use fixed feedback rules and gains. We studied the
reference gaits and tuned the rules offline using trajectory fits,
evolutionary search and policy gradients. Tuning and reference models run
outside the examples and tests. The HumanoidStandup checkpoint uses the
first 45 observation entries. Ant's [SAC expert](https://huggingface.co/farama-minari/Ant-v5-SAC-expert/tree/e2eb33e2b09c51a82716e1f106d1ff5ea19a88b5)
scored 5,391.64 on these starts, so we used the stronger medium checkpoint.

### Classic Control, Toy Text and Box2D additions

After freezing each controller, we ran the default task from seed
50,000,000 on Linux x86-64. Use the episode count in the table to repeat a
row, for example

```sh
python examples/heuristic Acrobot-v1 --seed 50000000 --episodes 1024
```

| Task | Episodes | Mean return ± SD | Outcome | Target or comparison |
|---|---:|---:|---|---|
| `MountainCarContinuous-v0` | 256 | 99.640 ± 0.026 | All reached summit | Upper bound 100 |
| `Acrobot-v1` | 1,024 | −65.10 ± 2.67 | All reached goal | [QR-DQN][acro] −69.13 |
| `Pendulum-v1` | 1,024 | −140.99 ± 73.61 | All upright | Numerical estimate −140.75 |
| `Catch-v0` | 256 | 1 ± 0 | All caught | Maximum 1 |
| `FrozenLake-v1` | 1,024 | 0.741 ± 0.438 | 759 goals, 237 holes, 28 timeouts | Optimal expectation 0.744 |
| `FrozenLake8x8-v1` | 1,024 | 0.926 ± 0.262 | 948 goals, 42 holes, 34 timeouts | Optimal expectation 0.913 |
| `Taxi-v4` | 1,024 | 8.02 ± 2.60 | All delivered | Optimal expectation 7.93 |
| `NChain-v0` | 1,024 | 3,662.05 ± 274.84 | All played 1,000 steps | Optimal expectation 3,665.83 |
| `CliffWalking-v1` | 256 | −13 ± 0 | All reached goal | Maximum −13 |
| `CliffWalkingSlippery-v1` | 1,024 | −63.46 ± 23.72 | All reached goal without falling | Optimal expectation −64.71 |
| `Blackjack-v1` | 4,096 | −0.029 ± 0.955 | 1,810 won, 357 draws, 1,929 lost | Optimal expectation −0.0431 |
| `BipedalWalker-v3` | 400 | 336.46 ± 18.78 | 398 finishes, 2 falls | [TQC][walker] 330.10 |
| `BipedalWalkerHardcore-v3` | 400 | 304.05 ± 65.13 | 374 finishes, 26 falls | [SAC][hardcore] 300.22 |
| `CarRacing-v3` | 400 | 933.08 ± 8.37 | 392 full laps, 8 timeouts | [Gymnasium][car] threshold 900 |

Expected values average over the default initial distribution and random
transitions. A finite sample can score above or below them. In Blackjack
the dealer stands on 17 and the default SAB payout favors a player's
two-card 21 over the dealer's non-natural 21. Even optimal play has a
negative expected return.

We replayed the public checkpoints deterministically on the same starts.
For Pendulum we also estimated the best return by backward induction over
200 steps on an 801 × 1,201 angle–velocity grid with nine torques. This
is an approximation. [TQC][pend] scored −147.86 on the same starts.
In CarRacing a full lap pays `1000 − 0.1 × steps`. Missing even one tile
can cause a timeout.

The Walker controllers use fixed feedback gains. We initialized them
offline from the actions of the linked TQC and SAC policies and refined
them with numerical optimization. Hardcore uses the leg angles and speeds
to anticipate where each foot will land. It eases torque at high motor
speeds. The last 155 generations of tuning yielded no improvement on a
separate set of development terrains.

On the 400 evaluation terrains, the Hardcore rule finished 374 times and
SAC finished 382 times. The rule scored 320.03 on its finishes, compared
with 311.78 for SAC. Including falls, the difference was +3.83 with a
95% paired bootstrap interval of −4.47 to +12.40. The mean is 23.05 below
the [327.1 reported for D2C-HRHR](https://arxiv.org/pdf/2510.17212#page=11)
on different starts.

[acro]: https://huggingface.co/sb3/qrdqn-Acrobot-v1/tree/4d7607f7c700c87c4a60ad802b7d74443e004ca2
[pend]: https://huggingface.co/sb3/tqc-Pendulum-v1/tree/1ec4845c3cf251b9d2ff1521d91446d7ccafb4cf
[walker]: https://huggingface.co/sb3/tqc-BipedalWalker-v3/tree/6c46aa98acdb6a107d6e0d0e7f3845353d310c52
[hardcore]: https://github.com/jaredtambua/sac-bipedal-walker/blob/72d33889124bb90de11ae9d29946d3e7450cf10b/docs/results.md
[car]: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/__init__.py

### First five controllers

We tuned the MountainCar, LunarLander and Humanoid parameters offline with
CMA-ES and checked reliability on additional development seeds. We froze all
five controllers before testing on 2,048 fresh seeds with EnvPool 1.3.0,
NumPy 2.3.5 and Python 3.12 on Linux x86-64. To evaluate the installed
controllers on those seeds, specify one task at a time.

```sh
python examples/heuristic MountainCar-v0 --seed 20000000 --episodes 2048
```

| Task | Mean return ± SD | Outcome / 2,048 | Reference mean | Difference [95% interval] |
|---|---:|---|---:|---:|
| `CartPole-v1` | 500 ± 0 | 500 steps balanced (2,048) | Upper bound 500 | 0 |
| `MountainCar-v0` | -97.70 ± 7.28 | Summit (2,048) | [PPO](https://huggingface.co/agercas/ppo-MountainCar-v0/tree/47c9a6729130fe728518362bbdd417d73cdccffa) -97.83 | +0.13 [+0.12, +0.15] |
| `LunarLander-v3` | 292.76 ± 27.60 | On pad (2,040) | [PPO][lander-ppo] 293.21 | -0.45 [-1.54, +0.55] |
| `LunarLanderContinuous-v3` | 294.46 ± 20.31 | On pad (2,047) | [Mapped PPO][lander-ppo] 293.21 | +1.25 [+0.53, +2.05] |
| `Humanoid-v5` | 9,675.96 ± 649.80 | 1,000 healthy steps (2,027) | [TQC](https://huggingface.co/farama-minari/Humanoid-v5-TQC-expert/tree/e5a86ffdb70e6f4750f39c0464ac026a8437001a) 10,400.08 | -724.11 [-790.45, -653.85] |

The reference column uses the CartPole ceiling or a public checkpoint
replayed with deterministic actions on the same seeds. The last column is
the mean of per-seed differences (heuristic minus reference). Its 95% interval
uses 10,000 bootstrap resamples of those pairs.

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
