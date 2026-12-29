# Can you hit it with the first shot?

The three Basic scenarios let you strafe along the wall. Try the rocket
launcher with an EnvPool build that includes these players.

```sh
python examples/heuristic RocketBasic-v1 --seed 29002 --episodes 1
python examples/heuristic PredictPosition-v1 --seed 29002 --episodes 1
```

The first command should end in about seven decisions with a return
above 1. Watch the sight between pulling the trigger and seeing the rocket.
You keep moving. Basic, SimplerBasic and RocketBasic
[share a controller](../../envpool/vizdoom/_shooting.py) that predicts
where the launcher will be when the shot leaves it.

In PredictPosition the monster walks across the room. You can turn and
you have a single rocket. Wait until the monster gets into a steady stride,
aim ahead of it and keep watching after pulling the trigger. You have
time for one last adjustment. Try `--seed 29099` to see the player
fire before the monster crosses the center of the screen.

Try `--seed 49709` for a longer turn. The player estimates the rocket's
flight time from the size of the monster before turning. A smaller
silhouette suggests a longer flight. The player then checks how far
the monster has walked since the turn began. Here it can let go of
the turn button and still hit the monster.

## How often does it work?

Each row uses seeds 29000–29255. Both columns report the mean ± one
standard deviation over complete episodes, including misses and timeouts.

| Task | First-shot kills | EnvPool return | Scenario return |
| --- | ---: | ---: | ---: |
| Basic | 256 / 256 | 1.039 ± 0.013 | 81.67 ± 8.76 |
| SimplerBasic | 256 / 256 | 1.039 ± 0.013 | 81.84 ± 8.83 |
| RocketBasic | 256 / 256 | 1.284 ± 0.136 | 66.84 ± 6.74 |
| PredictPosition | 249 / 256 | 1.540 ± 0.213 | 0.562 ± 0.573 |

The scenario's [original score](https://github.com/Farama-Foundation/ViZDoom/blob/1.3.3/docs/environments/default.md#predict-position)
makes waiting expensive. In PredictPosition you lose 0.001 per tic and
gain 1 for a kill. On 23 of the kills the player waited long enough to
lose the entire point. All 249 shots killed the monster. On the other
seven starts the player never fired. In those replays we found no
Cacodemon in ViZDoom's object list at any decision.

For example, try `--seed 22`. You'll hit the monster and get about
1.80 from EnvPool. Replaying those actions in the original scenario
gives **−0.768**. The kill took 442 decisions.

EnvPool pays separately for a kill, damage, ammo and other events. To
verify the kills we replayed the actions in ViZDoom 1.3.3 and checked
the scenario rewards, the screen at every decision and how each game
ended. Both runs used Freedoom and EnvPool's 525-decision limit
(60 seconds). Match the time limit before comparing scores with a paper.

All four players see the default stack of images and the decision count.
You can also [try the 2018 competition camera](cig2018/observations.md)
on procedural maps. Those settings apply only to the competition client.

## How far did I turn?

In PredictPosition, leave your finger off the trigger and watch the
ceiling. We gave ourselves more time for this measurement by setting
`max_episode_steps=4096`. Use seed 55413. Wait four decisions, then
alternate Right and no buttons. Photograph the top 32 rows of the
newest RGB frame after each tap and release.

After 256 taps the picture is identical to the one you started with.
**How many times did we go around?** Lay the 256 photos side by side
to make a panorama. Try skipping ahead by the same number of photos
each time, wrapping at the end. Adjacent views are most alike if you
skip 51 places forward or backward. In this order, two photos taken
one tap apart are five places apart. A tap moves 5/256 of a circle.

Now turn twice before releasing. Repeat that four times. You're facing
photo 55 in the panorama. With turns three decisions long you reach
photo 95. So the first, second and third decisions turn the view by
20, 35 and 40 parts in 1024, respectively. Even if you reverse direction
on the second decision it still turns by 35.
