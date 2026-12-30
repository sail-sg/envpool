# Can you hit it with the first shot?

The three Basic scenarios let you strafe along the wall. Try the rocket
launcher with an EnvPool build that includes these players.

```sh
python examples/heuristic RocketBasic-v1 --seed 29002 --episodes 1
python examples/heuristic PredictPosition-v1 --seed 29099 --episodes 1
```

The first command should report a return above 1 in about seven
decisions. You keep strafing while the launcher rises. Basic,
SimplerBasic and RocketBasic [share a controller](../../envpool/vizdoom/_shooting.py)
that predicts where you'll be when the shot leaves the barrel.

The second command should report a return of 1.50 in 22 decisions.
The monster is still on your left when the player turns right and
pulls the trigger. The monster's apparent size tells you how long
the rocket will take to reach it. Measure its stride over a few
frames and you can aim where it'll be when the rocket arrives.

Try changing one button. On this seed, wait ten decisions. Press
Right + Fire, Right, then Left for one decision each and let go.
You'll get the kill. Keep turning right on that last tap and the
monster survives. You can still adjust your aim while the launcher rises.

## How often does it work?

For the three Basic tasks we used seeds 29000–29255. For PredictPosition
we developed on those starts and tested the frozen player on seeds
4640000–4644095. Both scores are mean ± one standard deviation over
complete episodes, including misses and timeouts.

| Task | First-shot kills | EnvPool return | Scenario return |
| --- | ---: | ---: | ---: |
| Basic | 256 / 256 | 1.039 ± 0.013 | 81.67 ± 8.76 |
| SimplerBasic | 256 / 256 | 1.039 ± 0.013 | 81.84 ± 8.83 |
| RocketBasic | 256 / 256 | 1.284 ± 0.136 | 66.84 ± 6.74 |
| PredictPosition | 3878 / 4096 | 1.506 ± 0.295 | 0.527 ± 0.628 |

In PredictPosition, the monster survived in 218 games. 114 of them
timed out. In the other 104 the player damaged the monster 48 times
and missed it entirely 56 times.

Try `--seed 22` to see why there are two scores. EnvPool awards points
for damage as well as the kill, and the return is **1.80**. The
[original scenario](https://github.com/Farama-Foundation/ViZDoom/blob/1.3.3/docs/environments/default.md#predict-position)
pays 1 for a kill and charges 0.001 per tic. After 442 decisions the
same kill scores **−0.768**.

For the scenario column we replayed the actions in ViZDoom 1.3.3 and
checked the screen at each decision, the kills and how each game ended.
Both runs used Freedoom and EnvPool's limit of 525 four-tic decisions
(60 seconds). Match that limit before comparing scores.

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
