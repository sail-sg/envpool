# Playing Atari from the screen

Try [Skiing](#did-my-agent-just-beat-the-skiing-record) first. You can
time a race, see which gates the skier turned for, and grade your own
agent from its finish photo.

How did I find the moves? The [development sources](atari_sources.md)
include the hints I encountered, what they influenced, and what I
could reproduce by playing from a new game.

Try either version with a wheel built from this branch.

```sh
python examples/heuristic --raw --list
python examples/heuristic SpaceInvaders-v5 --episodes 1
python examples/heuristic SpaceInvaders-v5 --raw --continuous --episodes 1
```

Every player takes the usual DQN input for NoFrameskip, four 84 × 84
gray images with a new action every four game frames. Eight also play on
each original RGB frame. Try `--raw` with any of the games in
[the comparison](#does-changing-the-input-help).

Both modes allow 108,000 game frames after reset, with unclipped
rewards and sticky actions off. Raw also lets you choose the first
action yourself. For Backgammon we set `difficulty=3` so the console
rolls everyone's dice. The default switches let you choose your roll
with the paddle.

At runtime the players receive just the observation and the episode step.
You can check their scores and milestones from the screens, rewards, lives
and end flags. Try [playing a matched pair](#replay-the-same-opening).

In [Earthworld](#why-do-seven-earthworld-clues-pay-five-points)
you can reproduce two of the puzzles before earning a single point.
I’m still looking for the ending.

## How do I know I cleared the maze?

Look below Ms. Pac-Man, to the right. In the first photo, eating
the last dot brings her to **4,300**. In the third, she’s back at
the starting line. Did she lose a life?

![At decision 1,364 the last dot pays ten points. At 1,368 the walls
flash. At 1,433 the next dot brings her to 4,310. The fruit icon below
the maze has changed from cherries to a strawberry.](two-mazes.png)

If she’d respawned on the same maze, you’d still see cherries. The
discrete gray test plays this opening (two NOOPs). It looks for
repeated +10 rewards with each of seven fruit icons. Can she still
have four lives when you see the fifth icon?

You can see what makes the difference on maze five. At frame 24,324
after reset, a dot shows through the cyan ghost’s eyes. Look just below
them. There’s enough of the ghost’s solid stripe left to recognize
it even in gray. We lose a life either way here. When I took out that
check, we spent another life getting the last dot.

On maze eight you're down to your last life. Pause after 10,833
decisions. There's a bright spot in the circle. Is it a dot?

![Ms. Pac-Man faces left. In the earlier gray observation you can
see the dot. Now she's covering it. The circle goes dark when she
leaves.](one-dot.png)

It already paid ten. When she’s between two of the last few dots,
the player leaves the one behind her out of the plan for this turn.
She goes left. Count it again and she turns back. She still gets
the dot on the left, 24 TV frames later. Watch the red ghost coming
down. It catches her with one dot left at the top.

How would you know she reached maze nine? The banana icon stays put.
Count the +10 payouts with a banana on screen. Mazes seven and eight
have 150 dots each. By the end of the test we’ve counted 322.

```bash
bazel test //envpool/atari:heuristic_test --test_filter='*next_round*'
```

## Does changing the input help?

In Breakout both players score 864. Try the continuous stick and
[watch how soon they finish](#which-paddle-controller-finishes-sooner).
In Montezuma’s Revenge both clear 24 pyramids. Count the gems
in [the last treasury](#does-every-pyramid-pay-10000) for a
better idea of what the extra points buy.

Here I give the RGB player the same startup buttons as the gray
player. Each gets another 108,000 game frames unless the game
ends first. Try the one-frame opening in
[Replay the same opening](#replay-the-same-opening), then vary
the wait. In Enduro the sign of the difference changes with it.

| Game | Return at wait 1, gray → RGB | Paired change over waits 1–30, mean ± population SD | RGB higher / tied / lower |
| --- | ---: | ---: | ---: |
| Breakout | 864 → 864 | 0 ± 0 | 0 / 30 / 0 |
| [Enduro](#can-you-score-enduro-from-the-finish-photo) | 2,383 → 2,375 | −1.2 ± 15.7 | 13 / 0 / 17 |
| Montezuma’s Revenge | 367,800 → 411,800 | +24,500 ± 19,287 | 28 / 0 / 2 |
| Ms. Pac-Man | 47,871 → 136,351 | +66,631 ± 17,078 | 30 / 0 / 0 |
| Pong | 21 → 21 | 0 ± 0 | 0 / 30 / 0 |
| Q*bert | 133,850 → 189,600 | +44,508 ± 29,029 | 23 / 7 / 0 |
| [Seaquest](#would-you-surface-here-in-seaquest) | 626,040 → 779,960 | +147,289 ± 23,750 | 30 / 0 / 0 |
| [Space Invaders](#when-should-you-hold-fire-in-space-invaders) | 70,625 → 71,890 | +1,560 ± 417 | 30 / 0 / 0 |

Each completed row gives the same result on the discrete and
continuous sticks, evaluated separately. These pairs compare
two strategies, including how often they see and use a new frame.
For published targets on each game and the comparison with
0–30 **no-op** starts, see [the score tables](https://github.com/sail-sg/envpool/pull/462).
Check the openings and clocks there before comparing scores.

## Would you surface here in Seaquest?

You have all six divers aboard and 9,910 points. The surface is
eleven pixels above you. The patrol is coming from the right.
The player steers **right, then down-right**. It passes under the
patrol and surfaces behind it.

Try going straight up instead. You'll get everyone ashore half a
second sooner, with **60 more points**. Both routes earn an extra life.
Pause at frame 9,692, just as the sixth diver steps out on the longer
route. Look at your submarine. It's flashing white. The patrol just
hit you while you were refilling. Once the explosion plays out you
lose the extra life. [Steve Cartwright warns about this in the game
manual.](https://atariage.com/manual_html_page.php?SoftwareLabelID=424)

**Would you take that move back?** Play on to frame 11,367. You're
ten points behind me, with a fish right in front of you. Advance
one frame. The fish is gone, you're 60 points ahead and I never
catch you.

| Your moves | After eight seconds | Final score | Full crews rescued |
|---|---|---:|---:|
| → ↘ (my choice) | All six home, four lives | 15,950 | 5 |
| ↑ ↑ | All six home, three lives | 45,970 | 9 |
| ↑ ↘ | All six home, four lives | 29,470 | 7 |

I played out all 81 pairs of directions here. My choice tied for
last. You can even save all six divers, keep the life and beat me
at the end. Twenty choices do all three in this situation.

To try it yourself, use [this version of the player](https://github.com/sail-sg/envpool/blob/3e86ee0d/envpool/atari/_diving.py).
Play `Seaquest-v5` with seed 8910612 on Linux x86-64 (two startup
frames). Start another game on a fresh console. Replace actions
2366 and 2367 (counting from zero) with UP and FIRE held together.
Let the same player take over again. It only sees the resulting images.

You can measure its motion model by playing. Fire once and change
depth. Even after you release the button, the torpedo follows your
depth. Watch the fins of fish in adjacent lanes. They rise and
fall together, repeating every 64 frames. We use the distant fish
to help time a shot at a nearer one.

That brought the default mean up from 5,335. There's still a wide
range, from 14,680 to 85,330. After the first points are scored,
there are just four distinct sequences of actions and rewards on
the 30 default starts, and one on RGB. The mean weights them as
often as they occur on reset.

## Can you score Enduro from the finish photo?

How many more cars did we pass between these photos? Try reading
the two dashboards before looking at the ALE return.

![At frame 108,000 we're on day 9 with 224 cars left. At frame
119,809 it's day 10 with 300 left.](two-finishes.png)

The [rules](https://atariage.com/manual_html_page.php?SoftwareLabelID=163)
ask for 200 passes on the first day and 300 on each subsequent day.
On the left, we've made `200 + 8 × 300 − 224` net passes. On the
right, we're starting a new day and the counter is back to 300.
Read the inverted wheel on the odometer as tenths of a kilometer.

| | Left, benchmark finish | Right | Change |
|---|---:|---:|---:|
| Odometer (km) | 1,732.8 | 1,924.9 | +192.1 |
| Net passes shown | 2,376 | 2,600 | +224 |
| Net passes earned | 2,376 | 2,601 | **+225** |
| ALE return | 2,376 | 4,401 | +2,025 |

Watch the last two payments. At frame 119,808, ALE 0.12.1 pays
1,800 as we finish day nine. One frame later it pays 1 for
passing a car. The photo on the right still shows 300 to go.
On the next frame you'll see 299.

<details>
<summary>Take the photos and check the rewards</summary>

This continues the zero-wait RGB game past the 30-minute benchmark.
The photos above are from Linux x86-64.

```python
from contextlib import closing

import envpool
from envpool.atari.heuristic import Enduro

p = Enduro(raw=True)
options = p.options_with_limit(119810) | {"render_mode": "rgb_array"}
with closing(envpool.make_gymnasium(p.task, seed=0, **options)) as env:
    obs, _ = env.reset()
    score = 0
    for frame in range(1, 119811):
        obs, reward, end, limit, _ = env.step(p(obs, frame - 1))
        score += int(reward[0])
        if frame == 108000 or frame >= 119808:
            print(frame, int(reward[0]), score, p.read_result(env.render()[0]))
        if end[0] or limit[0]:
            break
```

</details>

**Who won the race?** Stop at frame 108,000 on each of the 31 NOOP
starts. Both drivers always have a trophy and reach day nine. Gray
gets the higher return on 16 starts, RGB on 15. The manual scores
the race in days and kilometers. By those rules RGB wins all 31,
by 98 km on average.

**Can I park when I see the flags?** Try it on seed 0 (default, Linux).
At 2 min 30 s after reset (9,000 game frames), read your distance.

| What you do after your 200th pass | Return | Km |
|---|---:|---:|
| Let go | 200 | 97.0 |
| Brake | 200 | 97.1 |
| Hold FIRE | 200 | 98.4 |
| Let the driver play | 200 | **102.3** |

We start that last stretch together at 96.2 km. CI requires an
average of at least half a game kilometer per second from there.

I tried it for the full race at seed 15393. Whenever we could see
flags on the TV, I replaced the driver's chosen button with DOWN.
We still reached day nine with the trophy. On Linux I even scored
**17 more** that way (2,363 vs. 2,346). I'd pick the driver who
kept going. It finished at **1,630.2 km**, a full **455.9 km** ahead.

**Can you qualify any earlier?** Try reading the road twice as often.
In Raw we still measure a car's speed over four frames, but we can
steer after just two. On the zero-wait start we used to earn the
200th pass at 2 minutes 2 seconds. We now get it at 1 minute 52
and cover 4.4 km more in the first 2½ minutes.

To see how the driver steers, pause on a bend and pick a car.
What fraction of the way across the road is it? Measure between the
edges **on the same row as that car**. Even far up the road, the
cars still fall into three lanes. The driver watches how quickly
they come down the screen and plans a route through the next few gaps.
It can still crash. On snow, for instance, a car can disappear from
the grayscale observation as the bright road takes its place between
the two frames used in max-pooling.

I rebuilt an earlier driver that I'd tuned with game internals.
See the [source notes](atari_sources.md#what-can-i-check-on-the-screen)
for what I measured in play. On the 31 NOOP starts, both drivers'
mean returns are still below the roughly 2,382 reported by
[MuZero](https://arxiv.org/pdf/1911.08265#page=17).

## When should you hold fire in Space Invaders?

Leave seven aliens alive until the saucer appears. Then clear the wave.
During the victory animation you still have time to shoot the saucer.

Try it with `--raw`. At frame 6,004 the last alien of wave four vanishes.
Watch the top of the screen. At frame 6,082 the score goes from 2,520 to
2,720. The player does this on every wave from the fourth through the
87th, earning 16,800 points *while there are no invaders on screen*.
In the regular test both players have to earn those first 200 points
during the victory animation and keep all three lives.

To line up both shots, the player starts steering for the saucer
while the last shot at the fleet is still in flight. It considers
where every rocket it could fire would be on each march of the fleet.
Three bits per screen position say which first moves (left, right or
neither) can get a rocket there while still dodging the falling bombs.

Try the same shot in gray, where a move lasts four frames.
If you can land it from two places, take a step toward the
center. That leaves room on either side for dodging the next
bomb. While you're working the fleet down to seven, aim low.
Once the saucer is out, take the earliest hit on any row.

At a default opening wait of three, that change earned 69,655
in gray. [Previously](https://github.com/sail-sg/envpool/blob/c469d36d/envpool/atari/_invaders.py)
we got 66,240. It gained at least 515 on every opening, using
either clock and either controller. RGB still cleared more
waves (87 vs. 85–86). All four players kept all three lives.

## Which paddle controller finishes sooner?

| Game | Controls | Default return | Raw return | Mean time to full score, default → raw (matched starts) |
|---|---|---:|---:|---:|
| Pong | Discrete | +21 | +21 | 176.4 → 152.3 s |
| Pong | Continuous | +21 | +21 | 155.3 → 152.3 s |
| Breakout | Discrete | 864 | 864 | 398.4 → 332.8 s |
| Breakout | Continuous | 864 | 864 | 295.6 → 336.3 s |

The policies reach both score ceilings.
[Pong](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.12.1/src/ale/games/supported/Pong.cpp#L28-L38)
wins 21–0. If you pause on the last reward the board may
still show 20–0. Look for the ball going out on the left. In Breakout,
[clearing both walls](https://atariage.com/manual_html_page.php?SoftwareLabelID=52)
gives 864 points. The policy serves any remaining balls to finish the game.

To compare times from the same position, we also gave the raw controller
the default startup actions. In ALE 0.12.1 we tested every possible
opening (0–29 no-ops followed by FIRE) once per controller. The last
column measures game time from the end of that opening. Every run,
including the bare starts with no startup actions, earned the full score.

**Try serving for yourself.** Set `use_fire_reset=False`. We also
served after each of [MuZero's 0–30 frame waits](https://arxiv.org/pdf/1911.08265#page=16).

Want to see **864 on your first ball**? Try either RGB player or
the gray player with continuous controls. All three had five lives
left on the last brick, across all these openings. The gray player
using buttons also cleared both walls each time. It sometimes
needed a second or third ball.

Use `Pong().evaluate(seeds)` to play a batch. Each episode has its own
paddle history, even when games finish on different steps. To write your
own loop, call `agent(obs, step)` with a fixed batch order from step zero,
or use `agent.start()` to get a player for a single unbatched stream.

### Why is the paddle still moving?

Try both games in ALE 0.12.1 with one frame per step and no sticky
actions. From reset press FIRE for four frames, then wait 40.
In Breakout look at row 191 of the game image. The paddle starts at
pixel 99. Hold LEFT for four frames and watch that edge of the paddle.

| Button | LEFT | LEFT | LEFT | LEFT | NOOP | NOOP | 6 more NOOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Left edge | 99 | 96 | 92 | 87 | 81 | 78 | 76 |

Releasing the button at 87 won't stop the paddle there. Plan to
catch a ball near 84 (eight pixels to the right of that last 76).
Try the same buttons in Pong. This time LEFT sends the paddle
**down**. At column 140, its top edge goes from row 96 to 118.

To model this, keep two positions. One is where the paddle would
settle if we let go. The other is where we see it. In Breakout
each frame of LEFT shifts the first by about 5.75 pixels.
The onscreen position then closes about half the gap per frame.
Near contact we can try out the next few moves in this simple
model and see which would put us under the ball.

### Why let go just before the ball lands?

We recorded this shot with
[this version of Breakout](https://github.com/sail-sg/envpool/blob/08ed3a43/envpool/atari/_paddle.py).
To see it in the same game, check out that version. Use discrete
controls, `noop_max=1` for a fixed opening, and count from step zero.

Look at the last of the four gray images in the observation.
The bright spot below the bricks gives you the ball's position.
To see which bricks remain, check the center pixel of each brick.

* **Step 2738.** The last three sightings put the ball near x = 139,
  147 and 149, in original screen pixels. Follow that line down,
  reflecting it off the right wall. The player's prediction is x ≈ 38
  in 55 game frames. So it waits on the left.
* **Picking a shot.** There's one brick left on the first wall.
  The left-going shot passes closer, so the player aims to catch
  the ball on the left half of the paddle.
* **Steps 2749–2751.** Right, left, release. The controller shared
  with Pong estimates where the paddle will be **at contact** given
  the buttons it has pressed. Here it predicts x ≈ 41.

We replayed the same game from reset, changed only that last input
and then held the stick neutral through the volley.

| Last input | At contact (ball at x = 38) | What happened |
|---|---:|---|
| Release (policy) | Paddle centered at 41 | Rebounded left and scored +4 |
| Left | 33 | Rebounded right, missed the brick |
| Right | 48 | Missed the ball |

The actual ball came off the paddle with twice the predicted horizontal
speed and hit that brick on the way **down** from the ceiling.

You can measure why it helps to predict paddle motion, even before
serving. Use the raw settings. Hold left for eight frames, then release.
Read the paddle center on row 190. It's at 73 when you release.
Watch it coast to 67, 64, 63, 62. See how the distance to rest roughly
halves each frame? This supports the model. I haven't traced the
original source of every constant in this older controller.

## Did I miss the last cube?

Look at the floor of the pyramid. There are six cubes. Then five in
the next row, and so on, for 21 tops altogether. On board 13 you can
finish the board without ever seeing all 21 blue in a gray observation.

![Close-ups of the summit at game frames 20,692 (cyan), 20,693 (blue) and 20,696 (purple)](last-cube.png)

These three photos come from the gray player’s zero-wait game. It
earns 25 at frame 20,692. Its next observation is at 20,696, just as
the tally flashes the tops purple. In between, the summit turns the
same blue as the other twenty.

Try counting on the first board. If a foot covers the middle of a
face, check a pixel to its right. Watch for the last hop that takes
you from 20 matching tops to 21. You should get 25 and then 31
payments of 100. When I let go of the joystick 44 game frames before
the paint reward on the seed-0 opening, I got to the same time with
20 matching tops and 800 points. Completing the jump gave me 3,925.

```sh
python examples/heuristic Qbert-v5 --seed 0 --raw --episodes 1
```

In this game you can count **41 boards and 189,600 points**. The player
uses short routes to paint the bottom rows of the early boards.
Watch the peak the second time the player appears there. How much
of the head is still visible one decision later? It’s enough to tell
how late the picture is. That can change which route to take or
whether to wait half a hop at a crossing.

With RGB the player sees the summit arrival frame, uses two
neighboring pictures to pick up flickering enemies, and holds the
button between decisions. After that opening it decides every four
frames.

On board 39, would you jump down the left side? The landing looks
clear. Watch the cube two rows below you. If the enemy has just
climbed onto it, it can be on your landing when you get there.
Jump back toward the summit. We used to get caught here with
173,800 points.

Count the spare heads on the TV. In one of our Raw games at 62,750
points you can still see a head under the score. The `lives` field
in both EnvPool and Gymnasium reads **−1** and the game goes on.
We report the unmodified return and check each completed pyramid
on screen.

See [what went into this player](atari_sources.md#what-can-i-check-on-the-screen).

## Does every pyramid pay 10,000?

Watch the score as you leave the third treasury. Each gem paid
1,000. Returning to the entrance pays nothing. On each of the
first two floors, that transition earned 10,000 on its own.

```sh
python examples/heuristic MontezumaRevenge-v5 --raw --seed 2031 --episodes 1
```

Here’s how to check the 429,800 return. In the lit treasury, count
the jewels that disappear. To count a floor, look for a jewel there
and then the entrance ladder. A fall with a key can also put you
back on the ladder.

| Floor | Earned before the treasury | Jewels inside | Bonus | Total on return |
| --- | ---: | ---: | ---: | ---: |
| 1 | 9,500 | 15 | 10,000 | 34,500 |
| 2 | 3,200 | 12 | 10,000 | 59,700 |
| 3 | 4,300 | 12 | 0 | 76,000 |
| 24 | 4,300 | 11 | 0 | 429,300 |

The 9,500 on the way in includes five jewels, three keys (100
each), three doors (300 each), a sword (100), a spider (3,000)
and an amulet (200). Most floors repeat the keys, doors, sword
and spider for 4,300. At 29:25 in a 60 fps recording, the
eleventh jewel of floor 24 has paid out and the entrance is blue.
The final 500 comes from starting floor 25.

Notice when the player stops short of a wall. A diagonal jump
covers about 20 pixels. If that would overshoot the jewel, the
player walks underneath it and jumps straight up. Sometimes it
comes back down and the same jewel is still there. In the smaller
gray image it can be hard to see that you're a pixel short. Take a
step toward it before you jump again.

Watch the spare hats too. The first key in a pyramid can itself
earn an extra life. In one trial, picking it up took the score
from 109,900 to 110,000. The fall cost a life as usual. To
notice both changes, the player checks the hats before and
after each button press. Missing the fall can send all the
subsequent ladder and door moves to the wrong part of the room.

See [which hints influenced the route](atari_sources.md#puzzles-and-routes).

## How do you get through Adventure's blue maze?

Come in from below carrying the black key. Of the five doorways you can reach,
take the first on your right as you enter. Do the same in the next
room, even as the screen wraps back on itself. Use the other hand
in the room with the bridge. On the way home, reverse those rules.

You'll come to a solid blue wall with a rail on either side of you.
Go up between the rails. **You'll disappear.** The wall and your
square are the same shade of blue. Keep walking. Watch the black key
in your hand go through first.

The player counts steps until it can see itself again. To measure how
often Adventure reads the joystick, try pressing left for just one game
frame at different times. Two times out of three, nothing happens. On
default settings you hold each input for four frames, so every three
presses give you four steps. You can even tell which press will give
you two steps. Walk left as you start. Find the gray image with two
adjacent squares where your character should be. Count two presses
forward from there.

Try this on a wheel containing the [screen height fix](../../docs/env/atari.rst#env-wrappers).

```sh
python examples/heuristic Adventure-v5 --episodes 1
```

We mapped the rooms and measured movement from public images and
joystick presses. We used the [cartridge instructions](https://www.atariage.com/2600/manuals_old/adventure.html)
for the rules. This player knows how to solve the first kingdom on
default settings. It brought the chalice home and got the maximum
return (+1) on all 30 fresh openings with either stick. Independent
ALE matched the images, rewards, lives and end flags, including the
final transition. It took 1,633–1,725 game frames from the first input.
There may be faster routes.

## Can you find the flag on the other 60 squares?

In a 35-point game we first found a flag four squares east and two
south of home. We found every subsequent flag **one step** from
home, alternately south and north. The board wraps. Each was a
new round and a new capture under the [75-second game rules](https://www.atariage.com/manual_html_page.php?SoftwareLabelID=183).
That score relies on learning where flags tend to recur at a
particular walking pace. Take longer on a hunt and this prediction
can fail, so the player checks each guess and reads the new clue.

You can use [the player's chart](../../envpool/atari/_flags.py)
to find a flag **anywhere on the board in at most four digs**.
Start in the top left. If you get a 4, dig at the square marked 4.
If that square shows a ↙, dig at 4↙. There, a bomb would send
you back to the start. Walk to 4↙# and dig up your flag.

```sh
python examples/heuristic FlagCapture-v5 --episodes 1
```

We learned the clues from pictures and confirmed the flag locations
by going there and scoring. Watch for a ghost image right as you
dig. You can see the **previous** clue at your **new** square,
even in one frame of the raw game. Hold the button down for a
second look.

With the default gray observations, both joysticks earned 35 points
in each of the 30 fresh openings. Independent ALE matched each step.
We also handed the same player 126 games in progress, just after a
score. Its next flag was on each of the 63 squares once per joystick.
It found them all in one to four digs (96–460 frames to score).
The [Atari Compendium](https://www.ataricompendium.com/game_library/high_scores/high_scores_vcs.html)
lists a score of 16 for Game 8 on difficulty B. Hardware and controls
differ. We don't know the game's maximum.

## Did my agent just beat the Skiing record?

```sh
python examples/heuristic Skiing-v5 --episodes 30
```

**Check your finish photo.** Suppose you take all 20 gates and score
−3222. Did you just beat
[Agent57’s −3272 target](https://proceedings.mlr.press/v119/badia20a/badia20a.pdf#page=6)
by half a second? The clock can already have advanced that much
during reset. Here are two runs with our player, on default settings.

| | Faster run | Slower run |
|---|---:|---:|
| Finish photo | **0:32.70** | 0:32.72 |
| Time charged during reset | 0.02 s | 0.50 s |
| Episode return | −3268 | **−3222** |

The finish photo includes [miss penalties](https://atariage.com/manual_html_page.php?SoftwareID=1280).
To time your own agent, use a pool with `render_mode="rgb_array"`
and read the native RGB screen at game over, before stepping again.
In a max-pooled observation, two successive times can overlap.

```python
import numpy as np

from envpool.atari.heuristic import Skiing

(photo,) = pool.render(env_ids=np.array([slot]))
missed, centiseconds = Skiing.read_result(photo)
print(f"{centiseconds / 100:.2f} s, {missed} missed")
```

Agent57 calls −3272 the optimum. You can also find
[a human time of 32.72](https://www.twingalaxies.com/records/voting-performances/316670)
on the NTSC course. We got **32.70** in EnvPool and ALE, even with
`noop_max=0` (the full −3270 in rewards). We haven't tried it on a
physical console.

<details>
<summary>Ski it yourself on the stock 1.3.0 wheel. What does it cost to start the last turn one step early?</summary>

Replay the six turns of that zero-wait race. You'll get the same
skier twice, descending toward gate 18. In the second game, start
setting your right edge 4 frames earlier. Print the returns and the
actual clocks. You should still clear every gate and finish in
the same EnvPool step, at **32.70 and 32.72**.

```python
from contextlib import closing

import envpool
import numpy as np

# Three right traverses. Tap to lean, then tap the other way to straighten.
sticks = np.zeros((492, 2), dtype=np.int32)
_, right, left = range(3)
for lean, straighten in ((41, 56), (288, 296), (424, 478)):
    sticks[lean] = right
    sticks[straighten] = left

# Three left traverses. Hold through both upright stances to get on edge.
for lean, straighten in ((4, 10), (190, 211), (370, 375)):
    sticks[lean : lean + 3] = left
    sticks[straighten] = right
sticks[215] = left  # trim the middle traverse
sticks[217] = right
sticks[[12, 219, 377]] = right  # finish facing right each time

sticks[423, 1] = right  # your edit

pair = envpool.make_gymnasium(
    "Skiing-v5", num_envs=2, noop_max=0, render_mode="rgb_array"
)
scores = np.zeros(2)
with closing(pair):
    pair.reset()
    for move in sticks:
        _, points, done, timeout, _ = pair.step(move)
        scores += points
        if done.any() or timeout.any():
            break
    assert done.all() and not timeout.any()
    print(scores)
    for race in pair.render():
        for row in race[5:24, 55:100, 0]:
            print("".join("█" if x == 0 else " " for x in row).rstrip())
```

We also tried both alternative inputs at **every** decision in the
faster replay (984 complete races, keeping the other buttons fixed and
coasting if the replay ran out). None finished faster. Combinations
of changes could still help.

</details>

How do you choose those turns while playing? First watch a run straight
down the hill. Trace a line that slides sideways just far enough to
clear each pair of flags. You need to change direction at six gates.
Just before gate 18, watch the flagpoles rise. When their feet reach
the middle of the screen, set your edge to come out just inside the
left post of gate 20.

You can measure a turn's cost on film. At speed, a flag gains nine
scanlines in eight frames. See *which* frame it gains two on and you
can measure how far behind you've fallen to an eighth of a row. It
also matters how you set your edge. If you tap the stick twice, you
can put eight frames between stance changes. **Hold it and you get
nine**. That gives you a whole new set of turn lengths at frame skip 4.

With each joystick we finished in 32.70 on starts 1–19 and 32.72 on
20–30. We watched all 20 gates count down in each race. Mean return
−3244.90, standard deviation 13.62 across starts.

## Did we win if the last picture shows an unfinished cube?

```sh
python examples/heuristic VideoCube-v5 --episodes 1
```

Watch Hubie take blue over the bottom edge on his way to paint the
back. He gets to see two new faces on that trip. By move **37**
he's seen the whole cube. He didn't spend a single extra move
to look around. Even someone who knew all the hidden colors at the
start would need **158 moves** to solve this puzzle.

On move 157 you'll see red Hubie standing on the last blue tile.
Press FIRE. You get the sixth and final point, and the game ends
*before* it draws the red tile. We checked the win by following
what Hubie carried. We read back each step and swap from the scored
game's pictures and checked that applying the last swap would leave all six faces
solid. Same result on all 30 openings, with both controls.

The player knows which color it wants to put on each face, from
practicing on Cube 1. Give it a different puzzle and it has to
figure out new deliveries. We used the other 49 numbered
puzzles in ALE to catch mistakes, including a loop on a cube
where Hubie had to leave a color and come back for it later. The
resulting player solved them all. The 158-move claim is for Cube 1.

<details>
<summary>How to check that 158 is the minimum for Cube 1</summary>

Here are our photos in text form. View the top as if you'd walked
straight up from the front, and similarly for right, left and down.
Walk right twice to see the back.

| Front | Top | Right | Left | Bottom | Back |
|---|---|---|---|---|---|
| `RWP` | `PGB` | `WPB` | `OOW` | `RWP` | `BGR` |
| `OGB` | `BOW` | `ORG` | `WPR` | `OWG` | `PBB` |
| `GPO` | `WRO` | `RRG` | `PBG` | `BPG` | `ORW` |

W is white, P purple. Hubie starts in the center of the front, blue.
We used the [ordinary movement rules](https://www.atariage.com/2600/manuals_old/atari_video_cube.html).

To lower-bound the walking, send each patch of red to a different
tile of its destination face. Try all assignments and take the
smallest total distance, ignoring obstacles. Count the other
colors the same way. Include the paint Hubie carries, leaving one
blue wherever's cheapest. Each stride can carry just one color one
square. A swap doesn't move paint any distance. Add one swap per
misplaced tile.

Of the 720 ways to color the cube, only six can still beat 158.

| Coloring | OWRPGB | PORWGB | WORPGB | OWGPRB | PWROGB | ROGWPB |
|---|---|---|---|---|---|---|
| Lower bound | 155 | 156 | 156 | 157 | 157 | 157 |

From each position, try swapping on every square you can reach
without walking on your own color. Take a shortest walk to each
swap. Discard a position if its cost plus the new lower bound
exceeds 157. None of the six searches can finish. Allow 158 and
you can finish ROGWPB with 116 steps and 42 swaps, as in the scored game.

</details>

## Why does Space War end 7–0?

Look at the two pairs of horizontal bars. The lower bar in each
pair shows how many missiles you have left. Count at reset. Your
opponent has eight. You have seven, and that little green dot
leaving your ship is the eighth. Reset already pressed FIRE.
That missile travels straight up and down, well to the left of
the other ship.

Neither ship needs to move. Turn until you see your own nose pointing
down and to the right. Hold FIRE. Every remaining missile scores.
The regular test stops at 7–0, before the long wait for the clock.

That's the maximum you can score in default play. According to
[the game and scoring rules](https://1970sgaming.info/media/documents/atari-2600-space-war-manual.pdf),
you score by hitting your opponent in Game 1. There is no starbase
and neither side can reload until both empty their magazines.
EnvPool leaves the second joystick neutral, so that never happens.

We played through the end on all 30 openings with both controls.
Try `use_fire_reset=False` and `noop_max=0`. You get to aim that
first shot yourself. The same policy then wins 8–0.

## Would you leave a catch to the other worker in Lost Luggage?

The orange bag is about to fall straight into the left worker's hands.
There's another bag. What would you press?

| Horizontal position | 76 | 92 | 108 |
|---|---|---|---|
| A little way above you | | Orange | |
| At head height | Blue | Left worker | Right worker |

You have two moves to get both bags. Try it in EnvPool (Linux x86-64).

```python
import envpool
import numpy as np

from envpool.atari.heuristic import LostLuggage

player = LostLuggage()
env = envpool.make_gymnasium(player.task, seed=32140124, render_mode="rgb_array")
obs, _ = env.reset()
act = player.start()
for step in range(5650):
    obs = env.step(np.array([act(obs[0], step)]))[0]

photo = env.render()[0]  # See the two bags.
button = 4  # ALE joystick. Try 4 (left), 3 (right) or 0 (let go).
first = env.step(np.array([player.actions.index(button)]))[1]
second = env.step(np.array([0]))[1]  # Let go.
print(first + second)
env.close()
```

<details>
<summary>What happened over those eight frames?</summary>

| First move | Blue bag | Orange bag | Points paid |
|---|---|---|---:|
| Let go | Still falling | Caught | 43 |
| Right | Still falling | Still falling | 0 |
| Left | Caught by the left worker | Caught by the right worker | 86 |

One tap left moves both workers 16 pixels. The right worker ends up
where the left worker was. The game pays out on frames five and eight.
The player presses up-left here, which also gets both bags.

</details>

The player recognizes a moving bag from what's left of its handle and
body after two video frames have been pooled. From the last two sightings
it estimates how fast the bag is falling and whether it's headed left or
right. Say we press left now. How soon could **either worker** get a
hand to that bag? The player works this out for each of the nine buttons
and gives the lowest bag priority. Accounting for the gap between workers
made a big difference. The early player would sometimes run right up to
a bag and let it fall between them.

We used [the game's objective](https://atariage.com/manual_html_page.php?SoftwareID=1122)
and aimed to collect every suitcase intact. A damaged suitcase can lead
to a repeat wave and a higher score. Keep an eye on the spare suitcases
in the bottom left when comparing returns.

* Caught **2,125 bags every game** across all 30 fresh openings on
  each joystick. Verified each of 85 flights paid for exactly 25 bags.
  The reserve grew from three to six and never went down.
* **95,625 points** on screen and in episode return. Here the first
  flight pays three points per bag and the last pays 87. The manual
  gives four as the initial value.
* The last catch was at step 10,649–11,514. No new bags arrived over
  the rest of the 108,000-frame time limit. We didn't find a higher
  score with undamaged luggage. A maximum is unknown.
* Once we could catch every bag, we tuned to unload the last flight
  sooner. Mean decision count to the last catch fell from 11,640 to
  11,030 (about 41 seconds saved at 60 Hz). Compared timings on the
  same openings. Tried 100 more generations after the last speed gain.

## Can you ace the seventh in Miniature Golf?

It would take a stroke off this round. Try a bank from the left of
the screen to the flag on the right.

![Two ways through the seventh. Both first putts go under the wall on
the left, over the next wall and under the third. One continues around
a fifth wall before coming to rest.](seventh-map.png)

Follow the pale blue ball from the tee to the **white dot** where it
stops. From *either* lie, the same shot (amber) gets you to the flag.
The red gate is shown where it was at the first swing. We plotted
these tracks from actual frames and left gaps where we lost sight of
the ball against a wall for more than a frame.

Here's how to play both putts with `frame_skip=4`.

1. Hold right for two steps, down for 27, then right for 20. This
   runs the club up against the bottom rail.
2. Wait until the bottom of the red gate is on row 52, moving down.
   Press FIRE.
3. When the ball stops, hold down for 18 steps, then right for two.
   Wait for the bottom of the gate to reach row 61 on the way up.
   Press FIRE.

Use the newest 84 × 84 image. Row zero is the top. Read the solid
part of the gate (gray value 128) and ignore its faint edges.

| Hole | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Par | 4 | 3 | 4 | 4 | 4 | 3 | 7 | 3 | 4 | 36 |
| Our strokes | 1 | 1 | 1 | 1 | 1 | 1 | **2** | 1 | 1 | **10** |

That's the scorecard in all 60 full games (30 fresh openings on each
joystick). The final screen shows the
[cumulative strokes](https://atariage.com/manual_html_page.php?SoftwareLabelID=305),
10. The EnvPool return is the number of strokes under par, +26.

A nine-stroke round would need an ace here. We tried 885 bank
shots on each stick. None got the payout or reached the eighth
hole within 44.8 seconds of striking the ball. On two misses per
stick, we couldn't see where the ball stopped.

Here's the closest we got, measuring along the green around the
walls. Let the player take you to the tee. Set `noop_max=0` and
`use_fire_reset=False`. At step 955, try right for one step, down
for 28, right for 18, wait 29 and press FIRE. Count your first
move after reset as step zero. After finding this shot we went
100 search generations without improving it. We don't know if a
nine is possible.

## Tetris in two moves

You're at the ceiling. You get to choose the next two joystick
inputs, then you have to hold DOWN for five. Can you clear four
rows at once? Here's the top of your screen. The L (`@`) is falling
onto the stack (`#`). The next piece is a horizontal bar.

```text
...@......
.@@@......
###....#..
####...###
####.#####
####.#####
####.#####
####.#####
####.#####
.#######.#
```

Choose from LEFT, RIGHT, DOWN, FIRE (rotate) and letting go.

<details>
<summary>Play the two moves</summary>

**LEFT** slides the L out of the way just as it locks. **FIRE**
turns the *incoming* bar. Look down the fifth column. The bar
slides right in and your score goes from 27 to 37.

We played this position on both joysticks (seed 32140143, first
435 steps played as on the discrete stick). Of the 25 pairs of
inputs, this is the only one that works. It's still the only one
if you let the player press FIRE and left or right together. Try
FIRE first and the game ends on that very move.

</details>

Playing this high is deliberate. Shorter falls buy us more pieces in
the 30-minute game. We time gravity from the first fall, read the
stack from the picture on each piece and find a shortest path with
room to turn. You can follow the
[placement chart](../../envpool/atari/_tetris.py) with a joystick.

Watch for the skyline to repeat. In that time you've placed 80
pieces and cleared 32 lines (five quads), worth 62 points.

**At the 30-minute buzzer with no opening wait**

| Joystick | Steps per repeat | Four-line payouts per game | Final score |
|---|---:|---:|---:|
| Discrete | 456 | 294 | 3,646 |
| Continuous | 404 | 331 | 4,106 |

Here's one move that makes the faster continuous cycle playable.
Find the row starting `3340121336` in the player's chart. At
`v0*`, you've got the piece into place. Let gravity lock it.
We tried dropping it early (seed 31660). On the next input the
game ended at 63 points. Wait that extra beat and you're still
playing 40 inputs later, with another quad and 74 points.

We built our drop model from watching pieces fall and trying
joystick inputs. It was too optimistic about clears at the
ceiling. The next piece has to fit
**before** the line disappears. Watch at one TV frame per step.
On the frame that pays for a quad you can still see all four
rows. They vanish and the scoreboard catches up a frame later.
We put the spawn check first, searched again and bought enough
time for three more quads (previous score 4,069). We saw both
players reach the buzzer and checked the score on the TV.

The optimum is open. For context,
[a published Tetris heuristic](https://doi.org/10.1016/j.eswa.2025.127251)
scored 137.50 ± 40.30. We haven't established that its game settings
match ours.

## What happens at 999,500 in Asterix?

Watch the **next** catch. It's worth 500. You still have all your
lives, the score now reads zero and you get a **negative** reward.
Keep playing.

```sh
python examples/heuristic Asterix-v5 --seed 32140124 --episodes 1
```

On Linux, with either joystick, look for these milestones.

| After decision | What you can see | Episode return so far |
|---|---|---:|
| 25 | Eight little “50”s, one in each lane | 400 |
| 12,912 | First 999,500 | 999,500 |
| 12,920 | First rollover | 0 |
| 27,000 | Time limit after two rollovers | 398,500 |

How close was that to collecting everything? We counted the offers
in each lane, including ones that were visible for just one game
frame. The player collected 4,942 for **2,398,500 points**. Another
245 slid off, six disappeared when the title came up, and one was
still in play. Even at
[500 points apiece](https://atariage.com/manual_html_page.php?SoftwareID=2344),
that leaves at most 126,000 points on the table. So we got at least
95% of the value we saw. Playing differently changes what appears.
We don't know the highest achievable score.

You can also compare the time to 999,500 (51,648 frames here).
If you're comparing to [GDI's reported 999,999 in 100,000
frames](https://easychair.org/publications/preprint/w8wP/open#page=62),
check how the scores are counted. At that cutoff we had earned
2,195,500 and the return was 195,500.

To get all eight cauldrons, try planning backward. Find the last
place you could reach one before it leaves. Which other cauldrons
can you visit on the way there? Our player does this at each move,
also checking that the next three button presses take it safely past
the lyres. If it thinks it caught something, it remembers where.
A price should stay put. If the prize moves on, you can still chase it.

I also tried taking the controls from other players partway through
64 games. Both versions kept Asterix alive in all of them. The new
version earned 1,596,352 points on average in the time remaining.
The old one earned 1,598,297. So far the new player's advantage
is specific to playing the default game from the beginning.

## Try covering the next plane in Atlantis

```bash
python examples/heuristic Atlantis-v5 --seed 32140108 --episodes 1
```

On Linux, stop just before move 4,715. There's a ship flying to the
right. You can shoot it down with the **right** gun three moves from
now. What would you do with the **left** gun?

Try firing it now. You'll get **2,200 on move 4,726**. Here are the
returns on that step in four games where we changed just those two
button presses.

| Left gun now | Right gun later | Reward |
|---|---|---:|
| | | 0 |
| | Fire | 200 |
| Fire | | 2,000 |
| Fire | Fire | 2,200 |

The left round is in the air for 48 frames. It hits the *next*
attacker. By the time you can see the first four pixels of the
bandit at the right edge, you already have the points.

To play it by hand, watch row 9. When the ship is going right by
about six columns per move, tap left fire as it crosses column 28,
then right fire at 47. That's all our player could see when it made
the covering shot. You can
[try its other aiming marks](../../envpool/atari/_atlantis.py) too.
We found them by measuring where each gun's shots would cross each
kind of ship's path.

Either joystick earns **1,019,807 ± 9,877** across the 30 openings.
All 32 dusk bonuses in every game paid for the full seven buildings.
For a shorter test, play two of those days, check the 13,200 points
and count the buildings from their lights.

In an hour of play we got 2,007,700 to 2,045,900 on openings 1–4.
For comparison, Andrew Levine scored
[1,968,800 in his hour at the Atlantis championship](https://www.digitpress.com/library/magazines/video_games/video_games_mar83.pdf#page=76).
We still have an open question about the
[GDI result](https://easychair.org/publications/preprint/w8wP/open#page=54).
It lists 3,837,300. At 100,000 game frames our best was
950,500. We haven't seen a pattern of attacks that could pay that
quickly.

## Would you fire into the smoke in Atlantis II?

```bash
python examples/heuristic Atlantis2-v5 --seed 32140115 --episodes 1
```

On Linux, watch move 9,776, counting from zero. Follow the small
Bandit flying to the right on the third lane. It's gone offscreen.
There's still smoke on the bottom lane. Would you fire now?

<details>
<summary>Try both buttons</summary>

Tap **left + fire**. The Bandit is waiting for that lane to open.
It'll come back at the left edge, already firing at your city.

Play again, send a NOOP on that one move, then let the same player
continue. Watch the gun on the roof in the middle.

| | Bandit bounty | Roof at next dusk | City bonus |
| --- | --- | --- | --- |
| Fire now | 20 | Gun still there | 35 |
| Wait one move | 20 | Empty | 30 |

You can also try this on either stick with `noop_max=0` and
`use_fire_reset=False`. It's move 9,777 then. Both openings reach
the decision at game frame 39,108.

</details>

We traced the ships from gameplay photos. Each gray observation
combines two game frames, so a fast ship leaves a longer streak.
That lets us read its speed from one picture and time its return.
We measured each gun's reach by watching its shots too. There can be
two in the air. If we use one now, what other ships could get through?

On this opening either stick scores **14,000** in 30 minutes, including
45 full city bonuses. Try the first two waves in the regular test.
You can count the seven lit buildings yourself.

We haven't found a published 30-minute ALE score for the
[tournament game](https://www.atariage.com/features/atlantis2.php).
[Doug Leighty](https://www.ataricompendium.com/archives/interviews/doug_leighty/interview_doug_leighty.html)
recalls submitting a score of about 800 in the contest.

## How much is the last wall worth in Amidar?

Three gorillas, each a step down the same ladder. Hold DOWN for the
next 32 moves in all three games. Subtract the top score from the
one below it.

![Three views of the last stroke, before and after, with their score
displays. From the left, the stroke fills zero, one and two boxes.
The displays change from 3 to 4, 8 to 57, and 22 to 71.](last-wall.png)

You earn **1, 49, 49**. The first gorilla earns one point for the wall.
The second earns another 48 for filling the narrow box. The third fills
both boxes. Where's the second bonus?

<details>
<summary>Paint this wall on the released 1.3.0 wheel</summary>

Each player draws a different outline. When you take over, even the
enemy pixels line up across the games. Set `render_mode="rgb_array"` and use
`pool.render(np.arange(3, dtype=np.int32))` to see all three.

```python
from contextlib import closing

import envpool
import numpy as np

up, right, left, down = range(2, 6)


def walls(first, west, south=0):
    holds = [68, west, south, 79 - west - south, 20, 9, 2]
    path = [first, left, down, right, up, left, down]
    walk = np.repeat(path, holds).astype(np.int32)
    for t in (144, 176):
        walk[t : t + 2] += 4  # Press FIRE while moving.
    return walk


paths = walls(down, 8), walls(down, 20), walls(up, 25, 16)
pool = envpool.make_gymnasium("Amidar-v5", num_envs=3, noop_max=0)
with closing(pool):
    pool.reset()
    for move in np.column_stack(paths):
        pool.step(move)
    held = np.full(3, down, np.int32)
    print(sum(pool.step(held)[1] for _ in range(32)))
```

</details>

I planned the route so boxes could have different closing strokes.
The corner boxes also decide when the six patrollers
[turn into chickens](https://atariage.com/manual_html_page.php?SoftwareID=817).
I timed them at the junctions and looked for a last corner that would
let the gorilla catch all six with a street still left to paint.

Try `python examples/heuristic Amidar-v5 --episodes 1`. To follow
[the route](../../envpool/atari/_amidar.py), label the horizontal
streets A to F from the top. The wall in the picture runs from C29
to D29. Watch the guard patrol the perimeter. When it leaves the top-left
corner, start counting moves to time your button presses. The player
also checks its position after each move. If it misses a turn, it
steers back onto the road.

That steering mattered even on the first maze. On four development
starts, relying on estimated walking speed alone earned 2–7 points.
Of the two-route variants I tried, the strongest kept the first two
and got 8,507–8,639 points.

With all three, both sticks cleared **16 mazes** with all three lives
intact on all 31 test starts. The final scoreboard agreed with the
return in every game. If you're reading the score *during* play,
check one game frame later. In the zero-wait game I checked all
1,824 payouts and the new digits first appeared one frame after
each reward.

The [regular test](../../envpool/atari/heuristic_test.py) runs through
the first +48 bonus on each stick. At that point we have 81 points, all
three lives and a blue bottom-right box. Disable the red button and
you get 13 points, two lives and an empty box on every opening.

## Would you take the last pin?

You've just bowled nine strikes. You need **262** to beat
[MEME's NoFrameskip score](https://arxiv.org/pdf/2209.07550#page=33).
Here are three ways you can finish.

| How we played the tenth | Terminal reward | Return |
|---|---:|---:|
| Rolled another strike | +30 | 240 |
| Knocked down nine and took the spare | +20 | 259 |
| Knocked down nine and missed | **+28** | **267** |

Once you've knocked down nine, the screen says **239**. Want
those last 28 points? Leave the pin standing.
[Normally you'd get bonus rolls for a spare or strike](https://www.digitpress.com/library/manuals/atari2600/bowling.pdf).
Here ALE ends the game before they happen. The miss pays 19 for the
pending strike and nine for the last frame. A spare pays 20 for
the pending strike and leaves the last frame unscored.

You can account for all 267 points. Frames 1–7 are worth at most
210. With an open tenth, the last three can pay at most 29, 19
and 9. Clearing the rack leaves the tenth unscored. Frames eight
and nine then cap at 30 and 20, and can't both max out. A 30 would
take three final strikes and leave the ninth unscored too.
So **259** is the best you can do if you want all the pins.

Here's how to repeat a strike. Move up for 24 game frames, serve,
then press up as the ball crosses column 94 (column 49 in gray).
Throw every eight seconds. For nine pins, stand two pixels lower,
release 16 frames later and use the very same aiming mark.

**Want the full 300?** Move up for the usual 24 frames, serve
and hook. Do it on all three rolls in the tenth. Here's what we saw on Stella,
starting with the ball in hand and no opening wait.

| Strike | Score on TV | Which frame just paid? | ALE return |
|---|---:|---|---:|
| Ninth | 210 | Seventh | 210 |
| Tenth | 240 | Eighth | **240. Episode ends.** |
| Eleventh | 270 | Ninth | |
| Twelfth | **300** | Tenth | |

Count the twelve X's on the final screen. On Stella our player
hooked each ball four game frames earlier. I tried replaying the
exact EnvPool button presses, then bowling the two bonus balls.
That also scored 300.

If you get **257** instead, look at the first frame on your
scorecard. With the default reset, FIRE has already served the
ball. On waits 9–24, even trying both directions of hook on every
available frame left at least one pin. A spare and the same run of
strikes from there give us 257. That's the best score **assuming one
hook per ball**.

Can you bend the ball twice? On wait 9, I tried 674 combinations per
stick. In each, once the ball could be steered, the first up or down
press predicted the whole shot through pinfall. Try pressing down
against the gutter. The ball still looks like it's going straight.
Now press up. It won't turn. Try that same up press on its own and it
will.

Set `use_fire_reset=False` and you can get 267 on **all 31**
openings with 0–30 startup frames.
Try `python examples/heuristic Bowling-v5 --episodes 1`. With the
default reset, the mean is **261.67 ± 4.99**.

## Other games

| Game | Return | Outcome across all 30 openings in each action mode |
|---|---:|---|
| Basic Math | 9 | Answers every problem it gets to play |
| Human Cannonball | 7 | Hits every shot it gets to aim |
| Freeway | 34 | Completes 34 trips with no visible knockback |
| Boxing | +100 | Scores a 100–0 knockout in under 16 seconds |
| [Surround](#how-much-room-have-i-left-myself-in-surround) | +10 | Wins all ten rounds |
| [Othello](#why-did-i-play-b3-in-othello) | +64 | Ends with a white disc on every square |
| Video Checkers | +1 | Takes every white piece |
| Hangman | +1 | Fills in every blank |
| Word Zapper | 3 | Correctly spells all three words from memory |
| 3D Tic-Tac-Toe | +1 | Completes a line of four X's before the computer |

Why does Basic Math score one point less by default? Watch the first
sum. Reset presses FIRE with the answer still blank. Turn off
`use_fire_reset` to play all ten. Try entering a wrong tens digit,
then let the policy finish that sum. It reads the underline to find
the cursor and corrects both digits before submitting.

In Human Cannonball the policy reads the muzzle speed, aims a high arc
and adjusts the cannon one or ten degrees at a time. It wins 7–0 when
FIRE is the first input after reset. With any preceding no-ops, reset
fires the opening shot at 43 mph and 30°. It flies past the tank, and
the policy hits all seven remaining shots for 7–1.

To check the arc, note the speed and elevation at FIRE. For example,
at 32 mph we hit at 62°, and at 39 mph we hit at 73°. The tank has
width, so several angles can work. The
[manual](https://1970sgaming.info/media/documents/atari-2600-human-cannonball-manual.pdf#page=3)
explains how to read the controls and score.

In 3D Tic-Tac-Toe, look for two open lines that cross on an
empty square. If we have two Xs on one line and one on the other,
where should we play? Add a second X to the weaker line. Leave the
intersection **empty**. If both lines are still open on our next
turn, playing there threatens two finishes at once.

Why check the board *and* the return? Try a 28-frame no-op opening
with [this older player](https://github.com/sail-sg/envpool/blob/f22d2f105476bd930fcd1076db83424b673ffdc0/envpool/atari/_board.py).
Watch the second row of the top board. While the cursor blinks, it
alternates between `X·XX` and `XXXX`. At game over (frame 1,203),
all four disappear and ALE 0.12.1 returns −1.

On the same start with the new player, look one row up. At frame 883, we get
`XXXX` and +1. We checked both on the **last frame** of all 122
games (31 no-op and 30 default openings per stick). With a 30-frame
no-op opening, the old player drew. The longest game now takes 19.6
seconds, including the opening.

In Freeway the chicken makes it across 34 times in every opening.
The counter goes up once per trip. The player looks for the chicken
on the bottom curb, then plans its next trip with the same
[crossing search](../../envpool/atari/_paths.py) that Alien uses on
its bonus level. If it gets knocked back, it finds the chicken's wing
in the new picture and plans from there.

You can reproduce its three cutouts. Take two runs of 36 steps and stack
the unscaled channel-first observations into `road` (NOOP) and `walk` (UP).
Set `frame_skip=1`,
`noop_max=0` and `use_fire_reset=False`. Number the reset picture 0.

```python
def ink(a, b):
    return np.packbits((a != b).any(axis=0)).tobytes().hex()


for t in (8, 10):
    bird = np.s_[t, :, 187 - t : 195 - t, 44:51]
    print(ink(walk[bird], road[bird]))

print(ink(road[36, :, 91:101, 122:130], road[0, :, 91:101, 50:51]))
```

Those two poses are what let the chicken slip past a tire. Both
simpler footprints I tried missed crossings. Follow a car in each
lane to measure its speed. From the top lane to the bottom, cars
move one pixel every 5, 4, 3, 2, 1, 1, 2, 3, 4 and 5 frames. The
first five go left.

Did the bird get hit? Start counting when its feet first leave
the curb. Allow it one pixel per frame of up or down input. Check
the predictions against the beak as it reappears between cars, and
see if it scores on time. They held for all 4,148 crossings. Try
holding UP on a zero-wait start. It scores 21 times. Only five trips
go as predicted, and you can see the chicken get knocked back.

My earlier argument against a 35th point used ALE's internal
collision detector. The model you can measure above also predicts
34. I haven't ruled out a faster route that takes a hit.

Pause Boxing when the score goes up, then step back one decision.
On opening waits 0–7, we counted 400 scoring punches. In 392 of
those *preceding* images, the fighters' outer edges were 13–14
columns apart. By the time the score changed, the most common width
was 12. The player starts punching within 14 columns.

The [Boxing manual](https://www.atariage.com/manual_html_page.php?SoftwareLabelID=45)
and [game description](https://www.gamesdatabase.org/game/atari-2600/boxing)
we read suggest cornering the opponent and alternating punches. We
measured when to move and punch in our own games.

Wait 14 frames before taking over and try to spot your first checker.
The flashing cursor covers it. Our player used to sit there waiting
for a legal move. Accounting for that one man took it from 15 wins
to 31 in the 31 no-op openings.

To check the reading, we played until we'd seen every prompt. We
let the player take over when each word flashed on screen. It
spelled all 31 five- and six-letter words correctly. In CI we check
each completed word against what the game actually showed.

### What counts as a win in Video Checkers?

Try this endgame on a board. Number rows from the top and columns
from the left. White has men at (4,1) and (7,8). Black has men at
(2,7), (5,2) and (6,3). We just finished a jump with our king at
(8,7). Where can White go?

We reached this position by ranking a blocked opponent above a
final capture in our search. With no opening waits it came up after
about two minutes. White never moved again. We got no point or
game-over signal, even if we pressed FIRE every four steps from
then until the 30-minute limit.

Play the regular player from that same start. It will capture the
last white piece. We see that capture and a point in all 122 scored
games, after 92 to 187 seconds of play. It looks six moves ahead,
counting both sides' moves. If the next player has to take a piece,
it follows the exchange too.

### What can I guess from one letter in Hangman?

Start a game on a fresh console. Watch the second blank fill in
when we guess R. Why do we move the dial to B next? `BR` fits
`_R___`. `ER` would also fit, but we've already tried E.

Each time a blank fills in, we write down the letter we played.
We'll miss three times (P, C and T) before we get `BRO__`.
Then the pair `OW` puts W first in line.

When there's no clue we try letters we see more often in our games.
Count how many of these words have an E — it'll be our first guess
after A. BRING, BROWN, CAP, CAREER, CHOOSE, DECENT, OPAQUE, PLAY,
PLEASE, PRETTY, QUEST and RADAR. These are from repeat games at
all four levels. We've solved all twelve. We don't know how well
we'd do on a new word.

### Am I spelling the right word?

In [Word Zapper](https://atariage.com/manual_html_page.php?SoftwareLabelID=599),
pause when the word flashes. Take a photo of the bottom line.
When the word is done, compare the line with your photo.
We did this for all 366 words spelled in the score comparison.
Every letter matched, down to the shape of the pixels.

If the word is RANDOM, try moving towards M as soon as you hit O.
A hit stops the scrolling for about half a second, but the ship can
still move. If M slips past, you have to wait another 7.2 seconds for
it to come around again.

### How much room have I left myself in Surround?

Start with one NOOP and the default opening buttons. Look at frame
3,550 in round two. We're against the bottom wall. Left takes
us toward red. Count the squares each of us could reach first
if I took that turn. Give ties to red.

| Turn | Ours | Red's | Who scored the next point? |
| --- | ---: | ---: | --- |
| Right | 287 | 214 | Us, at frame 5,123 |
| Left | 3 | 498 | Red, at frame 4,088 |

I played that opening twice, taking each turn, then handing control
back to the player once the head moved. Frames are as in
[Replay the same opening](#replay-the-same-opening). The player
counts territory on every change of the trails. Once it has
twice as much space as red, it starts steering to close red in.

### Why did I play B3 in Othello?

Open with 16 NOOPs and play. Try again with zero, both times
without automatic FIRE. Read A1 at the top left.

| Opening | Us | Black | Us | Black | Us |
| --- | --- | --- | --- | --- | --- |
| 16 | D3 | C3 | C4 | C5 | **B3** |
| 0 | D3 | C3 | C4 | E3 | **C2** |

Either way, the last disc flips and the board is all white.
The player searches for such a line each time it sees a finished
board. It prefers to force Black's hand, including cases where
two likely replies leave mirror images. To see when Black has
finished, it waits for the board to match a legal reply down to
the last flipped disc.

I [estimated which squares Black likes](atari_sources.md#what-can-i-check-on-the-screen)
by playing it. The search can miss a win, both because of that
estimate and because it tries at most 1,024 placements per turn.
When it can't find a sweep, it goes for corners and limits the
number of legal replies.

## Can you find mate in the Video Chess game?

Here's the board from one of our games. It's White's turn (capitals).
There's mate in one.

```text
8   . r . q . b n r
7   p . N . . k p p
6   p . . . . . . .
5   . . . . . . . .
4   . . . . Q . . .
3   P . . . . . . .
2   . P P . . P P P
1   R . B . K . N R
    a b c d e f g h
```

<details>
<summary>Solution and full game</summary>

**15. Qe6#**. The c7 knight protects her. The three friendly pieces
around the king block its way out.

```text
1. d4 d5 2. Nc3 Nc6 3. e4 dxe4 4. d5 Nb4 5. a3 Na6 6. Bb5+ Bd7
7. Bxa6 bxa6 8. Qe2 e5 9. dxe6 Bc6 10. exf7+ Kxf7 11. Qc4+ Bd5
12. Nxd5 Rb8 13. Nxc7+ Kg6 14. Qxe4+ Kf7 15. Qe6#
```

Watch the e-pawn vanish on move nine. We move diagonally to an *empty*
square and take it en passant.

</details>

[VideoChess](../../envpool/atari/_chess.py) uses an opening book for the
default opponent and level. It watches the piece blink after each reply,
then carries its own piece across the board. With this book it achieved
the objective of the game, checkmate, for a return of **+1 on all 30
starts**, in 2,132–2,141 steps on either joystick. It expects these
replies and will wait if you hand it a different game. There are many
winning lines. We used Stockfish 16 to try openings against the console
during development.

The CI test checks for the occupied squares of the mating position
before the board goes blank. For all 60 games we also verified the full
position, including piece types and colors. Starting from each observed
board, we enumerated legal move pairs with python-chess and looked for
the resulting boards in the gray observations. This recovered the game
above, right through checkmate, without consulting the player's book.

## Hit the same color twice in Carnival

Watch the wheel above the targets as the score changes. Two hits on the
same color pay an extra 600. The color when you press fire can be quite
different. Animals shot between pipe hits don't break the chain.

[The player](../../envpool/atari/_carnival.py) uses the moving shelf as
a clock. A double image of an animal tells it the shelf moved between
the two frames in an observation. It aims at the end of a spoke and
predicts the color that will be on screen when it scores. We checked
these predictions against 1,949 real shots.

Try the default FIRE reset with a 17-frame wait. We used to
collect 50 points for each of 39 spare bullets after the last
target fell. Freeing up some shots for animals gave us 15 more
60-point hits and eight more 40s on this start. We cashed in
32 bullets and finished on **10,320**.

Both sticks cleared the gallery on every start. They averaged
10,356 across the 30 default starts and 10,400 with manual openings.
ALE still ends the game during the payout. We haven’t seen a second rack.

The previous player had also cleared the gallery on every start
(9,654 on average with the FIRE reset). We tried 116 distinct
shot sequences in qualifying without an improvement before we
learned to make better use of the spare bullets. These scores
don’t establish a ceiling.

## Why do seven Earthworld clues pay five points?

```sh
python -m examples.heuristic Earthworld-v5 --episodes 1 --atari-steps 4000
```

Watch the middle of the screen as you leave a room. On the sixth
rainbow page, can you recognize the two objects you carried earlier?

![Seven clues in order. The return stays at three on the fourth page
and at five on the seventh. Both pictures on page six match items in
the earlier inventory.](rainbow-clues.png)

These are pictures from the test’s zero-wait game. The left column
shows the ink on a light background. I missed `5 3` and `27 2` at
first because I only saved a picture when I scored.

You can try those two puzzles right at the start. Use the shelves to
identify the pieces. Count from 0 across the top row. On the third
row, skip the door and zodiac sign to reach pieces 12 to 14.

| Where to leave the pieces | What you'll read | Reward |
| --- | --- | ---: |
| Leave 12 in Scorpio, 13 in Libra and 14 in Virgo | `5 3` | 0 |
| After reading that page, leave 11 in Taurus and both 0 and 9 in Aries | `27 2` | 0 |

Walk through a door after the last drop. Any of the six orders works
for the second puzzle. Leave out one piece, or skip reading the first
page, and the same walk doesn't produce `27 2`.

Watch the river crossing in Aquarius. Before jumping, the player
compares two views of each current to see how far the rafts will
move while it's in the air.

The test recognizes the pictures from the pockets and the numbers
from earlier clues in the same game. In the zero-wait test you can
read `27 2` at decision 2,549 (2 minutes 50 seconds). An earlier
route already had five points too. It took another 41 seconds to
reach that clue.

The [source notes](atari_sources.md) document a previous player that
used a walkthrough. I started over from the opening room. This route
earns five points on every opening tested. After page seven the player
waits in the next room until time runs out. I haven't found the ending.

## Where should I stand on set point?

Watch orange's feet as blue serves. They take one stride toward
the net and nine diagonally toward the right post, then stand still.
The game [swings the racket for them](https://atariage.com/manual_html_page.php?SoftwareLabelID=555).
In all 30 of our sets blue never got a racket on that return.

You can play the same shot on the second point of each receiving
game. There's also a deep return in the [playbook](../../envpool/atari/_tennis.py).
Watch the far server's shoulders. If they're already moving as
the ball comes off the racket, leave for the right corner one stride
early, then cut left across the ball.

The result was a **perfect set** on all 30 openings with both sticks.
Every rally won, every set 6–0, return +24. That takes the fewest
points possible to win a set (four per game, six games). We also
played five consecutive sets on each of 30 consoles, resetting
without reseeding. All 150 of those sets finished 6–0 with +24.

## Which stick won in Turmoil?

Try seed 18271 with [the player in the test](../../envpool/atari/_turmoil.py).
With a 30-frame opening wait, you can see the problem with ranking
these two games by their EnvPool returns.

| Stick | EnvPool return | Prizes touched | Final score on screen |
|---|---:|---:|---:|
| Discrete | 67,200 | 355 | 467,200 |
| Continuous | 57,170 | 424 | 557,070 |

Watch the second lane. With the continuous stick, at game frame
372 you reach the first ring and earn 800 points. The board still
reads 120. When it reaches 920 at frame 451, you've already earned
another 10 points.

The five-digit counter rolls over four times with the discrete stick
and five times with the continuous stick. To count awarded points
across rollovers, add `(r + 50000) % 100000 - 50000` for each
unclipped reward `r`. This keeps small losses negative. Read the
board itself for the final score. Here 100 points were still being
counted on the last frame of the continuous game.

On the [30 default opening waits](#replay-the-same-opening), the two
metrics picked opposite winners in every pair of games.

| Stick | Mean return | On-screen score (mean ± SD) | Prizes touched per game |
|---|---:|---:|---:|
| Discrete | 70,039 | 470,029 ± 2,428 | 354–362 |
| Continuous | 56,474 | 556,470 ± 1,425 | 421–427 |

All 60 games ran the full 27,000 decisions. We also counted the prizes
the ship visibly touched. Eight times in the continuous games a ring
vanished at the edge while we were flying up the center. We got 790
points. Those awards are in the scores. We excluded them from the
touch counts.

[Atari Compendium](https://www.ataricompendium.com/game_library/high_scores/high_scores_vcs.html)
lists a console high score of 153,090, under different conditions.
The best possible score here is unknown.

We tuned for awarded points on these same 30 opening waits. To keep
a change, the average had to rise without the minimum falling, first
on four development starts and then across all 30. After the last gain
on each stick, 105 more changes produced new play. None passed that test.

Watch for a tank just about to reach the wall. You have a clear shot at
[its unarmored rear](https://atariage.com/manual_html_page.php?SoftwareID=1420).
By the time your bullet arrives, you'll be firing into its front.
Our pilot lets it pass again and plans where to be for the next shot.

```sh
bazel test //envpool/atari:heuristic_test --test_filter='*bank_prize*'
```

## Would you turn the car around?

One of these detectives is on the wrong street. Both clocks read
2:44 and both scores still read 1,100. Which jump earned 15,000?

![Both jumped. Only the street on the right ends in a yellow barricade.](cash-window.png)

Where did we find the cash? Use our map. Each mark between barricades
is a block. Hold ↑ at A or B to cross to the matching alley.

```text
          Police                Bank                  Gun
           +25k                 +20k                  +5k
             │                    │                    │
  ║ A──?──·──●──B──?──·──?──·──?──●──?──·──?──·──?──·──● ║

  ║ ●──·──·──B──·──·──·──●──?──A──·──·──● ║
    │                    │              │
 Arrest              Gun store        Cash
  +25k                 +10k           +15k
```

We used the [booklet map](https://www.digitpress.com/library/manuals/atari2600/private%20eye.pdf#page=2)
for our first policy. To plan a quicker patrol we drove up and down
both streets. At each marked window we tried the same approach twice.
Pressing FIRE earned the reward. Each ? paid 100.

<details>
<summary>Look along the road</summary>

See the yellow barricade on the right? That's the cash window at the
end of the street. Get the cash first, via A, and you can bank it on
the way to the gun. With no opening wait that saved us 180 decisions.

At A we thought we'd turned because the car narrowed to six dark
pixels. But look at tire height (row 67). All six are still on the
road. We replayed the turn one TV frame at a time. Holding ↑ for one
extra frame got us to the cash window. Every other button press matched.

</details>

### Back to the precinct

Think you still have Le Fiend? His hat is lit in both games.

![One step ago the hat in game B was missing.](yellow-hat.png)

In B we skipped a jump. A dagger hit, we lost 25,000 and his hat
started blinking. Turn left and you can catch him again for +25,000.

Count the last reward. The screen still reads 76,800 as you receive
25,000 for the booking. That's **101,800** including your starting
1,000, matching the human record listed in [GDI](https://easychair.org/publications/preprint/w8wP/open#page=60).

<details>
<summary>Try both mistakes</summary>

Now let the [player](../../envpool/atari/_detective.py) look where it
is after you miss a press. On Linux x86-64 it found the alley again
and finished nine decisions late. Letting Le Fiend escape cost 76.
Both patrols still earned the full episode return of **100,800**.

```python
from envpool.atari._controller import NOOP, RIGHT
from envpool.atari.heuristic import PrivateEye


def miss_a_press(when, substitute):
    car = PrivateEye()

    def drive(obs, step):
        buttons = car(obs, step)
        if step == when:
            buttons.fill(substitute)
        return buttons

    return car.evaluate([8347], drive)[0]


print(*PrivateEye().evaluate([8347]))
print(miss_a_press(125, NOOP))
print(miss_a_press(1881, RIGHT))
```

</details>

## Can I follow your 99-point route in Haunted House?

You're across the hall from the front door, 92 game frames in. You've
made the same moves in both houses, right down to the moment you lit
the match. In which house have you just picked up a piece of the urn?

![Two observations at the same shelf. A small mark between the floor
and life counters appears only in the game on the left.](two-houses.png)

<details>
<summary>In which house would you stay on the first floor?</summary>

**The left one.** Look just to the left of your nine lives. The shard
in your inventory accounts for all five pixels that differ between
these pictures. That find is a clue to check the room to the south next.
You can collect all three pieces on this floor.

On the right you'll need to climb. There's one piece on each of floors
2, 3 and 4. Replay either house's winning moves in the other, then
wait, and you'll score −1 in 2,400 game frames. Let the player see
where it's going and it gets **99 in both**, on either input.

To deal those two houses for your own player, use
`noop_max=0, use_fire_reset=False`. The first is on a fresh console.
For the second, wait 48 game frames at the entrance and reset.

</details>

**Did you beat that with a score of 100?** Read your finish photo.
[Atari scores you](https://atari.com/pages/hauntedhouse) on matches
used and lives left. Pass the native RGB photo to
`HauntedHouse.read_result(photo)`. A default game returns 100 with
`(1, 9)`. You'll get 99 with the same result when you light that first
match yourself.

Rematches can still cost lives or require more matches.

## Who has the first shot in Double Dunk?

You're Green. White has the ball in both of these openings. Try to
stop the first shot. To replay these two games, use
[this version of the player](https://github.com/sail-sg/envpool/blob/3fef1323dc4847b43aac0ed4eaf8a92f39717433/envpool/atari/_basketball.py).

```sh
python examples/heuristic DoubleDunk-v5 --seed 38332 --episodes 1
python examples/heuristic DoubleDunk-v5 --seed 8347 --episodes 1
```

| Seed | Opening wait in game frames | First basket | Green–White | Episode return |
| ---: | ---: | :--- | ---: | ---: |
| 38332 | 20 | Green | 24–0 | 24 |
| 8347 | 21 | White | 24–2 | 22 |

Watch the ball over the paint. Green jumps to block at the same
decision in both games. In the first, the ball comes back down and
**CLEAR THE BALL!** appears. In the second, White scores and Green
has to inbound from the end line.

Once you're clear to shoot, dribble up the right side, cut left
toward the hoop and release the shot on the way up. You can try
other plays from [the playbook](https://www.atariage.com/2600/manuals_old/double_dunk.html).

To check your return, subtract White's final score from Green's.
Count both payments for each basket. In the second game, the two
−1 rewards arrive eight decisions apart. For comparison,
[R2D2 with Retrace](https://proceedings.mlr.press/v119/badia20a/badia20a-supp.pdf#page=17)
averaged a margin of 24.

## Where did my 255 points go in Entombed?

Watch the **bottom right** of your screen as the score goes from 55
to 56 for the third time. You've cleared your 256th
[section](https://www.ataricompendium.com/archives/manuals/vcs/entombed.pdf#page=3).
ALE gives you **−255** on that step. You can reproduce this in EnvPool
or Gymnasium. Here's what I get taking the first move, on either stick.

![Score on sections 255 and 256. Yellow digits advance from 55 to 56.](section-256.png)

| Decisions played | TV score | Reward at rollover | Sections cleared | Return so far |
| ---: | ---: | ---: | ---: | ---: |
| 14,189 | 56 | −255 | 256 | 0 |
| 26,477 | 12 | −255 | 512 | 0 |
| 27,000 (time limit) | 22 | — | 522 | 10 |

The screen counts modulo 100. The running sum of rewards falls back
to zero every 256 sections. If you train an agent, check how far it
got as well as its return. Try saving the scoreboard from two
consecutive sections at each rollover.

```python
from contextlib import closing
from itertools import count

import cv2
import envpool
from envpool.atari.heuristic import Entombed

play = Entombed()
env = envpool.make_gymnasium(
    play.task, noop_max=0, use_fire_reset=False, render_mode="rgb_array"
)
with closing(env):
    obs, _ = env.reset()
    score, previous = 0, None
    for i in count():
        obs, reward, end, limit, _ = env.step(play(obs, i))
        points = reward.item()
        if points:
            score += points
            digits = env.render()[0, 191:203, 101:125, ::-1].copy()
            if points < 0 and previous is not None:
                print(i + 1, points, score)
                pair = cv2.hconcat([previous, digits])
                cv2.imwrite(
                    f"rollover-{i + 1}.png",
                    cv2.resize(pair, (384, 96), interpolation=cv2.INTER_NEAREST),
                )
            previous = digits
        if end.item() or limit.item():
            print(i + 1, score)
            break
```

This gives you the first move. With a default reset, any sections
credited during reset are already on the TV and won't count again
in your return.

To steer, try counting how many walls you'd have to dig through to
reach the flashing bar. Check the number at **bottom left**. Can you
afford that path? Can you get there before the top of the screen
overtakes you? Watch where your shovel lands, too. If you strike an
open square you'll build a wall there. Accounting for the step we
take as we dig saved a game where we used to die on section 138.

## Would you double with 990 chips?

Here's a whole [Blackjack](https://atariage.com/manual_html_page.php?SoftwareID=869)
win with the regular player. Let one TV frame go by at startup.
On this opening it earns 800 and the game ends showing 1,000.

```python
from envpool.atari.heuristic import Blackjack

player = Blackjack(continuous=True)
player.env_options = dict(player.env_options, noop_max=1)
print(player.evaluate([1]))
```

Try playing the last two hands yourself. You may hit, stay or
double your bet and take exactly one more card.

| Chips left | Bet | Your cards | Dealer shows |
| ---: | ---: | --- | ---: |
| 940 | 25 | 3, 8 | 8 |
| 990 | 10 | 2, 10 | 10 |

<details>
<summary>See how the player gets to 1,000</summary>

Double on the first. You win 50. Can you see why the second double
can't help, even if you don't know the dealer's odds? Consider the
possible payouts for the same draw. You can just hit and stand.
You'd reach 1,000 on the same wins and lose less on every loss. In the actual game you hit, draw an ace and
get to hit *again*. The seven makes 20. You win the last ten chips.

What if you do double? We tried it. Same ace. You lose twenty on
this hand. You can still win the game. We got to 1,000 with a six-card
hand 79 game seconds later.

On that second win the gray player read **1888**. The TV showed 999
then 1,000. Keep the brighter of each pair of pixels and the zeros
still have strokes from the nines. Which digit can tell you who won?
Watch the thousands place. It's blank until you break the bank.

</details>

Why bet just ten? That's all it'll pay. Earlier in this same game,
with 603 in hand, it bets a single chip. Even if it lost a double,
it'd still have 601 of its chips. It also sets aside
winnings on the way to 600. Try the two seats in the
[regular test](../../envpool/atari/heuristic_test.py). With 237 it'll
bet the limit of 25. With 375 it bets 15. It's already confirmed a
balance of 400 there and saved seven eighths of it (350). Of the
remaining 25 it will risk five eighths, rounded down. Losing
a double would still dip five chips into those savings.

Include losses when comparing strategies. This player can still go
broke. Plenty of different seeds give it the same deals.

## Which hand needs another look?

Try reading the dealer's cards from the gray image the player sees.
In this game it's been betting the limit. With 956 chips, it's 44
away from winning. Its last two hands both start with 13 (a ten-valued card and a three).
With that hand, the player stands if the dealer shows 2–6 and hits
otherwise.

I'll show you **one pixel** of the dealer's card from each hand,
`obs[-1, 2, 26]`. Here are the card values that can print that shade
of gray. You can peek at one more pixel in **one** hand. Which?

| Your bet | Pixel value | Dealer could be showing |
| ---: | ---: | --- |
| 25 | 188 | 4, 5 or 6 |
| 19 | 106 | 2, 3, 7, 8, 9 or 10 |

<details>
<summary>See the hands</summary>

Spend your peek on the **last** hand. Two pixels to the left,
`obs[-1, 2, 24]` reads 101. That leaves 8 or 9. You can now play
both hands without identifying either upcard.

![The two actual bets, each with an enlargement of the agent’s view
of the dealer’s card. The three readings are boxed in gold.](last-chip.png)

Stand on the first. You collect 25 when the dealer busts. If you draw,
you get a jack and bust. Hit on the second. The seven brings you to 20
and beats the dealer's 18. **The TV shows 1,000 and the game ends.**
Doubling also wins this last hand, but it risks 38 to collect the same 19.

To replay these two hands, keep betting the limit or enough to win.
This printed a return of 800 and `broke_bank` on Linux x64. Make sure to
include losses when comparing scores. Usually these bets leave us broke.

```python
from envpool.atari.heuristic import Blackjack, BreakTheBank


class BigBets(Blackjack):
    wager = BreakTheBank.wager


player = BigBets(continuous=True)
player.env_options = dict(
    player.env_options, noop_max=1, repeat_action_probability=0.25
)
print(player.evaluate([9753128]))
```

</details>

Both players count the cards on the felt. Ties lose.
With five cards and a soft 21, **hit**. There's no card that can bust you,
and drawing your sixth pays immediately.

To see why `BreakTheBank` takes more risks, imagine playing this game
on paper, reshuffling between hands, with no clock. You can solve every
hand, then every wager from every bankroll. Even with the best play, the
chance of turning 200 into 1,000 is about **1.1%**. With only 200 chips,
I'd take a fair coin flip to double my money or lose everything.
At 999, I'd be giving up a near-certain win.

## Why would I double on fourteen?

You're playing [Casino](https://atariage.com/manual_html_page.php?SoftwareID=909).
You have 550 chips, you've bet 180 and split your tens. Now you have
14 and 19 against a five. You could be back above your original 1,000
chips by the end of this round. Which hand would you double?

With two cards, as long as you can afford to double, the left stop on
the dial reads DBLE. **You can't stand.** Hit on 14 and you'll also have to draw on
19. Double on 14 and you can't afford to double again. **Now you can
stand on 19.** In our game the 14 drew a seven, both hands won and we
collected 540. When deciding whether to split or double, the player
prices both hands together. Buying insurance can change the menu too.

To play a new game, run `python examples/heuristic Casino-v5 --continuous`.
The default discrete buttons in Casino and Blackjack are NOOP, FIRE,
UP and DOWN. None of them turn the paddle.

Try placing the same bet with two controllers. Start a fresh `Casino-v5`
with `seed=0`, `noop_max=0` and `use_fire_reset=False`. Wait two steps,
press FIRE once and wait 47 steps. You have a four and an eight against
a two. The button reads **DBLE**.

- With the default buttons, hold UP for eight steps, DOWN for seven,
  then wait two. You're still on DBLE. Press FIRE and you double.
- With all 18 buttons (`full_action_space=True`), hold RIGHT for three
  steps and wait fourteen. The button now reads **HIT**. Press FIRE
  to draw a two. With three cards you can stand.

We stood on 14 and lost our 80-chip bet. Doubling cost us 160.

## Can you still get 114,000?

In both Pitfall! pictures you have 110,000 points and 69 seconds.
There's one gold bar left, worth 4,000. **In which picture can you
still finish with a perfect score?** You play from the gray pixels
in the bottom row.

![In A, Harry stands to the right of a log rolling across the top
rung. In B, he's facing the same log on his way down the ladder.
The score and both spare lives are unchanged.](last-point.png)

<details>
<summary>See the move and what it buys you</summary>

Only A. Tap **right**. By the time you turn back, the log has
cleared the rung. Look at the outlined square. A passing log
darkens that patch of grass. Harry checks it whenever he takes
a tunnel under rolling logs.

Press down-left in A and you get B. We replayed the game to B
and tried all 18 buttons. Every one lost a point on the very next
game frame. You can still get all 32 treasures. You even reach
the last bar on the same frame as the perfect run, with both
spare lives. The score reads 113,999.

</details>

Here's a way to find every treasure yourself. Walk left and watch
the leftmost tree. When the left edge of its trunk shifts from
TV column 24 to 32, go two more rooms left for a prize.
In one circuit of all 255
screens, this sign predicted all 32 prizes with no false alarms.

You'll also need shortcuts to make it before time runs out. We'd
read [a walkthrough with directions to the tunnels](https://forums.atari.io/topic/509-pitfall-walkthrough-kill-screen/).
It starts by running right. For our route, start down the first ladder.
After treasures 2, 7, 18 and 31, take the next westbound tunnel
with rolling logs. You'll see one prize go by *above your head*
on the third shortcut. Turn right when you surface to go back
for it.

[Activision's manual](https://www.atariage.com/manual_html_page.php?SoftwareLabelID=360)
confirms the ceiling. ALE gives you **112,000** in rewards because
the first 2,000 are there at reset. Winning freezes the clock.
ALE will keep accepting actions until you hit its 30-minute time
limit. The test checks every payout, then lets the episode run to
the end and reads the TV again. Did the clock *stay* stopped?

## Did I get the last 10,000 in Pitfall II?

From the last ladder you can see Quickclaw waiting on the left.
**Go right.** Chase the rat to the end of the tunnel, then come back
for the cat. Here are both endings with zero opening frames. Times are
on the game clock.

| At the top of the ladder | Last rescue | Final TV score | Episode return | What you'll see |
| --- | ---: | ---: | ---: | --- |
| Left to Quickclaw | 11m28s | 184,000 | 180,000 | Credits roll. ALE keeps going to the time limit. |
| Right to the rat first | 11m41s | **199,000** | **195,000** | ALE terminates on the rescue. |

Both beat the game. Only the second reaches the
[score ceiling](https://atariage.com/manual_html_page.php?SoftwareLabelID=359).
You start with 4,000, collect 28 bars worth 5,000 each, earn 10,000 for
each rescue, 20,000 for the diamond and 15,000 for the rat.
Even a hard landing costs points.

To find your way to this ladder, start with
[the room-by-room directions](https://atariage.com/2600/archives/strategy_pitfall2_tips.html).
We consulted those and [a speedrunner’s route notes](https://speeddemosarchive.com/Pitfall2.html)
while planning our trail.

![199000 on the TV beside three strips of the gray observation.
Two outlined pixels in the first 9 brighten on the last step.](last-rescue.png)

To grade your agent, include **the reward on the final step**.
If you're reading the digits from observations, watch out for max
pooling. Here the final 9 still has strokes from the 8 underneath it.

You can check the observation even without a digit reader. Look back
at the same run when the score was 99,000. Every bright stroke should
be present again at 199,000. The two outlined pixels were dimmer at
189,000. Our test would fail with a stale last frame, even with the
correct reward. Gymnasium 1.4.0's `AtariPreprocessing` misses those
strokes in this example. The bare Gymnasium RGB frame and EnvPool's
render both show 199,000.

<details>
<summary>Play both endings</summary>

```python
from contextlib import closing
from itertools import repeat

from envpool.atari._controller import RIGHT
from envpool.atari.heuristic import Pitfall2
from envpool.heuristic import rollout
from envpool.registration import make_gymnasium


class CatFirst(Pitfall2):
    def _climb(self, room, start, goal, side):
        yield from super()._climb(room, start, goal, -1 if goal == 1 else side)
        if goal == 1:
            yield from self._collect(1, -1)
            yield from repeat(RIGHT)  # Try to go back for the rat.


for harry in (Pitfall2(), CatFirst()):
    cave = make_gymnasium(harry.task, seed=0, noop_max=0, use_fire_reset=False)
    with closing(cave):
        print(rollout(harry, [0], cave.reset(), cave.step)[0])
```

</details>

Follow [Harry's map](../../envpool/atari/_pitfall.py) to play it yourself.
To reach the little towers, steer the balloon so a bat pops it just above
your landing. On ladders, perch halfway between birds. Watch the frog
land on the yellow lip in the forest. The birds keep that rhythm even
26 floors underground.

The perfect games took 11m37s to 11m56s across all 31 no-op openings
on both sticks. If you're racing, there's a
[9m47s perfect-score run on console](https://speeddemosarchive.com/Pitfall2.html).

## Why move up in Centipede?

Two insects can reach your firing lane at once. The first dodges
your shot. The other disappears, then reappears right where you're
heading. With one shot in flight, you can't always shoot your way
out. Look at the mushrooms too. Hitting one can free your shot
several game frames early.

Try letting go of the stick. The wand can still slide to the next
post. By timing its reversals on the TV we also found an eight-frame
acceleration cycle. The player checks which phase fits the observed
motion and tries nine short walks along each axis. For each pair it
asks whether we have a clear shot and where an insect might touch us.

## Has the last ship turned?

Run `python examples/heuristic JourneyEscape-v5 --seed 20896 --episodes 1`.
When SP runs for the ship, look at the light on the door.

![In three consecutive observations the light moves from column 37 to 35, then back to 37. SP is still to its left.](read-the-turn.png)

After the first two frames you'd expect the door at column 33,
almost straight ahead. Do you trust the third sighting?

| How I read the light | First button | Did SP board? | Last reward |
| --- | --- | --- | ---: |
| Reject sightings that disagree with its previous motion | Up | Missed | \$0 |
| Use the new sighting | Up-right with FIRE | Aboard, 38 seconds to spare | \$3,800 |

I replayed the same game and changed how I tracked the door from
this moment on. SP could still make it if I reacted one decision
later. He earned \$3,700 then. Waiting 16 decisions stranded him.

The losing game still shows \$128,300. To tell the endings apart,
look for SP's initials, the boarding flash and the last payment.

## Did Clark file his story?

```sh
python examples/heuristic Superman-v5 --episodes 1 --seed 19793
```

Watch the six mugshots above the city. Each time Superman takes a
fugitive through the bars of the jail, one disappears.

Try seed `6794` to see why he sometimes flies in an arc. That little
spark he steers around is kryptonite. Once he's rebuilt the bridge and
cleared the last mugshot, he returns to the phone booth and waits to
see Clark step out. Which way would you send Clark?

If you hold **up and right**, he'll enter the yellow station. ALE
ends the episode there and pays you for winning. In the
[original game](https://atariage.com/manual_html_page.php?SoftwareID=1380)
the clock is still running. You can miss your stop.

This player takes the long walk to the block with the blue globe,
then turns up into the Daily Planet. Look for a **light ceiling above
blue windows** in the last frame. At all four stations the ceiling
is dark. This is how the test tells the endings apart. Grading by
return alone would favor the station, since Clark gets there earlier.

We kept the [existing episode ending](https://github.com/sail-sg/envpool/pull/462#user-content-yellow-station)
for comparability. If you're timing a subway run, compare with the
stopped clock at the Planet.

## Replay the same opening

If you're comparing scores, check when the clock starts. Even with no
opening wait, Gymnasium's `episode_frame_number` reads 16 when you
first see Pac-Man. A cutoff at frame 108,000 on that clock gives
you 107,984 frames to play.

On Linux x86-64 the seeds below give default waits of 1 through 30
frames on the first reset, in order. We used them for Space War, Video
Chess, Lost Luggage, Miniature Golf, Tetris, Asterix, Atlantis,
Carnival, Earthworld, Tennis, Turmoil and Private Eye.

Play the two [Turmoil games](#which-stick-won-in-turmoil).
This plays half an hour of game time on each stick. Use `seeds` in
full to run all 30 pairs.

```python
from envpool.atari.heuristic import Turmoil

offsets = (
    23, 7, 42, 14, 0, 16, 58, 1, 187, 4,
    9, 6, 2, 153, 18, 82, 3, 68, 10, 36,
    35, 64, 8, 12, 26, 115, 5, 11, 17, 49,
)
seeds = [32140101 + i for i in offsets]

for continuous in (False, True):
    for episode in Turmoil(continuous=continuous).evaluate(seeds[:1]):
        print(episode)
```

To replay the Freeway test from fresh consoles, use `seeds[0]` and
`seeds[-1]` above. In the test, seed 31 is on its second reset (a
1-frame wait). Seed 18271 is on its first (30 frames). The player
crosses 34 times on both. Reusing the first car's timing in the second
game gets 20.

In Krull, try seven opening NOOPs. Count the spare men at the bottom
when Colwyn gets to the web. With so few men he can’t afford to
miss the next gap. We used to wait and never get Lyssa home on
this start. At the castle, watch for the Glaive flying upward
after you release FIRE. If none appears, slip past the Beast
and ride back for more. The `manual_start` test uses NOOP on
the last button of the opening wait. The default reset uses FIRE.

If you’re comparing moves in a rematch, play the preceding match on
both consoles too. In Hangman it can change the letters you’ll need.
