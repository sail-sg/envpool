# Playing Atari from the screen

Try [Skiing](#did-my-agent-just-beat-the-skiing-record) first. You can
time a race, see which gates the skier turned for, and grade your own
agent from its finish photo.

In the last minute of one game of Montezuma's Revenge, the default
player took the lead in the 24th treasury. The player on raw frames
was already in the 25th pyramid. It used the sword on a spider,
regained the lead and finished 12,100 points ahead. Both games
started in the same state.

That extra pyramid held up in all 30 pairs. Both players use a
shortcut that costs a life at the first key. They start with six
lives and finish with six or seven.

Try either version with a wheel built from this branch.

```sh
python examples/heuristic --raw --list
python examples/heuristic SpaceInvaders-v5 --episodes 1
python examples/heuristic SpaceInvaders-v5 --raw --continuous --episodes 1
```

By default you see four 84 × 84 gray images and act every four game
frames. With `--raw`, you see each original 160 × 210 RGB frame and can
act on it. You also get to choose the very first input. Both settings
allow 108,000 game frames with unclipped rewards and no sticky actions.

At runtime the players receive just the observation and the episode step.
We're checking how each strategy was developed as well. For example, the
Enduro driver below was built with help from the ROM and emulator state.
We've marked that result separately. We haven't finished this audit for
the other games. Some earlier tests also read RAM to count milestones.

## Does changing the input help?

To separate the effect of the opening, we also replayed the default
startup actions before handing control to the RGB player. Each pair
starts in the same game state.

| Game | Default | RGB, same starts | RGB, zero startup frames | What the bare game achieved |
|---|---:|---:|---:|---|
| Pong | +21 | +21 | +21 | Won 21–0 |
| Breakout | 864 | 864 | 864 | Cleared both walls |
| [Enduro (ROM-assisted)](#how-much-of-enduro-do-you-need-to-see) | 2,415.37 ± 0.80 | 2,415.43 ± 0.76 | 2,414 | Reached day nine without a collision |
| Qbert | 23,283 ± 334 | 32,050 | 32,050 | Painted seven pyramids |
| Ms. Pac-Man | 5,516 ± 1,001 | 12,401 ± 6,756 | 12,531 | Cleared two mazes |
| Seaquest | 42,812 ± 29,726 | 243,570 | 243,570 | Returned 156 divers in 26 full loads |
| Space Invaders | 68,874 ± 1,454 | 71,903 ± 13 | 71,890 | Cleared 87 waves and hit 84 saucers without losing a life |
| Montezuma’s Revenge | 401,670 ± 8,625 | 426,867 ± 7,902 | 416,300 | Cleared 25 pyramids and finished with six lives |

We tried **every opening the default reset can deal on a fresh console**
(1–30 startup frames). The last frame presses FIRE when the action
set includes it. The first two columns show the mean ± population
standard deviation over those 30 openings, including losses. We omit
± when every return was the same. The third column is
a single deterministic start on a fresh console. Resetting a console
you've been playing can give you other starts.

Discrete and continuous controls reached the same scores and milestones
on every opening. In total, that's 976 full games in native EnvPool
on Linux x86-64. An independent ALE 0.12.1 matched every transition.

Raw beat the default score on every matched opening in four games.
In Ms. Pac-Man raw sometimes cleared six mazes, but got through
the first only 22 times. The gray player cleared it all 30 times.

These results measure color, resolution, time between actions and the
player tuned for each setting together. To compare the two players
from the same opening, make a fresh environment for each.

```python
from contextlib import closing

import envpool
from envpool.atari.heuristic import MontezumaRevenge
from envpool.heuristic import rollout

seed = 8_910_627  # The game described at the top, on Linux x86-64.
for raw in (False, True):
    player = MontezumaRevenge(raw=raw)
    options = dict(player.env_options, noop_max=30, use_fire_reset=True)
    env = envpool.make_gymnasium(player.task, seed=seed, **options)
    with closing(env):
        print(rollout(player, [seed], env.reset(), env.step)[0])
```

A seed can pick a different opening on a different C++ standard library.
The two players will still get the same opening on your machine.

Pong, Breakout and Enduro attain their score ceilings. The other five remain open. Published
returns with a 30-minute budget give us stronger targets for default play.
[The MuZero preprint's no-op evaluation](https://arxiv.org/pdf/1911.08265#page=17)
includes about 2,382 in Enduro, 243,401 in Ms. Pac-Man and 74,335 in
Space Invaders. The [original Nature evaluation data](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-020-03051-4/MediaObjects/41586_2020_3051_MOESM2_ESM.zip)
include a higher peak mean of 75,995 in Space Invaders. In the
[Agent57 results](https://proceedings.mlr.press/v119/badia20a/badia20a-supp.pdf#page=16),
R2D2 (Bandit) scores about 788,781 in Qbert and 999,999 in Seaquest.
Observation histories, action sets and reset procedures differ across
these evaluations. Treat them as targets. The paired comparisons in
our table use the same emulator, time limit and openings.

Ms. Pac-Man's on-screen score can differ by one point from the
[ALE return](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.12.1/src/ale/games/supported/MsPacman.cpp#L42-L46).
In the bare game, eating a ghost at 9,990 brings the score to 10,390
and earns an extra life. The game remembers the award with a bit in
the ones digit. ALE reads that digit too and returns 401 for the bite.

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

## How much of Enduro do you need to see?

Try `python examples/heuristic Enduro-v5 --raw --episodes 1`. Keep an
eye on the last car. We earn point 2,414 on frame 108,000.

For the table above we covered the screen except for one horizontal
line across the road. Within nine seconds we covered that too. Across
all 122 half-hour races we never hit a car or the shoulder.

The driver knows Enduro's rules, including how steering affects
future traffic. It infers the race clock and traffic sequence by
watching cars cross that line. Then it plans its steering so every
new car appears in an outside lane, leaving room to pass on either side.

You earn 2,300 for meeting the quotas on days one through eight.
You'll have about 25 seconds of day nine to pass the last few cars.
Once the previous day's quota is met, the driver eases off to arrive
with four cars ready to count. A one-tick brake on day nine can also
delay a scenery scroll, giving traffic one more frame to move.

How many cars could you possibly pass in the time left? Even if you
could drive right through them, you’d still have to wait for them to
scroll to the rear. [Calculate the upper bound](enduro_limit.py) with
just NumPy. Here's the result for every fresh opening.

| Startup frames | Most default can score | Most RGB can score |
|---|---:|---:|
| 0 | | 2,414 |
| 1–5 | 2,414 | 2,414 |
| 6 | 2,414 | 2,415 |
| 7–12 | 2,415 | 2,415 |
| 13 | 2,415 | 2,416 |
| 14–30 | 2,416 | 2,416 |

Both sticks attain every entry. The [previous player](https://github.com/sail-sg/envpool/blob/159ccea1/envpool/atari/_road.py)
gained 446 points on average from switching to RGB on matched starts.
Now the two players differ by one car on just two starts.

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

On the same starts as [the previous player](https://github.com/sail-sg/envpool/blob/501c93ec/envpool/atari/_invaders.py),
the mean went from 3,818 to 68,874 in gray and 41,925 to 71,903 in RGB.
The score improved on every start and we kept all three lives.
We tried changing when to fire and which invaders to leave for last.
Neither player improved its full-game score in the last 100 rounds of
search. There's room to clear the fleet faster. In particular, the gray
player avoids point-blank shots where holding FIRE could launch a second
rocket before it gets its next observation.

## Which paddle controller finishes sooner?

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

To compare times from the same position, we also gave the raw controller
the default startup actions. In ALE 0.12.1 we tested every possible
opening (0–29 no-ops followed by FIRE) once per controller. The last
column measures game time from the end of that opening. Every run,
including the bare starts with no startup actions, earned the full score.

Use `Pong().evaluate(seeds)` to play a batch. Each episode has its own
paddle history, even when games finish on different steps. To write your
own loop, call `agent(obs, step)` with a fixed batch order from step zero,
or use `agent.start()` to get a player for a single unbatched stream.

## How does the raw player fit in one more pyramid?

The trip to the first key takes you all the way down to the bottom
of the room and partway back up. To get back to the door, we jump
through the key and off the shelf. The game puts us back at the
top with the key. There are enough bonus lives to repeat this on
every pyramid. Neither player's stock ever fell below five.

As each player leaves its 24th treasury, raw is ahead by an average
of 11,833 points. It also leaves 49 to 73 seconds earlier on every
opening. By the end of the half hour, it's cleared another pyramid
and the average lead has grown to 25,197 points.

After the third pyramid the layout repeats. In CI the player must
clear all three layouts in 14,400 frames and score at least 62,000.
We check the side prizes separately so a lucky haul in the treasury
can't hide a missed jewel in the dark room. We also check each lost
life against the shortcut and make sure the player earns lives back.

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

If you got −3223, check the clock. Here are two runs through all 20
gates on Slalom 1, both on default settings.

| What you can measure | Faster run | Slower run |
|---|---:|---:|
| Finish photo | **0:32.72** | 0:32.73 |
| Time charged during reset | 0.02 s | 0.50 s |
| Episode return | −3270 | **−3223** |

For a fair comparison with another player, give it the same start. For a
comparison with a skier's time, read the clock at game over. It includes
[miss penalties](https://atariage.com/manual_html_page.php?SoftwareID=1280).
During reset the race is already running. Also, in default observations,
the digits from two successive frames can overlap.

You can use the same check as CI on your own agent. Create your pool
with `render_mode="rgb_array"` and keep the native render size. Read a
finished slot before stepping it again.

```python
import numpy as np

from envpool.atari.heuristic import Skiing

(photo,) = pool.render(env_ids=np.array([slot]))
missed, centiseconds = Skiing.read_result(photo)
print(f"{centiseconds / 100:.2f} s, {missed} missed")
```

To find the racing line, watch a run straight down the hill, even if it
misses most of the gates. See that sharp right at the end? Coming out of
gate 17 you need to reach the finish on a single long traverse. But if
you start too early, you'll hit the right post of gate 18. The skier
watches for those two flags to rise to the right height. It checks
where its skis are and sets its edge accordingly. Only six gates require
it to change direction.

You can measure what a turn costs using a flag in the background. At
full speed it rises nine rows every eight frames. Look for the frame
where it moves *two* rows. That lets you measure the fall in downhill
speed through a turn to an eighth of a scanline. For example, a
60-frame traverse to the right gained 10¼ pixels sideways and lost
9⅜ rows downhill. That gets us just inside the left post of gate 3.

[Agent57](https://proceedings.mlr.press/v119/badia20a/badia20a.pdf#page=6)
and [human record submissions](https://www.twingalaxies.com/records/voting-performances/316670)
give the same target on the NTSC course. With either joystick, starts
1–14 reached 32.72 s. Starts 15–30 reached 32.73 s. We saw all 20
gates count down in every game, with mean return −3246.70 (standard
deviation 13.99 across starts). We don't have a proof that you can't
recover that last hundredth on a late start.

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

## Other games

| Game | Return | Outcome across all 30 openings in each action mode |
|---|---:|---|
| Basic Math | 9 | Answers every problem it gets to play |
| Human Cannonball | 7 | Hits every shot it gets to aim |
| Bowling | 257 or 267 | Reaches the highest return for each opening roll |
| Freeway | 34 | Gets the chicken across 34 times without a collision |
| Boxing | +100 | Scores a 100–0 knockout in under 16 seconds |
| Surround | +10 | Wins all ten rounds |
| Othello | +64 | Ends with a white disc on every square |
| Video Checkers | +1 | Takes every white piece |
| Hangman | +1 | Fills in every blank |
| Word Zapper | 3 | Correctly spells all three words from memory |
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

Can the chicken in Freeway cross a 35th time? To check, we gave it
every game frame to act and let it wait anywhere without being knocked
back. At each height we used ALE's collision detector to find the
earliest clear frame to step up. A real chicken can't leave sooner.
Its last upward step from that height must avoid contact, since a stun
would drag it back through the same height.

Even starting before the reset no-ops and allowing the shortest scoring
pause (28 frames), crossing 34 finishes no earlier than frame 8,043 of
8,192. Another crossing would take at least 200 more frames.

In Boxing, watch the opponent after he gets hit. He travels across our
body, right into the path of our other glove.

In Surround, drawing a line from wall to wall puts the players
on separate sides. We take one more step into the opponent's
territory whenever we can still get to the end of that line
first. The regular test includes a second reset where our
previous strategy boxed itself in and conceded a point.

The Othello player looks one move ahead. For each place it could put
a white disc, it counts the legal replies. It penalizes moves that
give Black a corner or leave its own discs exposed. To see when the
computer has finished a turn it watches for the board to match one of
the legal replies, down to the last flipped disc.

In Video Checkers, the computer has to take a jump if it's offered.
Once ahead, the player offers trades. It looks three moves ahead early
on and five in the endgame, playing out forced captures from there.
It took between 117 and 187 seconds to capture the last white piece.

All fresh starts in Hangman give you BROWN. Try playing again
on the same console to see the policy narrow down a different word.
For instance, revealing an I in a six-letter word rules out O and U
in Game 1. We used the console's RESET switch in ALE to deal all
128 words. The player solved every one with both controls. In CI
it plays three words of different lengths.

In [Word Zapper](https://atariage.com/manual_html_page.php?SoftwareLabelID=599),
try spelling RANDOM. Shooting O briefly stops the alphabet from
scrolling. Move left during that pause and you can still catch M.
We tried it with and without this move from the same flash of the
word. It saved 432 frames, one trip through the alphabet.

To check the reading, we played until we'd seen every prompt. We
let the player take over when each word flashed on screen. It
spelled all 31 five- and six-letter words correctly. In CI we check
each completed word against what the game actually showed.
