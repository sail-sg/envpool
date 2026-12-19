# What changes when you play Atari from raw frames?

The biggest difference showed up in Space Invaders. The RGB player
cleared 11–65 waves from the same six starts where the default player
cleared 1–5. In Montezuma's Revenge, both cleared 23 pyramids. The
difference there was how many jewels the player took out of each one.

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

The players act on pixels from the public observation. In tests we
also read the game's RAM to count things like how many times the
sub surfaces and unloads all six divers.

## Does changing the input help?

To separate the effect of the opening, we also replayed the default
startup actions before handing control to the RGB player. Each pair
starts in the same game state.

| Game | Default | RGB, same starts | RGB, zero startup frames | What the bare game achieved |
|---|---:|---:|---:|---|
| Pong | +21 | +21 | +21 | Won 21–0 |
| Breakout | 864 | 864 | 864 | Cleared both walls |
| Enduro | 653 ± 135 | 1,242 ± 123 | 1,398 | Met the passing quota four days running |
| Qbert | 23,417 ± 330 | 32,050 ± 0 | 32,050 | Painted seven pyramids |
| Ms. Pac-Man | 5,098 ± 978 | 12,434 ± 6,551 | 12,531 | Cleared two mazes |
| Seaquest | 6,667 ± 1,324 | 17,740 ± 0 | 17,740 | Returned five full loads of divers |
| Space Invaders | 2,585 ± 648 | 17,285 ± 11,185 | 41,920 | Cleared 65 waves in 30 minutes |
| Montezuma’s Revenge | 297,057 ± 8,265 | 307,900 ± 7,953 | 289,400 | Cleared 23 pyramids without losing a life |

The first two score columns show the mean ± population standard
deviation across starts, including every loss. The third column uses
the single deterministic bare start. Discrete and continuous controls
scored the same. For the paddle games they took different amounts of
time to finish.

In Pong, Breakout and Montezuma we tested all 30 startup durations.
For the five other games we used seeds 9,303,017–9,303,022. Each of the eight also ran in native EnvPool on Linux x86-64 with an
independent ALE 0.12.1 matching every transition.

In Ms. Pac-Man, gray cleared the first maze every time. With the same
starts, RGB twice fell short of the first clear and once cleared six
mazes. In Space Invaders, every matched RGB game went further. Only
one of the six made it to 65 waves. In Enduro, Qbert and Seaquest the scores
also reflect tuning the player to each input.

Beyond the two paddle games, the score search is still open. Published returns with a
30-minute budget give us stronger targets for default play.
[The MuZero preprint's no-op evaluation](https://arxiv.org/pdf/1911.08265#page=17)
includes about 2,382 in Enduro, 243,401 in Ms. Pac-Man and 74,335 in
Space Invaders. In the
[Agent57 results](https://proceedings.mlr.press/v119/badia20a/badia20a-supp.pdf#page=16),
R2D2 (Bandit) scores about 788,781 in Qbert and 999,999 in Seaquest.
Observation histories, action sets and reset procedures differ across
these evaluations. Treat them as targets. The paired comparisons in
our table use the same emulator, time limit and openings.

Ms. Pac-Man's on-screen score can differ by one point from the
[ALE return](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.12.1/src/ale/games/supported/MsPacman.cpp#L42-L46).
When the player earns a bonus life at 10,000, the ones digit in RAM
becomes 1. The screen still shows a zero. We report the return.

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

## Where do the extra points in Montezuma come from?

The two players cleared 23 pyramids in every game. Across matched
starts, the RGB player collected an extra 11.3 jewels per game on
average. Each jewel is worth a thousand points.

After the third pyramid the layout repeats. To keep CI short, the
regular test plays through the three distinct layouts. Within 15,000
frames it must leave all three treasure rooms, earn at least 50,000
points and keep every life.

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
body, right into the path of our other glove. In Surround, drawing a
long line between the two players can win the round. To pick which side
to keep, the player tries following each wall and counts how many
squares it can visit without hitting its own trail.

The Othello player looks one move ahead. For each place it could put
a white disc, it counts the legal replies. It penalizes moves that
give Black a corner or leave its own discs exposed. To see when the
computer has finished a turn it watches for the board to match one of
the legal replies, down to the last flipped disc.

In Video Checkers, the computer has to take a jump if it's offered.
Once ahead, the player offers trades. It looks three moves ahead early
on and five in the endgame, playing out forced captures from there.
It took between 117 and 187 seconds to capture the last white piece.
