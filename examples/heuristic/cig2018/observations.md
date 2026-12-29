# What could a contestant see in 2018?

To race with just the screen, [start here](README.md#try-the-player).
This page and its probe configs are for testing the old servers.

**A usable map wasn't part of the advertised task.** The
[single-player rules](https://www.aicrowd.com/challenges/visual-doom-ai-competition-2018-singleplayer-track-1/challenge_rules)
let you request the map, depth and label images. They also said
those images would be noise.

So how did one of our players see the exit switch marked in red?
We joined both of these hosts with the same contestant config.

| If you used… | Depth and labels | Map | Compass and velocity |
| --- | --- | --- | --- |
| [The starter kit's mock server](https://github.com/crowdAI/vizdoom2018-singleplayer-starter-kit/blob/d22a5c619d823d20c7dfad89150d910991856374/README.md#L48-L62) (July 26) | No images | Black | Zero |
| [The crowdAI grading image](https://hub.docker.com/layers/crowdaidocker/vizdoom2018_host/latest/images/sha256-f23bd11223dc33d9b0a57b80814ff5b7c992fba84cd45423e2400287461b0b0f) in single-player mode (July 28) | Real images | Marks exits | Live readings |

The difference is `viz_nocheat`.
[The mock host](https://github.com/crowdAI/vizdoom2018-host/blob/6b206aa87a0d69cee5831102f17a47469964ad68/host.py#L45-L56) sets it in every game. The grading host sets
it for deathmatch. These public host files alone don't establish the settings of the private finals.

We [excluded two early results](https://github.com/sail-sg/envpool/commit/b243937083d4f4ec0f84ef59b356856da2023b89)
(388/400 and 51/80) because both players used the map, depth and labels.
The first also had numeric instruments. A [later player][rgb] also
cleared 388/400, using only RGB. For times with that input, see the
[speedrun results](README.md#what-time-did-we-get).
All runs use [Freedoom 0.13.0](README.md#which-game-data-do-i-need).

[rgb]: https://github.com/sail-sg/envpool/blob/eba3f88d3f8c973249e9ccf79b9ed5ae126702ac/examples/heuristic/cig2018/results.csv

## What should I load?

To race on the first-person screen alone, use this in the 2018
client before joining. The health and ammo displays on the HUD
will still be visible.

```python
import vizdoom as vzd

game = vzd.DoomGame()
game.load_config("archive-probe.cfg")
game.clear_available_game_variables()
```

[archive-probe.cfg](archive-probe.cfg) already leaves all three auxiliary
images off. Clearing the variables is our choice here. The rules
also allow readings such as [hit counts](#did-that-last-shot-hit).

To repeat the **extra-input experiments** below, replace the last
line with `game.load_config("public-buffers.cfg")`. Once you've
spawned, check `game.get_state().depth_buffer`. On the starter kit's
host, it's `None` even with [that config](public-buffers.cfg) loaded.

## How does it pick a door without a map?

At 9.06 s on training map 142, the player sees three arches.
How can we tell it saw the tiny exit sign on the right?

We can run it on a recording. Its only inputs are the 640 × 360
first-person image and the decision number. It estimates how far
it moved by tracking the brickwork between frames. When it sees two exit signs framing a passage, it aims between
them. It tries pressing Use between pairs of white lamps.

![A red exit sign under the rightmost arch. With the sign visible,
the player strafes right and turns 12.5 degrees toward the arch.
Erase 75 red pixels and it stops strafing and faces almost straight
ahead.](which_arch.webp)

We changed one frame and checked its next action. All of the
pixels we changed fall between the player's rangefinder samples.
In both cases it estimated the same pose and distances. Editing beside
the sign instead leaves the original action intact.

The trick with the lamps can backfire. On map 019,
126.2 s into the game, the player presses Use in front of a monster.
It doesn't shoot. It saw the white stripes on the monster's armor
and tried to press a switch between them. It makes the same mistake
on its next life and times out.

We used map 142 to develop the sign reader. After freezing it,
we tried it on 20 other training maps, including 019.
It reached six exits. See the
[paired results](https://github.com/sail-sg/envpool/pull/463).

## Which settings apply to the extra-input experiments?

| Setting | What it's good for | Works on |
| --- | --- | --- |
| 640 × 360 | See about 106° across. At 640 × 480 we measured 90° from the same spot. | Both hosts |
| Hide the weapon and crosshair | See pickups at your feet and small, distant targets. | Both |
| Hit and damage counts | Know if you hit something in the dark. [Add these four through the API](#did-that-last-shot-hit). | Both |
| Health, armor, ammo, attack readiness | Decide when to shoot or look for supplies. | Both |
| Heading and velocity | Draw your path from an arbitrary origin. | July 28 |
| Depth | See whether a doorway is open. When turning, [check when the compass updates](#why-does-my-wall-land-in-the-middle-of-a-doorway). | July 28 |
| Ordinary automap | Start with textures on to [check for lava](#can-you-see-whats-at-the-bottom-of-a-pit). During play, call `game.set_automap_render_textures(False)` to see wall and exit lines. | July 28 |
| Label image | Pick out a silhouette in the dark. | July 28 |

No player receives absolute position, object records or `info`.
The other 16 scenarios keep their defaults.
EnvPool 1.4.0's `VizdoomCustom-v1` returns only the screen, even with
depth enabled in the cfg.

## Does seeing depth help you win?

Here's the [organizers' practice map](https://github.com/crowdAI/vizdoom2018-singleplayer-starter-kit/blob/80f35b63a280f221849b651154bfb94180281274/mock.wad),
4.91 seconds before our player hit the exit switch.

![The camera faces a wall. Its projected view stops at the wall on the map. A red dot marks the switch farther down the next corridor.](practice.webp)

The crosshair points towards the switch. There's a wall in the way.
You can see the opening on the left. We've annotated the two images
from one decision in the live match.

**Did the player actually use that little red line?**
We replayed its inputs, painting the line the same color as the walls.
When it first appeared, we had only ten pixels to paint. At 25.97 s,
the real player turned left. Without the red line, it chose right.
That's the first difference in its actions, so we stop the comparison there.

<details>
<summary>When should I press Use to open a door?</summary>

![Two decisions from one real-time run. A closed door and an open archway, with depth estimates and the view after each action.](when-to-use.webp)

At the first door, both map and depth put a solid surface about
50 units ahead. The player pressed Use, the door went up and it got
the gun. At the open archway the map still showed a doorframe, but
depth saw right through the opening. The player kept moving.

These are two decisions from one live match on training map 200.
Times start at the first observation. We've colored depth by distance
and bracketed the columns used for the decision.

</details>

### What does that save over many maps?

We sent the same player looking for exit lights, with and without
depth and map lines. It always had the first-person view and the
instruments in `archive-probe.cfg`.

| Inputs to the same player | Exits in 200 attempts | Exits per 40-map round | Mean seconds per map |
| --- | ---: | ---: | ---: |
| Base | 79 | 14–17 | 231.45 |
| Add depth | 79 | 15–17 | 215.57 |
| Add map lines | 93 | 18–20 | 204.96 |
| Add both | 137 | 26–28 | 155.92 |

Each row covers the same 40 training maps, played five times with
their manifest seeds in synchronous solo play. We shuffled the
order, kept every attempt (including respawns) and counted a failure
as 300 seconds. We rendered all sensors and changed only what reached
the player. No labels or textures here. For that setup, call
`game.set_automap_render_textures(False)` **before** init.

Giving the player both images improved its clear count on 17 maps
and hurt it on three. On map 007 that meant five wins. Either
image alone left it at five timeouts.

## How do you know it was the mask?

To isolate the effect of `viz_nocheat`, we also ran the July 28
host twice, changing **only that setting**.

| Client observation | July 28 single-player host | The same host with `+viz_nocheat 1` |
| --- | --- | --- |
| Depth | Near and far barrels have distinct depths | Buffer absent |
| Labels image | Silhouettes match the objects on screen | Buffer absent |
| Automap | Renders the room and player marker | All zeros |
| Heading and velocity | Change with turning and walking | Stay zero |
| Hit and damage counts | Four hits and 55 damage dealt | Same four hits and 55 damage |

In 1.1.6 you can't enable the
audio, full-world object or sector observations found in newer
versions.

**Found an old competition recording?**
Check `viz_nocheat` in the `VARS` chunk of the referee's `.lmp`.
To locate the setting quickly, run

```sh
LC_ALL=C strings -a old.lmp | tr '\134' '\n' | grep -x -A1 viz_nocheat
```

We checked this on all four practice maps, switching the setting
on and off. In each pair the first-person pictures at tic 111 were
identical. Only the match recorded as `false` gave us depth.
The flag alone can't tell you whether a contestant requested depth
or what appeared on their screen.

## Can you see what's at the bottom of a pit?

![The same first-person view with two pits. The contestant maps show lava in opposite pits. The player took the safe path in both games.](pick-a-side.webp)

We built two one-way drops, each ending at an exit. The ledge hides
both floors. We swapped which side had lava and played both maps on
the referee. RGB, depth, labels and the plain map matched pixel for
pixel at the decision point.

With **floor textures** on, the player took the cool side and finished
with 100 health both times. With them off, it always chose right and
lost 40 health on one run. When we gave both floors the same stone
texture, it could no longer tell which one did damage.

The tiles were visible on **100/100** training maps when we turned
textures on before init. Waiting until after init worked on **0/100**.
If you start with them on, you can switch between floor and line
views during the match.

### Can I just cross a long stretch of lava?

On a long flat stretch, yes. Add `available_buttons += { JUMP }`.
We timed hops from the first loss of health. On this floor the next
damage tick came 32 tics later. The player started its jump 20 tics
after the hit so it would be airborne then.

We tried a longer stretch of lava on the actual referee with four
starting delays. Running straight failed all four. Holding Jump
worked and cost 40–60 health. Timing the hops worked, cost 20 health
and crossed about a second faster. This only needs the health
reading. It also worked when the host masked the depth and map.

## Which switch ends the game?

![Two identical green switches. The red exit line moves from the left switch to the right between matches.](two-switches.webp)

On the plain `NORMAL` map a red line gave away the exit. Swapping
the working switch moved that line. The closed door between the
switches stayed brown. The same player turned, walked up and pressed
the working switch in both matches.

Try alternating a north-up map and a rotating one. As each new
corner comes into view, the two maps crop the level differently.

![Two original map images. Aligning them by the walls places the red exit line 112 pixels beyond the top edge of the earlier image.](one-turn.webp)

Here's where that paid off on practice MAP01 (July 28 host,
seed 1191). Both players received that rotated image. Neither used
numeric readings.

| | At the fork | At the same doorway | Finish |
| --- | --- | ---: | ---: |
| Remember what the rotated view showed | Left | 7.51 s | 8.77 s |
| Forget it | Right | 23.29 s | 24.54 s |

The two live matches saw identical images up to the fork.
Replaying just the exit cue from the extra image reproduced all
77 actions of the fast finish. Keeping just the corridor made the
player take the detour.

Over 80 other training maps, both cleared 44 within two minutes.
There's no clear speed advantage, so for now we race with north up.

In 1.1.6, writing `automap_rotate = false` in the cfg disables
the **whole map**. Use `game.set_automap_rotate(True)` or
`game.set_automap_rotate(False)`.

If you're spinning to explore, give the map time to draw each view.
We put an exit behind the starting player. A full turn with
`advance_action(4)` missed it. With the same turn and decision rate,
calling `advance_action()` every tic revealed it on both clients.

## How accurately can you measure a distance?

Let the green spawn effect fade. It can hide even a wall from the
depth camera. At eye level, if the byte reads 26, the wall is
about 200 units ahead.

On the calibration walls we estimated forward distance as
`13.58 + 7.14 × byte`, using frontal views at 640 × 360. We then
turned 45° and tried the estimate across the image. For distances up
to 1,280 units, the median absolute error was 2.0 units and the
95th percentile was 5.2 (1,763 rays).

**Check the foot of the wall before you trust the range.** We got
the same reading of 191 for a wall 1,800 units away and for the
much closer wall on the right in this first picture.

![Swapping two textures on a flat wall. The lighter region in the raw depth image follows the STEP10 texture.](same-wall.webp)

The entire wall is 384 units away. In ViZDoom 1.1.6 its depth reads
52 on `STARTAN3`, 191 on `STEP10`. Swap them and the readings
swap too. We reproduced this in 1.3.3 with the same Freedoom data.
If the floor runs right up to the wall, they should be at nearly
the same range where they meet. In this picture the floor reading
agrees with the 52 side.

### What if the server gives me no depth?

Add `JUMP` to `available_buttons` and try jumping in place.
Both these doorways appear 60 pixels wide. Watch the hands
of the clock.

![Before and during a jump, as seen on the July 26 mock server. The two sides of the clock move down by different amounts.](one-jump.webp)

To measure the range, keep the camera level and track a mark
as you jump in place. Plot its row in each picture against time.
In free fall its acceleration on screen is inversely proportional
to its forward distance. Calibrate once on a wall at a known range
and you have a ruler for the rest. If you hit the ceiling, fit only
the free-fall part.

We built that test hall. The gaps really are 24 and 96 units wide.
The RGB-only player measured 24.0 and 95.7, chose the wider one
and got through. On the July 28 host it could check both values
against the floor and ceiling in the depth image, and do it in one
look.

### Why does my wall land in the middle of a doorway?

Try a one-tic turn, then let go. On both clients, depth already shows
the new wall one tic **before** ANGLE catches up. This held for all
96 turns (and all 64 tilts for PITCH) on practice map 02. Turning off
client prediction got depth and ANGLE to agree, but the picture took
four tics to react.

**You can keep the faster update.** If you just turned 25° right,
project the depth rays 25° clockwise from the lagging compass.
You can estimate the delay from previous commands and changes in ANGLE.

We used this to draw the green overlay in the practice photo.
Two and a half seconds later in the same run, projecting straight from ANGLE
put a wall **32 pixels** from the nearest wall line. Allowing for
the turn put it within **one pixel**.

We checked the fit on subsequent line maps after the player's
initial scale calibration. On 41 quick turns (10° or more per tic)
in the four practice runs, the median distance to the nearest wall
line fell from 3.95 to 0.69 map pixels. Moving the ray origin a tic
ahead made the fit worse.

## Did that last shot hit?

You can get a hit counter and the damage dealt to the monster.
In the old SDK, setting `available_game_variables = { HITCOUNT }`
in your cfg prints "Unsupported value". Add these after loading
the cfg, before `init()`. They'll be appended to
`state.game_variables` in this order.

```python
import vizdoom as vzd

for counter in (
    vzd.GameVariable.HITCOUNT,
    vzd.GameVariable.DAMAGECOUNT,
    vzd.GameVariable.HITS_TAKEN,
    vzd.GameVariable.DAMAGE_TAKEN,
):
    game.add_available_game_variable(counter)
```

We tried it on the July 28 server. Four hits dealt 55 damage
and killed two monsters. Standing on a damaging floor through two
deaths registered ten hits received and 200 damage taken.

We repeated this with the **July 26 script**. We could count six
hits and 50 damage in one room, even with depth and the compass
masked. We also saw the ammo counter change and the armor reading
go up to 200.

Of the 61 variables we tried, only these four needed the workaround.
The cfg accepted all 36 resolutions and ten pixel formats in both
SDKs. Of 43 buttons, `ACTIVATE_SELECTED_ITEM` failed to parse.
Adding `CROUCH` or `MOVE_UP` had no measurable effect on eye level
in the switch test.

## Can the labels tell me which monster that is?

In our test room both clients showed the same closed door whether
there was a Cacodemon, a soldier or a shotgun behind it. We pressed
Use at tic 164. At tic 186 the first pixels showed through the gap.

The label *image* tags pixels with a number. In a **separate sensor
audit**, matching those numbers to the names in the SDK's label
records yielded `Cacodemon`, `ShotgunGuy` and `Shotgun`, respectively,
as they came into view. We could even tell when the soldier died
(`DeadShotgunGuy`).

For these labels, only image pixels reach the player. The rules explicitly list
the label buffer. They don't discuss the accompanying records,
which include world coordinates.

## Can I see rooms I haven't visited?

Try placing a barrel in the next room, just behind a solid wall.
In a local one-player game, `WHOLE` draws walls you haven't seen.
`OBJECTS_WITH_SIZE` even marks the hidden barrel.

Join the July 28 referee and hold still in the same spot. In this
scene **both modes produce exactly the normal exploration map**.
Neither shows the next room or either barrel, even the one in
plain sight. You can still rotate the map and draw floor textures.
Test these settings as a contestant. Practicing offline can give
a player information it won't get in the match.

## Which exact referee?

To repeat the runs with working map and depth, use the July 28
image. If you have an archive
from a teammate, these hashes let you check which file you have.

| Artifact | SHA-256 |
| --- | --- |
| [July 28 image manifest](https://hub.docker.com/layers/crowdaidocker/vizdoom2018_host/latest/images/sha256-f23bd11223dc33d9b0a57b80814ff5b7c992fba84cd45423e2400287461b0b0f) | `f23bd11223dc33d9b0a57b80814ff5b7c992fba84cd45423e2400287461b0b0f` |
| Its `/home/crowdai/host.py` | `2c076a5ed3ed5bdf62cb73f23d2291249c81d71eea80a1c26d43950cab623a98` |
| [July 26 mock host's `host.py`](https://github.com/crowdAI/vizdoom2018-host/blob/6b206aa87a0d69cee5831102f17a47469964ad68/host.py#L45-L56) | `ecfc1428d198d45f8ccb9a685e0112eb5c4d7e229d409ba3a13e7b54c67fff01` |

The July 28 Python file is in a 3,383-byte Docker layer with digest
`sha256:36986c0d3f797c24d3b09e9510c55f4a3b07094d1365201a269f117664728729`.

We checked by running both original scripts, joining them as contestants
and comparing the replay headers with the images we actually received.
For the July 28 script we saved the crowdAI reporting events to a local
file. We tried both its default `PLAYER` mode and `ASYNC_PLAYER`.
Both gave us depth.

<details>
<summary>How to reproduce the sensor check</summary>

Use the following Docker images. The digests identify the layers
containing the ViZDoom binaries.

| Side | Image | Layer SHA-256 |
| --- | --- | --- |
| Host | `crowdaidocker/vizdoom2018_host` | `057b5c4f6d6a7c78ebe4eb894b7af91b7a00d418fbc0525faaaa29a6646a9208` |
| Starter | `vizdoom/vizdoom:1.1.6-ubuntu16.04-cuda9.0` | `8a864092008769375aa7d4407860166ad48ed0d503955e00a4ca14a29145a087` |
| Random agent | `crowdaidocker/vizdoom2018_random_agent` | `425a4e370f93007debf162dcbc79ed9ed1ab2ed98ded0de9c4c9d576b3b75630` |

1. Host a fresh SINGLE_PLAYER match. Run both sides in ASYNC_PLAYER
   mode. Join over localhost as in the starter kit.
2. Run once with the main cfg and once with the overlay. Both client
   binaries loaded them and produced a 3 × 360 × 640 screen.
3. Let the spawn effect fade. Compare the depth and label images with
   the first-person view. Turn, then walk forward.
4. Run the same check with `+viz_nocheat 1` on the host.
   Check whether each buffer is absent, all zero, noisy or actually
   depicts the scene.

</details>
