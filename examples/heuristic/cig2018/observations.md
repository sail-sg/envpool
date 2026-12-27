# What could a contestant see in 2018?

**For a speedrun, I'd turn on both depth and the ordinary automap.**
On the map you can spot an [exit switch](#which-switch-ends-the-game)
from a distance and check for [lava](#can-you-see-whats-at-the-bottom-of-a-pit)
before dropping into a pit.

The [single-player rules](https://www.aicrowd.com/challenges/visual-doom-ai-competition-2018-singleplayer-track-1/challenge_rules)
allowed depth, map and label images. The organizers expected them
to contain noise. Both archived contestant clients received real
images from the published host. We haven't verified the settings used
in the private finals. All matches below use [Freedoom 0.13.0](README.md#which-game-data-do-i-need).

## What should I load?

[contestant.cfg](contestant.cfg) gives you a 640 × 360 first-person
camera and the readings the rules explicitly allowed. For the
**separate public-host score**, also load
[public-buffers.cfg](public-buffers.cfg) before joining.

```python
import vizdoom as vzd

game = vzd.DoomGame()
game.load_config("contestant.cfg")
game.load_config("public-buffers.cfg")
```

Once connected, read `depth_buffer`, `automap_buffer` and
`labels_buffer` from `game.get_state()`, alongside `screen_buffer`
and `game_variables`.

These are configs for the **contestant SDK**.
EnvPool 1.4.0's `VizdoomCustom-v1` returns a screen-only observation
even if you enable depth in your cfg. The other 16 scenarios keep
their default observations. No player receives `info`.

## Does seeing depth help you win?

![Two decisions from one real-time run. A closed door and an open archway, with depth estimates and the view after each action.](when-to-use.webp)

In the top row, there's a solid surface right where we expect the
door. Both estimates put it about 50 units away. The player pressed
Use, the door went up and it picked up the gun behind it.

In the bottom row the map still shows a frame, but depth sees
right through it. The player kept moving.

Both decisions are from the same **live match on training map 200**.
Times start at the first observation. We've colored depth by
distance and bracketed the columns used for the decision.

### What does that save over many maps?

We sent the same player looking for exit lights, with and without
depth and map lines. It always had the first-person view and the
instruments in `contestant.cfg`.

| Inputs to the same player | Exits in 200 attempts | Exits per 40-map round | Mean seconds per map |
| --- | ---: | ---: | ---: |
| Base | 79 | 14–17 | 231.45 |
| Add depth | 79 | 15–17 | 215.57 |
| Add map lines | 93 | 18–20 | 204.96 |
| Add both | 137 | 26–28 | 155.92 |

Each row covers the same **40 training maps**, played five times with
their manifest seeds in synchronous solo play. We shuffled the order.
All four groups rendered all sensors. We only changed which images
the player received. It never saw labels or map textures in this
experiment. To reproduce it with the current overlay, call
`game.set_automap_render_textures(False)` **before** `init()`. Each attempt included respawns. We charged 300 seconds for every failure.

On map 007, giving the player depth and lines together made the
difference between five timeouts and five clears. Giving it either
alone left it at five timeouts. The pair improved clear counts on
17 maps and hurt them on three, including 003, where we lost the
only win.

Keep repeated runs in the score. Even at the same game tic, we saw
moving liquid change color between runs while depth, heading and all
previous actions still agreed.

## Did the public server mask depth?

We joined as contestants, then tried turning on the host's
anti-cheat setting. Here's what we received.

| Client observation | Public single-player host | The same host with `+viz_nocheat 1` |
| --- | --- | --- |
| Depth | Near and far barrels have distinct depths | Buffer absent |
| Labels image | Silhouettes match the objects on screen | Buffer absent |
| Automap | Renders the room and player marker | All zeros |
| Heading and velocity | Change with turning and walking | Stay zero |
| Hit and damage counts | Four hits and 55 damage dealt | Same four hits and 55 damage |

The [published server](https://github.com/crowdAI/vizdoom2018-host/blob/6b206aa87a0d69cee5831102f17a47469964ad68/host.py)
sets `viz_nocheat` only for multiplayer. In 1.1.6 you can't enable the
audio, full-world object or sector observations found in newer
versions.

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

Start the client **with textures on** as in `public-buffers.cfg`.
Then you can alternate views during play. Call
`game.set_automap_render_textures(False)` to see wall and exit
lines in the next observation. Set it to `True` to see the floor
again. On the first 100 training maps, all 100 showed tiles underfoot when we enabled textures
*before* init. Waiting until after init didn't work on any of them.

## Which switch ends the game?

![Two identical green switches. The red exit line moves from the left switch to the right between matches.](two-switches.webp)

On the plain `NORMAL` map a red line gave away the exit. Swapping
the working switch moved that line. The closed door between the
switches stayed brown. The same player turned, walked up and pressed
the working switch in both matches.

In 1.1.6, leave `automap_rotate` out of the cfg.
Setting it to `false` there silently disabled the whole map.
Use `game.set_automap_rotate(True)` if you want the chart to rotate.

## Which settings help?

| Setting | What it buys |
| --- | --- |
| 16:9 | More of the room fits in view. With the same camera pose and 640 columns, we measured a horizontal field of view of about 106° at 640×360 and 90° at 640×480. |
| Hide the held weapon | See items on the floor where the gun would obscure them. |
| Hide the crosshair | Keep small distant objects visible at the aiming point. |

You can also observe heading, pitch, velocity, health, armor,
weapon inventory, ammunition and whether the weapon was ready.
For instance, a player could integrate velocity to draw its path from
an arbitrary origin. The speedruns never request absolute position.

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

### Did that last shot hit?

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

We tried it against the published judge. Four hits dealt 55 damage
and killed two monsters. Standing on a damaging floor through two
deaths registered ten hits received and 200 damage taken.

Of the 61 variables we tried, only these four needed the workaround.
The cfg accepted all 36 resolutions and ten pixel formats in both
SDKs. Of 43 buttons, `ACTIVATE_SELECTED_ITEM` failed to parse.
Adding `CROUCH` or `MOVE_UP` had no measurable effect on eye level
in the switch test.

### Can the labels tell me which monster that is?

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

## How accurately can you measure a distance?

Let the green spawn effect fade. It can hide even a wall from the
depth camera. At eye level, if the byte reads 26, the wall is
about 200 units ahead.

We estimated forward distance from the depth byte as
`13.58 + 7.14 × byte`, using frontal views at 640 × 360. We then
turned 45° and tried the estimate across the image. For distances up
to 1,280 units, the median absolute error was 2.0 units and the
95th percentile was 5.2 (1,763 rays).

Treat 191 as "far". We got that same reading anywhere from 1,380 to
1,800 units. Using it as an exact distance puts walls
on your map where there's open space.

## Can I see rooms I haven't visited?

Try placing a barrel in the next room, just behind a solid wall.
In a local one-player game, `WHOLE` draws walls you haven't seen.
`OBJECTS_WITH_SIZE` even marks the hidden barrel.

Join the public referee and hold still in the same spot. In this
scene **both modes produce exactly the normal exploration map**.
Neither shows the next room or either barrel, even the one in
plain sight. You can still rotate the map and draw floor textures.
Test these settings as a contestant. Practicing offline can give
a player information it won't get in the match.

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
