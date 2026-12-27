# What could a contestant see?

The [2018 single-player rules](https://www.aicrowd.com/challenges/visual-doom-ai-competition-2018-singleplayer-track-1/challenge_rules)
let players choose the screen size, format and several rendering options.

Use [contestant.cfg](contestant.cfg) for the main speedrun. Load it in
the **2018 contestant client** before joining the host. It leaves depth,
labels and automap off.

```python
from vizdoom import DoomGame

game = DoomGame()
game.load_config("contestant.cfg")
```

To see the extra images the public server supplied, also call
`game.load_config("public-buffers.cfg")` before `init()`. Compare
`state.depth_buffer`, `state.labels_buffer` and `state.automap_buffer`
with `state.screen_buffer`. Keep scores using these images separate.
Neither configuration requests absolute position. Don't forward label
metadata to a player. It includes world coordinates.

These are client configs. In EnvPool 1.4.0, enabling depth in a cfg
still gives `VizdoomCustom-v1` a screen-only Gymnasium observation. The other
16 scenarios keep their default observations. No player reads `info`.

## Which switch ends the game?

![Two identical green switches. The red exit line moves from the left switch to the right between matches.](two-switches.webp)

All three views came from the contestant in two-client matches. We built two versions of this room. **Only one thing changed**
between them. Which switch ends the game when you press it?

Load the public buffers config. In ordinary `NORMAL` map mode the
active switch has a pure red line along its face. A player that turns
toward red, checks the depth and presses Use picked the correct side
both times. A closed door sits between the switches. Its edge is
brown. We've also seen the red line at the exit of a generated
training map.

**Leave `automap_rotate` out of your 1.1.6 config file.**
Setting it to `false` after enabling automap made
`game.is_automap_buffer_enabled()` return `False`, even though
`load_config()` returned `True`. To rotate, call
`game.set_automap_rotate(True)`.

You can also switch the floor view in the middle of a run.

```python
game.set_automap_render_textures(True)
```

Try this while standing still. Where the plain map shows outlines on
a brown background, you'll see the room's actual floor tiles. Set
it back to `False` for easier reading of the lines. We tried both
directions twice as the contestant in a live match.

## Which settings help?

| Setting | What it buys |
| --- | --- |
| 16:9 | More of the room fits in view. With the same camera pose and 640 columns, we measured a horizontal field of view of about 106° at 640×360 and 90° at 640×480. |
| Hide the held weapon | See items on the floor where the gun would obscure them. |
| Hide the crosshair | Keep small distant objects visible at the aiming point. |

The rules also permit the game variables apart from player position.
In 1.1.6 these included heading, pitch, velocity, health, armor,
weapon inventory, ammunition and whether the weapon was ready.
For instance, a player could integrate velocity to draw its path from
an arbitrary origin. The speedruns never request absolute position.

## Did the public server mask depth?

The rules said depth, labels and the automap could be enabled but
would contain noise. We tested that promise using the archived host
and both the published random-agent and [starter-kit](https://github.com/crowdAI/vizdoom2018-singleplayer-starter-kit/blob/2125f00d79b216fb2821e0d674f5abe0b7b6dd92/Dockerfile)
client binaries. We requested those buffers in a room we built with
barrels at different distances.

| Client observation | Public single-player host | The same host with `+viz_nocheat 1` |
| --- | --- | --- |
| Depth | Near and far barrels have distinct depths | Buffer absent |
| Labels image | Silhouettes match the objects on screen | Buffer absent |
| Automap | Renders the room and player marker | All zeros |
| Heading and velocity | Change with turning and walking | Stay zero |

The [published server](https://github.com/crowdAI/vizdoom2018-host/blob/6b206aa87a0d69cee5831102f17a47469964ad68/host.py)
sets `viz_nocheat` only for multiplayer. These measurements don't
tell us which build or flags ran in the private finals. ViZDoom
1.1.6 also supports an indexed-color screen, grayscale and several
RGB formats. It has a sound toggle, but its observation API has no
audio buffer, full-world object list or sector geometry like newer
versions. It does provide metadata for labeled objects when labels
are available.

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
1,800 units. It would put phantom walls on a floor plan.

## Does the automap reveal the way to the exit?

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
