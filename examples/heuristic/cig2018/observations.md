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
still gives `VizdoomCustom-v1` a screen-only observation. The other
16 scenarios keep their default observations. No player reads `info`.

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
