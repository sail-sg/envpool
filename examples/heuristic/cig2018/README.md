# Speedrunning Doom from the screen

![At 75.49 s on training map 333, the previous player is still by a gray crate. The current player is pressing the exit switch.](back-at-the-signs.webp)

Both players saw an EXIT sign at 20.8 s, died, and respawned. At
45.09 s they had exactly the same view. The previous player strafed
left. This one went right and finished **34.40 s sooner**.
That turn can lose time, too. On training map 117 we lost 102.63 s.
These are synchronized practice games. See the
[real-time results](#what-time-did-we-get) for the full 450-map comparison.

All the [player][policy] sees is the first-person RGB image, including
the HUD. It draws a route from what it's seen.
When 45 s of decisions pass, it checks whether its route still leads to
an EXIT clue. If so, it sticks with the drawing for 90 s in all. If it's
lost the trail, it redraws every 45 s. It remembers doors, signs and
its bearings across redraws.

For this [CIG 2018](https://www.aicrowd.com/challenges/visual-doom-ai-competition-2018-singleplayer-track-1)
practice set we drew new maps with the difficulty-3 preset. Deaths and
respawns both count against the time limit.

| Split | Maps | How it's used | Clears needed to exceed 95% |
| --- | ---: | --- | ---: |
| [Train](splits/train.csv) | 400 | Develop the player and review failures | 381 |
| [Validation](splits/val.csv) | 50 | Compare frozen candidates | 48 |
| Test | 50 | One evaluation after freezing the player | 48 |
| Simulated finals | 10 | The same frozen player, scored separately | 10 |

A clear requires actually exiting the level. Death and respawn both
cost time. An unfinished map costs the full 300 seconds. First aim to
clear more than 95% of each development split. Then minimize **total
in-game time across all maps**, including timeouts, while staying above
both thresholds. Keep every blind result. Changes made in response to
a blind result need new, independently drawn maps to qualify again.

## Try the player

[Build and install this revision](../../../docs/content/build.rst),
then give the player the two images from the regression test. This needs no map, referee or 2018 SDK.
Run from the repository root. `-I` loads the installed wheel.

```sh
python -I - <<'PY'
import numpy as np
from envpool.vizdoom.heuristic import CIG2018

with np.load("envpool/vizdoom/testdata/on_the_way_out.npz") as photos:
    for name in ("at_the_exit", "at_the_keypad"):
        obs = np.take(photos["palette"], photos[name], axis=1)
        action = CIG2018()(obs, 0)
        print(f"{name}    forward={bool(action[3])}    use={bool(action[1])}")
PY
```

It should walk between the EXIT signs in the first photo and press Use
at the keypad in the second. Both are first looks. In a game the same
player also remembers what it's seen.

Can it still finish after dying? In the
[regular test](../../../envpool/vizdoom/vizdoom_test.py), we first let
the lava kill it, then hand it the controls. It has to respawn, pick up
a shotgun, fire it and finish within 14 seconds, including the wait
on the lava. In MAP02, the guard and switch are in the other wing.

For a timed match you'll need EnvPool built from this revision and
a separate interpreter with the [2018 ViZDoom SDK][host]. To try
the same rooms without a referee, run this from the repository root.
Use the archived Linux SDK's Python 3.5 for `join.py`. Pass the
absolute path to the Python with EnvPool installed in `--python`.

```sh
python3.5 examples/heuristic/cig2018/join.py \
    envpool/vizdoom/testdata/choose.wad MAP01 --practice 10 \
    --iwad /path/to/freedoom2.wad --python /path/to/envpool/bin/python
```

To join a match on localhost, use the host's WAD and level, omit
`--practice` and pass `--port` if you changed the host's default.

### What time did we get?

**3 h 21 min 6 s to play 450 maps**, averaged over two laps. Each lap
exceeded 95% clears on train and on validation. We used the July 28
asynchronous host and its default one-second respawn delay. Test and
simulated finals stay sealed.

| Lap | Player | Train exits | Validation exits | Deaths seen | Median per map | Total |
|---|---|---:|---:|---:|---:|---:|
| 1 | Previous | 397/400 | 49/50 | 306 | 16.09 s | 13,831.80 s |
| 1 | This PR | 399/400 | 48/50 | 288 | 15.57 s | 12,553.69 s |
| 2 | Previous | 398/400 | 49/50 | 201 | 16.03 s | 11,715.83 s |
| 2 | This PR | 398/400 | 50/50 | 211 | 15.23 s | 11,578.60 s |

“Previous” is the fastest player from development before this one.
It redrew every 90 s. Each row in [results.csv](results.csv) pairs
the two times at 35 Hz. `tics` is this PR and `control_tics` is Previous.
Maps starting with `v` are validation maps. We reversed who went
first on lap 2. One host failed to bind its port (lap 1, train 371).
We charged the full 300 s and didn't replay it.

Both laps were faster overall. We saved 13 min 18 s per lap on train
and lost 1 min 31 s on validation. The result is sensitive to the
maps. Resampling within each split, keeping all four attempts per map
together, gives a 95% interval from losing 482 s to saving 1,879 s per
lap. On five maps we couldn't rule out CPU sharing between matches.
Even the worst case of dropping affected maps and their paired runs
gives positive savings (555 s per lap on average).

### What happens after a death?

Watch the health readout in the status bar. If you die, the July 28
host brings you back into the **same game**, even if you don't press
anything. In our lava room we let go of every button. Health hit
zero at tic 257 and returned to 100 at tic 293. We saw the same
36-tic wait in all nine trials (three starts each with Use released,
held or tapped). The clock kept running.

The [player][policy] also taps Use when it sees zero health. This works
in the native EnvPool practice room too, where leaving the buttons
alone for twelve seconds left us dead. When health returns, the player
remembers the rooms it saw and reads what weapons it has. On the way
back it can step over a monster it killed in its last life and collect
its clip.

### What if there's a monster in front of the switch?

The monster can look like a wall that's always square to the camera.
It used to turn the compass as it charged. In the [test photo](../../../envpool/vizdoom/vizdoom_test.py)
there's still a way to read the angle. The lamps on the real wall look
247 and 359 pixels tall. Use two wall readings for the compass only
if you can tell which is nearer.

Likewise, when one end of an EXIT plaque looks smaller, the player
expects the letters at that end to be closer together. It runs between
paired signs and presses a switch within reach, even on its way elsewhere.
It [fits its position to the walls in view](../../../envpool/vizdoom/vision/location.cc).
When running parallel to a wall doesn't change its appearance, it relies
on its last movement to estimate how far it slid.

Getting hit tints the whole scene red, even the letters on the HUD. We
measured how their colors changed in practice. We can still recognize
a tinted color if it uniquely identifies one ink in the photos.

### What may the player see?

[Its config][screen] enables 17 controls and requests no game variables.
[The SDK client](join.py) rejects extra sensors, passes a read-only
view of the RGB frame to a separate process and sends one byte when
it's time to choose. That process counts its own decisions. The client
never passes it the map, seed, game clock, reward or info. Even health
and ammo have to be read from the screen.

If the screen is invalid or the player loses track of where it is
(e.g. an estimate carries it outside its drawing), it reports the
reason and stops. That counts as a 300 s failure. Zero health is a
normal reading and play continues.

How do you spot a shotgun in a dark room? We put one on a plain backdrop,
chose how far away to stand and took its picture. In the
[player's gallery](../../../envpool/vizdoom/speedrun), we traced
all 409 monster and pickup crops (`observed.npz`) and 19 door and
switch crops (`panels.npz`) to our RGB photos and reproduced them.
The keypad comes from train 035. We also use 64 color-chart photos to
measure how the light changes.

We cut the health and ammo digits (`fonts-from-playing.npz`) out
of 492 frames from our own games and read them by eye. See the
[Freedoom license][art].

If you're studying what sensors the 2018 servers enabled, see
[the separate experiments](observations.md). Keep scores with those
configs separate from the race above.

[policy]: ../../../envpool/vizdoom/speedrun/runner.py
[screen]: ../../../envpool/vizdoom/speedrun/contestant.cfg
[art]: ../../../envpool/vizdoom/speedrun/Freedoom-LICENSE.txt
[host]: https://github.com/crowdAI/vizdoom2018-singleplayer-starter-kit/tree/d22a5c619d823d20c7dfad89150d910991856374

## What's on the maps?

In the [July preset](https://github.com/mwydmuch/PyOblige/blob/e028d327c22d46b62948ede01eeb69018f3945fd/pyoblige/wad_configs.py),
`few` falls back to the generator's **normal** monster quantity. Keys
are off. Even on these small maps you can encounter lava, barrels and
doors. Enemies and weapons also depend on a level's place in a campaign.
For example, our audit found Cacodemons on 12 of 44 episode maps and
none of 500 standalone maps at this setting.

Each split samples ten cases equally.

| Requested length | Levels sampled |
| --- | --- |
| Single | MAP01 |
| Four maps | MAP01, MAP02, MAP03, MAP04 |
| Eleven maps | MAP01, MAP04, MAP07, MAP09, MAP11 |

Each map gets its own generator seed, bundle and game seed. We keep
the selected level with its original number and the bundle's shared
resources. Its siblings never enter another split.

## Which copy should I play?

Use the WAD whose SHA-256 matches the manifest. Rerunning the
historical generator on the same seed can change wall segments and
rendered pixels even when the floor plan and item placements agree.
The archived WADs define this benchmark.

[The commitments](splits/commitment.json) identify both archives and
all four manifests by SHA-256. Test and finals are sealed together
and kept off the development machine. Only train and validation
files are available during development.

Before sealing, we checked each new layout against earlier draws and
3,847 previously inspected layouts, including DoomNet training maps.
We compared walls, steps and triggers on a coarse grid, accounting for
rotations, reflections and translations. We redrew one candidate whose
estimated intersection over union reached 0.5. This screens for near
duplicates without claiming that every pair plays differently. We kept
maps regardless of difficulty. This map processing runs separately from
gameplay. The player never gets a manifest, seed or WAD.

### Which game data do I need?

For these scores, use [Freedoom Phase 2 v0.13.0](https://github.com/freedoom/freedoom/releases/tag/v0.13.0),
the same release EnvPool uses. Check with `sha256sum freedoom2.wad`.

```text
a8772e088847032510d97ba2312406a6998f21cbab44d4ff10696faa9c0ecd4b  freedoom2.wad
```

The [2018 SDK's installer](https://github.com/Farama-Foundation/ViZDoom/blob/c6ae517e255ea8ff6c27972b6df9edaabcda65bd/scripts/download_freedoom.sh)
specified 0.11.3. We haven't verified the private finals' game data.
Our times are for the new maps and game data, played with the
archived 2018 server and clients.

## Timing the run

**Record which referee you used.** The server recommended in the
starter kit masks sensors that work in the
[July 28 grading image](observations.md#which-exact-referee).
For a matched start you can set `+viz_nocheat 1` on the grading
host. This lets us reuse the game seed and timekeeping. Check
[the recording](observations.md#how-do-you-know-it-was-the-mask)
to confirm the mask was set.

Start a fresh host and contestant for each map, with the manifest seed.
Keep the spectator, respawns, disabled autoaim and real-time 35 Hz
clock. A crash or disconnect never counts as a clear. Score every failure as 300 seconds. Start each player in a
fresh process with no map name, seed, reward, `info`, end flags or
referee clock in its input.

### Does a zero mean an instant finish?

We built a room with an exit switch straight ahead and joined the
July 28 host. The spectator's clock went from tic 41 to **0** as
we exited. Dying first took us to tic 321, then again to 0 on exit.
The host read that final zero for both scores. On new training map
028 we saw the same jump at the end of a solo run. Timeouts worked
differently. The clock stayed at the limit.

So for these speedruns, keep the last live reading, as in
[ViZDoom's own 1.1.6 timing example](https://github.com/Farama-Foundation/ViZDoom/blob/c6ae517e255ea8ff6c27972b6df9edaabcda65bd/examples/python/cig_singleplayer_host.py#L74-L91).
Log it on both spectator and player, take the later of the two and
divide by 35. Keep the host's original final reading too. If there's
any doubt that the player exited before the limit, verify the replay
before counting a clear. Don't infer the timekeeping used in the
private finals from this public setup.

### Faster experiments

There are also two ways to play synchronously in a solo co-op game.
The 1.1.6 starter kit can run the contestant cfg.
`VizdoomCustom-v1` runs the same player on EnvPool's engine.
Both still charge for deaths and respawns. Spawn point, tick timing
and time available to think can differ from a match. Label these
development times separately.

Why did we move the decision earlier? Here we could stop the clock
at 90 seconds in each of the previous player's training games and
keep the finish time for any game that ended earlier. That alone
accounts for 8,520.51 s of its 9,372.69 s total. An improvement that
only kicked in after 90 s could save at most 9.1%, even if the rest
of each game took zero seconds.
