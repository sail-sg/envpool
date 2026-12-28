# Speedrunning 510 new Doom maps

How quickly can a player find the exit on a level it has never seen?
The [2018 single-player competition](https://www.aicrowd.com/challenges/visual-doom-ai-competition-2018-singleplayer-track-1)
gave each agent five minutes per final map, including respawns. Here we
use its time limit and scoring on a new draw of difficulty-3 maps. The
2018 finals are still missing. Six of the original maps were also
[edited for regrading](https://groups.google.com/g/vizdoom/c/UQXrW6rJupM).
If they turn up, check for overlap and report that race separately.

| Split | Maps | How it's used | Clears needed to exceed 95% |
| --- | ---: | --- | ---: |
| [Train](splits/train.csv) | 400 | Develop the player and review failures | 381 |
| [Validation](splits/val.csv) | 50 | Select among players developed on train | 48 |
| Test | 50 | One evaluation after freezing the player | 48 |
| Simulated finals | 10 | The same frozen player, scored separately | 10 |

A clear requires actually exiting the level. Death and respawn both
cost time. An unfinished map costs the full 300 seconds. First aim to
clear more than 95% of each development split. Then minimize **total
in-game time across all maps**, including timeouts, while staying above
both thresholds. Keep every blind result. Changes made in response to
a blind result need new, independently drawn maps to qualify again.

## Try the player

Can it still finish after dying? In the
[regular test](../../../envpool/vizdoom/vizdoom_test.py), we first let
the lava kill it, then hand it the controls. It has to respawn, pick up
a shotgun, fire it and finish within 14 seconds, including the wait
on the lava. In MAP02, the guard and switch are in the other wing.
You can open either map in a Doom editor.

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

| July 28 host | Exits | Time per map, mean ± SD | Median | Exits after respawning |
| --- | ---: | ---: | ---: | ---: |
| Train | 388/400 | 51.77 ± 63.17 s | 28.94 s | 156 |
| Validation | 50/50 | 45.88 ± 46.23 s | 34.77 s | 20 |

One real-time match per map. We charged the full 300 s for each of
the twelve timeouts. On 176 maps the player died, respawned and still
finished. Test and finals are still sealed.

Which way around a monster? On the same 20 training maps, charging
less time to pass near a monster, giving it a little less room and
ignoring more distant fights saved 24.1 seconds per map. We froze
those settings and ran the full 450. The difference shrank to 3.0
seconds per map (standard error 3.0) against
[the previous player on these maps][before].
At 438 finishes, we met both thresholds. We had three fewer finishes
and the lowest total time so far.

[before]: https://github.com/sail-sg/envpool/blob/6485c5ba/examples/heuristic/cig2018/results.csv

[Each result](results.csv) includes the last active tic and end clock
from both spectator and player. Divide `tics` by 35 for the graded
time. In the CSV, the `v` in a map ID indicates validation. For example,
race `v049` is [val](splits/val.csv)'s `049.wad`.

Source at [5aa6d9d5](https://github.com/sail-sg/envpool/commit/5aa6d9d53ccab37336bf4462617ce822e7d05cbb).
On Linux x86-64, with the C++ module built with GCC `-O3` and
a two-tic allowance to react, 99.7% of decisions were on time.
Real-time scheduling can change the outcome if you repeat a race.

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

The player surveys walls, watches for signs and plans a route through
rooms it has seen. It can take a detour to gear up, angle a shot
between the doorposts, or shoot on the move. When the exit door
opens, it looks for the back wall to judge where to stand and press Use.

[Its config][screen] enables 17 controls and requests no game variables.
[The SDK client](join.py) rejects extra sensors, passes a read-only
view of the RGB frame to a separate process and sends one byte when
it's time to choose. That process counts its own decisions. The client
never passes it the map, seed, game clock, reward or info. Even health
and ammo have to be read from the screen.

How do you spot a shotgun in a dark room? We put one on a plain backdrop,
chose how far away to stand and took its picture. In the
[player's gallery](../../../envpool/vizdoom/speedrun), we traced
all 409 monster and pickup crops (`observed.npz`) and 18 door and
switch crops (`panels.npz`) to our RGB photos and reproduced them.
There are 64 color-chart photos to measure how the light changes.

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
Keep the spectator, respawns, disabled autoaim and real-time 35 Hz clock. A crash or disconnect never counts as a
clear. Score every failure as 300 seconds. Start each player in a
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
