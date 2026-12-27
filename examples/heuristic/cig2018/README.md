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

**If your server gives you a usable map, depth or labels, keep those
results separate.** The rules said entrants would get noise. Here's
[how to reproduce both settings](observations.md#what-should-i-load).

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
`VizdoomCustom-v1` in EnvPool 1.4.0 runs the screen-only player.
Both still charge for deaths and respawns. Spawn point, tick timing
and time available to think can differ from a match. Label these
development times separately.
