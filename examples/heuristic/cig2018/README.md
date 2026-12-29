# Speedrunning new Doom maps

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
| [Validation](splits/val.csv) | 50 | Score the frozen player | 48 |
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

On the July 28 competition host, **450 maps took 3 h 29 min on average**.
That's from spawn to exit, including deaths and respawns. Every failed
attempt here reached the 300 s time limit. We tuned the player on the
400 training maps and scored the frozen player on those and the 50
validation maps. Both sets of blind maps are still sealed.

| Lap | If still exploring at 90 s | Train exits | Validation exits | Deaths | Median per map | Total |
|---|---|---:|---:|---:|---:|---:|
| 1 | Keep paths | 390/400 | 50/50 | 318 | 14.70 s | 14,125.34 s |
| 1 | Redraw | 396/400 | 49/50 | 226 | 14.60 s | 12,106.77 s |
| 2 | Keep paths | 394/400 | 49/50 | 205 | 14.96 s | 12,290.03 s |
| 2 | Redraw | 398/400 | 50/50 | 259 | 16.77 s | 12,977.06 s |

**We saved 11 min 6 s per lap** against the previous player in the same
meet. Of the games still going at 90 seconds, we reached the exit in
44/51 with the new player and 28/45 with the previous one. Time spent
past 90 seconds fell on both laps. On maps both players finished we
were 7 min 32 s slower per lap overall.

In real time the same key can arrive a frame later. We reversed who
went first on each map for lap 2. We won that lap by five exits and
lost it by 11 min 27 s. Stop each game's clock at 90 seconds, before
the first redraw, and we'd already spent 21 extra minutes that lap.
On validation alone we averaged a 2 min 1 s slowdown. If we resample
maps within each split, keeping all four attempts on each map together,
the middle 95% of savings per lap range from −593 to +1,966 s.

[Each CSV row](results.csv) has one attempt and its same-lap control.
Divide `tics` and `control_tics` by 35 for the two times. On Linux
x86-64 we set a new record of 12,541.91 s per lap. Our previous record
was 13,493.83 s and our [original player][earlier] took 23,002.51 s.

[earlier]: https://github.com/sail-sg/envpool/blob/eba3f88d3f8c973249e9ccf79b9ed5ae126702ac/examples/heuristic/cig2018/results.csv

### Can it get back to an exit it's already seen?

![Both face the gray crate. Five seconds later one faces a corner and the other can see the exit again.](back-at-the-signs.webp)

We took these photos during synchronized practice on training map 333.
Both players had seen the two EXIT signs at 20.8 s, died twice,
and picked up 20 shells on the way back. At 90.63 s their screens
were still identical. This is where they first pressed different buttons.

Every minute and a half we [redraw the paths][policy] from where we
think we are. We keep our bearings and remember doors
and signs. Here, that got us back in front of the two signs in 5.6 s.
We pressed Use at 109.94 s. The player that kept its paths timed out.
On 017, redrawing cost us two minutes. Across all 400 training maps
in this practice session we went from 394 to 399 exits and saved
19 min 10 s. Every game that had finished within 90 s still finished
at exactly the same time. In the *real-time* races above, all four
runs of 333 finished before the first redraw.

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

Watch how long it takes to get back in an earlier run on training map 319.
Health drops to zero at 12.37 s. At 13.40 s we're back at the start
with 100 health, still carrying the gun we picked up and the same 24
shells. We run through the courtyard, fire, and hit the exit switch
7.60 s after getting up. Total time was 21.09 s. We started a separate
match for that recording and left it out of the scores above.

### Can it still see when it gets hit?

Watch the status bar. On a hit, even the lettering turns red. We
measured that tint on the letters during training. When we look up a
color from our practice photos, we also accept tinted versions where
the color still identifies a single ink.

Before teaching the player to redraw, we timed this change.
We raced it against the same player with its old color table,
alternating who went first. In the first lap it saved 43.60 s over
450 maps. In the rematch it saved 964.20 s. Both players cleared over
95% of each split on both laps. We took the new player by total time,
although on validation alone it was 57.91 s slower per lap.

How much time did the change itself save? Our estimate is 1.12 s per
map. Resample maps within each split, keeping all four attempts on a
map together, and the 95% interval goes from a 1.91 s slowdown to a
4.19 s saving.

### How do you know which way you're facing?

Look at the [training photo in the test](../../../envpool/vizdoom/vizdoom_test.py).
Two identical lamps on the switch wall look 247 and 359 pixels tall.
We're seeing the wall at an angle. In front of it there's a monster
facing us square on. The old player used him as a compass and turned
its drawing of the room by 20 degrees. Now it only uses a pair of
wall readings for this measurement if it can tell which is nearer.

How far did we run along that wall? Sliding parallel to it can
leave the wall at exactly the same angle and distance. We use our
last movement to predict how far we slid. When choosing among
possible positions, [fit each one to the walls in view](../../../envpool/vizdoom/vision/location.cc)
and check how well it lines up after the fit.

Before changing the color table, we also raced a player that picked one
position and refined it. On a third training start, we randomized
who went first, with each player leading on 200 maps. Fitting each
candidate cleared 394/400 in 11,983.51 s. Picking a position first
cleared 389/400 in 13,445.26 s. Across
three training starts per version, the fit saved 0.97 s per map on
average. The 95% interval from resampling maps spans a 2.21 s
slowdown to a 4.31 s saving.

To read an EXIT plaque at that angle, the player measures the height
of the frame at each end. That tells it how much of the screen each
letter should occupy. It can run between two plaques or take a closer
look for a switch by a single plaque.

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

How late can another improvement start? In synchronized practice,
this player finished 399 of the 400 training maps in 9,372.69 s.
If it sends the same buttons for the first 90 seconds, it has
**already spent 8,520.51 s**, counting all the games it finished
in less than 90 seconds. Even instant exits on the remaining games
would save less than 10%. That's a good reason to look at the
opening of a slow game before you spend time tuning its last fight.
