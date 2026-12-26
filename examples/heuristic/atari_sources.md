# Where did the Atari strategies come from?

This page records which sources influenced the strategies. For the
openings and scores, see [the Atari examples](atari.md).

All of [these players](atari.md) use only their screen, the step
number and their own history during a game. During development I
also read walkthroughs, watched other players and looked at game
internals. I’ve stopped doing that. I should have disclosed those influences at the time.

## What can I check on the screen?

- In **Enduro**, pick a car in the distance. Mark both road edges at
  the car's height and watch it approach. Expressing its position as
  a fraction of the road width keeps it in the same lane through a
  bend. Comparing turns with and without traffic helps distinguish
  steering from a collision. Keep watching when the car leaves the
  front view. Losing track of a car alongside you can turn a lane
  change into a crash.

  Some of the numbers in the driver are costs, e.g. how much to
  penalize getting close to a car. I tuned those in the
  [rewrite](https://github.com/sail-sg/envpool/commit/5da655a2)
  on six openings. I don't have a measurement or a per-generation
  log to justify each decimal place. Changing a cost from 4.3891
  to 4.4 first changed a steer after 11,144 game frames (gray,
  seed 34951). When I revisited the tuning, one candidate improved
  both return and distance on the 23-frame default opening in gray.
  On the same opening in RGB it failed to qualify and ended at 1,968.
- In **Space Invaders**, pause when all six rows are visible. Pick
  a column and copy each alien's silhouette in both poses. Where
  would an eight-pixel rocket overlap it? That recovered all twelve
  masks used to predict hits. In a new game the model timed 283
  scoring hits correctly. March timing is measurable too. Projecting
  the silhouettes onto their next predicted positions gave the right
  column on 25,775 of 25,990 readings. A reversal or a disappearing
  alien can leave the estimate a few pixels off.
- In **Boxing**, follow the gloves back to the ropes. The left
  and right ropes occupy columns 14–16 and 67–69 of the 84-pixel
  picture. The mat has brightness 132. Halfway from there to the
  black and white gloves gives the two thresholds, 66 and 173.
- In **Human Cannonball** I kept the idea of taking the high arc and
  filmed 108 flights. Fitting the odd speeds predicted the man's
  position at even speeds to within two TV pixels RMS. Aiming for
  the center of the rim gave 840 for speed² × sin(2θ). I haven't
  traced the old value of 810.
- In **Freeway**, walk up for 47 TV frames from a zero-wait start.
  Take [cutouts](atari.md#other-games) of the bird at frames 3 and
  6. Which one should you use when its top is at row `y`? The first
  if `(y + 2) % 8 < 4`. Of eight possible offsets, `+2` was the only
  one that fit all 47 pictures. Slide these cutouts across a car
  cutout. Marking a position unsafe wherever the ink overlaps
  reproduced the existing traffic model for all ten lanes. We
  kept the crossing search shared with Alien.
- In **3D Tic-Tac-Toe**, we read the boards in new games and tried
  players that rank open lines in different orders. That led to the
  [fork setup and cursor example](atari.md#other-games).
- In **Surround**, the origins of one old rule (turn north after
  four moves west) are unclear. The player now [counts territory
  from the visible trails](atari.md#how-much-room-have-i-left-myself-in-surround).
  On a match I also counted steps with an ordinary breadth-first
  search. All the distances matched. Even the longest
  (143 steps) fit in the shared pathfinder's byte.
- In **Othello**, I watched Black's replies in 48 games. On 1,271 turns
  it had a choice. Grouping moves by position (e.g. corner first)
  ranked its reply in the top group 1,234 times, with 2.89 moves
  in that group on average. Ranking by number of discs flipped
  got only 391 right, even allowing ties. Those are development
  data. Even there, I saw Black take A3 when the model ranked G6
  alone first. Watch [two different replies](atari.md#why-did-i-play-b3-in-othello)
  against the current player.
- **Hangman** used to exclude letters based on a list of 128 words.
  We'd said we dealt them with the RESET switch. That experiment used
  a custom C++ runner, RAM and saved states. We've removed those
  exclusions. Try the new player
  [when R appears](atari.md#what-can-i-guess-from-one-letter-in-hangman).
  We counted letters in twelve words we saw in play. The reviewer saw
  the old hint about mutually exclusive letters while checking its
  source. The author saw it after writing the first version.
- We saw two hints in the
  [old examples](https://github.com/sail-sg/envpool/blob/5558b549/examples/heuristic/atari.md).
  **Video Checkers** suggested offering a piece for trade and
  following forced captures to the end. We kept both ideas in the new
  six-ply search. **Word Zapper** suggested
  [using the pause after shooting O to catch M](atari.md#am-i-spelling-the-right-word).
  We measured the aim, letter spacing and pause in new games.
- **Breakout and Pong** had been part of the earlier investigation
  using internals. Here you can
  [measure what LEFT does](atari.md#why-is-the-paddle-still-moving).
  We fitted paddle models from new games before reading the previous
  players. Across 24 fits in Breakout, the median center, gain and
  lag coefficient round to 107.1, 5.75 and 0.49. The travel limit
  rounds to 16.58 frames of input. Pong's final gain (−5.78),
  lag (0.70) and shot offset (7.5) are choices we tried in play.
  We kept the original approach of trying short button sequences
  before contact. We also checked the Breakout ball model. A fast
  ball typically crosses 16 pixels horizontally and 27 vertically
  over eight game frames.

The [pull request](https://github.com/sail-sg/envpool/pull/462)
tracks which scores we've checked again with the new players.

- In **Q*bert**, [look at the summit between two observations](atari.md#did-i-miss-the-last-cube).
  A hop lasts about 30 game frames. Hopping out and back told us when
  the next visit would finish a color and when it would undo it. On
  later boards the player uses those counts to plan a path to the
  disc. I kept the different early sweeps after trying to use the same
  one on every opening. Arriving a frame too late for a jump can cost
  five frames, enough for an enemy to meet you on the next cube.
  Two bits of the superseded tests turned up during integration.
  A linter printed an obsolete import name after the new player had
  cleared 29 boards. Later, checking River Raid turned up an old
  Q*bert comment about counting boards by their side colors and part
  of an old score. By then the 34-board recording and tests that
  count painted tops were finished. Neither influenced the moves or
  the grading.

- In **Ms. Pac-Man**, try following the dots at the end of
  [maze five](atari.md#how-do-i-know-i-cleared-the-maze).
  We compared the cyan sightings to color photos. Some turned out
  to be our own mouth or a flashing ghost. Looking for the stripe
  under the eyes kept all four real sightings in the four games I
  checked. It can still miss ghosts in a crowd or wrongly predict
  that we’ll get past one in a narrow street.
- For **Earthworld** I started again from the opening room. We
  traded objects and checked the halls for new messages, including
  [two that earn zero reward](atari.md#why-do-seven-earthworld-clues-pay-five-points).
  After reading seven clues, we visited the halls again and again,
  moving objects each time. For every four objects, we saw each
  way of assigning them to three consecutive rooms. There could
  be other objects in those rooms. We learned from `27 2` that
  what you've read can matter too. We didn't find an eighth page
  and the ending remains open.

## Earlier use of game internals

| Game | What I used them for |
| --- | --- |
| Bowling | Finding a score ceiling. Since then I've worked out the ceiling from the scoring rules and measured the hooks in play. |
| Freeway | Using the internal collision detector to check how soon a 35th point would be possible. |
| Ms. Pac-Man | Investigating how the game awards points. |
| Enduro | Writing the old driver. To rebuild it I followed the visible road edges and varied the clearance as I passed each car. |
| Q*bert | Earlier work included looking at internals. I abandoned that line of investigation. The scores here are for normal play. |

## Puzzles and routes

- **Montezuma’s Revenge.** Our earlier example and tests gave away
  the shortcut that spends a life for the first key, the sword
  against the spider and the first three prize totals. I used
  those hints to choose what to try. After completing a route
  with a torch, I saw that our previous player had gone through
  in the dark, carried a sword across the bridge and picked up
  jewels at a different rate in the treasury. That prompted
  experiments with the shorter route and with jumps closer to
  the center. I measured the run-ups at the skulls, the bridge
  crossings and the reach of a jump in new games.
  [Replay the route and count the jewels.](atari.md#does-every-pyramid-pay-10000)

| Game | What the source gave away | What I tried in play |
| --- | --- | --- |
| Earthworld | The previous player used a published solution to decide where to put the objects. See the [original disclosure](https://github.com/sail-sg/envpool/blob/c81d104a/examples/heuristic/atari_sources.md) for the sources. | I discarded that route. Walking from the first room, I drew the exits, numbered the objects by shelf position and tried new placements. Omitting a piece and changing the order let me check the [two pages that pay zero](atari.md#why-do-seven-earthworld-clues-pay-five-points). |
| Private Eye | The [booklet map][streets] shaped even my later route. | Photographed both streets and tried every window with and without a jump. On Linux, seed 8347, watching the wheels leave the road scored 100,800. Treating a narrow image of the car as a turn scored 100. |
| Pitfall | [When to take the underground shortcut][shortcut], including the rolling-log landmark. | Tried a different westbound route. |
| Pitfall II | [Room-by-room directions][rooms] and [a runner's account][runner], including a shortcut after a rescue. | [Checked when the final 10,000 paid out](atari.md#did-i-get-the-last-10000-in-pitfall-ii). |
| H.E.R.O. | Used [mine maps][mines] in the 40-miner run. | Later started with an empty map and learned exits over repeated games. One such game with zero opening NOOPs rescued 19 miners and ended in mine 20 (232,940). |
| Pac-Man | Read [Joystik on repeating routes][turns] and the manual. | Found the turns and vitamin timing. |

In that 19-miner game, EnvPool and Gymnasium agreed on all 278
saved room views, rewards, end flags and final RGB. Gymnasium
repeated its previous grayscale frame at termination. An earlier
player rescued 12 miners on four fresh starts.

## Moves we tried because of something we read or saw

| Game | Decision |
| --- | --- |
| Elevator Action | [Wait by the left shaft][shaft] on floor nine. |
| Kool-Aid | [Dive in][dive]. We found which straw to leave until last. |
| Journey Escape | [Back away diagonally][ship] to reach the ship. |
| Frostbite | [Jump through geese and crabs][geese]. Tested it and dropped the midair collision check. |
| Phoenix | [Shoot newly hatched birds][birds] at close range. Also saw [arcade tips][arcade] in search results. |
| Road Runner | [Double back][back]. Also read [advice for later stages][later]. |
| James Bond | Choose [where to land][landing]. |
| Video Pinball | Test [the rollovers][roll]. |
| River Raid | Prioritize [fuel and bridges][fuel]. |
| Star Gunner | [Intercept enemies][gather] as they gather. |
| Mario Bros. | [Bump the platform from below and kick the flipped turtle][flip]. Also read about POW and fireballs and saw [a game review][review]. Measured when to jump and turn. |
| Krull | [Look for the glint, collect Glaives and break the cage][glint] before fighting the Beast. Measured the web motion and where to stand for the throw. |
| Name This Game | An early shot predictor used advice on [where a shark is worth more][shark]. |

## Other advice I saw

I can't always tell whether it changed a move.

- In **Up N Down** we were already collecting flags when we read about [bends, jumps and flags][flags].
- Some **Chopper Command** flights already faced right when we saw the advice to [stay left and face right][stay].
- For **E.T.** I read about [the symbols][symbols] and saw search snippets on [leaving wells][wells] and [power zones][zones].
- For **Kangaroo** I read about [ducking, punching, fruit and bells][bells].
- For **Time Pilot** I read about [approaching head-on just outside collision range][range].
- In **Gravitar** I looked up [where to find the reactor][reactor] and saw a guide snippet.
- In **Assault** I looked up [the ending][ending] after we'd seen we could still score after the planes stopped coming.
- In **Asteroids** I only saw video titles.

[streets]: https://www.digitpress.com/library/manuals/atari2600/private%20eye.pdf#page=2
[shortcut]: https://forums.atari.io/topic/509-pitfall-walkthrough-kill-screen/
[rooms]: https://atariage.com/2600/archives/strategy_pitfall2_tips.html
[runner]: https://speeddemosarchive.com/Pitfall2.html
[mines]: https://atariage.com/2600/archives/HEROMaps/index.html
[turns]: https://vgpavilion.com/mags/1982/12/joystik/pac-man/
[shaft]: https://www.youtube.com/watch?v=qrBE8iUwgg4&t=190s
[dive]: https://recordsetter.com/world-record/highest-score-kool-aid-man-atari-2600/34296
[ship]: https://static.atariage.com/manual_html_page.php?SoftwareLabelID=252
[geese]: https://www.atariage.com/manual_html_page.php?SoftwareLabelID=199
[birds]: https://www.atariage.com/2600/manuals_old/phoenix.html
[arcade]: https://strategywiki.org/wiki/Phoenix/Gameplay
[back]: https://www.atariage.com/2600/manuals_old/road_runner.html
[later]: https://www.atariprotos.com/2600/software/roadrunner/roadrunner.htm
[landing]: https://atariage.com/manual_html_page.php?SoftwareID=1094
[roll]: https://www.atariage.com/2600/manuals_old/video_pinball.html
[fuel]: https://atariage.com/manual_html_page.php?SoftwareLabelID=409
[gather]: https://manuals.plus/telesys/star-gunner-stargunner-atari-2600-video-game-system-manual
[flip]: https://www.atariage.com/2600/manuals_old/mario_bros.html
[review]: https://www.atariprotos.com/2600/software/mariobros/mariobros.htm
[glint]: https://www.atariage.com/2600/manuals_old/krull.html
[symbols]: https://www.atariage.com/manual_html_page.php?SoftwareLabelID=157
[wells]: https://gamefaqs.gamespot.com/atari2600/563239-et-the-extra-terrestrial/faqs/14398
[zones]: https://www.randomterrain.com/atari-2600-memories-et.html
[flags]: https://www.atariprotos.com/2600/software/upndown/upndown.htm
[bells]: https://www.atariage.com/manual_html_page.php?SoftwareLabelID=923
[shark]: https://www.atariage.com/2600/manuals_old/name_this_game.html
[reactor]: https://primagames.com/eguides/atari-flashback-the-essential-companion-guide/1983-87/gravitar
[stay]: https://atariage.com/manual_html_page.php?SoftwareID=921
[range]: https://videogamecritic.com/2600tt.htm
[ending]: https://forums.atariage.com/topic/194912-atari-2600-games-you-can-completebeat/
