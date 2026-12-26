# Where did the Atari strategies come from?

If you want to explore Earthworld on your own, stop before the
[routes](#puzzles-and-routes). Some of the sources give away the solution.

All of [these players](atari.md) use only their screen, the step
number and their own history during a game. During development I
also read walkthroughs, watched other players and looked at game
internals. I’ve stopped doing that. I should have disclosed those influences at the time.

## What can I check on the screen?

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
- Try watching **Word Zapper** without firing. All 26 letters
  scroll past. Using glyphs from that game we read STAR,
  FLAME and METEOR on the three winning cards in another game.
  I haven't traced all the corrections for aiming while moving.
- In **Surround**, following the two trails explained their colors
  and the board dimensions. I haven't traced the choice to turn
  north after four moves west.

These measurements explain specific choices today. I still can't
trace every constant in Basic Math, Boxing, Breakout, Freeway,
Hangman, Human Cannonball, Montezuma's Revenge, Ms. Pac-Man,
Othello, Pong, Q*bert, Space Invaders, Surround, 3D Tic-Tac-Toe,
Video Checkers or Word Zapper.

## Earlier use of game internals

| Game | What I used them for |
| --- | --- |
| Bowling | Finding a score ceiling. Since then I've worked out the ceiling from the scoring rules and measured the hooks in play. |
| Freeway | Using the internal collision detector to check how soon a 35th point would be possible. |
| Ms. Pac-Man | Investigating how the game awards points. |
| Enduro | Writing the old driver. To rebuild it I followed the visible road edges and varied the clearance as I passed each car. |
| Q*bert | Earlier work included looking at internals. I abandoned that line of investigation. The scores here are for normal play. |

## Puzzles and routes

| Game | What the source gave away | What I tried in play |
| --- | --- | --- |
| Earthworld | [Item placements][items] and [a delivery route][route]. | Built the raft controller and saw all eleven clues and the prize. |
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

[items]: https://www.ataricompendium.com/archives/articles/swordquest_archive_of_adventure/swordquest_earthworld_solution.html
[route]: https://gamefaqs.gamespot.com/atari2600/585196-swordquest-earthworld/faqs/8428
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
