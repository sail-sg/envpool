# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check scores and milestones in real games from reset."""

import itertools
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing

import numpy as np
from absl.testing import absltest, parameterized

import envpool.atari.registration  # noqa: F401
from envpool.atari._card_table import Play, table
from envpool.atari._elevator_action import floor_number
from envpool.atari._entombed import DIGITS
from envpool.atari._haunted import _FONT as HAUNTED_FONT
from envpool.atari._haunted import _hand as held_item
from envpool.atari._klax import quota
from envpool.atari._road import RaceResult
from envpool.atari._up_n_down import remaining_flags
from envpool.atari._vision import (
    boxes,
    coverage,
    print_glyphs,
    print_tiles,
    read_display,
    spans,
)
from envpool.atari._yars_revenge import FIVE_TO_NINE
from envpool.atari.heuristic import (
    Adventure,
    AirRaid,
    Alien,
    Amidar,
    Assault,
    Asterix,
    Asteroids,
    Atari,
    Atlantis,
    Atlantis2,
    Backgammon,
    BankHeist,
    BasicMath,
    BattleZone,
    BeamRider,
    Berzerk,
    Blackjack,
    Bowling,
    Boxing,
    Breakout,
    BreakTheBank,
    Carnival,
    Casino,
    Centipede,
    ChopperCommand,
    CrazyClimber,
    Crossbow,
    Darkchambers,
    Defender,
    DemonAttack,
    DonkeyKong,
    DoubleDunk,
    Earthworld,
    ElevatorAction,
    Enduro,
    Entombed,
    Et,
    FishingDerby,
    FlagCapture,
    Freeway,
    Frogger,
    Frostbite,
    Galaxian,
    Gopher,
    Gravitar,
    Hangman,
    HauntedHouse,
    Hero,
    HumanCannonball,
    IceHockey,
    Jamesbond,
    JourneyEscape,
    Kaboom,
    Kangaroo,
    KeystoneKapers,
    KingKong,
    Klax,
    Koolaid,
    Krull,
    KungFuMaster,
    LaserGates,
    LostLuggage,
    MarioBros,
    MiniatureGolf,
    MontezumaRevenge,
    MrDo,
    MsPacman,
    NameThisGame,
    Othello,
    Pacman,
    Phoenix,
    Pitfall,
    Pitfall2,
    Pong,
    Pooyan,
    PrivateEye,
    Qbert,
    Riverraid,
    RoadRunner,
    Robotank,
    Seaquest,
    SirLancelot,
    Skiing,
    Solaris,
    SpaceInvaders,
    SpaceWar,
    StarGunner,
    Superman,
    Surround,
    Tennis,
    Tetris,
    TicTacToe3d,
    TimePilot,
    Trondead,
    Turmoil,
    Tutankham,
    UpNDown,
    Venture,
    VideoCheckers,
    VideoChess,
    VideoCube,
    VideoPinball,
    WizardOfWor,
    WordZapper,
    YarsRevenge,
    Zaxxon,
)
from envpool.heuristic import Episode, rollout
from envpool.heuristic_test_utils import check_heuristic
from envpool.python.protocol import GymnasiumStepReturn, InfoDict
from envpool.registration import make_gymnasium


def play_for(
    policy: Atari,
    frames: int,
    observe: Callable[[InfoDict], None],
    *,
    seed: int = 0,
    games: int = 1,
) -> list[Episode]:
    """Inspect the observations and request native photos when needed."""
    options = policy.options_with_limit(frames // policy.skip)
    options["render_mode"] = "rgb_array"
    runs = []
    with closing(make_gymnasium(policy.task, seed=seed, **options)) as env:

        def photo() -> np.ndarray:
            batch = env.render()
            assert batch is not None
            return batch[0]

        def report(screen: np.ndarray, info: InfoDict) -> None:
            observe({**info, "screen": screen[0], "photo": photo})

        def step(action: np.ndarray, ids: np.ndarray) -> GymnasiumStepReturn:
            transition = env.step(action, ids)
            report(transition[0], transition[-1])
            return transition

        for _ in range(games):
            initial = env.reset()
            report(*initial)
            runs.extend(rollout(policy, [seed], initial, step))
    return runs


def _patch(
    obs: np.ndarray, left: int, top: int, width: int, height: int
) -> np.ndarray:
    """Look at the same sign or landmark in RGB or pooled gray."""
    h, w = obs.shape[-2:]
    current = obs if h == 210 else obs[-1:]
    return current[
        :,
        top * h // 210 : round((top + height) * h / 210),
        left * w // 160 : round((left + width) * w / 160),
    ]


def _ink(frame: np.ndarray, margin: int = 72) -> np.ndarray:
    # Column 72 is between the scores in Boxing, Surround and Freeway.
    # The colors can change when the game ends.
    return np.any(frame != frame[:, margin : margin + 1], axis=2)


def _three_on_second_road(
    _first: np.ndarray, last: np.ndarray
) -> tuple[bool, int, bool]:
    # Two pink cars, each eight pixels long, become four after we
    # fill all five homes. One car can be offscreen.
    cars = np.all(last[124] == [198, 89, 179], axis=1)
    spares = last[184, :40, 0] == 236
    # Look for the flag in each of the five homes.
    homes = last[13:26, :, 1].reshape(13, 5, 32)[:, :, 10:22]
    filled = (homes == 126).sum(axis=(0, 2)) == 52
    lives = int((spares[1:] & ~spares[:-1]).sum())
    return bool(cars.sum() > 2 * 8), lives, bool(filled.sum() >= 3)


def _borne_off(_first: np.ndarray, last: np.ndarray) -> bool:
    board = last[38:194, 24:136]
    white = np.all(board == 236, axis=2)
    red = np.all(board == [214, 92, 92], axis=2)
    return bool(not white.any() and red.any())


def _ten_to_zero(first: np.ndarray, last: np.ndarray) -> bool:
    # Both units still show the zeros from reset. A vertical stroke
    # has appeared in the winner's tens column.
    want = _ink(first)[6:21]
    want[:, 104:108] = True
    return np.array_equal(want, _ink(last)[6:21])


def _mine_and_spares(_first: np.ndarray, last: np.ndarray) -> tuple[str, int]:
    # On the title card, the mine number and the spare pilots' helmets
    # are yellow. The score that replaces the number is white.
    red, _, blue = last.transpose(2, 0, 1)
    yellow = red > blue
    return read_display(yellow, 179, 96), len(spans(yellow[152]))


def _anglers(first: np.ndarray, last: np.ndarray) -> tuple[int, int]:
    red, _, blue = last.transpose(2, 0, 1)
    scores = read_display(
        red > blue, 8, 40, 48, 104, 112, extra={"183878181818187e": "1"}
    )
    return int(scores[:2]), int(scores[2:])


def _lead(_first: np.ndarray, last: np.ndarray) -> int:
    ink = _ink(last)
    home, away = (int(read_display(ink, 14, x, x + 9)) for x in (36, 100))
    return home - away


def _in_custody(_first: np.ndarray, last: np.ndarray) -> bool:
    # Find the officer's blue uniform against the prisoner's stripes.
    # At the middle stripe his hand reaches two pixels further in.
    red, green, blue = last[84:].transpose(2, 0, 1)
    white = (red == green) & (red == blue) & (red >= 180)
    uniform = (green > red) & (blue > green)
    touch = white[:, :-1] & uniform[:, 1:]
    return bool((touch[:-4, 2:] & touch[2:-2, :-2] & touch[4:, 2:]).any())


def _buckets_left(_first: np.ndarray, last: np.ndarray) -> int:
    # Gold staves. The sprays of water above them are blue.
    red, green, blue = last[[155, 171, 187]].transpose(2, 0, 1)
    return int(((red == green) & (red > blue)).any(1).sum())


def _boxing_result(first: np.ndarray, last: np.ndarray) -> tuple[str, str]:
    def read(frame: np.ndarray) -> str:
        return read_display(
            _ink(frame), 5, 37, 46, extra={"63666c786c666300": "K"}
        )

    return read(first), read(last)


def _crossings(first: np.ndarray, last: np.ndarray) -> int:
    return int(read_display(_ink(last), 5, 40, 48)) - int(
        read_display(_ink(first), 5, 40, 48)
    )


def _painted_corner(first: np.ndarray, last: np.ndarray) -> tuple[bool, int]:
    # A finished box fills with blue stripes. Look inside the bottom
    # right one and count the yellow lives beside the score.
    red, _, blue = last[140:162, 122:140].transpose(2, 0, 1)
    return bool((blue > red).mean() > 0.3), int(
        np.count_nonzero(last[177, 116::16, 0])
    )


def _set_score(first: np.ndarray, last: np.ndarray) -> tuple[str, str]:
    def games(frame: np.ndarray) -> str:
        court = np.any(frame[:13] != frame[:13, 15:16], axis=2)
        return read_display(court, 5, 48, 112)

    return games(first), games(last)


def _prizes(first: np.ndarray, last: np.ndarray) -> int:
    # Each cauldron leaves its price between two purple marks.
    def receipts(frame: np.ndarray) -> int:
        purple = (frame[24:152] == (198, 89, 179)).all(axis=-1)
        return int(purple.reshape(8, -1).any(axis=1).sum())

    return receipts(last) - receipts(first)


def _buildings(first: np.ndarray, last: np.ndarray) -> int:
    # Count clusters of lit windows against the blue sea and green
    # cliffs. Leave out the two indestructible guns at the edges.
    lights = last[112:180, 8:152, 0].max(axis=0) > 110
    return int(np.count_nonzero(lights[1:] & ~lights[:-1]))


def _won_space_war(first: np.ndarray, last: np.ndarray) -> bool:
    # Sample one pixel per stroke. On the right we should still
    # see the zero from reset. On the left, a 7.
    points = last[30:40:2, 32:44:4, 1] > 100
    seven = np.array([[1, 1, 1]] + [[0, 0, 1]] * 4)
    enemy = np.s_[30:40, 112:124]
    return np.array_equal(points, seven) and np.array_equal(
        first[enemy], last[enemy]
    )


def _unloaded(first: np.ndarray, last: np.ndarray) -> tuple[str, int]:
    """Read the airport's score and remaining suitcases."""
    ink = np.all(last == first[177, 30], axis=-1)
    score = read_display(
        ink,
        186,
        *range(88, 129, 8),
        extra={"78fc0c18180cfc78": "3", "78fcccccccccfc78": "0"},
    )
    return score.strip(), int(ink[177, 30:77:8].sum())


def _ten_strokes(first: np.ndarray, last: np.ndarray) -> bool:
    ink = np.all(last == first[9, 40], axis=-1)
    display = ink[9:19:2, 16:44:4]
    cap, sides = [0, 0, 1, 0, 1, 1, 1], [0, 0, 1, 0, 1, 0, 1]
    return np.array_equal(display, [cap, sides, sides, sides, cap])


# Qe6 is protected by the knight on c7. The cursor occupies
# the queen's previous square (x).
_RANKS = (
    ".r.q.bnr p.N..kpp p...Q... ........ ....x... P....... .PP..PPP R.B.K.NR"
)
_MATE = np.array(list(_RANKS.replace(" ", ""))) != "."


def _both_towers(_: np.ndarray, last: np.ndarray) -> bool:
    # The towers scroll together, 80 pixels apart. Look for walls
    # at least 20 pixels high to exclude passing ships and rubble.
    brick = (last[178:210] != last[140, 0]).any(axis=2)
    wall = brick.sum(axis=0) >= 20
    return bool(np.any(wall[:80] & wall[80:]))


def _two_carrots(_: np.ndarray, last: np.ndarray) -> bool:
    # Look for orange roots under the leaves in the three beds.
    return bool((last[170, (64, 80, 96), 1] == 83).sum() >= 2)


def _squadron(obs: np.ndarray) -> bool:
    # Five lines, from ENEMY to 1 TANK, with a blank row between them.
    rows = obs[-1, 23:50, 31:53].max(1)
    return bool(
        (rows[[1, 6, 11, 17, 23]] >= 55).all()
        and not rows[[4, 9, 15, 20, 26]].any()
    )


def _second_dungeon(obs: np.ndarray) -> bool:
    # The second map has two short walls hanging from the ceiling.
    f = obs[-1]
    return bool((f[11:14, 26] > 50).all() and (f[11:14, 57] > 50).all())


def _entered_igloo(obs: np.ndarray) -> bool:
    # The floes stop drifting during the entry bonus. Catch the
    # last block disappearing as the game pays for the house.
    before, after = obs[-2:, 21, 60] != obs[-2:, 21, 10]
    return bool(
        before and not after and np.array_equal(obs[0, 32:72], obs[2, 32:72])
    )


def _flipper_save(obs: np.ndarray) -> bool:
    # The ball and the raised flipper meet in one column. Then a
    # strip of black reappears between them as the ball rises.
    for x in (35, 44):
        touch, after = obs[-2:, :, x : x + 5]
        if touch[71].max() > 110 and touch[69:73].all(0).any():
            if not after[69].any() and after[59:69].any():
                return True
    return False


def _split_aliens(obs: np.ndarray) -> bool:
    # Ignore afterimages of teleporting aliens. Look for two ships
    # in the same lane in both exposures.
    lanes = obs[-2:, 21:51].reshape(2, 3, 10, 84)[:, :, :4].sum(2)
    for row in lanes.min(0):
        runs = spans(row > 75)
        width = runs[:, 1] - runs[:, 0]
        ships = runs[(3 <= width) & (width <= 6)]
        if len(ships) >= 2 and ships[-1, 0] - ships[0, 1] > 8:
            return True
    return False


def _over_city(obs: np.ndarray) -> bool:
    # At intermission the white "1" stands alone in the sky.
    # The repeating skyline disappears if we lose the last Humanoid.
    f = obs[-1]
    roofs = f[66]
    return bool(
        f[29:31, 43].min() > 200
        and f[16:62].sum() == f[28:32, 42:45].sum()
        and np.ptp(roofs) > 0
        and np.array_equal(roofs[:42], roofs[42:])
    )


def _red_castle(obs: np.ndarray) -> bool:
    # Back outdoors, with the second castle on the horizon.
    f = obs[-1]
    return bool(not f[3, 40] and (f[58:61, 38:46] == 87).all())


def _third_centipede(obs: np.ndarray) -> bool:
    # The stripe below the mushrooms turns orange for the third wave.
    return bool((obs[-1, 73, 9:75] == 103).all())


def _rivet_board(obs: np.ndarray) -> bool:
    # A solid floor connects the outer ladders on the second board.
    return bool(obs[-1, 69, 24:56].min() > 35)


def _four_pacmen(obs: np.ndarray) -> bool:
    # Emptying the maze adds one life beside the score.
    return bool((obs[-1, 73, 5:18:4] >= 100).all())


def _third_tree(obs: np.ndarray) -> bool:
    # Only the third tree has a branch across the middle.
    return bool(np.count_nonzero(obs[-1, 43:45, 33:43] == 96) >= 15)


def _zaxxon_fuel(obs: np.ndarray) -> bool:
    # A small gain on the gauge and a change of score together.
    # Respawning refills the tank but doesn't give points.
    before, after = (obs[-2:, 78:, 31:53] > 0).any(1).sum(1)
    points = obs[-2:, 4:7, 27:53]
    return bool(
        before >= 4
        and 2 <= after - before <= 5
        and not obs[-2:, :7, 0].any()
        and np.any(points[0] != points[1])
    )


def _finish_line(obs: np.ndarray) -> bool:
    # Both Ls in LEVEL, with a blank road below the message.
    f = obs[-1]
    return bool((f[31:34, (31, 50)] > 190).all() and not f[50:65, 8:76].any())


def _escorted_pair(obs: np.ndarray) -> bool:
    # Two different coats, in succession, on the *left* podium.
    # A person on the right can be a new recruit.
    return bool(
        obs[0, 44, 24] == 142
        and obs[-1, 44, 24] == 170
        and not obs[:, 44, 18:21].any()
    )


def _file_on_19(obs: np.ndarray) -> bool:
    # A door can disappear just because the floor scrolled away.
    before, after = (obs[-2:, 24:33, 29:32] == 107).sum((1, 2))
    return bool(before >= 18 and after <= 3 and floor_number(obs[-1]) == 19)


def _on_light_bank(obs: np.ndarray) -> bool | None:
    # Both banks at the bottom of the playfield, behind the plane.
    # When they change from dark to light we've flown through the
    # gap in an even-numbered bridge.
    left, right = obs[-1, 64, [5, 78]]
    return {74: False, 132: True}.get(int(left)) if left == right else None


def _breathed(obs: np.ndarray) -> bool:
    # Treasure intact and the hose is down. See two small rises
    # in the air gauge so losing a life can't count as a breath.
    change = np.diff((obs[:, 76] < 140).sum(1))
    return bool(
        (obs[:, 65, 41:43] == 128).all()
        and (obs[-2, 12:50] >= 71).sum(0).max() >= 24
        and np.all((change >= 0) & (change <= 6))
        and np.count_nonzero(change >= 3) >= 2
    )


def _fourth_flag(obs: np.ndarray) -> bool:
    # Icons for flags we still need. Watch one vanish from
    # a row of five. A blank HUD doesn't count as progress.
    before, after = remaining_flags(obs[-2:])
    return bool(before.sum() == 5 and after.sum() == 4 and before[after].all())


def _second_race(obs: np.ndarray) -> bool:
    # Top of the digit after RD (lit on a 2) and eight fresh flags.
    # We can take the last flag on the very frame the game ends.
    return bool(obs[-1, 78, 29] and remaining_flags(obs[-1]).all())


def _next_phase(obs: np.ndarray) -> bool:
    # See the PHASE counter change from 1 to 2. At the top of
    # the digit the center stroke dims and the right one lights up.
    one, two = obs[[0, -1], 72, 43:45]
    return bool(one[0] > 170 > one[1] and two[0] < 165 < two[1])


def _cleared_blue_floor(obs: np.ndarray) -> bool:
    """After the eighth treasure, the blue hallway switches to pink."""
    walls = obs[:, 10:72]
    return bool((walls[0] == 85).sum() > 200 and (walls[-1] == 95).sum() > 200)


def _back_at_the_wedding(obs: np.ndarray) -> bool:
    # See both Colwyn and Lyssa back at the wedding after the cell empties.
    cell, aisle = obs[-2:]
    return bool(
        cell[7, 22] == cell[7, 62] == 110
        and not cell[9:15, 26:58].any()
        and aisle[36, 20] == 40
        and (aisle[61:66, 37:43] > 92).sum() >= 6  # Colwyn
        and (aisle[64:67, 44:47] > 100).sum() >= 7  # Lyssa's skirt
    )


def _shields_intact(obs: np.ndarray) -> bool:
    # The shield bar is full at least seven ticks into the countdown.
    f = obs[-1]
    return bool(f[65, 45] >= 48 and f[75, 44] > 10 and not f[75, 47])


def _second_klax_wave(obs: np.ndarray) -> bool:
    # The first wave asked for three klaxes. Now we owe five.
    return quota(obs[-1]) == ("K", 5)


def _refueled(obs: np.ndarray) -> bool:
    # Green town, fifth spare car and needle at the top of the gas pump.
    f = obs[-1]
    return bool(f[17, 32] == 127 and f[6, 57] > 80 and f[5, 25] < 60)


def _reserve_tank(obs: np.ndarray) -> bool:
    """See a tank added to the reserve below the score."""
    # Only the treads are drawn on this line. Each tank adds 243 or
    # 244 to the sum. Ignore the initial drawing of the row.
    before, after = obs[[0, -1], 77].sum(axis=1, dtype=int)
    return bool(before > 0 and after - before > 200)


_YAR_COUNTER = print_tiles(FIVE_TO_NINE, np.array([95, 95]), np.array([73, 74]))


def _earned_yar(obs: np.ndarray) -> bool:
    """Read at least five reserves on the card between fights."""
    f = obs[-1]
    if f[:, :15].any() or f[:, 65:].any():
        return False
    i, j, ink = _YAR_COUNTER
    return bool(np.min(abs(f[i, j][:, None] - ink).sum((2, 3))) <= 4)


def _picked_up_survivor(obs: np.ndarray) -> bool:
    # Each blue ship adds 93 to this scanline of the brown HUD.
    slots = obs[[0, -1], 77, 5:16]
    before, after = slots.sum(1, dtype=int) - 79 * 11
    return bool(
        before >= 0
        and before % 93 == 0
        and after == before + 93
        and np.count_nonzero(obs[-1, 42:65] == 63) >= 500  # Purple planet.
    )


def _collected_bonus(obs: np.ndarray) -> bool:
    """Look above the last lane. The prize is gone and the player is there."""
    f = obs[-1]
    return bool(
        f[16, 6] == 0 and not f[7, 40:45].any() and f[11, 40:45].max() > 75
    )


def _unlocked_while_armed(obs: np.ndarray) -> bool:
    """Spend a key at a locked door while carrying the extra gun."""
    # Check the gun against the black inventory bar to exclude title cards.
    bar = obs[:, 65]
    if not (np.all(bar[:, 9] > 110) and not np.any(bar[:, 47])):
        return False
    key = obs[:, 65:70, 52].sum(axis=1)
    return bool(key[0] > 70 and key[-1] <= 70)


def _second_tomb(obs: np.ndarray) -> bool:
    """Entered the red passages, beyond the relic in the first tomb."""
    f = obs[-1]
    return bool(f[7, 50] == 111 and np.count_nonzero(f[17:67] == 44) > 500)


def _airlifted(obs: np.ndarray) -> bool:
    # While waiting for the helicopter, the roof is under our feet.
    # During the bonus we hang from the skid with open air below.
    f = obs[-1]
    if f[74:82].any():
        return False
    hull = np.count_nonzero(f[54:60] >= 80)
    return bool(hull >= 12 and (f[64:69] > 150).any())


def _et_back_home(obs: np.ndarray) -> bool:
    # The saucer also takes off empty at the start of a game.
    # Look for E.T. at Elliott's house afterward. He stands six or
    # seven rows tall if he made it home. Otherwise he wilts.
    f = obs[-1]
    return bool(
        f[25, 22] == f[25, 61] == 32
        and f[25, 42] == 49
        and (f[50:59, 40:44] > 120).any(1).sum() >= 6
    )


def _year_1940(obs: np.ndarray) -> bool:
    # The sky turns turquoise once we've shot down the 1910 boss.
    return bool(np.count_nonzero(obs[-1, 14:70] == 141) > 2000)


def _second_wave(obs: np.ndarray) -> bool:
    # The 2 in the wave counter has a bottom-left stroke.
    return bool(obs[-1, 77, 72] > 128)


def _pilot_down(obs: np.ndarray) -> bool:
    # After the pilot explodes, look for white between the two wings.
    f = obs[-1, 20:64]
    wings = (f[:, 37] == 157) & (f[:, 46] == 157)
    return bool(wings.sum() >= 3 and (f[wings, 41:43] == 236).all())


def _fifth_ship(obs: np.ndarray) -> bool:
    # Read the 5 in the reserve counter. Upper left lit, upper right and lower left dark.
    f = obs[-1]
    return bool(f[2, 70] >= 80 and f[3, 74] < 50 and f[4, 70] < 50)


def _three_spares(obs: np.ndarray) -> bool:
    # Each rescued yellow pod adds a ship to the two we start with.
    hangar = obs[-1, 74]
    return bool(
        (hangar[[18, 22, 27]] > 150).all() and not hangar[[20, 25]].any()
    )


def _fifth_cannon(obs: np.ndarray) -> bool:
    # A clear wave earns a reserve. Compare the fifth barrel with
    # the blue strip beside it.
    row = obs[-1, 76]
    return abs(int(row[26]) - int(row[24])) >= 15


def _second_swarm(obs: np.ndarray) -> bool:
    # In wave two, pooling reveals both alternating aliens at
    # once. Their tall bodies are brighter than our ship (128).
    sky = obs[-1, 19:75]
    return (
        sum(
            sky[y : y + h, x : x + w].max() > 130
            for x, y, w, h in boxes(sky > 0)
            if 4 <= w <= 7 and 5 <= h <= 6
        )
        >= 2
    )


def _next_wave(obs: np.ndarray) -> bool:
    # After the last kill and convoy bonus, see the empty scanner
    # fill up with new contacts. Omit the row showing our trucks.
    radar = obs[:, 71:74, 30:54]
    return bool(
        radar[:-1].max() <= 131 and np.count_nonzero(radar[-1] > 131) >= 10
    )


def _third_system(obs: np.ndarray) -> bool:
    # Back in open space. In the third chart the sun is at the
    # upper right, with the reactor on the left edge.
    sky = obs[-1]
    return bool(
        np.count_nonzero(sky[16:]) < 400
        and np.count_nonzero(sky[24:28, 56:61]) >= 10
        and np.count_nonzero(sky[32:36, 8:14]) >= 10
    )


def _past_boulder(obs: np.ndarray) -> bool:
    # After the uphill wave, a 3 replaces the score (which ends
    # in 0 or 5). Read the 3 by its top bar and open left side.
    left = obs[-1, 1:4, 50]
    return bool(left[0] > 100 and left[1:].max() < 100)


def _third_field(obs: np.ndarray) -> bool:
    # Green soil on the first field, blue on the second. Look for a
    # fresh field of the gold soil that replaces it.
    soil = obs[-1, 18:69, 6:78]
    return bool(((soil >= 37) & (soil <= 39)).mean() > 0.5)


def _reunited(obs: np.ndarray) -> bool:
    # See both characters, head to toe, standing beside the score.
    roof = obs[-1, 7:13] > 12
    # See sky between them. A lost life lights up the whole background.
    return not roof[:, 48].all() and all(
        roof[:, x : x + 3].any(axis=1).all() for x in (44, 50)
    )


def _victoria(obs: np.ndarray) -> bool:
    # On floor five, both characters stand at the left end of the
    # hall while the game adds the remaining time to the score.
    f = obs[-1]
    return bool(
        f[13, 32] == 68
        and f[17, 26] == f[20, 26] == 64  # Both energy bars are empty.
        and (f[53:62, 13:17] < 40).any()
        and (f[53:62, 18:23] > 176).any()
    )


def _checkmate(obs: np.ndarray) -> bool:
    return np.array_equal(VideoChess.occupied(obs), _MATE)


def _four_rows(obs: np.ndarray) -> bool:
    columns = Tetris.well(obs).sum(axis=-2)
    lost = columns[:-1] - columns[-1]
    # The next piece at spawn can hide some of the change.
    return bool((lost >= 4).sum(axis=-1).max() >= 7)


# We start with at most one charge. Look for a clear 2–9 in the
# units column of the make-break counter, stable across the stack.
_STOCK_Y, _STOCK_X, _STOCK = print_glyphs(
    DIGITS[16:], np.array([50]), np.array([193])
)
_STOCK *= 220


def _refilled(obs: np.ndarray) -> bool:
    digits = obs[:, _STOCK_Y[0], _STOCK_X[0]]
    error = np.abs(digits[:, None] - _STOCK)
    return bool(error.max(axis=(0, 2, 3)).min() <= 1)


def _players(
    *cases: tuple[type[Atari], *tuple[object, ...]],
    noop_max: int | None = None,
    include_raw: bool = False,
) -> Iterator[tuple[str, Atari, *tuple[object, ...]]]:
    """Run both sticks. Set noop_max to test playing the first move.

    Use the discrete gray game for that start. The continuous stick
    still covers the default reset, including FIRE where available.
    Set include_raw so losing the RGB player can't remove its score test.
    """
    for game, *checks in cases:
        for stick, analog in (("discrete", False), ("continuous", True)):
            for raw in (False, True) if include_raw else (False,):
                name = f"{game.__name__}_{stick}" + ("_raw" if raw else "")
                player = game(continuous=analog, raw=raw)
                if noop_max is not None and not (analog or raw):
                    player.env_options = dict(
                        player.env_options,
                        use_fire_reset=False,
                        noop_max=noop_max,
                    )
                    name += "_manual_start"
                yield name, player, *checks


class _SevenChips(Blackjack):
    """Try to turn the paddle to the same intermediate price twice."""

    def wager(self, chips: int) -> int:
        return min(chips, 7)


class _LevelVisits:
    """Count distinct visits to a landmark and lives lost along the way."""

    def __init__(self) -> None:
        self.count = 0
        self._outside = False
        self.losses = self._lives = 0

    def observe(self, inside: bool | None, lives: int) -> None:
        self.losses += max(0, self._lives - lives)
        self._lives = lives
        if inside is not None:
            if inside and self._outside:
                self.count += 1
            self._outside = not inside


class AtariHeuristicTest(parameterized.TestCase):
    """Check game outcomes and returns under each control scheme."""

    @parameterized.named_parameters(
        *_players(
            # The paddle tests exercise keeping the second player's
            # history when the first slot retires.
            (Pong, 2, {(21, "win")}, 15000),
            include_raw=True,
        ),
        *_players(
            (Adventure, 2, {(1, "chalice_home")}, 2000),
            # Waiting 21 frames (seed 8347 on Linux) makes the car look
            # narrow even before it turns into the first alley.
            (PrivateEye, 8347, {(100800, "case_closed")}, 8000),
            (FlagCapture, 8, {(35, "game_over")}, 4648),
            (VideoCube, 2, {(6, "solved_in_158")}, 4500),
            # Default reset submits a blank answer to problem one.
            (BasicMath, 2, {(9, "game_over")}, 3500),
            # With seed 1590, FIRE is the first input after reset.
            # Also cover the forced miss with a longer start.
            (
                HumanCannonball,
                1590,
                {(7, "hit_7_of_7"), (7, "hit_7_of_8")},
                5000,
            ),
        ),
    )
    def test_scored_game(
        self,
        policy: Atari,
        second: int,
        results: set[tuple[float, str]],
        frame_limit: int,
    ) -> None:
        """Finish the game and collect the expected return."""
        # The raw games have a single deterministic opening.
        runs = (
            policy.evaluate([0])
            if policy.raw
            else check_heuristic(policy, (0, second))
        )
        self.assertEqual(
            {(run.score, run.outcome) for run in runs}, results, runs
        )
        for run in runs:
            self.assertLessEqual(run.steps * policy.skip, frame_limit, run)

    @parameterized.named_parameters(_players((DoubleDunk,)))
    def test_basketball(self, policy: Atari) -> None:
        """Win from all three opening possessions."""

        def judge(run: Episode, first: np.ndarray, last: np.ndarray) -> None:
            ink = last.max(axis=2) > 0
            digits = {
                "70d8d8d8d8d87000": "0",
                "70d81870c0d8f800": "2",
                "183878d8f8181800": "4",
            }
            ours = int(read_display(ink, 9, 38, 46, extra=digits))
            theirs = int(read_display(ink, 9, 102, 110, extra=digits))
            self.assertEqual(ours, 24)
            self.assertLessEqual(theirs, 2)
            self.assertEqual(
                (run.score, run.outcome), (ours - theirs, "game_over")
            )

        # Save a loose rebound, take possession, lose the ball to a steal.
        # In the last game we're already too late for the block.
        seeds = (38088, 21563, 605, 36517)
        games = check_heuristic(policy, seeds, check_render=judge)
        self.assertEqual([game.score for game in games[:3]], [24] * 3)

    def test_first_point(self) -> None:
        """Reuse a callable player. Give it one more step to win the point."""
        pong = Pong(raw=True)
        for steps, score in ((854, 0), (855, 1)):
            with self.subTest(steps=steps):
                runs = pong.evaluate(
                    [0], policy=pong.__call__, max_episode_steps=steps
                )
                self.assertEqual(runs, [Episode(0, score, steps, "time_limit")])

    @parameterized.named_parameters(_players((Superman,)))
    def test_file_at_the_planet(self, player: Superman) -> None:
        """Rebuild the bridge, jail all six and make it to the office."""

        def judge(run: Episode, first: np.ndarray, last: np.ndarray) -> None:
            self.assertEqual(run.outcome, "game_over", run)
            self.assertGreaterEqual(run.score, 5880, run)
            # Empty wanted poster.
            self.assertTrue((last[8, 18:60:8] == last[8, 2]).all(), run)
            # You can earn even more by going to the yellow station.
            # All four stations have a dark ceiling. Clark's office
            # has a light ceiling above a row of blue windows.
            np.testing.assert_array_equal(
                np.median(last[[32, 46]], axis=1),
                [[214, 214, 214], [101, 160, 225]],
                err_msg=str(run),
            )

        # Two starts where we lost time to kryptonite or left the bridge
        # unfinished. Give Clark two minutes to get back to work.
        check_heuristic(
            player, (6794, 19793), max_episode_steps=1800, check_render=judge
        )

    @parameterized.named_parameters(_players((Bowling,)))
    def test_last_pin(self, player: Bowling) -> None:
        """Leave one pin in the tenth to collect both strike bonuses."""

        def judge(run: Episode, first: np.ndarray, last: np.ndarray) -> None:
            rack, standing = (
                photo[115:160, 120:136, 0] < 95 for photo in (first, last)
            )
            # Each pin occupies eight pixels.
            self.assertEqual((rack.sum(), standing.sum()), (80, 8), run)
            self.assertTrue(rack[standing].all(), run)
            self.assertEqual(run.outcome, "game_over", run)

        serve = player.continuous
        player.env_options = dict(
            player.env_options, noop_max=30, use_fire_reset=serve
        )
        # Waits of 1, 8 and 12 frames. If reset serves for us, the first
        # two need different hook timings in gray. The third needs a spare.
        runs = check_heuristic(
            player,
            (20896, 37813, 38088),
            check_render=judge,
            max_episode_steps=6000 // player.skip,
        )
        self.assertEqual(
            [r.score for r in runs], [267, 267, 257 if serve else 267]
        )

    @parameterized.named_parameters(
        _players((Breakout,), noop_max=30, include_raw=True)
    )
    def test_both_walls(self, player: Breakout) -> None:
        """Collect the last brick even when it pays at the deadline."""
        if player.raw:
            lives = set()

            def watch(info: InfoDict) -> None:
                if info["reward"][0]:
                    lives.add(int(info["lives"][0]))

            runs = play_for(player, 26000, watch)
            self.assertEqual(lives, {5})
        else:

            def cleared(run: Episode, _: np.ndarray, last: np.ndarray) -> None:
                # Both rails are visible. Any light left in the brick
                # rows between them must fit in the two-pixel-wide ball.
                lit = np.any(last[57:93], axis=(0, 2))
                self.assertTrue(lit[7] and lit[152], run)
                self.assertLessEqual(lit[8:152].sum(), 2, run)

            def at_deadline(step: GymnasiumStepReturn) -> None:
                _, reward, _, truncated, _ = step
                if truncated.any():
                    np.testing.assert_array_equal(reward[truncated], 7)

            # The old player stalled after waits of 16 and 1 frames.
            # On the 27-frame wait the discrete player now earns +7
            # from the final brick exactly at the deadline.
            runs = check_heuristic(
                player,
                (48, 80, 92),
                max_episode_steps=7574,
                check_render=cleared,
                record_step=at_deadline,
            )
            if not player.continuous:
                self.assertEqual(
                    runs.pop(), Episode(92, 864, 7574, "time_limit")
                )
        for run in runs:
            self.assertEqual((run.score, run.outcome), (864, "empty_wall"), run)

    @parameterized.named_parameters(
        *_players(
            # Require repeated payouts with each landmark on screen.
            # Earn the score before eating the first dot on maze two.
            (MsPacman, (124, 173, 13, 11), 10, 2, 6800, 8700, 15393),
            noop_max=2,
            include_raw=True,
        ),
        *_players(
            # Score panel during round one, the dive bonus and round two.
            (Koolaid, (32, 13, 8, 3), 100, 3, 3840, 4800),
        ),
    )
    def test_next_round(
        self,
        policy: Atari,
        landmark: tuple[int, int, int, int],
        payout: int,
        screens: int,
        frames: int,
        score: int,
        seed: int = 0,
    ) -> None:
        """Finish the objective and still be playing at the time limit."""
        boards: Counter[bytes] = Counter()
        before_second = 0.0
        lives_on_arrival: list[int] = []
        lives = 0
        maze = isinstance(policy, MsPacman)
        late_mazes = maze and not (policy.raw or policy.continuous)
        if maze and policy.raw:
            # The ghost covers a corridor after five NOOPs. We used to
            # lose a life before eating even one dot on this start.
            policy.env_options = dict(policy.env_options, noop_max=30)
            seed, score, frames = 29115, 11500, 6800
        elif late_mazes:
            # Two NOOPs and no FIRE. If we miss the cyan ghost on
            # maze five, we spend a second life getting the last dot.
            seed, score, screens, frames = 18271, 4300, 7, 44_400

        def watch(info: InfoDict) -> None:
            nonlocal before_second, lives
            reward = info["reward"][0]
            lives = int(info["lives"][0])
            if reward == payout:
                view = _patch(info["screen"], *landmark)
                if view.any():
                    icon = view.tobytes()
                    boards[icon] += 1
                    if boards[icon] == 3:
                        lives_on_arrival.append(lives)
            if len(boards) < 2:
                before_second += reward

        (episode,) = play_for(policy, frames, watch, seed=seed)
        self.assertGreaterEqual(len(lives_on_arrival), screens, episode)
        if maze:
            # Points from maze two can hide a missed 1,600-point ghost
            # on maze one.
            self.assertGreaterEqual(before_second, score, episode)
            if late_mazes:
                # Keep all our lives through the first four mazes,
                # including the extra life we earned at 10,000.
                self.assertEqual(lives_on_arrival[4], 4, episode)
                self.assertGreaterEqual(lives_on_arrival[5], 3, episode)
                # The icon stops changing at the first banana. Eat
                # 150 dots on maze seven, 150 on eight and keep going.
                self.assertGreater(max(boards.values()), 300, episode)
            else:
                self.assertEqual(lives, 3 + (episode.score >= 10_000), episode)
        self.assertGreaterEqual(episode.score, 50_000 if late_mazes else score)
        self.assertEqual(episode.outcome, "time_limit", episode)

    @parameterized.named_parameters(_players((Seaquest,), include_raw=True))
    def test_rescue(self, player: Seaquest) -> None:
        """Deliver full crews on time, keep every boat and start the next rescue."""
        seconds, target, score = (20, 1, 1200) if player.raw else (72, 3, 6000)
        delivered = lives = 0
        picked_up = False
        fares: list[tuple[int, int]] = []

        def watch(info: InfoDict) -> None:
            nonlocal lives, delivered, picked_up
            remaining = int(info["lives"][0])
            self.assertGreaterEqual(remaining, lives)
            lives = remaining
            award = info["reward"][0]
            if delivered == target:
                picked_up = picked_up or player.passengers(info["screen"]) > 0
            elif award:
                # A kill can pay 50, too. Look for all six passengers
                # leaving in order, then check what each one paid.
                fares.append((player.passengers(info["screen"]), int(award)))
                if [n for n, _ in fares[-7:]] == [6, 5, 4, 3, 2, 1, 0]:
                    delivered += 1
                    # Fares level off at 1,000. An oxygen bonus can
                    # arrive in the same step as a payment.
                    self.assertGreaterEqual(
                        min(pay for _, pay in fares[-6:]),
                        min(50 * delivered, 1000),
                        f"Crew {delivered} paid {fares[-6:]}",
                    )

        # Three startup frames. The old analog player lost its first boat here.
        (episode,) = play_for(player, 60 * seconds, watch, seed=15393)
        self.assertEqual(delivered, target, f"Full crews returned in {episode}")
        self.assertTrue(
            picked_up, f"No pickup after the last delivery in {episode}"
        )
        self.assertGreaterEqual(episode.score, score, episode)
        self.assertEqual(episode.outcome, "time_limit", episode)

    @parameterized.named_parameters(_players((Skiing,)))
    def test_slalom(self, player: Skiing) -> None:
        """Time the whole descent, including the part skied during reset."""
        starts: set[bool] = set()

        def judge(run: Episode, first: np.ndarray, last: np.ndarray) -> None:
            gates, start = player.read_result(first)
            missed, finish = player.read_result(last)
            self.assertEqual(
                (gates, missed, run.outcome), (20, 0, "all_gates"), str(run)
            )
            self.assertLessEqual(run.steps, 492, str(run))
            # If we caught the first pole in time to turn entirely
            # during acceleration, require the faster finish.
            early = start <= 30
            starts.add(early)
            self.assertLessEqual(finish, 3270 if early else 3272, str(run))
            # In the first half second the clock prints 0, 2, 3, 5,
            # 7, 8, ... ALE has already charged the next tick.
            already_paid = start + (1 if start % 5 == 2 else 2)
            self.assertEqual(run.score, already_paid - finish, str(run))

        # The repeated reset waits 24 frames. The fresh one waits just one.
        check_heuristic(
            player, (6198, 1590), extra_resets=1, check_render=judge
        )
        self.assertEqual(starts, {False, True})

    @parameterized.named_parameters(_players((Earthworld,), noop_max=0))
    def test_read_seven_clues(self, player: Earthworld) -> None:
        """Two pages give no reward. Read them using digits from earlier pages."""
        pocket: set[bytes] = set()
        paid: list[list[bytes]] = []
        free: list[list[bytes]] = []
        payments = []

        def watch(info: InfoDict) -> None:
            if reward := info["reward"][0]:
                payments.append(reward)
            # A clue stays up for two seconds. Sample every 64 TV frames.
            if info["elapsed_step"][0] % 16:
                return
            photo = info["photo"]()
            if len(payments) < 5:
                ink = (photo[180:192] == 0).all(axis=-1)
                for x in range(37, 118, 16):
                    symbol = ink[:, x : x + 8]
                    if symbol.any() and not symbol.all():
                        pocket.add(symbol.tobytes())
            # A rainbow spans a clue page, even through the text.
            screen = info["screen"][-1, 4:64]
            if (
                np.array_equal(screen[:, 1], screen[:, -2])
                and np.unique(screen[:, 1]).size > 16
            ):
                band = photo[82:94]
                ink = np.any(band != band[:, 3:4], axis=-1)
                if ink[:, 95:103].any():
                    page = [ink[:, x : x + 8].tobytes() for x in (55, 63, 95)]
                    if page not in paid and page not in free:
                        if len(payments) > len(paid):
                            paid.append(page)
                        else:
                            free.append(page)

        (run,) = play_for(player, 10_600, watch)
        self.assertEqual(run.outcome, "time_limit")
        self.assertEqual(payments, [1] * 5)
        self.assertEqual(run.score, 5)
        self.assertEqual(len(paid), 5)
        self.assertEqual(len(free), 2)
        self.assertNotEqual(paid[4][0], paid[4][2])
        self.assertLessEqual({paid[4][0], paid[4][2]}, pocket)
        two, five, _ = paid[2]  # 25  6
        three = paid[3][2]  # 13  3
        self.assertEqual(free[0][1:], [five, three])
        self.assertEqual(free[1][::2], [two, two])  # Both twos in 27  2

    @parameterized.named_parameters(_players((Enduro,), include_raw=True))
    def test_enduro(self, player: Enduro) -> None:
        """Race on after taking the flag, even while no passes pay."""
        sprint = 9000
        full = not (player.raw or player.continuous)
        limit = 108000 if full else sprint
        splits: dict[int, RaceResult] = {}
        points = 0

        def watch(info: InfoDict) -> None:
            nonlocal points
            frame = int(info["elapsed_step"][0]) * player.skip
            if frame <= sprint:
                points += int(info["reward"][0])
            if frame in (sprint, limit) or (not splits and points == 200):
                splits[frame] = player.read_result(info["photo"]())

        (run,) = play_for(player, limit, watch)
        self.assertEqual(run.outcome, "time_limit")
        lap = splits[sprint]
        self.assertTrue(lap.flags, lap)
        self.assertEqual((lap.day, lap.net_passes, points), (1, 200, 200))

        # From the 200th pass, cover at least one game km every
        # two seconds on average. Just holding FIRE doesn't make it.
        qualified = min(splits)
        self.assertLess(qualified, 120 * 60 if player.raw else sprint)
        seconds = (sprint - qualified) / 60
        self.assertGreaterEqual(
            lap.km - splits[qualified].km, seconds / 2, splits
        )

        if full:
            finish = splits[limit]
            self.assertEqual(finish.day, 9)
            self.assertGreaterEqual(finish.km, 1550)
            self.assertTrue(finish.trophy)
            self.assertGreaterEqual(run.score, 2300)
            # Allow for a final pass that won't show until the following frame.
            self.assertAlmostEqual(finish.net_passes, run.score, delta=1)
        else:
            self.assertEqual(run.score, 200)

    @parameterized.named_parameters(
        # On this opening the bird has to change lanes while waiting for food.
        ("fourth_finish", RoadRunner(), 34951, 12_700, _finish_line, 4, 55_000),
        ("third_ride", CrazyClimber(), 38615, 28_000, _airlifted, 3, 160_000),
        # With a 22-frame wait we used to lose a plane on the way to
        # the fourth bridge. Count crossings of bridges two and four.
        (
            "fourth_bridge",
            Riverraid(),
            9015,
            3300,
            _on_light_bank,
            2,
            5000,
            True,
        ),
        ("second_race", UpNDown(), 12438, 33_000, _second_race, 1, 60_000),
    )
    def test_later_levels(
        self,
        player: Atari,
        seed: int,
        frames: int,
        visible: Callable[[np.ndarray], bool | None],
        count: int,
        score: int,
        no_losses: bool = False,
    ) -> None:
        """Play one opening through to a later level."""
        arrivals = _LevelVisits()
        (run,) = play_for(
            player,
            frames,
            lambda info: arrivals.observe(
                visible(info["screen"]), int(info["lives"][0])
            ),
            seed=seed,
        )
        self.assertEqual(arrivals.count, count, run)
        if no_losses:
            self.assertEqual(arrivals.losses, 0, run)
        self.assertGreaterEqual(run.score, score)
        self.assertEqual(run.outcome, "time_limit", run)

    @parameterized.named_parameters(
        _players((SpaceInvaders,), include_raw=True)
    )
    def test_victory_shot(self, player: SpaceInvaders) -> None:
        """Hit the saucer after clearing the first wave without shields."""
        kills = 0
        bonus = False

        def watch(info: InfoDict) -> None:
            nonlocal kills, bonus
            pay = info["reward"][0]
            if pay in range(5, 31, 5):  # One of the six rows.
                kills += 1
            if kills == 4 * 36 and pay == 200:
                bonus = not _patch(info["screen"], 0, 32, 160, 142).any()
            self.assertEqual(info["lives"][0], 3)

        # Wave 2 used to end in an invasion on this opening.
        (run,) = play_for(player, 6260, watch, seed=80)
        self.assertTrue(bonus, run)
        self.assertEqual(run.outcome, "time_limit", run)
        self.assertGreaterEqual(run.score, 4 * 630 + 200)

    @parameterized.named_parameters(*_players((Berzerk,), noop_max=30))
    def test_clear_a_room(self, player: Berzerk) -> None:
        """Collect a room bonus and escape on the first life."""
        # On 9207 we used to mistake our own foot for a bullet and die.
        seeds = (0, 19793, 12438, 9207)
        lives = np.zeros(len(seeds) + 1, int)
        paid = np.zeros(len(lives), bool)
        escaped = np.zeros_like(paid)

        def watch(step: GymnasiumStepReturn) -> None:
            obs, reward, *_, info = step
            ids, left = info["env_id"], info["lives"]
            # Robots pay 50 each. The extra tens come from a room
            # bonus, which can pay even if we die at the door.
            died = ~escaped[ids] & (left < lives[ids])
            self.assertFalse(died.any(), f"Died before escaping in {ids[died]}")
            lives[ids] = left
            # Watch two opposite corners reappear as the next maze loads.
            lit = (obs[:, :, (2, 71), (7, 76)] > 80).all(axis=-1)
            escaped[ids] |= paid[ids] & ~lit[:, 0] & lit[:, -2:].all(axis=1)
            paid[ids] |= reward % 50 != 0

        runs = check_heuristic(
            player,
            seeds,
            max_episode_steps=900,  # One minute at 15 decisions per second.
            record_step=watch,
            extra_resets=1,
        )
        self.assertTrue(escaped.all(), runs)
        for run in runs:
            self.assertGreaterEqual(run.score, 1300, run)
            self.assertEqual(run.outcome, "time_limit", run)

    @parameterized.named_parameters(
        *_players(
            (VideoChess, _checkmate, 1),
            # Play through the lock that leaves just enough room to spawn.
            (Tetris, _four_rows, (63, 74), 680),
            (Entombed, _refilled, 8, 1600),
            # With this 27-frame wait we used to miss the first ship.
            (Et, _et_back_home, 9000, 1250, (31660, 36517)),
            (CrazyClimber, _airlifted, 25_000, 2100),
            (KingKong, _reunited, (890, 760), 1024),
            (KungFuMaster, _victoria, 100_000, 3800),
            (MrDo, _third_field, 6800, 1800),
            (Pooyan, _past_boulder, 3300, 2200),
            (Robotank, _squadron, 12, 1100),
            (Frostbite, _entered_igloo, 320, 340),
            (VideoPinball, _flipper_save, 2000, 200),
            # Ten kills worth 21 points in each of the first four waves.
            (Assault, _split_aliens, 840, 1024),
            (StarGunner, _second_swarm, 4000, 900),
            (Defender, _over_city, 7000, 480),
            (ChopperCommand, _next_wave, 2500, 1100),
            (WizardOfWor, _second_dungeon, 1500, 600),
            (Asteroids, _fifth_ship, 5000, 640),
            (Galaxian, _second_wave, 1280, 840),
            (Phoenix, _pilot_down, 6520, 1120),
            # On the repeated reset we must hold fire to save the ship.
            # On the fresh three-NOOP start we used to score enough
            # without picking it up.
            (BeamRider, _three_spares, 480, 480, (407683, 15393)),
            (TimePilot, _year_1940, 3800, 450),
            (Darkchambers, _unlocked_while_armed, 1150, 2550),
            (Tutankham, _second_tomb, 240, 750),
            # On the second start, allow for the ceiling bounce on
            # the way in and flank the dragon to make it back out.
            (SirLancelot, _red_castle, 13_500, 400, (31660, 6794)),
            (Pacman, _four_pacmen, 1286, 980),
            (Kangaroo, _third_tree, 3600, 950),
            (Zaxxon, _zaxxon_fuel, 800, 480),
            (RoadRunner, _finish_line, 30_000, 860),
            (Crossbow, _escorted_pair, 4900, 780),
            # With a seven-frame wait, we used to die on floor nine at
            # step 2408, long after we'd picked up the first file.
            (ElevatorAction, _file_on_19, 5500, 2420, (6198, 6518), True),
            # With the old plane detector we missed the second bridge
            # on the latter opening and lost a plane.
            (Riverraid, _on_light_bank, 2500, 420, (15393, 8347), True),
            (NameThisGame, _breathed, 1300, 600),
            # Reach the fourth flag after 16 or 29 opening NOOPs.
            (UpNDown, _fourth_flag, 3500, 900, (1154, 16838)),
            (MarioBros, _next_phase, 2400, 280),
            (LaserGates, _shields_intact, 1600, 480),
            # After robbing all nine, start collecting in the green town.
            (BankHeist, _refueled, 900, 1300, (20896, 6794)),
            # By step 390 both games are in the second wave. Three
            # single Klaxes in wave one would miss the score target.
            (Klax, _second_klax_wave, 3500, 390, (1019484, 60291)),
            (YarsRevenge, _earned_yar, 6000, 136),
            (BattleZone, _reserve_tank, 50_000, 2336, (1, 92482)),
        ),
        *_players(
            # With 25 NOOPs the old discrete player passed the score
            # check while still on wave two. With 14 the continuous
            # player needs both the narrower wand mask and the new
            # tracker to reach the third wave in time.
            (Centipede, _third_centipede, 3000, 375, (10053, 174)),
            # With 12 NOOPs a barrel rolls over the top of the ladder.
            (DonkeyKong, _rivet_board, 4300, 390, (0, 38088)),
            # With seven opening NOOPs the old player never rescued Lyssa.
            (Krull, _back_at_the_wedding, 4700, 1620, (1002, 6518)),
            # Three opening NOOPs (15393) used to strand us on the blue floor.
            (Venture, _cleared_blue_floor, 3900, 2700, (31660, 15393)),
            # After the extra reset, 4609 waits 8 frames on both platforms.
            # Without FIRE we left an egg here. At 26 we lost the first race.
            (Alien, _collected_bonus, 2700, 1020, (4609, 19793)),
            # After ten NOOPs we miss the first pickup. The passenger's
            # beacon reappears on the map when we move the cursor away.
            (Solaris, _picked_up_survivor, 8000, 2048, (31660, 38255)),
            # After 16 opening no-ops, we used to fall one cannon short.
            # At wait 28 the old player earns a fifth cannon, then loses
            # one in wave four (step 865). Seed 957 on its first reset
            # gives us this shot. Keep all our cannons through step 900.
            (DemonAttack, _fifth_cannon, 200, 900, (1309423, 2293, 957), True),
            noop_max=30,
        ),
        *_players(
            # With no opening wait we used to crash at the third reactor.
            # Each 4000-point award requires making it back out.
            (Gravitar, _third_system, 12_000, 1040),
            noop_max=0,
        ),
    )
    def test_milestone(
        self,
        player: Atari,
        visible: Callable[[np.ndarray], bool | None],
        score: int | tuple[int, int],
        steps: int | None = None,
        # With noop_max=30, libc++ and libstdc++ both give a 17-frame
        # wait on the extra reset, then 18 and 13 on the scored starts.
        # Another opening can keep the pinball in the bumpers for this
        # whole test without giving the player a chance to save it.
        seeds: tuple[int, ...] = (31660, 2293),
        no_losses: bool = False,
    ) -> None:
        """See the landmark appear in each scored game."""
        visits = [_LevelVisits() for _ in range(len(seeds) + 1)]

        def watch(step: GymnasiumStepReturn) -> None:
            obs, *_, info = step
            for frame, slot, lives in zip(
                obs, info["env_id"], info["lives"], strict=True
            ):
                visit = visits[slot]
                visit.observe(
                    None if visit.count else visible(frame), int(lives)
                )

        runs = check_heuristic(
            player,
            seeds,
            max_episode_steps=steps,
            record_step=watch,
            extra_resets=1,
        )
        self.assertFalse(
            [slot for slot, visit in enumerate(visits) if not visit.count],
            f"{visible.__name__} missing in {runs}",
        )
        if no_losses:
            for visit in visits:
                self.assertEqual(visit.losses, 0, runs)
        target = score[player.continuous] if isinstance(score, tuple) else score
        for run in runs:
            if steps is None:
                self.assertEqual(
                    (run.score, run.outcome), (target, "game_over")
                )
            else:
                self.assertGreaterEqual(run.score, target, run)
                self.assertEqual(run.outcome, "time_limit", run)

    @parameterized.named_parameters(_players((Trondead,)))
    def test_defeat_gold(self, player: Trondead) -> None:
        """Score an 800-point hit in the highest wave."""
        gold = False

        def watch(info: InfoDict) -> None:
            nonlocal gold
            if not gold and info["reward"][0] == 800:
                # Other gold warriors are still standing in the arena.
                arena = info["photo"]()[50:160, 20:138]
                gold = (arena == [187, 159, 71]).all(axis=2).sum() >= 36

        # The old player died before scoring an 800 on both starts.
        # Give one game longer to check he can keep fighting at this level.
        seed, frames, target = (
            (82088, 5520, 4385) if player.continuous else (60291, 7200, 12000)
        )
        (run,) = play_for(player, frames, watch, seed=seed)
        self.assertTrue(gold, run)
        self.assertGreaterEqual(run.score, target, run)
        self.assertEqual(run.outcome, "time_limit", run)

    @parameterized.named_parameters(_players((Turmoil,)))
    def test_bank_prize(self, player: Turmoil) -> None:
        """Allow time for the 800-point prize to reach the scoreboard."""
        digits = {
            "3e6363636363633e": "0",
            "0c1c0c0c0c0c0c1e": "1",
            "3e4303033e60607f": "2",
            "3e43031e0303433e": "3",
            "060e16267f060606": "4",
            "7f60607e0303433e": "5",
            "3e60607e6363633e": "6",
            "7f41020408103030": "7",
            "3e63633e6363633e": "8",
            "3e6363633f03433e": "9",
        }
        earned = first_prize = bank = 0

        def watch(info: InfoDict) -> None:
            nonlocal earned, first_prize, bank
            delta = int(info["reward"][0])
            earned += delta
            if not first_prize and delta >= 800:
                first_prize = earned
            if info["elapsed_step"][0] == 200:
                ink = (info["photo"]() > 0).any(axis=2)
                bank = int(
                    read_display(ink, 20, *range(60, 100, 8), extra=digits)
                )

        (run,) = play_for(player, 800, watch)
        self.assertGreaterEqual(first_prize, 800)
        self.assertGreaterEqual(bank, first_prize)
        self.assertGreaterEqual(run.score, 1200)
        self.assertEqual(run.outcome, "time_limit")

    @parameterized.named_parameters(
        *_players(
            (Pitfall, 72060, 2000, dict.fromkeys(range(2000, 6000, 1000), 8)),
            (Pitfall2, 48000, 4000, {5000: 28, 10000: 2, 20000: 1, 15000: 1}),
            noop_max=0,
        )
    )
    def test_find_all_treasures(
        self,
        player: Pitfall | Pitfall2,
        frames: int,
        initial: int,
        prizes: dict[int, int],
    ) -> None:
        """See each payout on TV and in the observation on the same step."""
        jungle = isinstance(player, Pitfall)
        # Scoreboard origin on TV and footprint in the observation.
        x, y = (21, 9) if jungle else (22, 10)
        columns = coverage(x + np.arange(48), 1, 160)[:, 11:37]
        rows = coverage(y + np.arange(8), 1, 210)[:, 3:8].T
        awards: list[float] = []
        previous = np.zeros((8, 48), dtype=bool)
        last_paid = 0

        def shows(hud: np.ndarray, prints: np.ndarray) -> bool:
            # Compare the shapes relative to the brightest stroke.
            # In both games, stale digits differ by at least 20%,
            # and valid payouts by less than 1%.
            ink = hud.astype(float) - hud.min()
            error = np.abs(prints - ink / max(1, ink.max()))
            return bool(error.max(axis=(1, 2)).min() < 0.1)

        def watch(info: InfoDict) -> None:
            nonlocal previous, last_paid
            frame = int(info["elapsed_step"][0]) * player.skip
            points = info["reward"][0]
            if points or not frame:
                ink = _ink(info["photo"]())
                digits = ink[y : y + 8, x : x + 48]
                value = int(read_display(ink, y, *range(x, x + 48, 8)))
                if points:
                    self.assertIn(points, prizes, f"Frame {frame}")
                    awards.append(points)
                    last_paid = frame
                    # The max pool can still contain strokes from
                    # the old number if paid on the last game frame.
                    options = np.stack((digits, digits | previous))
                    prints = rows @ options @ columns
                    prints /= prints.max(axis=(1, 2), keepdims=True)
                    before, paid = info["screen"][-2:, 3:8, 11:37]
                    self.assertFalse(shows(before, prints), (frame, value))
                    self.assertTrue(shows(paid, prints), (frame, value))
                self.assertEqual(value, initial + sum(awards))
                previous = digits

            if frame == frames and jungle:
                # A second past the 20-minute bell. The TV clock should
                # still show the time left when we won, and both spare lives.
                ink = _ink(info["photo"]())
                self.assertEqual(ink[23, 21:29].sum(), 2)
                clock = read_display(ink, 22, 29, 37, 53, 61)
                left = 60 * int(clock[:2]) + int(clock[2:])
                self.assertGreater(left, 0)
                # Whole seconds on TV. Up to half a second at reset.
                self.assertAlmostEqual(left + last_paid / 60, 1200, delta=1)

        # For the default (continuous) reset on Linux, exercise the
        # shorter hops on the crocs (3-frame opening) and the previously
        # failing ascent of Pitfall II's second tower (30 frames).
        (run,) = play_for(
            player, frames, watch, seed=15393 if jungle else 18271
        )
        self.assertEqual(Counter(awards), prizes, run)
        self.assertEqual(run.score, sum(awards))
        if jungle:
            self.assertEqual(
                (run.steps * player.skip, run.outcome), (frames, "time_limit")
            )
        else:
            self.assertEqual(run.outcome, "game_over")
            self.assertEqual(awards[-2:], [15000, 10000])  # Rat then Quickclaw.

    @parameterized.named_parameters(_players((JourneyEscape,)))
    def test_last_ship(self, player: JourneyEscape) -> None:
        """Get all five aboard and bring home at least $130,000."""
        balance = 0

        def finish(info: InfoDict) -> None:
            nonlocal balance
            if info["terminated"][0]:
                self.assertGreater(info["reward"][0], 0)
                ink = _ink(info["photo"](), margin=18)
                balance = int(
                    read_display(
                        ink,
                        6,
                        *range(50, 98, 8),
                        extra={"3c62603c6666663c": "6"},
                    )
                )

        # With one reset NOOP, the last ship reverses in front of SP.
        seed = 20896 if player.continuous else 18271
        (run,) = play_for(player, 18000, finish, seed=seed)
        self.assertEqual(run.outcome, "all_aboard", run)
        self.assertGreaterEqual(run.score, 80000, run)
        self.assertEqual(balance, 50000 + run.score, run)

    @parameterized.named_parameters(_players((Carnival,)))
    def test_clear_gallery(self, player: Carnival) -> None:
        """Collect all seven same-color pipe bonuses and cash out."""
        prizes = []

        def watch(info: InfoDict) -> None:
            if delta := info["reward"][0]:
                prizes.append(delta)

        (run,) = play_for(player, 6800, watch)
        self.assertEqual(prizes.count(800), 7)
        self.assertIn(500, prizes)
        # After the very last target, pay out for the unused bullets.
        payout = itertools.takewhile(lambda p: p in (50, 100), reversed(prizes))
        self.assertEqual(sum(payout), 32 * 50)
        self.assertGreaterEqual(run.score, 9900)
        self.assertEqual(run.outcome, "game_over")

    @parameterized.named_parameters(_players((HauntedHouse,)))
    def test_return_the_urn(self, player: HauntedHouse) -> None:
        """Bring the whole urn home with all nine lives."""
        seeds = [0] if player.continuous else [0, 0]
        settings = dict(
            player.env_options,
            render_mode="rgb_array",
            num_envs=len(seeds),
            seed=seeds,
            max_episode_steps=2400 // player.skip,
        )
        if len(seeds) == 2:
            settings.update(noop_max=0, use_fire_reset=False)

        with closing(make_gymnasium(player.task, **settings)) as game:
            if len(seeds) == 2:
                # The entrances look identical. In slot 0 all three
                # shards are on the ground floor. Wait 48 frames and
                # restart slot 1 to put them on floors 2, 3 and 4.
                slot = np.array([1])
                game.reset(slot)
                for _ in range(48 // player.skip):
                    game.step(np.array([0], np.int32), slot)
            floors = [""] * len(seeds)

            def watch(
                action: np.ndarray, ids: np.ndarray
            ) -> GymnasiumStepReturn:
                transition = game.step(action, ids)
                obs, *_, info = transition
                for f, i in zip(obs, info["env_id"], strict=True):
                    # The low three bits identify the fragments in hand.
                    # At each pickup read the floor from the native display.
                    if (held_item(f[-1]) & 7).bit_count() > len(floors[i]):
                        view = game.render(env_ids=np.array([i]))
                        assert view is not None
                        ink = view[0, :, :, 1] > 150
                        floors[i] += read_display(
                            ink, 166, 59, extra=HAUNTED_FONT
                        )
                return transition

            advance = game.step if player.continuous else watch
            runs = rollout(player, seeds, game.reset(), advance)
            if not player.continuous:
                self.assertEqual(floors[0], "111")
                self.assertCountEqual(floors[1], "234")

            last = game.render(env_ids=np.arange(len(runs)))
            assert last is not None
            # FIRE reset pays for the first match, before the display changes.
            score = 100 if settings.get("use_fire_reset", True) else 99
            for run, photo in zip(runs, last, strict=True):
                self.assertEqual((run.score, run.outcome), (score, "urn_home"))
                self.assertEqual(player.read_result(photo), (1, 9), str(run))

    @parameterized.named_parameters(_players((Hangman,), noop_max=30))
    def test_new_words(self, player: Hangman) -> None:
        """Solve different puzzles. A fresh pool always gets the same word."""
        lengths = set()

        def finish(info: InfoDict) -> None:
            if info["terminated"][0]:
                found = Hangman.revealed(info["screen"])
                self.assertTrue(found.all())
                lengths.add(found.size)

        # It takes eight deals to see all three lengths with these guesses.
        for run in play_for(player, 2000, finish, seed=5, games=8):
            self.assertEqual((run.score, run.outcome), (1, "game_over"), run)
        self.assertEqual(lengths, {4, 5, 6})

    @parameterized.named_parameters(_players((WordZapper,)))
    def test_spell(self, player: WordZapper) -> None:
        """Spell each word shown at the start of its round."""
        solved = 0
        prompt: np.ndarray | None = None

        def watch(info: InfoDict) -> None:
            nonlocal prompt, solved
            card = WordZapper.card(info["screen"])
            length = 4 + solved
            if info["reward"][0]:
                self.assertIsNotNone(prompt)
                np.testing.assert_array_equal(card[:length], prompt)
                solved += 1
                prompt = None
            elif prompt is None:
                word = WordZapper.spelling(card)
                if len(word) == length and word.isalpha():
                    prompt = card[:length]

        # This opening deals RANDOM, exercising both D and O.
        (run,) = play_for(player, 6000, watch, seed=957)
        self.assertEqual(solved, 3, run)
        self.assertEqual((run.score, run.outcome), (3, "game_over"), run)

    @parameterized.named_parameters(
        _players((MontezumaRevenge,), noop_max=0, include_raw=True)
    )
    def test_pyramids(self, player: MontezumaRevenge) -> None:
        """Earn back the lives spent on shortcuts and collect the side prizes."""
        # Cover a manual gray start and the other RGB flicker phase.
        # Both continuous sticks retain their default openings.
        if player.raw and not player.continuous:
            player.env_options = dict(
                player.env_options, noop_max=1, use_fire_reset=True
            )
        lives = initial_lives = points = 0
        bonuses: list[int] = []
        entrance: np.ndarray | None = None
        vault = False
        clears: list[int] = []
        falls: set[int] = set()

        def visit(info: InfoDict) -> None:
            nonlocal entrance, vault, lives, points, initial_lives
            obs = info["screen"]
            # At mid-height we can see the entrance's central ladder,
            # rope and outer walls, even when the next pyramid changes color.
            deck = np.any(_patch(obs, 0, 118, 160, 8), axis=0)
            pay = int(info["reward"][0])
            if entrance is None:
                entrance = deck
            home = np.array_equal(deck, entrance)
            # In the treasury the whole room is lit as we fall.
            if pay >= 1000 and _patch(obs, 10, 88, 140, 102).any(axis=0).all():
                vault = True
            if pay == 10000:
                bonuses.append(len(clears) + 1)
            if not vault:
                points += pay
            elif home:
                # With action repeat, the final treasury payout and the
                # return to the entrance can happen on the same step.
                clears.append(points)
                points, vault = 0, False
            current = int(info["lives"][0])
            if not initial_lives:
                initial_lives = current
            if current < lives:
                # Budget one fall per pyramid, with the entrance key in hand.
                self.assertTrue(home)
                self.assertEqual((points, lives - current), (100, 1))
                self.assertTrue(_patch(obs, 56, 30, 8, 14).any())
                self.assertNotIn(len(clears), falls)
                falls.add(len(clears))
            lives = current

        (episode,) = play_for(player, 15600, visit)
        # Check the route separately from the variable treasury haul.
        doors = 3 * (100 + 300)  # Three keys and three doors.
        sword = 100 + 3000  # Pick it up and use it to kill a guard.
        amulet, jewel = 200, 1000
        self.assertEqual(
            clears,
            [
                doors + sword + 5 * jewel + amulet,
                doors + 2 * jewel,
                doors + sword,
            ],
            episode,
        )
        self.assertEqual(bonuses, [1, 2])
        self.assertGreaterEqual(lives, initial_lives)
        self.assertGreaterEqual(episode.score, 62000)
        self.assertEqual(episode.outcome, "time_limit")

    @parameterized.named_parameters(
        *_players(
            # Game, second seed, return (or bounds), expected finish.
            # Use the native render for details such as the K in KO.
            (Tennis, 2, 24, ("00", "60"), _set_score),
            (Surround, 2, 10, True, _ten_to_zero),
            (Boxing, 2, 100, (" 0", "K0"), _boxing_result),
            # First to 99 wins. The last point is paid but isn't on
            # the board yet. Return is the final margin of victory.
            (
                FishingDerby,
                16838,  # The previous angler lost by one point here.
                (3, 99),
                lambda run: (98, 99 - run.score),
                _anglers,
            ),
            (IceHockey, 29, (1, np.inf), lambda run: run.score, _lead, 120),
            (KeystoneKapers, 29, (1000, np.inf), True, _in_custody, 665),
            # Forty catches at four points each finish the fourth wave.
            (Kaboom, 2, (300, np.inf), 3, _buckets_left, 495),
            # Reusing the first game's traffic estimate misses crossings here.
            (Freeway, 18271, 34, 34, _crossings),
            # After 13 opening frames, check the second flag before
            # the old crossing route catches up.
            (
                Frogger,
                1309423,
                (668, np.inf),
                (True, 4, True),
                _three_on_second_road,
                720,
            ),
            # On the third reset the computer can play first.
            (Backgammon, 12438, 1, True, _borne_off, None, 2),
            (Othello, 2, 64, "all_white"),
            # After the last missile, all that remains is to let the
            # ten-minute match clock run out.
            (SpaceWar, 2, 7, True, _won_space_war, 270),
            # Two days. Ten fighters, then eleven and a bandit.
            # Each dusk the city pays 500 per surviving building.
            (Atlantis, 2, 13200, 7, _buildings, 950),
            # Two full city bonuses pay 70. Two center hits, 19 side
            # hits and a side hit on a Bandit pay 2 + 38 + 20.
            (Atlantis2, 2, 130, 7, _buildings, 450),
            # Jump past a guard and earn the first +48 box bonus.
            (Amidar, 2, 81, (True, 3), _painted_corner, 242),
            # Three flights. Collect 25 bags each at 3, 4 and 5
            # points and keep all the spares.
            (LostLuggage, 2, 300, ("300", 3), _unloaded, 975),
            (MiniatureGolf, 2, 26, True, _ten_strokes),
            # Rescue three miners. The 13,200 includes shooting
            # both the spider and the moth in the dark.
            (Hero, 2, 13210, ("4", 3), _mine_and_spares, 612),
        ),
        *_players(
            # On Linux these seeds wait 30 and 14 frames. The old players
            # drew a full board in the first case and missed the checker
            # behind the blinking cursor in the second.
            (
                TicTacToe3d,
                18271,
                1,
                True,
                lambda _, last: TicTacToe3d.shows_four_x(last),
            ),
            (VideoCheckers, 12187, 1, "captured_all"),
            # Waiting to swing until the gopher surfaces still scores 2,480
            # on seed 4279 (Linux), but leaves only one carrot.
            (Gopher, 4279, (1400, np.inf), True, _two_carrots, 2016),
            noop_max=30,
        ),
        *_players(
            (Asterix, 2, 400, 8, _prizes, 26),
            (AirRaid, 1, (1000, np.inf), True, _both_towers, 400),
            noop_max=0,
        ),
    )
    def test_final_result(
        self,
        policy: Atari,
        second: int,
        score: int | tuple[int, float],
        expected: object,
        read: Callable[[np.ndarray, np.ndarray], object] | None = None,
        steps: int | None = None,
        extra_resets: int = 1,
    ) -> None:
        """Check the game's own result as well as its return."""

        def judge(run: Episode, first: np.ndarray, last: np.ndarray) -> None:
            assert read is not None
            finish = expected(run) if callable(expected) else expected
            self.assertEqual(read(first, last), finish, str(run))

        runs = check_heuristic(
            policy,
            (31, second),
            extra_resets=extra_resets,
            check_render=judge if read else None,
            max_episode_steps=steps,
        )
        outcome = "game_over" if steps is None else "time_limit"
        low, high = score if isinstance(score, tuple) else (score, score)
        for run in runs:
            self.assertBetween(run.score, low, high, str(run))
            self.assertEqual(
                run.outcome, outcome if read else expected, str(run)
            )

    @parameterized.named_parameters(*_players((Jamesbond,)))
    def test_bond_missions(self, player: Jamesbond) -> None:
        """Rescue Anya, then check a game that continues."""
        seas: list[list[int]] = [[], [], []]
        first = [0, 0, 0]

        def watch(step: GymnasiumStepReturn) -> None:
            obs, rewards, *_, info = step
            for frames, award, slot in zip(
                obs, rewards, info["env_id"], strict=True
            ):
                # The rating and title overwrite the score after a win.
                if len(seas[slot]) < 3:
                    first[slot] += int(award)
                if 5000 <= award < 6000:
                    # The oldest picture still shows the sea before the
                    # payout. The rating screen by itself can be a loss.
                    water = np.bincount(frames[0, 60, 5:])
                    seas[slot].append(int(water.argmax()))

        # Wait 4 lost its last car when we fired without aiming.
        # Wait 27 wins, starts again and earns a fourth mission payout
        # on the last step. This catches getting stuck on the title screen.
        won, resumed = check_heuristic(
            player,
            (12438, 36517),
            max_episode_steps=5203,
            record_step=watch,
        )
        missions = [64, 41, 60]
        for score, stages in zip(first, seas, strict=True):
            self.assertEqual(stages[:3], missions)
            self.assertGreaterEqual(score, 21_000)
        # The first episode ends on the rescue payout. In the second,
        # the title screen takes back the original score. Check that
        # the new mission's 5,000 points count toward the return.
        self.assertEqual((won.score, won.outcome), (first[1], "game_over"), won)
        self.assertEqual(seas[2][:4], [*missions, 64])
        self.assertEqual(resumed.outcome, "time_limit", resumed)
        self.assertGreaterEqual(resumed.score, 5000, resumed)

    @parameterized.named_parameters(
        _players((Qbert,), noop_max=0, include_raw=True)
    )
    def test_last_cube(self, player: Qbert) -> None:
        """Finish each board with a landing that unifies all 21 tops."""
        row, col = np.tril_indices(6)
        x = (78 + 12 * (2 * col - row))[:, None] + [0, 4]
        y = (36 + 29 * row)[:, None]
        before = after = tally = boards = 0
        take_photo = False

        def watch(info: InfoDict) -> None:
            nonlocal before, after, tally, boards, take_photo
            if take_photo:
                # The avatar can cover one sample. Use either flat spot.
                faces = info["photo"]()[y, x, 0]
                color = np.median(faces[:, 0])
                before, after = after, int((faces == color).any(axis=1).sum())
            # Paint shows up a TV frame after it pays. With action repeat
            # the whole board may have started flashing by then.
            reward = info["reward"][0]
            take_photo = bool(reward and reward != 100)
            if reward:
                tally = tally + 1 if reward == 100 else 0
                if tally == 31:
                    self.assertEqual((before, after), (20, 21), boards + 1)
                    boards += 1

        end, seed = "time_limit", 15393
        if player.raw and player.continuous:
            # Seeing a flickering enemy takes two RGB frames.
            frames, count, score = 18_800, 12, 48_600
        elif player.raw:
            frames, count, score = 6_200, 5, 18_500
        elif player.continuous:
            # Wait in the corner for our only exit to clear. Later,
            # duck under an enemy falling down our diagonal.
            frames, count, score = 76_000, 34, 153_000
        else:
            # With no spare lives on board 39, we meet a climber.
            # Jump back up the pyramid to get out of its way.
            frames, count, score = 108_000, 41, 189_000
            end = "game_over"
        (episode,) = play_for(player, frames, watch, seed=seed)
        self.assertGreaterEqual(boards, count, episode)
        self.assertGreaterEqual(episode.score, score, episode)
        self.assertEqual(episode.outcome, end, episode)

    def test_break_the_bank(self) -> None:
        """Place the bet that used to get stuck six chips from winning."""
        player = BreakTheBank(continuous=True)
        player.env_options = dict(
            player.env_options, noop_max=1, repeat_action_probability=0.25
        )
        last: InfoDict = {}
        (win,) = play_for(player, 108000, last.update, seed=9753487)
        self.assertEqual((win.score, win.outcome), (800, "broke_bank"), win)

        # On another win the chip counter read 1888 at game end.
        # Pool the last two views here to reproduce that overlap.
        before, paid = last["screen"][-2:]
        self.assertEqual(
            player._outcome(
                np.maximum(before, paid)[None],
                float(last["reward"][0]),
                bool(last["terminated"][0]),
            ),
            win.outcome,
        )

    @parameterized.named_parameters(
        # Each seed, cards before the gain, stakes before and after, return.
        # The default discrete buttons can't turn the paddle. In Casino
        # we win back 160 on the third compulsory double.
        (
            "double",
            Blackjack(),
            238,
            ((36517, "62T", 8, 4, 4), (9207, "62T", 8, 4, 4)),
        ),
        (
            "forced_double",
            Casino(),
            368,
            ((18271, "3A3", 160, 80, -160), (19793, "3A3", 160, 80, -160)),
        ),
        (
            # With 375 left, bet 15 to protect some of what we earned.
            # On the next seat we've only got 237 and still bet 25.
            "keep_winnings",
            Blackjack(continuous=True),
            1558,
            ((131, "TT", 25, 15, 175), (19793, "T29", 25, 25, 37)),
        ),
        (
            # On the first seed we used to buy eight.
            "settle_the_dial",
            _SevenChips(continuous=True),
            225,
            ((6794, "TT", 7, 7, 7), (131, "TT", 7, 7, 7)),
        ),
        (
            "choose",
            Casino(continuous=True),
            147,
            ((38332, "47A", 40, 20, 40), (4279, "4357", 20, 20, 20)),
        ),
    )
    def test_play_with_winnings(
        self,
        player: Atari,
        steps: int,
        wins: tuple[tuple[int, str, int, int, int], ...],
    ) -> None:
        """Earn chips and play again with the money shown on the table."""
        casino = isinstance(player, Casino)
        initial = 1000 if casino else 200
        read = table(casino)
        hands: dict[int, Play] = {}
        before: dict[int, Play] = {}

        def watch(step: GymnasiumStepReturn) -> None:
            obs, *_, info = step
            for frame, slot in zip(obs, info["env_id"], strict=True):
                offer = read(frame[-1])
                if offer and isinstance(hand := offer[0], Play):
                    if (last := hands.get(slot)) and last.chips != hand.chips:
                        before[slot] = last
                    hands[slot] = hand

        seeds = [seed for seed, *_ in wins]
        runs = check_heuristic(
            player, seeds, max_episode_steps=steps, record_step=watch
        )
        # Slot 0 repeats the first seed in check_heuristic.
        for slot, (win, run) in enumerate(zip(wins, runs, strict=True), 1):
            seed, cards, stake, new_bet, score = win
            self.assertIn(slot, before, f"Seed {seed} didn't bet again")
            paid, playing = before[slot], hands[slot]
            self.assertEqual((paid.cards, paid.stake), (cards, stake))
            self.assertEqual(playing.stake, new_bet)
            self.assertEqual(playing.chips, paid.chips + stake)
            self.assertEqual(playing.chips, initial + run.score)
            self.assertEqual((run.score, run.outcome), (score, "time_limit"))


if __name__ == "__main__":
    absltest.main()
