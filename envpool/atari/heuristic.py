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

"""Play single-player Atari from public screen observations."""

from envpool.atari._adventure import Adventure
from envpool.atari._air_raid import AirRaid
from envpool.atari._alien import Alien
from envpool.atari._amidar import Amidar
from envpool.atari._assault import Assault
from envpool.atari._asterix import Asterix
from envpool.atari._asteroids import Asteroids
from envpool.atari._atlantis import Atlantis, Atlantis2
from envpool.atari._backgammon import Backgammon
from envpool.atari._bank_heist import BankHeist
from envpool.atari._basketball import DoubleDunk
from envpool.atari._battle_zone import BattleZone
from envpool.atari._beam_rider import BeamRider
from envpool.atari._berzerk import Berzerk
from envpool.atari._board import TicTacToe3d
from envpool.atari._bowling import Bowling
from envpool.atari._boxing import Boxing
from envpool.atari._cards import Blackjack, Casino
from envpool.atari._cards import BreakTheBank as BreakTheBank
from envpool.atari._carnival import Carnival
from envpool.atari._centipede import Centipede
from envpool.atari._checkers import VideoCheckers
from envpool.atari._chess import VideoChess
from envpool.atari._chopper_command import ChopperCommand
from envpool.atari._clown import MrDo
from envpool.atari._controller import Atari
from envpool.atari._crazy_climber import CrazyClimber
from envpool.atari._crossbow import Crossbow
from envpool.atari._cubes import Qbert
from envpool.atari._darkchambers import Darkchambers
from envpool.atari._defender import Defender
from envpool.atari._detective import PrivateEye
from envpool.atari._discs import Trondead
from envpool.atari._diving import Seaquest
from envpool.atari._donkey_kong import DonkeyKong
from envpool.atari._earthworld import Earthworld
from envpool.atari._elevator_action import ElevatorAction
from envpool.atari._entombed import Entombed
from envpool.atari._et import Et
from envpool.atari._fishing_derby import FishingDerby
from envpool.atari._flags import FlagCapture
from envpool.atari._freeway import Freeway
from envpool.atari._frogger import Frogger
from envpool.atari._frostbite import Frostbite
from envpool.atari._golf import MiniatureGolf
from envpool.atari._gopher import Gopher
from envpool.atari._gravitar import Gravitar
from envpool.atari._gunnery import SpaceWar
from envpool.atari._haunted import HauntedHouse
from envpool.atari._hero import Hero
from envpool.atari._ice_hockey import IceHockey
from envpool.atari._invaders import SpaceInvaders
from envpool.atari._jamesbond import Jamesbond
from envpool.atari._journey import JourneyEscape
from envpool.atari._kaboom import Kaboom
from envpool.atari._kangaroo import Kangaroo
from envpool.atari._keystone_kapers import KeystoneKapers
from envpool.atari._king_kong import KingKong
from envpool.atari._klax import Klax
from envpool.atari._koolaid import Koolaid
from envpool.atari._krull import Krull
from envpool.atari._kung_fu_master import KungFuMaster
from envpool.atari._laser_gates import LaserGates
from envpool.atari._letters import Hangman, WordZapper
from envpool.atari._luggage import LostLuggage
from envpool.atari._mario_bros import MarioBros
from envpool.atari._maze import MsPacman
from envpool.atari._name_this_game import NameThisGame
from envpool.atari._numbers import BasicMath, HumanCannonball
from envpool.atari._othello import Othello
from envpool.atari._pacman import Pacman
from envpool.atari._paddle import Breakout, Pong
from envpool.atari._phoenix import Phoenix
from envpool.atari._pitfall import Pitfall, Pitfall2
from envpool.atari._pooyan import Pooyan
from envpool.atari._pyramid import MontezumaRevenge
from envpool.atari._river_raid import Riverraid
from envpool.atari._road import Enduro
from envpool.atari._road_runner import RoadRunner
from envpool.atari._robotank import Robotank
from envpool.atari._sir_lancelot import SirLancelot
from envpool.atari._skiing import Skiing
from envpool.atari._solaris import Solaris
from envpool.atari._star_gunner import StarGunner
from envpool.atari._superman import Superman
from envpool.atari._surround import Surround
from envpool.atari._tennis import Tennis
from envpool.atari._tetris import Tetris
from envpool.atari._time_pilot import TimePilot
from envpool.atari._turmoil import Turmoil
from envpool.atari._turret import DemonAttack, Galaxian
from envpool.atari._tutankham import Tutankham
from envpool.atari._up_n_down import UpNDown
from envpool.atari._venture import Venture
from envpool.atari._video_cube import VideoCube
from envpool.atari._video_pinball import VideoPinball
from envpool.atari._wizard_of_wor import WizardOfWor
from envpool.atari._yars_revenge import YarsRevenge
from envpool.atari._zaxxon import Zaxxon

GAMES: tuple[type[Atari], ...] = (
    Pong,
    Breakout,
    Enduro,
    Qbert,
    MsPacman,
    Seaquest,
    SpaceInvaders,
    MontezumaRevenge,
    BasicMath,
    Bowling,
    Hangman,
    Hero,
    HumanCannonball,
    TicTacToe3d,
    Freeway,
    Boxing,
    Surround,
    Othello,
    VideoCheckers,
    WordZapper,
    Adventure,
    FlagCapture,
    VideoCube,
    Skiing,
    SpaceWar,
    VideoChess,
    LostLuggage,
    MiniatureGolf,
    Tetris,
    Asterix,
    Atlantis,
    Atlantis2,
    Amidar,
    Carnival,
    Earthworld,
    Tennis,
    Turmoil,
    PrivateEye,
    HauntedHouse,
    DoubleDunk,
    Entombed,
    Pitfall,
    Pitfall2,
    Blackjack,
    Casino,
    JourneyEscape,
    AirRaid,
    Alien,
    KingKong,
    MrDo,
    Pooyan,
    Gravitar,
    Frogger,
    Frostbite,
    Trondead,
    WizardOfWor,
    Gopher,
    Robotank,
    VideoPinball,
    ChopperCommand,
    Assault,
    Backgammon,
    StarGunner,
    KungFuMaster,
    Defender,
    Darkchambers,
    DemonAttack,
    Asteroids,
    Galaxian,
    Phoenix,
    Koolaid,
    BeamRider,
    Berzerk,
    TimePilot,
    Tutankham,
    Centipede,
    SirLancelot,
    DonkeyKong,
    Pacman,
    Kangaroo,
    Zaxxon,
    RoadRunner,
    Crossbow,
    ElevatorAction,
    Riverraid,
    NameThisGame,
    UpNDown,
    MarioBros,
    Krull,
    LaserGates,
    Et,
    CrazyClimber,
    Solaris,
    FishingDerby,
    IceHockey,
    KeystoneKapers,
    Kaboom,
    BattleZone,
    Jamesbond,
    YarsRevenge,
    Venture,
    BankHeist,
    Klax,
    Superman,
)
