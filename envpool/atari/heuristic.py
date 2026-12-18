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

from envpool.atari._board import TicTacToe3d
from envpool.atari._bowling import Bowling
from envpool.atari._controller import Atari
from envpool.atari._numbers import BasicMath, HumanCannonball
from envpool.atari._paddle import Breakout, Pong
from envpool.atari._pyramid import MontezumaRevenge

GAMES: tuple[type[Atari], ...] = (
    Pong,
    Breakout,
    BasicMath,
    Bowling,
    HumanCannonball,
    MontezumaRevenge,
    TicTacToe3d,
)
