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

"""Translate a game's joystick commands into either public action space."""

from abc import abstractmethod
from collections.abc import Iterator
from itertools import repeat
from types import MappingProxyType

import numpy as np

from envpool.heuristic import StatefulHeuristic

# ALE joystick order. Codes 10 through 17 hold FIRE with a direction.
NOOP, FIRE, UP, RIGHT, LEFT, DOWN, UR, UL, DR, DL = range(10)
UF, RF, LF, DF, URF, ULF, DRF, DLF = range(10, 18)
HORIZONTAL = (NOOP, FIRE, RIGHT, LEFT)
HORIZONTAL_FIRE = HORIZONTAL + (RF, LF)
FOUR_WAY = (UP, RIGHT, LEFT, DOWN)
EIGHT_WAY = FOUR_WAY + (UR, UL, DR, DL)

_DIRECTIONS = ((UL, UP, UR), (LEFT, NOOP, RIGHT), (DL, DOWN, DR))


def direction(dx: float, dy: float) -> int:
    """Point toward a displacement in screen coordinates."""
    x = int(dx > 0) - int(dx < 0)
    y = int(dy > 0) - int(dy < 0)
    return _DIRECTIONS[1 + y][1 + x]


def with_fire(command: int) -> int:
    """Press the red button, keeping the stick where it is."""
    if command <= FIRE:
        return FIRE
    return command + 8 if command < UF else command


_DIRECTIONS_BY_NAME = dict(
    zip(("U", "R", "L", "D", "UR", "UL", "DR", "DL"), EIGHT_WAY, strict=True)
)
_BUTTONS = {
    **_DIRECTIONS_BY_NAME,
    **{key + "F": with_fire(d) for key, d in _DIRECTIONS_BY_NAME.items()},
    "N": NOOP,
    "F": FIRE,
}


def walk(path: str) -> Iterator[int]:
    """Expand holds like ``L5 UF2`` into one button press per decision."""
    for hold in path.split():
        key = hold.rstrip("0123456789")
        yield from repeat(_BUTTONS[key], int(hold[len(key) :]))


def move_wrapped_cursor(
    here: int,
    there: int,
    width: int,
    height: int,
    *,
    diagonal: bool = True,
    steps: int = 4,
) -> Iterator[int]:
    """Move a wrapping cursor, holding each direction for one cell."""
    dy = (there // width - here // width + height // 2) % height - height // 2
    dx = (there - here + width // 2) % width - width // 2
    while dx or dy:
        horizontal = dx if diagonal or not dy else 0
        yield from repeat(direction(horizontal, dy), steps)
        dx -= int(np.sign(horizontal))
        dy -= int(np.sign(dy))


_ANGLES = (2, 0, 4, -2, 1, 3, -1, -3)
_STICK = np.asarray(
    [(0, 0, 0), (0, 0, 1)]
    + [(1, n * np.pi / 4, fire) for fire in (0, 1) for n in _ANGLES],
    dtype=np.float32,
)
_STICK.flags.writeable = False

# Gymnasium's NoFrameskip-v4, with the RGB channels first as in EnvPool.
_RAW = dict(
    frame_skip=1,
    noop_max=0,
    use_fire_reset=False,
    gray_scale=False,
    stack_num=1,
    img_height=210,
    img_width=160,
    max_episode_steps=108000,
)


class Atari(StatefulHeuristic):
    """Keep the joystick and observation configuration fixed for a game."""

    actions: tuple[int, ...] = tuple(range(18))
    supports_raw = False

    def __init__(self, *, continuous: bool = False, raw: bool = False) -> None:
        """Select the action space and optionally play from unprocessed RGB."""
        if raw and not self.supports_raw:
            raise ValueError(f"No raw-screen policy for {self.task}")
        self.continuous = continuous
        self.raw = raw
        self.skip = 1 if raw else 4
        self.env_options = MappingProxyType({
            "continuous": continuous,
            **(_RAW if raw else {}),
        })

    @abstractmethod
    def move(self, obs: np.ndarray, step: int) -> int | tuple[int, float]:
        """Choose an ALE command, optionally with an analog paddle strength."""

    def _act_one(self, obs: np.ndarray, step: int) -> np.ndarray | np.int32:
        cmd = self.move(obs, step)
        button, strength = cmd if isinstance(cmd, tuple) else (cmd, 1.0)
        if not self.continuous:
            return np.int32(self.actions.index(button))
        stick = _STICK[button]
        if strength != 1:
            stick = stick.copy()
            stick[0] *= strength
        return stick

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        return "game_over" if terminated else "time_limit"


class JoystickSequence(Atari):
    """Play in phases, for instance aiming, serving and waiting for a return."""

    obs: np.ndarray
    step: int

    @abstractmethod
    def play(self) -> Iterator[int]:
        """Yield one command at a time. Each command advances obs and step."""

    def _reset(self) -> None:
        """Start a separate sequence for each player."""
        self._sequence = self.play()

    def move(self, obs: np.ndarray, step: int) -> int:
        """Resume play with the latest observation."""
        self.obs, self.step = obs, step
        return next(self._sequence)
