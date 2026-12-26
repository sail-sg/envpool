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

"""Read the 21 cube colours, paint one side at a time and lure the snake."""

from collections.abc import Iterator
from functools import cache

import numpy as np

from envpool.atari._controller import FIRE, FOUR_WAY, NOOP, Atari
from envpool.atari._vision import coverage

# In row r, column c, the centre is near (78+12*(2*c-r), 36+29*r)
# at native resolution. Read a flat pixel on each face in an 84x84 view.
_Paths = tuple[tuple[int, ...], ...]
_GRID = [(r, c) for r in range(6) for c in range(r + 1)]
_X = np.array([9, 15, 22, 28, 34, 41, 49, 55, 61, 67, 74])[
    [5 + 2 * c - r for r, c in _GRID]
]
_Y = np.array([14, 25, 37, 49, 60, 72])[[r for r, c in _GRID]]
# At the upper right edge of the fifth row, sample just right of centre.
_SCAN_X = np.where(_X == 67, 68, _X)[:, None]
_SCAN_Y = _Y[:, None] - np.arange(2, 9)
# Target, one more jump, unpainted. The fifth set repeats.
_COLOURS = (
    (132, 193, 85),
    (193, 130, 85),
    (193, 85, 115),
    (115, 85, 193),
    (69, 130),
    (192, 111),
    (193, 85),
    (85, 193),
    (85, 200, 132),
    (193, 207, 85),
    (192, 200, 193),
    (130, 207, 85),
    (85, 200, 193),
    (85, 207, 130),
    (115, 200, 85),
    (193, 207, 85),
)


def _shade(board: int) -> tuple[int, ...]:
    return _COLOURS[board - 4 if board < 16 else 12 + board % 4]


def _after_hop(n: int, period: int) -> int:
    """Visits left to reach the target colour after one landing."""
    return n - 1 if n else period - 1


def _index(r: int, c: int) -> int:
    return r * (r + 1) // 2 + c


# U, R, L, D. D descends to the left, R to the right.
_MOVES = [
    {
        a: _index(r + y, c + x)
        for a, (y, x) in enumerate(((-1, 0), (1, 1), (-1, -1), (1, 0)), 2)
        if 0 <= c + x <= r + y < 6
    }
    for r, c in _GRID
]
_DISC = {0: 2, 3: 4, 5: 2, 10: 4, 14: 2}
_BUTTONS = "NFURLD"
_ODD = ("RRDLDDRURUURDURLU", "RDURDLUDDDRURURULRRLU")


@cache
def _wing(kind: int) -> _Paths:
    """All paths that visit the flank's cubes enough times to paint them."""
    # At the bottom left the only way out of cell 15 is through cell 10.
    # Include an extra complete cycle there. Split the centre between the
    # two wings and finish at the disc next to the corner.
    demand = [0, 2, 0, 2, 2, 0, 2, 2, 0, 0, 4, 2, 2, 0, 0, 2, 2, 2, 0, 0, 0]
    if kind != 1:
        demand[0] = 1
        demand[12] = 1
    if kind == 2:
        demand[4] = 1
        demand[10] = 5

    def visit(i: int, left: int) -> Iterator[tuple[int, ...]]:
        if not left:
            if i == 10:
                yield (0,)
            return
        for t in _MOVES[i].values():
            if demand[t]:
                demand[t] -= 1
                for path in visit(t, left - 1):
                    yield (t, *path)
                demand[t] += 1

    return tuple(visit(0, sum(demand)))


def _mirror(i: int) -> int:
    r, c = _GRID[i]
    return _index(r, r - c)


def _reflect(paths: _Paths) -> _Paths:
    return tuple(tuple(map(_mirror, path)) for path in paths)


def _to_right_disc(pairs: int) -> str:
    """Double back over each pair of faces along the bottom row."""
    return "RUDU" * pairs + "RLRLU"


@cache
def _sweep(board: int) -> tuple[_Paths, ...]:
    # In boards 5 and 6 a painted face stays painted. Cross the entire
    # bottom row, then take the disc. Odd parity boards use the right
    # flank and part of the centre; the other flank is the shorter one.
    if board < 6 or 8 <= board < 12:
        if board < 6:
            moves = "DDDD" + ("DUDU" if board == 4 else "") + _to_right_disc(4)
        else:
            moves = _ODD[int(board != 9)]
        place = 0
        path = []
        for ch in moves:
            place = _MOVES[place].get(_BUTTONS.index(ch), 0)
            path.append(place)
        start = (tuple(path),)
        return (_reflect(start) if board == 10 else start,)
    paths = _wing(2 if board >= 16 else int(board in (6, 7, 12, 15)))
    return paths, _reflect(paths)


def _advance(
    options: _Paths, needs: list[int], enemies: set[int], mode: int
) -> tuple[int, _Paths]:
    def rank(i: int) -> tuple[int, ...]:
        r, c = _GRID[i]
        danger = (
            2
            if i in enemies
            else int(bool(enemies.intersection(_MOVES[i].values())))
        )
        paint = -(needs[i] == 1)
        edge = abs(r - 2 * c)
        if mode in (0, 3):
            return danger, paint, edge, -r, i
        return (
            (danger, paint, -r, -edge, i)
            if mode == 1
            else (danger, -r, paint, -edge, i)
        )

    dest = min({path[0] for path in options}, key=rank)
    return dest, tuple(path[1:] for path in options if path[0] == dest)


def _finish(
    needs: list[int], start: int, unused: set[int], period: int
) -> tuple[int, ...]:
    """Try the least repainting first. A wrong step costs one colour cycle."""
    seen: set[tuple[int, int, frozenset[int], tuple[int, ...]]] = set()

    def visit(
        i: int, extra: int, discs: frozenset[int]
    ) -> tuple[int, ...] | None:
        if not any(needs):
            return ()
        state = (i, extra, discs, tuple(needs))
        if state in seen or len(seen) >= 50000:
            return None
        seen.add(state)
        moves = list(_MOVES[i].items())
        if i in discs:
            moves.append((_DISC[i], 0))
        for a, t in moves:
            n = needs[t]
            if not n and not extra:
                continue
            needs[t] = _after_hop(n, period)
            path = visit(
                t, extra - (not n), discs - {i} if a not in _MOVES[i] else discs
            )
            needs[t] = n
            if path is not None:
                return (a, *path)
        return None

    for extra in range(8):
        path = visit(start, extra, frozenset(unused))
        if path:
            return path

    # A heavily repainted board can exhaust the search budget. Move
    # towards the closest unfinished face, then plan again after landing.
    return (_toward(start, [i for i, n in enumerate(needs) if n]),)


def _toward(start: int, targets: list[int]) -> int:
    def rank(action: int) -> tuple[int, int]:
        r, c = _GRID[_MOVES[start][action]]
        return min(
            abs(c - v) + abs(r - c - u + v)
            for u, v in (_GRID[k] for k in targets)
        ), -r

    return min(_MOVES[start], key=rank)


def _bottom(board: int, phase: int) -> str:
    """Paint the two bottom rows and catch the disc next to the corner."""
    if board >= 14:
        # Two separate corners. Flip their order on the next board.
        if (board == 14) == (phase == 0):
            return "RRLRRRRLRLLDRLRUU"
        return ("RLRL" if board == 14 else "RLDU") + "DDUDDDDUDUURDUDLL"
    if board == 13:
        return "DUDUDDUDDDDUDU" + _to_right_disc(4)
    if board < 6:
        # Each out-and-back visits the next two faces twice. On the
        # first board circle above the left corner to let the egg pass.
        if board == 4:
            return "RLRLDDUDDDRULDDUDURU" + _to_right_disc(3)
        return "DDDDDUDU" + _to_right_disc(4)
    if 8 <= board < 12:
        # Odd visit counts on the right half. Leave the left for later.
        return _ODD[board % 2]
    top = "RLDURRRRRLRL"
    if board == 6:
        top = "DURRLRLRRRRLRL"
    if board == 7:
        top = "RLDURRRLRRRLRL"
    return top + "DLRL" * 4 + "DUDUL"


def _upper(board: int, frame: np.ndarray) -> str:
    """Read each face after a lift and plan the remaining visits."""
    palette = _shade(board)
    period = 1 if board < 8 else 2
    needs = [
        palette.index(c) if c in palette else 0 for c in frame[_Y, _X].tolist()
    ]
    # The returning disc paints the peak just after the first glimpse
    # of the avatar, except on the ride back from the far right detour.
    far_corner = board >= 12 and needs[20]
    needs[0] = 0 if far_corner else _after_hop(needs[0], period)
    # Stay above the floor as the first egg hatches. The lead depends
    # on which part of the floor is left and the colour of the entrance.
    lead = ""
    if far_corner:
        lead = "RRLRDURRRLLRLLDLDD"
    elif board >= 12 and needs[14]:
        lead = "DDDUDURUDURURDL"
    elif board >= 12:
        lead = "RRDDLDRLRURLRLLULRRUL" if needs[2] else "RRLRDDLDRL"
    elif board < 8:
        if needs[2]:
            lead = "RRRRLDLLRULLDUD"
        elif needs[11]:
            lead = "DURDDLDUDRUURLRUR"
        elif not needs[9]:
            lead = "DDDURURLRDLD"
    pos = 0
    for ch in lead:
        pos = _MOVES[pos][_BUTTONS.index(ch)]
        needs[pos] = _after_hop(needs[pos], period)
    if not any(needs):
        return lead
    return lead + "".join(
        _BUTTONS[a] for a in _finish(needs, pos, set(), period)
    )


def _entry(board: int, phase: int) -> int:
    # Hold the first direction even before the disc has landed.
    if phase == 0 and board < 14:
        return _BUTTONS.index(_bottom(board, phase)[0])
    return 3 if board < 6 or board >= 13 else 5


def _lives(frame: np.ndarray) -> int:
    # Three little heads under the score, hidden during a disc ride.
    return sum(int(frame[8:11, x : x + 3].max() > 8) for x in (18, 22, 27))


def _samples() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray, np.ndarray
]:
    # Pool only the few screen regions used by the player. An 84x84
    # output pixel overlaps at most three input pixels per axis.
    used = np.zeros((84, 84), dtype=bool)
    used[_Y, _X] = used[_Y, _X - 3] = used[_SCAN_Y, _SCAN_X] = True
    used[7:10, 40:45] = used[8:11, 17:30] = True
    pixels = np.nonzero(used)

    def spans(coords: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        indices = coords[:, None] * size // 84 + np.arange(3)
        overlap = coverage(np.arange(size), 1, size)[indices, coords[:, None]]
        # Keep whole area units until we round the pooled gray value.
        return indices, np.rint(size * overlap)

    row, h = spans(pixels[0], 210)
    col, w = spans(pixels[1], 160)
    weight = h[:, :, None] * w[:, None, :]
    return pixels, row[:, :, None], col[:, None, :], weight


_PIXELS, _ROW, _COL, _AREA = _samples()


class Qbert(Atari):
    """Paint the faces, then repair any visits undone by green opponents."""

    task = "Qbert-v5"
    actions = (NOOP, FIRE, *FOUR_WAY)
    supports_raw = True

    def _reset(self) -> None:
        self._board = 0
        self._start = -1
        self._lives = 0
        self._stun = 0
        self._rim = np.ones(21)
        self._action: int = NOOP
        self._gray = np.zeros((84, 84), dtype=np.uint8)
        self._previous = np.empty(0)
        self._rhythm = -1
        self._lag = 3
        self._phase = 0
        self._trapped = False
        self._held = 0
        self._damage = False
        self._streak = 0
        self._repaint = False

    def _new_board(self, step: int) -> None:
        self._start = step
        self._held = 0
        self._tick = step
        self._pos = 0
        self._ride = False
        self._jump = False
        self._complete = -1
        self._needs = [len(_shade(self._board)) - 1] * 21
        self._period = 1 if self._board < 8 else 2 if self._board < 16 else 3
        self._spare = set(_DISC)
        if self._board < 6:
            self._spare.remove(0)
        self._finish: tuple[int, ...] = ()
        sides = _sweep(min(self._board, 16))
        self._streak = self._streak + 1 if self._damage else 0
        # When the corners are crowded, prioritise depth after one
        # collision and the centre after two boards with collisions.
        if self._board < 16:
            self._priority = 0
        elif self._streak >= 2 or self._trapped:
            self._priority = 3
        elif self._damage and not self._repaint:
            self._priority = 2
        else:
            self._priority = 1
        self._pause = self._trapped
        self._trapped = False
        self._damage = False
        self._fork = self._priority == 3 or not self._repaint
        left_first = (
            self._repaint
            or self._priority == 3
            or (self._lag < 3 and self._board == 16)
        )
        self._sides = list(sides[::-1] if left_first else sides)
        self._repaint = False
        self._choices = self._sides.pop()
        self._since = np.full(21, -100)
        self._seen = np.full(21, -100)

    def _opening(self, frame: np.ndarray, step: int, apex: bool) -> int | None:
        """A jump takes 30 frames. Point at the next cube halfway there."""
        # The first four boards need one landing per face. Cross the top first
        # or zigzag back from the floor as the eggs speed up.
        while self._board < 4:
            if self._start < 0 and apex:
                self._start = step
            prefix = "DDRUULDDDDD" if self._board < 2 else "RLDRRURRR"
            if self._start < 0:
                return _BUTTONS.index(prefix[0])
            n = ((step - self._start) * 4 + 15) // 30
            if step == self._start:
                self._pos = 0
                self._prev = -1
                self._end = -1
                self._fresh = (85, 193, 192, 130)[self._board]
            if self._board == 1 and step == self._start + 1:
                # The head moves left one native pixel per frame. The
                # remaining strip one decision after arrival integrates
                # to 270, 214, 158 or 102. A pixel contributes about
                # 107 * 84 / 160 = 56 to the pooled grey image.
                light = int(frame[8, 40:45].sum())
                self._lag = max(0, min(3, round((270 - light) / 56)))
            if self._board == 1 and step == self._start + 3:
                # Use solid yellow faces, after the tally has stopped
                # flashing, to measure how much of each rim is visible.
                self._rim = frame[_Y, _X - 3].clip(min=1) / 193
            if n == self._prev:
                return self._action
            self._prev = n
            if self._end < 0:
                if n < len(prefix):
                    a = _BUTTONS.index(prefix[n])
                else:
                    remaining = [
                        i
                        for i, x in enumerate(frame[_Y, _X])
                        if x == self._fresh and i != self._pos
                    ]
                    if remaining:
                        a = _toward(
                            self._pos,
                            [i for i in remaining if i >= 15] or remaining,
                        )
                    else:
                        self._end = n
                if self._end < 0:
                    self._pos = _MOVES[self._pos][a]
                    return a
            if n < self._end + 3:
                return 3 if self._board else 5
            self._board += 1
            self._start = -1
        while self._lag < 3 and self._board < 16:
            board = self._board
            upper = self._phase == (2 if board >= 14 else 1)
            if self._start < 0:
                if not apex:
                    return _entry(board, self._phase)
                self._start = step
                self._delay = 0
                self._lives = 0
                self._route = (
                    _upper(board, frame)
                    if upper
                    else _bottom(board, self._phase)
                )
            lives = _lives(frame)
            if upper and step - self._start > 40 and self._lives == lives + 1:
                self._damage = True
                self._delay += 30
            self._lives = lives
            n = ((step - self._start - self._delay) * 4 + 15) // 30
            if n < len(self._route):
                return _BUTTONS.index(self._route[n])
            if n < len(self._route) + 3:
                return (
                    _entry(board + 1, 0)
                    if upper
                    else _entry(board, self._phase + 1)
                )
            self._board += int(upper)
            self._phase = 0 if upper else self._phase + 1
            self._start = -1
        return None

    def _step(self, frame: np.ndarray, step: int) -> int:
        apex = bool(np.ptp(frame[7:10, 40:45]) > 8)
        action = self._opening(frame, step, apex)
        if action is not None:
            return action
        if self._start < 0:
            if not apex:
                return NOOP
            self._new_board(step)
        tone = frame[_Y, _X]
        if self._complete >= 0:
            # While the tally flashes, the previous target can look like
            # the next starting colour. Wait for the avatar's return too.
            if (
                step - self._complete < 39
                or not apex
                or np.count_nonzero(tone == _shade(self._board + 1)[-1]) < 19
            ):
                return NOOP
            self._board += 1
            self._new_board(step)
        palette = _shade(self._board)
        values = {color: d for d, color in enumerate(palette)}
        # Count the spare heads before committing to a risky jump.
        # On a late picture a missing head can also signal an interruption.
        lives = _lives(frame)
        if (
            self._lag < 3
            and self._lives == lives + 1
            and self._jump
            and not self._ride
            and step - self._start > 40
        ):
            self._stun = step + 32
        self._lives = lives
        scan = frame[_SCAN_Y, _SCAN_X]
        height = (scan > 24).sum(axis=1)
        # A green visitor can be caught. On a pooled frame, check
        # for the brighter enemy silhouette on the same tile too.
        friendly = (scan == 98).any(axis=1) & ~(scan == 107).any(axis=1)
        active = (height >= 2) & ~friendly
        active[self._pos] = False
        if active.sum() > 5:
            active[:] = False  # The tally flashes the whole board.
        self._since[active & (self._seen < step - 2)] = step
        self._seen[active] = step
        if self._jump:
            # A normal hop ends after 30 frames. A collision may block
            # the controls for another four hops. Wait for paint or for
            # the player to appear at the summit after a disc ride.
            age = (step - self._tick) * 4
            if step < self._stun:
                return NOOP
            if age < 16:
                return self._action
            if self._ride:
                if age < 72 or not apex:
                    return NOOP
            else:
                if age < 32:
                    return NOOP
                i = self._pos
                old = self._needs[i]
                rim = int(frame[_Y[i], _X[i] - 3]) / self._rim[i]
                if (
                    self._lag == 3
                    and age < 160
                    and tone[i] == palette[old]
                    and abs(rim - palette[old]) < 3
                    and abs(rim - palette[self._expect]) > 3
                ):
                    return NOOP
            if age >= 116 and not self._ride and self._board >= 16:
                self._damage = True
            self._jump = False
            self._needs[self._pos] = self._expect
        for i, c in enumerate(tone.tolist()):
            if i != self._pos and c in values and values[c] != self._needs[i]:
                self._needs[i] = values[c]
                self._finish = ()
        if not any(self._needs):
            self._complete = step
            return NOOP
        # Look for the new egg before leaving the peak again if we
        # were just pinned at a corner with one exit.
        if (
            self._pause
            and not self._pos
            and not self._needs[0]
            and step - self._start < 42
        ):
            return NOOP
        return self._plan(step, height, set(np.flatnonzero(active).tolist()))

    def _incoming(self, cube: int, dest: int) -> bool:
        # Link two sightings up to two samples apart. Watch both
        # exits above a climber. For a falling enemy, check whether
        # another hop along the same diagonal would land on dest.
        for back, prev in _MOVES[cube].items():
            if abs(self._seen[prev] - self._since[cube]) > 2:
                continue
            if prev > cube > dest:
                return True
            if prev < cube < dest and _MOVES[dest].get(back) == cube:
                return True
        return False

    def _plan(self, step: int, height: np.ndarray, enemies: set[int]) -> int:
        remaining: _Paths = ()
        r = self._pos
        if self._choices and not self._choices[0]:
            self._choices = self._sides.pop() if self._sides else ()
        last = not self._lives and bool(self._choices)
        if self._choices:
            # Both sweeps can start with a short out-and-back. On the
            # first return, take the other wing if its entrance is clear.
            # Keep the visits already paid on this side.
            if (
                self._priority
                and self._fork
                and not r
                and self._needs[0] == 1
                and self._sides
            ):
                if self._sides[0][0][0] not in enemies:
                    self._choices, self._sides[0] = (
                        self._sides[0],
                        self._choices,
                    )
                self._fork = False
            t, remaining = _advance(
                self._choices, self._needs, enemies, self._priority
            )
            action = next((a for a, i in _MOVES[r].items() if i == t), None)
            # On the last life, abandon a blocked return leg if our
            # current cube is finished and a disc can take us home.
            # The finish search will see what we still owe on this side.
            if (
                last
                and not self._sides
                and r in self._spare
                and not self._needs[r]
                and self._held >= 2
                and t in enemies
            ):
                remaining = ()
                self._held = 0
                action = None
            if action is None:
                action = _DISC[r]
        else:
            if (
                self._board >= 16
                and r == 0
                and sum(n > 0 for n in self._needs) >= 5
            ):
                self._repaint = True
            if not self._finish:
                self._finish = _finish(
                    self._needs, r, self._spare, self._period
                )
            action = self._finish[0]
        self._ride = action not in _MOVES[r]
        if self._ride:
            # Take off as soon as the snake is one tile away.
            if (
                r in (10, 14)
                and (self._board >= 16 or self._board in (4, 6, 9, 12))
                and not enemies.intersection(_MOVES[r].values())
                and (step - self._tick) * 4 < 330
            ):
                return NOOP
            self._spare.remove(r)
            dest = 0
        else:
            dest = _MOVES[r][action]
            close = enemies.intersection(_MOVES[dest].values())
            adjacent = enemies.intersection(_MOVES[r].values())
            fresh = 9 if self._pause else 8 if not self._lag else 5
            blocked = dest in enemies and (
                height[dest] < 5 or step - self._since[dest] < fresh
            )
            crossing = (
                close
                and not adjacent
                and (
                    self._priority in (1, 3)
                    or any(step - self._since[k] >= 2 for k in close)
                )
            )
            # Run straight through most parity boards. On later boards
            # wait for a crossing, but leave before the snake catches up.
            if self._board in (8, 10, 11, 13, 14, 15):
                limit = 0
            elif self._board == 9:
                limit = 6
            else:
                limit = 8 if self._priority >= 2 else 12
            # Give a tall arrival time to leave if the paint lags.
            # At a bottom corner this is our only way out.
            corner = len(_MOVES[r]) == 1
            if (
                dest in enemies
                and height[dest] >= 5
                and step - self._since[dest] < 5
            ):
                if self._board >= 16 and corner and self._held >= limit:
                    if step - self._since[dest] <= 2:
                        self._trapped = True
                    return NOOP
                if self._lag < 3:
                    return NOOP
            if self._pause and crossing:
                limit += 7
            # Since a jump lasts 30 frames and observations are four
            # frames apart, only an even offset can put a landing right
            # on a sample boundary. Give crossings another half jump.
            if self._lag % 2 == 0 and crossing and dest not in enemies:
                limit += 4
            # No spare heads and still blocked after the usual wait.
            # A corner has only one exit, so allow another hop there.
            if last and r and self._held and self._held >= limit:
                row, col = _GRID[dest]
                climbing = crossing and any(
                    k > dest and self._incoming(k, dest) for k in close
                )
                arriving = (
                    crossing
                    and not self._sides
                    and any(
                        height[k] < 5
                        or step - self._since[k] < 8
                        or self._incoming(k, dest)
                        for k in close
                    )
                )
                # A crossing can turn into an occupied centre tile
                # while we wait out the extra half jump.
                crowded = (
                    dest in enemies and self._held > limit and 0 < col < row
                )
                if crossing and corner:
                    limit += 8
                elif climbing or arriving or crowded:
                    # Back away from a climber. Otherwise take the
                    # deepest free exit, breaking ties to the right.
                    # To find the opposite button, look for the one
                    # that would take us from dest back to r.
                    exits = [
                        (climbing and _MOVES[dest].get(a) == r, i, a)
                        for a, i in _MOVES[r].items()
                        if i != dest and i not in enemies
                    ]
                    if exits:
                        _, dest, action = max(exits)
                        remaining = tuple((r, *path) for path in self._choices)
            if (blocked or crossing) and self._held < limit:
                self._held += 1
                return NOOP
            self._held = 0
        if self._choices:
            self._choices = remaining
        else:
            self._finish = self._finish[1:]
        self._pos = dest
        self._expect = _after_hop(self._needs[dest], self._period)
        self._tick = step
        self._jump = True
        return action

    def move(self, obs: np.ndarray, step: int) -> int:
        """Sample the tops and the space above them before each jump."""
        if self.raw:
            # Keep neighbouring RGB frames to see flickering enemies. Make
            # decisions at the same cadence as for the four-frame input.
            if step == 0:
                return FIRE
            if self._rhythm < 0:
                # Anchor the first pooled pair on the arrival at the summit.
                if np.ptp(obs[0, 18:26, 76:84]) <= 8:
                    return 5
                self._rhythm = step
            step = step - self._rhythm + 3
            if step % 4 in (1, 2):
                return self._action
            r, g, b = obs[:, _ROW, _COL]
            gray = np.rint(0.299 * r + 0.587 * g + 0.114 * b)
            if step % 4:
                self._previous = gray
                return self._action
            pixels = np.maximum(gray, self._previous)
            self._gray[_PIXELS] = np.rint(
                (pixels * _AREA).sum((1, 2)) / (210 * 160)
            )
            frame = self._gray
            step //= 4
        else:
            frame = obs[-1]
        self._action = self._step(frame, step)
        return self._action
