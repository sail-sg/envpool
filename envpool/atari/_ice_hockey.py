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

"""Dekes and wrist shots from the DQN observation.

A black puck against bright ice can disappear completely when the two
frames are combined. We reconstruct what the rink would look like
without it. The skaters' stances help with the frames where there isn't
even a mark left on the ice, e.g. when a stick follows through.
"""

from functools import cache
from itertools import product

import numpy as np

from envpool.atari._controller import (
    DR,
    FIRE,
    NOOP,
    UF,
    Atari,
    direction,
    with_fire,
)
from envpool.atari._paths import reflect
from envpool.atari._vision import bitmap, coverage

# Each skater's (x, y, pose) at a faceoff. y is measured 16 rows
# below the top of the helmet. x is midway between the two positions
# of that helmet when we turn in place. Thus it doesn't move six pixels
# to the left when we turn left, or four when we swing.
_FACEOFF = np.array([[75, 52, 0], [64, 100, 4], [95, 121, 5], [75, 171, 1]])
_SKATE = {
    button: (x, 2 * y)
    for x, y in product((-1, 0, 1), repeat=2)
    for button in (direction(x, y), with_fire(direction(x, y)))
}
_STAGE = np.repeat(np.arange(9), 2)
_SIDE = np.tile([1, -1], 9)
_IDLE, _WINDUP, _FOLLOW = 0, 5, 8
_STANDING = "3030300070f8fcbcb6b2013038786c4cc486c0"
_JERSEY = "03030300060e1e3e3303"
_LEGS = [
    "313038fce682820203",
    "31383c366242c282c3",
    "3130383c3c2828080c",
    "31303838282c202030",
]
_SWINGS = (
    [
        "3030300030383c3c3636033139796d4dc587c1",
        "30303000303838383834043838787c6cd486c0",
        "30303000303030b0b0b0c03038786c4cc486c0",
    ],
    [
        "3030300038383c3c343606323b786c4cc486c0",
        "30303000333a3e3e3030003038786c4cc486c0",
        "37343406323a3e3e3030003038786c4cc486c0",
    ],
)


@cache
def _prints(player: int) -> np.ndarray:
    """TV photographs of isolated skaters, separated from their sticks."""
    team = player // 2
    poses = [
        _STANDING,
        *(_JERSEY + legs for legs in _LEGS),
        *_SWINGS[team],
        _STANDING,
    ]
    shapes = np.zeros((len(_STAGE), 21, 24), bool)
    row, col = np.ogrid[:21, -12:12]
    for shape, stage, side in zip(shapes, _STAGE, _SIDE, strict=True):
        shape[:19, 8:16] = bitmap(poses[stage], (19, 8))
        if _IDLE < stage < _WINDUP or stage == _FOLLOW:
            # The yellow team's sticks end one line lower and one
            # pixel closer to the body.
            shaft = row - team
            blade = 8 - team - (side < 0)
            shoulder = 5 if team and stage != _FOLLOW else 4
            shape |= (
                (col == blade - 1 - (18 - shaft) // 2)
                & (shaft >= shoulder)
                & (shaft < 19)
            )
            shape |= (shaft == 19) & (col >= blade) & (col < blade + 4)
        if side < 0:
            shape[:] = shape[:, ::-1]
    # Our skaters cover theirs. Use the high byte as the layer
    # number, the low byte as the shade. Max then composites them.
    stripe = [110, 179, 200, 104] if team else [110, 64, 64, 90]
    paint = np.repeat(stripe, [4, 2, 4, 11])[:, None] + 256 * (4 - player)
    sprites = np.pad(
        (shapes * paint).astype(np.int16), ((0, 0), (8, 9), (4, 4))
    )
    return np.asarray([
        [sprites[:, 4 - dy : 34 - dy, 2 - dx : 30 - dx] for dx in range(-2, 3)]
        for dy in range(-4, 5, 2)
    ])


@cache
def _ice() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, x = np.ogrid[:210, :160]
    goal = (64 <= x) & (x < 96) & ((y < 46) | (y >= 184))
    white = (32 <= x) & (x < 128) & (42 <= y) & (y < 187) & ~goal

    def weights(size: int) -> np.ndarray:
        return coverage(np.arange(size), 1, size).astype(np.float32)

    return white.astype(np.int16) * 192, weights(210).T, weights(160)


@cache
def _axis(start: int, stop: int, size: int) -> tuple[slice, slice, np.ndarray]:
    tv = slice(start, stop)
    dqn = slice(start * 84 // size, (stop * 84 + size - 1) // size)
    _, rows, cols = _ice()
    part = rows[dqn, tv] if size == 210 else cols[tv, dqn]
    return tv, dqn, part.copy()


@cache
def _moves(
    pose: int, button: int | None, wide: bool
) -> tuple[np.ndarray, np.ndarray]:
    # One stride is one pixel sideways and two lengthways. Try a
    # wider search when two skaters push each other off course.
    span = 2 if wide else 1
    x, y, p = np.mgrid[
        -span : span + 1, -2 * span : 2 * span + 1 : 2, : len(_STAGE)
    ].reshape(3, -1)
    stage = _STAGE[pose]
    # Skating cycles through leg positions 1, 3, 4, 2. An empty
    # swing goes through 5, 6, 7 and back before extending the stick.
    if stage in (_IDLE, _FOLLOW):
        following = [_IDLE, 1, 2, _WINDUP, _FOLLOW]
    elif stage < _WINDUP:
        following = [_IDLE, stage, [3, 1, 4, 2][stage - 1], _WINDUP, _FOLLOW]
    else:
        swings = range(max(5, stage - 1), min(7, stage + 1) + 1)
        following = [_IDLE, *swings]
        if stage == _WINDUP:
            following.append(_FOLLOW)
    facing = _SIDE[p]
    glides = (stage == _IDLE) & (_STAGE[p] == _IDLE) & ((x != 0) | (y != 0))
    turns = (facing != _SIDE[pose]) & (x == 0)
    plausible = np.isin(_STAGE[p], following) & ~glides & (facing * x >= 0)
    prior = 30 * (p == pose) - 6 * turns - 10 * glides - 16 * ~plausible
    if button is not None:
        dx, dy = _SKATE[button]
        fits = ((x == 0) | (x == dx)) & ((y == 0) | (y == dy))
        if button != FIRE and button < UF and stage < _WINDUP:
            fits &= _STAGE[p] < _WINDUP
        fits &= (_STAGE[p] == _IDLE) | (facing == (dx or _SIDE[pose]))
        prior -= 20 * ~fits
        plausible &= fits
    keep = plausible | wide
    return np.column_stack((x, y, p))[keep], 0.35 * prior[keep]


# Use diminishing weights so that matching the exact shade of a faint
# shaft matters, even when the uniforms overlap beside it.
_ERROR = np.rint(7 * np.log1p(np.arange(512) / 2))


def _mismatch(delta: np.ndarray) -> np.ndarray:
    return _ERROR[abs(delta).astype(int)].sum((-2, -1))


class _Frame:
    def __init__(self, view: np.ndarray, players: np.ndarray, button: int):
        self._old = players
        self._button = button
        self.players = players.copy()
        arena, r, c = _ice()
        self._layers = np.zeros((5, *arena.shape), np.int16)
        self._layers[-1] = arena
        for i, (x, y, pose) in enumerate(players):
            self._layers[i, y - 20 : y + 10, x - 14 : x + 14] = _prints(i)[
                2, 2, pose
            ]
        self._before = self._layers.max(0) & 255
        self._now = self._before.copy()
        self.residual = r @ self._now.astype(np.float32) @ c - view

    def fit(
        self, i: int, blur: bool, *, refine: bool = False, commit: bool = True
    ) -> float:
        """Fit one skater. For a trial exposure, return its residual error."""
        x, y, k = self._old[i]
        row, v, r = _axis(y - 20, y + 10, 210)
        col, u, c = _axis(x - 14, x + 14, 160)
        delta = self.residual[v, u]
        if (
            commit
            and np.count_nonzero(abs(delta) > 1.1) <= 5
            and delta.min() >= -1.1
        ):
            # Everything left in this patch could be the puck.
            return 0.0
        film = self._now[row, col]
        layers = self._layers[:, row, col]
        others = np.delete(layers, i, 0).max(0)
        button = self._button if i < 2 else None

        def pick(
            wide: bool,
        ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            moves, prior = _moves(k, button, wide)
            dx, dy, pose = moves.T
            paint = _prints(i)[2 + dy // 2, 2 + dx, pose]
            shown = np.maximum(paint, others) & 255
            if blur:
                np.maximum(shown, self._before[row, col], out=shown)
            remaining = delta + r @ (shown - film).astype(np.float32) @ c
            error = _mismatch(remaining)
            off = (
                (x + dx < 43) | (x + dx > 117) | (y + dy < 46) | (y + dy > 180)
            )
            j = np.where(off, np.inf, error - prior).argmin()
            return float(error[j]), moves[j], paint[j], shown[j], remaining[j]

        best = pick(False)
        if refine and best[0] > 125:
            best = pick(True)
        error, (sx, sy, p), layer, photo, rest = best
        if commit and error < _mismatch(delta):
            self.players[i] = (x + sx, y + sy, p)
            layers[i] = layer
            film[:] = photo
            delta[:] = rest
        return error


def _marks(residual: np.ndarray) -> np.ndarray:
    # A complete puck removes about 161 gray levels in total.
    # A much bigger mark, or light edges nearby, suggests a
    # misread uniform.
    marks = []
    patch = residual[16:76, 16:68].copy()
    for _ in range(4):
        j, i = divmod(int(patch.argmax()), patch.shape[1])
        if patch[j, i] < 5:
            break
        y, x = j + 16, i + 16
        area = residual[y - 1 : y + 2, x - 1 : x + 2]
        shade = (area - 1).clip(0)
        size = float(shade.sum())
        cy = (shade[2].sum() - shade[0].sum()) / size
        cx = (shade[:, 2].sum() - shade[:, 0].sum()) / size
        strength = min(8.0, 3.0 + size / 26) - 0.04 * max(0.0, size - 165)
        strength -= 0.11 * max(0.0, -area.min() - 2)
        marks.append([
            (x + cx + 0.5) * 160 / 84,
            (y + cy + 0.5) * 210 / 84,
            strength,
        ])
        patch[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3] = 0
    return np.array(marks).reshape(-1, 3)


# The carried puck slides along the blade and back. Both ends
# are held for two decisions.
_SWAY = np.r_[-3:5, 4:-4:-1]


class _Puck:
    def __init__(self) -> None:
        self._last: np.ndarray | None = None
        self._pos = np.array([80.0, 115.0])
        self._speed: np.ndarray = np.zeros(2)
        self._owner: int | None = None
        self._phase = 0
        self._visible = False
        self._confidence = np.zeros((2, len(_SWAY)))

    def track(
        self, frame: _Frame, active: np.ndarray, blur: bool
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        marks = _marks(frame.residual)
        current = frame.players[active]
        # On blurred strides, the puck is drawn from the
        # previous position of the stick.
        x, y, pose = (
            self._last if blur and self._last is not None else current
        ).T
        self._last = current
        facing = _SIDE[pose]
        hand = x[:, None] + 0.5 + facing[:, None] * (9.5 + _SWAY)
        foot = y + [5, 4]
        n = len(_SWAY)
        grips = np.column_stack([hand.ravel(), foot.repeat(n)])
        phase = (self._phase + 1) % n
        owner = self._owner
        speed = self._speed
        prediction = self._pos + speed
        if owner is not None:
            prediction = grips[owner * n + phase].copy()
            if _STAGE[pose[owner]] >= _WINDUP:
                # Treat even the first backswing as a shot. On a
                # close shot the puck can be in the net before
                # the shooter finishes swinging.
                # The release angle depends on where in the
                # sweep it leaves the blade.
                dx = facing[owner] * (_SWAY[phase] - 0.5)
                speed = np.array([dx, 3.8 if owner == 0 else -3.8])
                prediction += speed
                owner = None
        px, py = prediction
        dest = np.array([reflect(px, 33, 127), reflect(py, 43, 187)])
        if not 33 <= px <= 127:
            speed = speed * [-1, 1]
        if not 43 <= py <= 187:
            speed = speed * [1, -1]
        options = np.vstack([grips, dest, marks[:, :2]])
        cost = np.minimum(5.0, 0.24 * abs(options - dest).max(1))
        if owner is not None:
            # Keep both possible phases when we can't tell
            # which way the puck is sliding.
            memory = np.roll(self._confidence[owner], 1)
            cost[owner * n : (owner + 1) * n] -= 2.6 + 0.65 * memory
        else:
            # If it vanished near a skater, consider a pickup
            # at the inside end of that skater's sweep.
            for team in (0, 1):
                reach = (dest[0] - x[team]) * facing[team]
                if (
                    -5 <= reach <= 12
                    and -17 <= dest[1] - y[team] - 3 - team <= 2
                ):
                    cost[n * team] -= 1.8
        coast = 2 * n
        cost[coast] -= 0.2
        seen = np.zeros(len(cost))
        if len(marks):
            miss = (abs(options[:, None] - marks[:, :2]) - 0.65).clip(0).max(2)
            seen = (marks[:, 2] - 1.8 * miss).clip(0).max(1)
        if self._visible and self._owner is None:
            # An observed jump from the ice onto a stick, too
            # fast to be free flight, tells us who has it.
            leap = abs(grips - self._pos).max(1) > 7
            skating = ((pose > 1) & (_STAGE[pose] < _WINDUP)).repeat(n)
            caught = np.flatnonzero(leap & skating & (seen[:coast] >= 7.9))
            cost[caught] = np.minimum(-0.3, cost[caught])
        score = seen - cost
        best = int(score.argmax())
        self._confidence = (
            (score[:coast] - score[best]).clip(-4.0).reshape(2, n)
        )
        self._visible = bool(seen[best] >= 7.9)
        delta = options[best] - self._pos
        self._pos = options[best]
        if best < coast:
            self._owner, self._phase = divmod(best, n)
            speed = delta
        else:
            if best > coast:
                if self._owner is None and abs(delta).max() <= 9:
                    speed = 0.3 * speed + 0.7 * delta
                elif abs(delta).max() > 20:
                    speed = np.zeros(2)
            self._owner = None
        # Shots gradually lose speed on the ice.
        self._speed = 0.97 * speed.clip([-4, -6], [4, 6])
        now = self._pos
        if blur and self._owner is not None:
            phase = (self._phase + 1) % n
            a, b, k = current[self._owner]
            now = np.array([
                a + 0.5 + _SIDE[k] * (9.5 + _SWAY[phase]),
                b + 5 - self._owner,
            ])
        blade = np.roll(self._confidence[0], int(blur))
        return now, blade, bool(seen[best] < 2.0)


# Three ways to skate to each release point and two sides to
# shoot from. Give their goalie time to come out of the net.
_WAIT, _GLIDE, _SHOOT = np.array(list(product(range(9), (0, -1, 1), (-1, 1)))).T
_T = np.arange(49)[:, None]
_CARRIED = np.minimum(_T, _WAIT)
_AWAY = _T > _WAIT
_SLIDE = (1 - 0.972 ** (_T - _WAIT).clip(0)) / (1 - 0.972)
_WHEN = np.arange(1, 28)[:, None]


def _attack(units: np.ndarray, ours: int, phase: int) -> int:
    x, y, pose = units[ours]
    foot = (x + _GLIDE * _CARRIED + _AWAY * _SHOOT).clip(45, 115)
    depth = (y + 2 * (_CARRIED + _AWAY)).clip(max=128 if ours == 0 else 176)
    dribble = np.where((_CARRIED > 0) & (_GLIDE != 0), _GLIDE, _SIDE[pose])
    face = np.where(_AWAY, _SHOOT, dribble)
    sway = _SWAY[(phase + _CARRIED + _AWAY) % 16]
    travel = np.minimum(_SLIDE, (185 - depth - 5) / 3.8)
    px = reflect(
        foot + 0.5 + face * (9.5 + sway + (sway - 0.5) * travel), 33, 127
    )
    py = depth + 5 + 3.8 * travel
    reaches = py >= 185 - 1e-4
    end = np.where(reaches[-1], reaches.argmax(0), len(py) - 1)

    # Predict who will chase each shot. He'll aim for where
    # the puck was. Banking off the boards can wrong-foot him.
    n = int(end.max()) + 1
    guard_x, guard_y, hand = np.zeros((3, n, 2, len(end)), int)
    guard_x[0], guard_y[0] = units[2:, :2].T[:, :, None]
    for i in range(1, n):
        saw = max(0, i - 2)
        dx, dy = px[saw] - guard_x[i - 1], py[saw] - guard_y[i - 1]
        dist = dx**2 + (dy - 2) ** 2
        back = dist[0] <= dist[1]
        live = np.array([back, ~back])
        hand[i] = live * np.where(dx >= 0, 1, -1)
        guard_x[i] = (guard_x[i - 1] + hand[i]).clip(45, 115)
        guard_y[i] = (guard_y[i - 1] + live * np.where(dy > 5, 2, -2)).clip(
            [[47], [93]], [[129], [175]]
        )

    dx, dy = px[:n, None] - guard_x, py[:n, None] - guard_y
    shirt = np.maximum(abs(dx) - 4, np.maximum(-dy - 16, dy - 2))
    shaft = abs(dx * hand - (dy + 12) * 0.5) - 1.5
    stick = np.maximum(shaft, np.maximum(dy - 5, -dy - 13))
    open_ice = np.minimum(shirt, np.where(hand, stick, 30.0)).min(1)

    # Allow more room for error farther into the prediction.
    t = _T[1:n]
    space = (open_ice[1:] - 0.075 * t).min(0, where=t <= end, initial=15.0)
    # How likely are we to get checked before we shoot?
    check = np.maximum(
        abs(foot[:n, None] - guard_x) - 7, abs(depth[:n, None] - guard_y) - 15
    ).min(1)
    room = np.minimum(check + 2, open_ice)
    carry = (room[1:] - 0.1 * t).min(0, where=t <= _WAIT, initial=15.0)

    # Send it between the posts. From deep in our half, a
    # clearance to the slot also sets us up for the rebound.
    wide = np.logaddexp(0.0, (abs(px[-1] - 80) - 13) / 5.0)
    blocked = np.logaddexp(0.0, (1 - space) / 3.0)
    stolen = np.logaddexp(0.0, (1 - carry) / 3.0)
    k = (wide + stolen + blocked + 0.018 * end).argmin()
    if _WAIT[k] == 0:
        return with_fire(direction(int(_SHOOT[k]), 1))
    return direction(int(_GLIDE[k]), 1)


def _chase(unit: np.ndarray, puck: np.ndarray, velocity: np.ndarray) -> int:
    x, y, pose = unit
    t = _WHEN
    where = reflect(puck[0] + t * velocity[0], 33, 127)
    travel = puck[1] + t * velocity[1]
    row = reflect(travel, 43, 187)
    # Which side should we meet it on? Include the stride it takes
    # to turn the stick toward the puck.
    dx = where - x - [-9, 10]
    dy = row - y - 5
    cost = (abs(dx) - t).clip(0) + (abs(dy) - 2 * t).clip(0) + 0.4 * t
    in_net = (travel < 47) & (abs(where - 80) < 16)
    cost += 40 * np.maximum.accumulate(in_net, axis=0)
    i, hand = np.unravel_index(cost.argmin(), cost.shape)
    turn = round(dx[i, hand])
    if i < 2:
        face = 2 * hand - 1
        turn = face if face != _SIDE[pose] or turn * face > 0 else 0
    return direction(turn, round(dy[i, 0]))


class IceHockey(Atari):
    """Intercept with either skater and time a wrist shot."""

    task = "IceHockey-v5"

    def _reset(self) -> None:
        self._opening: bytes | None = None
        self._blur: bool | None = None
        self._odds = 0.0

    def move(self, obs: np.ndarray, step: int) -> int:
        """Rush the faceoff, chase loose pucks and shoot down the rink."""
        view = obs[-1]
        rink = view[12:75].tobytes()
        if self._opening is None:
            self._opening = rink
        if rink == self._opening:
            # The score can change before the players go back to
            # their places. Wait for the formation itself.
            self._players = _FACEOFF
            self._active = np.array([1, 2])
            self._puck = _Puck()
            self._seen = np.array([80.0, 115.0])
            self._velocity = np.zeros(2)
            self._rush = step + 4
            self._next_probe = step
            self._button = DR
            return DR
        frame = _Frame(view, self._players, self._button)
        if self._blur is None:
            # Some openings always combine frames across a stride.
            # Read which exposure we get from the winger's first moves.
            i = self._active[0]
            self._odds += frame.fit(i, False, commit=False) - frame.fit(
                i, True, commit=False
            )
            if abs(self._odds) > 100:
                self._blur = self._odds > 0
        blur = self._blur if self._blur is not None else self._odds > 0
        for refine in (False, True):
            # Revisit unexplained marks once we see who covers whom.
            for i in range(4):
                frame.fit(i, blur, refine=refine)
        self._players = frame.players
        for team in (0, 1):
            first = 2 * team
            back, wing = self._players[first : first + 2, 2]
            if (back < 2) != (wing < 2):
                self._active[team] = first + int(back < 2)
        puck, blade, unclear = self._puck.track(frame, self._active, blur)
        # Estimate the flight across sightings, excluding the
        # jumps when the puck changes hands.
        dx, dy = puck - self._seen
        self._seen = puck
        if abs(dx) <= 4:
            self._velocity[0] = 0.8 * dx + 0.2 * self._velocity[0]
        if abs(dy) <= 9:
            self._velocity[1] = dy
        us = int(self._active[0])
        if step < self._rush:
            cmd = DR
        elif blade.max() < (-2.0 if unclear else 0.0):
            cmd = _chase(self._players[us], puck, self._velocity)
        else:
            cmd = _attack(self._players, us, int(blade.argmax()))
            # If we might have it, a swing doubles as a shot.
            # If there's no immediate shot we can wait for a better look.
            if unclear and cmd < UF and step > self._next_probe:
                self._next_probe = step + 7
                cmd = NOOP
        self._button = cmd
        return cmd
