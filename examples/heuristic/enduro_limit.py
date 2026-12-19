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

"""How much can *any* policy score in half an hour of Enduro?

Run ``python examples/heuristic/enduro_limit.py``. Requires only NumPy.
We relax the rules to favor the driver. Even one who sees the future and
can steer through other cars cannot beat this bound.

Sail through the first eight days

ALE returns the change in completed quotas plus cars passed. Each day
lasts 52 * 256 frames. Finish eight quotas for 200 + 7 * 300 points.
Failing an earlier day ends the game. With n startup frames, day nine
has 108000 + n - 8 * 52 * 256 + 1 frames. Its first frame already scores.

Pack the road as densely as the game allows

In a block of eight forward shifts of the seven car slots, count at
most four points. Up to four cars could already be on screen. A new car
entering at the front can only score in that block if it enters on the
first shift. It takes seven more to reach the rear, and the game won't
add it if four cars were present going into that shift.

Could we farm points by slowing down and overtaking the same car twice?
Take play since the last full quota of 300 remaining. From then until
zero remaining, each car entering from the rear already costs a point.
It contributes at most zero net when passed. Reverse shifts can only
delay the front entrants. An incomplete block counts at most four, and
at most one per forward shift. We bound play up to the deadline or the
300th point. The bound falls short of 300, so day ten is out of reach.

Maximize the number of forward shifts, even if the road is empty

On day nine, scenery moves by v subpixels per frame. Traffic moves by
v - 48, except that it stays still when the scenery scrolls. Both shift
every 256 subpixels. Speed v tops out at 120. To reach v in [49, 90], let
the driver ignore the brake or drop any amount of speed for free.
To reach v above 90, exact braking (-1) applies. Even a shoulder skid drops v to 90
or below and we can't accelerate during the skid. Acceleration above
traffic speed is at most +1, on frames divisible by eight.

Below, `best` counts forward shifts in units of 256, plus credit toward
the next one. For the same speed, road phase and brake, keep the most
credit. These determine future progress on our empty road. At or below
traffic speed we even let the driver move right up to the next shift and
pick any road phase and brake, retaining *all* previous forward shifts.

Give the driver 255 units of credit and any state to begin with, at any
frame. This also allows starting late, e.g. if the last pass of day
eight caused a pause.

Rules read from the ALE 0.12.1 Enduro ROM (MD5
94b92a882f6dbaa6993a46e2dcc58402). See F2A1 for skids, F335 for the
day clock, F484 for the pedals, F584 for movement and F5C7 for passing
and inserting cars. `best` uses no code or data from the player.
"""

import numpy as np


def ceilings(hold: int) -> dict[int, int]:
    """Return an upper bound per opening with one press every hold frames."""
    v = np.arange(49, 121)[:, None]
    # To arrive at road phase d at speed v, come from (d - v) % 256.
    before = np.arange(256) - v
    phase = before % 256
    progress = (v - 48) * (before >= 0)
    fast = 91 - 49
    caps = {}
    for offset in range(hold):
        # Axes are brake (released, pressed), speed and road phase.
        best = np.full((2, len(v), 256), 255)
        slow = shifts = 0
        for frame in range(1, 1536):
            best = np.maximum(best, 255)
            if (frame - 1) % hold == offset:
                best[:] = np.maximum(best[0], best[1])

            # Incoming maxima over speeds >= v. Include v - 1 on an
            # acceleration tick. Above 90, respect the held pedal.
            entering = np.maximum.accumulate(best[:, ::-1], 1)[:, ::-1]
            entering[0, fast:] = best[0, fast:]
            entering[1, fast:-1] = best[1, fast + 1 :]
            entering[1, -1] = -1  # Cannot brake to 120.
            if frame % 8 == 0:
                entering[:, 1:fast] = entering[:, : fast - 1].copy()
                entering[:, 0] = np.maximum(entering[:, 0], slow + 255)
                entering[0, fast:] = np.maximum(
                    entering[0, fast:], best[0, fast - 1 : -1]
                )

            slow = max(slow, int(best.max()) // 256 * 256)
            best = entering[:, v - 49, phase] + progress
            shifts = max(shifts, int(best.max()) // 256)
            # The last action runs right up to the deadline.
            n = frame - 1505
            if frame % hold == offset and n >= int(hold > 1):
                caps[n] = 2300 + 4 * (shifts // 8) + min(4, shifts % 8)
    return caps


if __name__ == "__main__":
    default, rgb = ceilings(4), ceilings(1)
    print("startup frames    default     RGB")
    for start, score in sorted(rgb.items()):
        print(f"{start:>14} {default.get(start, '-'):>10} {score:>7}")
