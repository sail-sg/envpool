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

"""Count the exposed cards, price each reachable move, and turn the paddle."""

from abc import abstractmethod
from functools import lru_cache
from math import expm1
from typing import ClassVar, NamedTuple

import numpy as np

from envpool.atari._card_table import Ante, Play, Turn, display, table
from envpool.atari._controller import DOWN, FIRE, LEFT, NOOP, RIGHT, UP, Atari

_RANK = "A23456789T"
_PACK = np.array([4] * 9 + [16])
_BANK = 1000

# A hand is indexed by its hard total (22 for bust), plus 23 if it
# has an ace. Tabulate what drawing each of the ten ranks would do.
_ACE = 23
_HAS_ACE, _HARD = np.divmod(np.arange(2 * _ACE), _ACE)
_SOFT = (_HAS_ACE == 1) & (_HARD < 12)
_TOTAL = _HARD + 10 * _SOFT
_DRAW = np.arange(1, 11)
_AFTER = np.minimum(22, _HARD[:, None] + _DRAW) + _ACE * np.maximum(
    _HAS_ACE[:, None], _DRAW == 1
)
_PAIR = _AFTER[_AFTER[0]]


class _Odds(NamedTuple):
    """Expected profit per chip wagered, after a negative blackjack check."""

    stay: float
    hit: float
    double: float
    split: tuple[float, float, float] | None
    dealer_blackjack: float


@lru_cache(2048)
def _count(casino: bool, up: str, hand: str, other: str) -> _Odds:
    """Update the count at each decision. Hold it fixed for hypothetical draws."""
    left = _PACK.copy()
    for card in up + hand + other:
        left[_RANK.index(card)] -= 1
    hole = left.astype(float)
    if up in "AT":
        hole[9 if up == "A" else 0] = 0
    has_natural = 1 - hole.sum() / left.sum()
    hole /= hole.sum()
    # Exactly one card is out of play, even when we can't see it.
    draw = (left - hole) / (left.sum() - 1)

    limit = 10 if casino else 6
    dealer_hits = (_TOTAL < 17) | (casino & (_TOTAL == 17) & _SOFT)
    dealer = np.bincount(_PAIR[_RANK.index(up)], hole, minlength=_TOTAL.size)
    destinations = _AFTER[dealer_hits].ravel()
    for _ in range(limit - 2):
        mass = dealer[dealer_hits, None] * draw
        dealer[dealer_hits] = 0
        dealer += np.bincount(destinations, mass.ravel(), minlength=dealer.size)
    final = np.bincount(_TOTAL, dealer)
    win = np.roll(final, 1).cumsum()[_TOTAL]  # Include a dealer bust.
    stay = 2 * win - 1
    if casino:
        stay += final[_TOTAL]  # Ties push here. In Blackjack they lose.
    stay[_TOTAL == 22] = -1

    # Drawing our last allowed card without busting wins automatically.
    hit = np.where(_TOTAL == 22, -1.0, 1.0)
    for _ in range(limit - len(hand)):
        hit = np.maximum(hit, stay)[_AFTER] @ draw
    double = 2 * (stay[_AFTER] @ draw)

    split = None
    if casino and not other and len(hand) == 2 and hand[0] == hand[1]:
        # After splitting, we see both new cards before playing either
        # hand. With exactly three bets covered, we can choose which
        # menu the second hand gets by doubling on the first.
        rows = _PAIR[_RANK.index(hand[0])]
        can_stay = np.maximum(hit, stay)[rows]
        can_double = np.maximum(hit, double)[rows]
        combined = np.maximum(
            double[rows, None] + can_stay, hit[rows, None] + can_double
        )
        split = (
            float(2 * draw @ can_stay),
            float(draw @ combined @ draw),
            float(2 * draw @ can_double),
        )

    total = sum(_RANK.index(c) + 1 for c in hand)
    i = min(22, total) + _ACE * ("A" in hand)
    return _Odds(stay[i], hit[i], double[i], split, has_natural)


# Left-to-right stops on the paddle. Some are missing on a given turn.
_DIAL = ("STAY", "DBLE", "SPLIT", "HIT", "PASS", "INSR")


class _Player(Atari):
    actions = (NOOP, FIRE, UP, DOWN)
    casino: ClassVar[bool]
    low: ClassVar[int]
    high: ClassVar[int]

    def _reset(self) -> None:
        self._read = table(self.casino)
        self._seen: Turn = None
        self._wallet = -1
        self._set = self._release = False
        self._turned = self._sent = -1000
        self._travel = 0
        self._hand: Play | None = None
        self._choice: str | None = None

    def wager(self, chips: int) -> int:
        """How many chips would we put down before seeing any cards."""
        raise NotImplementedError

    def _bet(self, seat: Ante, rest: int) -> int | tuple[int, float]:
        chips, bid = seat
        if chips != self._wallet:
            self._wallet, self._travel = chips, 0
            self._set = False
        goal = self.wager(chips)
        # The previous stake can linger beside the ? during payout.
        # Park the dial at a known stop during this time. A full turn
        # takes at most 40 game frames.
        big = goal == min(chips, self.high)
        stop = min(chips, self.high if big else self.low)
        turn = LEFT if big else RIGHT
        if self._travel < 40:
            self._travel += self.skip
            return turn
        if rest < 2:
            return NOOP
        if not self._set and bid != stop:
            return turn
        self._set = True
        if bid == goal:
            # A pooled black 7 can hide the change to an 8. Give an
            # intermediate price one more step to settle before buying.
            return FIRE if bid == stop or rest >= 3 else NOOP
        turn = LEFT if bid < goal else RIGHT
        if abs(goal - bid) > 3 * self.low:
            return turn
        # Both strokes must clear the stick's dead zone (0.5). Four
        # units one way and three back let us advance by less than one
        # notch. Use the shorter stroke toward the nearer end stop.
        toward_end = (turn == LEFT) == (goal > self.high / 2)
        return turn, 9 / 16 if toward_end else 12 / 16

    def _price(self, seat: Play) -> _Odds:
        return _count(
            self.casino, seat.up, "".join(sorted(seat.cards)), seat.other
        )

    @abstractmethod
    def _choose(self, seat: Play, word: str) -> str | None:
        """Name our play, or ask to see what's on the left of the dial."""

    def _play(self, seat: Play, word: str, step: int, steady: bool) -> int:
        if not steady:
            return NOOP
        # The stake and wallet may change during the insurance payout.
        if self._hand is None or self._hand[2:] != seat[2:]:
            self._hand, self._choice, self._sent = seat, None, -1000
        # Let the dealer act before we press again.
        if step - self._sent < 60:
            return NOOP
        if self.continuous:
            if self._choice is None:
                self._choice = self._choose(seat, word)
            if self._choice is None:
                return LEFT
            if self._choice != word:
                return (
                    RIGHT
                    if _DIAL.index(word) < _DIAL.index(self._choice)
                    else LEFT
                )
        self._sent = step
        return FIRE

    def move(self, obs: np.ndarray, step: int) -> int | tuple[int, float]:
        """Let the dial settle so pooled images show the wager we actually chose."""
        seen = self._read(obs[-1])
        rest = step - self._turned if seen == self._seen else 0
        self._seen = seen
        if self._release or seen is None:
            self._release = False
            return NOOP
        seat, word = seen
        if isinstance(seat, Ante):
            self._hand = None
            if self.continuous:
                action = self._bet(seat, rest)
            else:
                action = FIRE if rest >= 2 else NOOP
        else:
            self._wallet = -1
            action = self._play(seat, word, step, rest >= 2)
        if action == FIRE:
            self._release = True
        elif action != NOOP:
            self._turned = step
        return action


class Blackjack(_Player):
    """Try to keep our winnings. Take the automatic sixth-card win when we can."""

    task = "Blackjack-v5"
    casino = False
    low, high = 1, 25

    def _reset(self) -> None:
        super()._reset()
        self._peak = 200

    def _bet(self, seat: Ante, rest: int) -> int | tuple[int, float]:
        action = super()._bet(seat, rest)
        if action == FIRE:
            # Keep the balance we confirmed. The digits can overlap
            # while a payout is in progress.
            self._peak = max(self._peak, seat.chips)
        return action

    def wager(self, chips: int) -> int:
        """Protect our winnings as we go for 600."""
        if chips >= 600:
            # Play with the profits beyond that, up to what we can collect.
            spare = (chips - 600) // 2
            return max(1, min(self.high, spare, _BANK - chips))
        peak = max(chips, self._peak)
        if peak < 400:
            reserve = 50 + (peak - 200) / 2
        else:
            hundreds = peak - peak % 100
            reserve = hundreds * 7 / 8
        stake = int((chips - reserve) * 5 / 8)
        return min(chips, max(2, min(self.high, stake, 4 * (600 - chips))))

    def _value(self, chips: int) -> float:
        return min(chips, _BANK)

    def _choose(self, seat: Play, word: str) -> str:
        odds = self._price(seat)
        if len(seat.cards) == 2 and seat.chips >= 2 * seat.stake:

            def take(bet: int, win: float) -> float:
                return win * self._value(seat.chips + bet) + (
                    1 - win
                ) * self._value(seat.chips - bet)

            single = 0.5 + max(odds.hit, odds.stay) / 2
            double = 0.5 + odds.double / 4
            if take(2 * seat.stake, double) > take(seat.stake, single):
                return "DBLE"
        return "HIT" if odds.hit >= odds.stay else "STAY"

    def _outcome(self, obs: np.ndarray, reward: float, terminated: bool) -> str:
        # Only a win lights the thousands digit. Pooling 999 and
        # 1,000 can make the other three digits read 888.
        if terminated and display(False)(obs[-1]).startswith("1"):
            return "broke_bank"
        return super()._outcome(obs, reward, terminated)


class BreakTheBank(Blackjack):
    """Play to turn 200 chips into 1,000, even at the risk of going broke."""

    def _value(self, chips: int) -> float:
        # With fresh shuffled decks, the chance of ever reaching
        # the bank is approximately proportional to this value.
        return expm1(min(chips, _BANK) / 200)

    def wager(self, chips: int) -> int:
        """Bet the limit or enough to get there on this hand."""
        return min(chips, self.high, _BANK - chips)


class Casino(_Player):
    """Split, double and insure only when we expect to gain chips by doing so."""

    task = "Casino-v5"
    casino = True
    low, high = 20, 180

    def wager(self, chips: int) -> int:
        """Raise the bet when we can stand on two cards."""
        if chips < 2 * self.high:
            return min(chips, self.high)
        if 2.5 * self.high < chips < 3 * self.high:
            # If we split, both hands can stand. If we lose a bet,
            # we can afford to put STAY on the dial next time.
            return self.high
        return self.low

    def _choose(self, seat: Play, word: str) -> str | None:
        """If we need to see what the dial offers on the left, return None."""
        chips, stake, cards, up, other, _, insurance = seat
        odds = self._price(seat)

        def quote(available: int, can_double: bool) -> dict[str, float]:
            values = {"HIT": odds.hit}
            if not can_double:
                values["STAY"] = odds.stay
            else:
                values["DBLE"] = odds.double
                if odds.split is not None:
                    values["SPLIT"] = odds.split[min(4, available // stake) - 2]
                if seat.seat and available // stake == 3:
                    top = _count(True, up, "".join(sorted(other)), cards)
                    values["DBLE"] += max(top.hit, top.stay) - max(
                        top.hit, top.double
                    )
            return values

        if insurance:

            def price(wallet: int) -> float:
                return max(quote(wallet, wallet >= 2 * stake).values())

            # Buying insurance may leave too few chips to double. That puts
            # STAY back on the dial. Price that option as well as the side bet.
            p = odds.dealer_blackjack
            option = (
                0.0  # A natural settles without a decision.
                if cards in ("AT", "TA")
                else price(chips - stake // 2) - price(chips)
            )
            return "INSR" if (1 - p) * option + p - (1 - p) / 2 > 0 else "PASS"

        def favorite(can_double: bool) -> str:
            values = quote(chips, can_double)
            return max(values, key=values.__getitem__)

        if len(cards) > 2:
            return favorite(False)
        if word != "HIT":
            return favorite(word != "STAY")
        return "HIT" if favorite(False) == favorite(True) == "HIT" else None
