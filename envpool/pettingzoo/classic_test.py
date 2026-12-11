# Copyright 2026 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PettingZoo board games and simultaneous rock-paper-scissors."""

from collections import deque
from contextlib import closing
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
from absl.testing import absltest, parameterized

from envpool.pettingzoo.oracle import (
    check_frame,
    check_parallel_step,
    check_step,
    pair,
)
from envpool.registration import make_gymnasium


def check_turn(obs: np.ndarray, info: dict[str, Any], oracle: Any) -> None:
    """Check every player's perspective and mask, including the last turn."""
    agents = oracle.possible_agents
    expected = [oracle.observe(a) for a in agents]
    np.testing.assert_array_equal(
        obs, np.stack([o["observation"] for o in expected]), strict=True
    )
    np.testing.assert_array_equal(
        info["players"]["action_mask"],
        np.stack([o["action_mask"] for o in expected]),
    )
    np.testing.assert_array_equal(
        info["current_player"], [agents.index(oracle.agent_selection)]
    )


def check_turn_step(result: tuple, oracle: Any, move: int) -> None:
    """Advance a single legal or illegal AEC move, not an entire round."""
    oracle.step(move)
    check_step(
        result, oracle, oracle.rewards, oracle.terminations, oracle.truncations
    )
    check_turn(result[0], result[-1], oracle)


class _ClassicTest(parameterized.TestCase):
    def test_boards(self) -> None:
        for task in ("chess-v6", "go-v6", "connect_four-v3", "tictactoe-v3"):
            with (
                self.subTest(task=task),
                pair("classic/" + task) as (native, oracle),
            ):
                rng = np.random.default_rng(6)
                obs, info = native.reset()
                oracle.reset()
                check_turn(obs, info, oracle)
                check_frame(native, oracle)
                for i in range(800):
                    mask = info["players"]["action_mask"]
                    choices = np.flatnonzero(mask[info["current_player"][0]])
                    # Pass twice after a long game including captures.
                    move = (
                        choices[-1]
                        if task.startswith("go") and i >= 450
                        else rng.choice(choices)
                    )
                    result = native.step(np.array([move], np.int32))
                    check_turn_step(result, oracle, int(move))
                    _, _, term, trunc, info = result
                    if i == 2 or term[0]:
                        check_frame(native, oracle)
                    if term[0]:
                        break
                self.assertTrue(term[0])
                self.assertFalse(trunc[0])

    @parameterized.parameters((5, [-1, 1]), (6, [0, 0]))
    def test_go_draw(self, version: int, scores: list[int]) -> None:
        with closing(
            make_gymnasium(f"classic/go-v{version}", board_size=9, komi=0)
        ) as pool:
            pool.reset()
            for _ in range(2):
                _, reward, term, trunc, _ = pool.step(np.array([81], np.int32))
            self.assertTrue(term[0])
            self.assertFalse(trunc[0])
            np.testing.assert_array_equal(reward, scores)

    @parameterized.parameters(
        ("classic/tictactoe-v3", (1, 1)),
        ("classic/chess-v6", (2421, 0)),  # e2-e4, then an illegal black move.
    )
    def test_illegal(self, task: str, moves: tuple[int, int]) -> None:
        with pair(task) as (native, oracle):
            native.reset()
            oracle.reset()
            for move in moves:
                result = native.step(np.array([move], np.int32))
                check_turn_step(result, oracle, move)
            self.assertTrue(result[2][0])
            check_frame(native, oracle)

    def test_rps(self) -> None:
        for n in (3, 5, 7):
            with pair("classic/rps-v2", num_actions=n, max_cycles=n * n) as (
                native,
                oracle,
            ):
                obs, _ = native.reset()
                expected, _ = oracle.reset()
                check_frame(native, oracle)
                np.testing.assert_array_equal(obs, list(expected.values()))
                for actions in np.ndindex(n, n):
                    result = native.step(np.asarray(actions, np.int32))
                    expected = check_parallel_step(result, oracle, actions)
                    np.testing.assert_array_equal(
                        result[0], list(expected.values())
                    )
                    if actions == (0, 1):
                        check_frame(native, oracle)

    def test_poker(self) -> None:
        from rlcard.games.limitholdem import Dealer

        awards: deque[int] = deque()

        def odd_chip(eligible: list[int]) -> int:
            winner = awards.popleft()
            self.assertIn(winner, eligible)
            return winner

        for name, count in (
            ("leduc_holdem-v4", 2),
            ("texas_holdem-v4", 2),
            ("texas_holdem_no_limit-v6", 2),
            ("texas_holdem-v4", 3),
            ("texas_holdem_no_limit-v6", 4),
            ("texas_holdem_no_limit-v6", 5),
        ):
            task = "classic/" + name
            kwargs = {"num_players": count} if "texas" in name else {}
            with (
                self.subTest(task=task, n=count),
                pair(task, **kwargs) as (native, oracle),
            ):
                rng = np.random.default_rng(12)
                game = oracle.unwrapped.env.game
                no_limit = "no_limit" in task
                split: set[bool] = set()
                for hand in range(1024 if count == 5 else 16):
                    obs, info = native.reset()
                    cards = info["snapshot"][0].astype(int)
                    self.assertLen(set(cards), len(cards))
                    self.assertTrue(
                        np.all(
                            (0 <= cards)
                            & (cards < (6 if "leduc" in task else 52))
                        )
                    )
                    small = (int(info["current_player"][0]) - 2) % count

                    # Only fix the deal and the blind position. RLCard deals
                    # from the end, and keeps the no-limit dealer across hands.
                    def shuffle(dealer: Any, order: np.ndarray = cards) -> None:
                        dealer.deck = [dealer.deck[i] for i in order[::-1]]

                    if no_limit:
                        game.dealer_id = (small - 1) % count
                    random = Mock(wraps=game.np_random)
                    random.randint.return_value = small
                    random.choice.side_effect = odd_chip
                    with (
                        patch.object(Dealer, "shuffle", shuffle),
                        patch.object(game, "np_random", random),
                    ):
                        oracle.reset()
                    check_turn(obs, info, oracle)
                    if hand == 0:
                        check_frame(native, oracle)
                    for i in range(150):
                        mask = info["players"]["action_mask"][
                            info["current_player"][0]
                        ].copy()
                        if hand % 3 != 2:
                            mask[0 if no_limit else 2] = 0  # Reach showdown.
                        moves = np.flatnonzero(mask)
                        if count == 5:
                            # Contributions 3, 100, 100, 1, 2 give two odd
                            # chips when the two all-in players tie.
                            move = (3, 4, 1, 0, 0, 0)[i]
                        else:
                            move = int(
                                moves[0] if hand == 0 else rng.choice(moves)
                            )
                        result = native.step(np.array([move], np.int32))
                        _, _, term, trunc, info = result
                        if term[0]:
                            # Replay only the draw for each pot. RLCard
                            # determines eligibility and computes all payoffs.
                            awards.extend(
                                int(x) for x in info["snapshot"][0] if x >= 0
                            )
                            if len(awards) == 2:
                                split.add(awards[0] != awards[1])
                        check_turn_step(result, oracle, move)
                        self.assertEmpty(awards)
                        if hand == 0 and (i == 1 or term[0]):
                            check_frame(native, oracle)
                        if term[0] or trunc[0]:
                            break
                    self.assertTrue(term[0])
                    if count == 5 and len(split) == 2:
                        break
                if count == 5:
                    self.assertEqual(split, {False, True})

    @parameterized.parameters(
        {},
        dict(
            players=3,
            colors=3,
            ranks=4,
            hand_size=3,
            observation_type="minimal",
        ),
        dict(players=4, hand_size=4, observation_type="seer"),
    )
    def test_hanabi(self, **kwargs: Any) -> None:
        with pair("classic/hanabi-v5", **kwargs) as (native, oracle):
            env = oracle.unwrapped.hanabi_env
            rng = np.random.default_rng(12)

            def deal() -> None:
                # Feed only chance events into OpenSpiel. The hands,
                # hints, score, masks and observations evolve independently.
                state = env.game_state
                for action in info["snapshot"][0]:
                    if action < 0:
                        break
                    self.assertTrue(state.is_chance_node())
                    self.assertIn(int(action), dict(state.chance_outcomes()))
                    env.game_length += 1
                    state.apply_action(int(action))
                self.assertFalse(state.is_chance_node())

            with patch.object(env, "_execute_chance_node", deal):
                obs, info = native.reset()
                oracle.reset()
                check_turn(obs, info, oracle)
                check_frame(native, oracle)
                for i in range(150):
                    choices = np.flatnonzero(
                        info["players"]["action_mask"][
                            info["current_player"][0]
                        ]
                    )
                    move = int(rng.choice(choices))
                    result = native.step(np.array([move], np.int32))
                    _, _, term, trunc, info = result
                    check_turn_step(result, oracle, move)
                    if i == 2 or term[0]:
                        check_frame(native, oracle)
                    if term[0] or trunc[0]:
                        break
                self.assertTrue(term[0])

                # Player 1 cannot discard while all information tokens remain.
                # The wrapper selects player 0 but reuses player 1's mask.
                _, info = native.reset()
                oracle.reset()
                for move in (native.config["hand_size"], 0):
                    result = native.step(np.array([move], np.int32))
                    info = result[-1]
                    check_turn_step(result, oracle, move)
                self.assertTrue(result[2][0])
                check_frame(native, oracle)


if __name__ == "__main__":
    absltest.main()
