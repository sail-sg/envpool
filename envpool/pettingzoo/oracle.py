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
"""Live PettingZoo 1.28 oracles for alignment tests and documentation."""

from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pettingzoo

import envpool.pettingzoo.registration  # noqa: F401
from envpool.registration import make_gymnasium


@contextmanager
def pair(task: str, seed: int = 13, **kwargs: Any) -> Iterator[tuple[Any, Any]]:
    """Create an EnvPool match and the corresponding official environment."""
    with closing(
        make_gymnasium(task, render_mode="rgb_array", seed=seed, **kwargs)
    ) as native:
        api = "parallel" if task in pettingzoo.parallel_registry else "aec"
        if task.startswith("atari/"):
            kwargs["auto_rom_install_path"] = str(
                Path(native.config["rom_path"]).parent
            )
        with closing(
            pettingzoo.make(api, task, render_mode="rgb_array", **kwargs)
        ) as oracle:
            agent = oracle.possible_agents[0]
            assert native.config["max_num_players"] == len(
                oracle.possible_agents
            )
            assert native.action_space == oracle.action_space(agent)
            expected = oracle.observation_space(agent)
            if api == "aec":
                expected = expected["observation"]
            if task.startswith(("classic/go-", "classic/chess-")):
                # EnvPool represents boolean planes by MultiBinary. Returned
                # arrays are still bool and are checked with strict dtypes.
                assert native.observation_space.shape == expected.shape
            elif kwargs.get("obs_method") != "vector-sequence":
                assert native.observation_space == expected
            yield native, oracle


def check_frame(native: Any, oracle: Any) -> None:
    """Compare the actual frame, including dimensions and RGB channel order."""
    actual, expected = native.render()[0], oracle.render()
    assert (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype == np.uint8
    )
    if native.config["task"].startswith("atari/"):
        np.testing.assert_array_equal(actual, expected)
        return
    # Nearest-neighbor sprite boundaries, alpha blending and font rasterization
    # can differ between pygame and the RGB canvas. Hanabi uses a system
    # font and rounded panels (~1.1% of pixels differ substantially).
    error = np.abs(actual.astype(np.int16) - expected)
    assert error.mean() < 2.5, error.mean()
    assert np.mean(error.max(axis=2) > 50) < 0.018, np.mean(
        error.max(axis=2) > 50
    )


def check_step(
    native_step: tuple,
    oracle: Any,
    rewards: dict,
    terminated: dict,
    truncated: dict,
    *,
    atol: float = 1e-6,
) -> None:
    """Check all slots, including players removed on a previous turn."""
    _, reward, term, trunc, info = native_step
    players = info["players"]
    agents = oracle.possible_agents
    np.testing.assert_array_equal(players["id"], np.arange(len(agents)))
    np.testing.assert_array_equal(players["env_id"], 0)
    np.testing.assert_allclose(
        reward, [rewards.get(a, 0) for a in agents], rtol=1e-6, atol=atol
    )
    for values, name, flag in (
        (terminated, "terminated", term),
        (truncated, "truncated", trunc),
    ):
        expected = [values.get(a, name == "terminated") for a in agents]
        np.testing.assert_array_equal(players[name], expected)
        np.testing.assert_array_equal(flag, [all(values.values())])


def check_parallel_step(
    result: tuple, oracle: Any, actions: Iterable[Any], *, atol: float = 1e-6
) -> dict:
    """Bind actions to fixed slots before filtering out eliminated players."""
    controls = {
        a: move
        for a, move in zip(oracle.possible_agents, actions, strict=True)
        if a in oracle.agents
    }
    obs, rewards, term, trunc, _ = oracle.step(controls)
    check_step(result, oracle, rewards, term, trunc, atol=atol)
    return obs
