# Copyright 2026 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Behavior checks shared by environment seeding tests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from contextlib import ExitStack, closing
from typing import Any

import numpy as np

from envpool.registration import make_gymnasium, registry

_NUM_ENVS = 2
_SEEDS = (11, 11, 43)
_Variation = tuple[bool | None, bool | None, bool | None]


def registered_task_ids(module: str = "", *, prefix: str = "") -> list[str]:
    """Find distinct tasks by binding module or public ID prefix."""
    tasks = []
    seen = set()
    for task_id, (owner, spec, config) in sorted(registry.specs.items()):
        if (module and owner != module) or not task_id.startswith(prefix):
            continue
        key = (owner, spec, json.dumps(config, sort_keys=True, default=str))
        if key not in seen:
            seen.add(key)
            tasks.append(task_id)
    return tasks


def _fingerprint(value: Any, slot: int | None = None) -> bytes:
    digest = hashlib.sha256()

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            for key in sorted(item):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
        else:
            array = np.asarray(item)
            if slot is not None and array.ndim:
                # EnvPool groups player observations by environment. Preserve
                # all players in each group, rather than comparing players.
                count = len(array) // _NUM_ENVS
                array = array[slot * count : (slot + 1) * count]
            digest.update(str((array.dtype.str, array.shape)).encode())
            if array.dtype.hasobject:
                digest.update(repr(array.tolist()).encode())
            else:
                digest.update(np.ascontiguousarray(array).tobytes())

    visit(value)
    return digest.digest()


def _state(obs: Any, info: dict[str, Any], info_keys: tuple[str, ...]) -> Any:
    # Do not include env_id, episode counters, engine_seed, or RNG state:
    # changing these does not establish that the simulated state changes.
    return {"obs": obs, **{key: info[key] for key in info_keys}}


def _pool(task_id: str, seed: int, kwargs: dict[str, Any]) -> Any:
    return closing(
        make_gymnasium(
            task_id, num_envs=_NUM_ENVS, num_threads=1, seed=seed, **kwargs
        )
    )


def check_seeded_resets(
    test: Any,
    task_id: str,
    *,
    info_keys: tuple[str, ...] = (),
    expected: _Variation = (True, True, True),
    field_expectations: dict[str, _Variation] | None = None,
    extra_state: Callable[[Any], Any] | None = None,
    min_resets: int = 8,
    **kwargs: Any,
) -> None:
    """Check seed, successive-reset and parallel variation for each field."""
    fields = {"": expected, **(field_expectations or {})}
    # Only shorten a positive check. A fixed component must stay fixed
    # throughout the full sequence, and rare draws get the full budget.
    budgets = (
        (min_resets, 8)
        if min_resets < 8 and all(all(wanted) for wanted in fields.values())
        else (8,)
    )
    for budget in budgets:
        reference: dict[str, list[bytes]] = {k: [] for k in fields}
        changes = {k: [0, 0, 0] for k in fields}
        minimum = 2 if budget < 8 else 1
        # Large models such as MyoSuite must release a pool before the next
        # one is constructed. Only keep compact fingerprints of the first.
        for index, seed in enumerate(_SEEDS):
            previous: dict[str, bytes] = {}
            with _pool(task_id, seed, kwargs) as pool:
                for reset in range(budget):
                    obs, info = pool.reset()
                    state = _state(obs, info, info_keys)
                    if extra_state is not None:
                        state["hidden_state"] = extra_state(pool)
                    if index == 1:
                        test.assertEqual(
                            reference[""][reset],
                            _fingerprint(state),
                            f"{task_id}: same seed differs at reset {reset}",
                        )
                        continue
                    for key, counts in changes.items():
                        value = state[key] if key else state
                        current = _fingerprint(value)
                        if index == 0:
                            reference[key].append(current)
                        else:
                            counts[0] += reference[key][reset] != current
                        counts[1] += reset > 0 and previous[key] != current
                        previous[key] = current
                        if counts[2] < minimum:
                            counts[2] += _fingerprint(value, 0) != _fingerprint(
                                value, 1
                            )
                    if index == 2 and all(
                        wanted is None or (wanted and hits >= minimum)
                        for k in fields
                        for wanted, hits in zip(
                            fields[k], changes[k], strict=True
                        )
                    ):
                        return
            del pool
    for key, requirements in fields.items():
        for label, count, wanted in zip(
            ("seed", "successive resets", "parallel slots"),
            changes[key],
            requirements,
            strict=True,
        ):
            if wanted is not None:
                test.assertEqual(
                    count > 0,
                    wanted,
                    f"{task_id}: {key or 'state'} variation across {label}",
                )


def check_action_replay(
    test: Any, task_id: str, actions: np.ndarray, info_keys: set[str]
) -> None:
    """Check a batched Box task at reset, zero control and supplied controls."""
    n = actions.shape[1]
    with (
        closing(make_gymnasium(task_id, num_envs=n, seed=42)) as left,
        closing(make_gymnasium(task_id, num_envs=n, seed=42)) as right,
    ):
        space = left.observation_space
        for step, action in enumerate((
            None,
            np.zeros_like(actions[0]),
            *actions,
        )):
            a = left.reset() if action is None else left.step(action)
            b = right.reset() if action is None else right.step(action)
            obs, *transition, info = a
            test.assertEqual(obs.shape, (n, *space.shape))
            test.assertEqual(obs.dtype, space.dtype)
            test.assertTrue(np.isfinite(obs).all())
            test.assertTrue(info_keys <= info.keys())
            for value in transition:
                test.assertEqual(value.shape, (n,))
                test.assertTrue(np.isfinite(value).all())
            test.assertEqual(
                _fingerprint(a), _fingerprint(b), f"{task_id} step {step}"
            )


def _sample_action(pool: Any, obs: Any, info: dict[str, Any], rng: Any) -> Any:
    space = pool.action_space
    mask = info.get("legal_action_mask")
    if mask is None and isinstance(obs, dict):
        mask = obs.get("action_mask")
    if mask is not None:
        mask = np.asarray(mask)[0]
    if (
        hasattr(space, "n")
        and mask is not None
        and mask.ndim == 1
        and mask.any()
    ):
        action = rng.choice(np.flatnonzero(mask))
    elif hasattr(space, "nvec") and mask is not None and mask.any():
        if tuple(space.nvec) == mask.shape:
            action = np.asarray(
                np.unravel_index(rng.choice(np.flatnonzero(mask)), mask.shape)
            )
        elif mask.ndim == 2 and mask.shape[0] == len(space.nvec):
            action = np.asarray([
                rng.choice(np.flatnonzero(row)) if row.any() else 0
                for row in mask
            ])
        else:
            action = space.sample()
    else:
        action = space.sample()
    count = len(info.get("players", {}).get("env_id", info["env_id"]))
    # Identical actions across seeds AND vector slots ensure any divergence
    # comes from environment randomness, not independently sampled actions.
    return np.repeat(np.asarray(action)[None], count, axis=0)


def check_seeded_rollouts(
    test: Any,
    task_id: str,
    *,
    info_keys: tuple[str, ...] = (),
    expect_different: bool = True,
    different: Callable[[Any, Any, int], bool] | None = None,
    extra_resets: int = 0,
    transform_sample: Callable[[Any, np.ndarray], np.ndarray] | None = None,
    **kwargs: Any,
) -> None:
    """Replay identical actions and check both seed and parallel variation."""
    seeded = parallel = False
    with ExitStack() as stack:
        pools = [
            stack.enter_context(_pool(task_id, seed, kwargs)) for seed in _SEEDS
        ]
        pools[0].action_space.seed(123)
        rng = np.random.default_rng(123)
        for episode in range(3):
            # Preserve a fresh-pool rollout before stressing repeated resets.
            for _ in range(1 + (extra_resets if episode == 1 else 0)):
                resets = [pool.reset() for pool in pools]
                obs, info = resets[0]
                other_obs, other_info = resets[1]
                test.assertEqual(
                    _fingerprint(_state(obs, info, info_keys)),
                    _fingerprint(_state(other_obs, other_info, info_keys)),
                    f"{task_id}: same seed differs at reset",
                )
            for step_index in range(64):
                action = _sample_action(pools[0], obs, info, rng)
                if transform_sample is not None:
                    action = transform_sample(pools[0].action_space, action)
                steps = [pool.step(action) for pool in pools]
                states = [
                    (_state(s[0], s[4], info_keys), s[1:4]) for s in steps
                ]
                first = _fingerprint(states[0])
                test.assertEqual(
                    first,
                    _fingerprint(states[1]),
                    f"{task_id}: same seed differs in episode {episode}, step {step_index}",
                )
                if len(pools) == 3:
                    # Small discrete choices can coincide for both slots of
                    # one seed. Either pool can demonstrate independence.
                    if not parallel:
                        parallel = any(
                            different(steps[i], steps[i], 1)
                            if different
                            else _fingerprint(states[i], 0)
                            != _fingerprint(states[i], 1)
                            for i in (0, 2)
                        )
                    if not seeded:
                        seeded = (
                            different(steps[0], steps[2], 0)
                            if different
                            else first != _fingerprint(states[2])
                        )
                    if expect_different and seeded and parallel:
                        pools.pop()
                obs, info = steps[0][0], steps[0][4]
        test.assertEqual(
            seeded,
            expect_different,
            f"{task_id}: seed sensitivity during rollout",
        )
        test.assertEqual(
            parallel,
            expect_different,
            f"{task_id}: parallel slot sensitivity during rollout",
        )
