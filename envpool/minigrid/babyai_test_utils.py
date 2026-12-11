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
"""Shared helpers for BabyAI alignment and render tests."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from minigrid.core.constants import COLOR_NAMES
from minigrid.envs.babyai.core.verifier import (
    AfterInstr,
    AndInstr,
    BeforeInstr,
    GoToInstr,
    Instr,
    ObjDesc,
    OpenInstr,
    PickupInstr,
    PutNextInstr,
)

from envpool.minigrid.minigrid_test_utils import restore_scene

_OBJ_TYPES = frozenset(("ball", "box", "door", "key"))
_COLOR_NAMES = frozenset(COLOR_NAMES)
_LOC_SUFFIXES = (
    (" in front of you", "front"),
    (" behind you", "behind"),
    (" on your left", "left"),
    (" on your right", "right"),
)
_ALL_STRICT_TASK_IDS = frozenset((
    "BabyAI-OpenDoorDebug-v0",
    "BabyAI-OpenDoorsOrderN2Debug-v1",
    "BabyAI-OpenDoorsOrderN4Debug-v1",
    "BabyAI-PickupDistDebug-v0",
))
_FIRST_OPEN_STRICT_TASK_IDS = frozenset(("BabyAI-OpenRedBlueDoorsDebug-v0",))


def babyai_task_ids() -> list[str]:
    """Run the shared harness on every ID in the upstream registry."""
    return sorted(name for name in gym.registry if name.startswith("BabyAI-"))


def patch_verifier_state(
    env: Any,
    task_id: str,
    debug_state: Any,
    elapsed_step: int,
) -> None:
    """Patch an upstream BabyAI env into the provided verifier state."""
    restore_scene(env, debug_state, elapsed_step)
    env.max_steps = int(debug_state.max_steps)
    if env.carrying is not None:
        env.carrying.init_pos = (-1, -1)
        env.carrying.cur_pos = (-1, -1)
    env.instrs = _parse_instr(task_id, env.mission)
    env.instrs.reset_verifier(env)
    if env.carrying is not None:
        # The official reset binds the object before removing it from the grid.
        instr = env.instrs
        assert isinstance(instr, PutNextInstr)
        assert (env.carrying.type, env.carrying.color) == (
            instr.desc_move.type,
            instr.desc_move.color,
        )
        instr.desc_move.obj_set.append(env.carrying)
        instr.preCarrying = env.carrying


def _parse_instr(task_id: str, mission: str) -> Instr:
    instr = _parse_instr_text(mission.strip())
    _apply_task_strictness(task_id, instr)
    return instr


def _parse_instr_text(text: str) -> Instr:
    if ", then " in text:
        instr_a, instr_b = text.split(", then ", 1)
        return BeforeInstr(
            _parse_instr_text(instr_a),
            _parse_instr_text(instr_b),
        )
    if " after you " in text:
        instr_a, instr_b = text.split(" after you ", 1)
        return AfterInstr(
            _parse_instr_text(instr_a),
            _parse_instr_text(instr_b),
        )
    if " and " in text:
        instr_a, instr_b = text.split(" and ", 1)
        return AndInstr(
            _parse_instr_text(instr_a),
            _parse_instr_text(instr_b),
        )
    if text.startswith("go to "):
        return GoToInstr(_parse_obj_desc(text[len("go to ") :]))
    if text.startswith("open "):
        return OpenInstr(_parse_obj_desc(text[len("open ") :]))
    if text.startswith("pick up "):
        return PickupInstr(_parse_obj_desc(text[len("pick up ") :]))
    if text.startswith("put "):
        desc_move, desc_fixed = text[len("put ") :].split(" next to ", 1)
        return PutNextInstr(
            _parse_obj_desc(desc_move),
            _parse_obj_desc(desc_fixed),
        )
    raise AssertionError(f"unsupported BabyAI mission: {text}")


def _parse_obj_desc(text: str) -> ObjDesc:
    loc = None
    text = text.strip()
    for suffix, suffix_loc in _LOC_SUFFIXES:
        if text.endswith(suffix):
            loc = suffix_loc
            text = text[: -len(suffix)]
            break
    for article in ("a ", "the "):
        if text.startswith(article):
            text = text[len(article) :]
            break

    tokens = text.split()
    if len(tokens) == 1:
        color = None
        obj_type = None if tokens[0] == "object" else tokens[0]
    elif len(tokens) == 2:
        color = tokens[0]
        obj_type = None if tokens[1] == "object" else tokens[1]
    else:
        raise AssertionError(f"unsupported BabyAI object description: {text}")

    if color is not None and color not in _COLOR_NAMES:
        raise AssertionError(f"unsupported BabyAI object color: {text}")
    if obj_type is not None and obj_type not in _OBJ_TYPES:
        raise AssertionError(f"unsupported BabyAI object type: {text}")
    return ObjDesc(obj_type, color, loc)


def _apply_task_strictness(task_id: str, instr: Instr) -> None:
    if task_id in _ALL_STRICT_TASK_IDS:
        _set_instr_strict(instr)
    elif task_id in _FIRST_OPEN_STRICT_TASK_IDS and isinstance(
        instr, BeforeInstr
    ):
        _set_instr_strict(instr.instr_a)


def _set_instr_strict(instr: Instr) -> None:
    if isinstance(instr, (OpenInstr, PickupInstr, PutNextInstr)):
        instr.strict = True
    if isinstance(instr, (AfterInstr, AndInstr, BeforeInstr)):
        _set_instr_strict(instr.instr_a)
        _set_instr_strict(instr.instr_b)
