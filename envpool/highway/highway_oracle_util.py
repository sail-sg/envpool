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
"""Test helpers for the upstream highway-env oracle."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, cast
from unittest.mock import patch

import gymnasium as gym
import numpy as np

import envpool.highway.registration  # noqa: F401


def _prepare_official_oracle_import() -> None:
    """Provide home/cache dirs before highway-env imports matplotlib.

    The upstream package imports matplotlib at module import time. Under the
    Windows Bazel test runner Python may not have an expandable home directory,
    which makes matplotlib's default config-dir lookup fail before tests start.
    """
    test_tmpdir = Path(os.environ.get("TEST_TMPDIR", tempfile.gettempdir()))
    home = test_tmpdir / "home"
    matplotlib_config = test_tmpdir / "matplotlib"
    home.mkdir(parents=True, exist_ok=True)
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HOME", str(home))
    os.environ.setdefault("USERPROFILE", str(home))
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
    import highway_env  # noqa: F401


_prepare_official_oracle_import()


class _Case(NamedTuple):
    official_id: str
    player_count: int = 1


def random_road_oracle(pool: Any, **config: Any) -> Any:
    """Share centerline samples and spot choices, not the derived geometry."""
    from highway_env.road.generation.engine import (
        Lane,
        generate_lane_boundaries,
        seal_dead_end,
    )

    state = pool.debug_states([0])[0]
    segments = state.road_lanes
    points = [np.array([s.start_x, s.start_y]) for s in segments]
    points.append(np.array([segments[-1].end_x, segments[-1].end_y]))
    assert len(points) >= 4
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(points, axis=0), axis=1), 10
    )
    lane = Lane("0", "1", points)
    generate_lane_boundaries([lane], lane_width=10)
    for node in (lane.start, lane.end):
        seal_dead_end([lane], node)

    oracle = gym.make(
        "random-road-v0",
        render_mode="rgb_array",
        config={
            "offscreen_rendering": True,
            "preloaded_lanes": [lane],
            **config,
        },
    )
    env = cast(Any, oracle.unwrapped)
    place = env.create_parking_spots

    def shuffle(candidates: list[dict[str, Any]]) -> None:
        # Infer each chosen segment from its closest midpoint. Upstream
        # independently sets the offset and heading and checks collisions.
        midpoints = []
        for candidate in candidates:
            edge = getattr(lane, candidate["side"])
            i = candidate["pt_id"]
            midpoints.append((edge[i] + edge[i + 1]) / 2)
        candidates[:] = [
            candidates[
                int(
                    np.linalg.norm(
                        np.asarray(midpoints) - [s.x, s.y], axis=1
                    ).argmin()
                )
            ]
            for s in state.road_objects
        ]

    def place_selected(**kwargs: Any) -> bool:
        kwargs["rng"] = SimpleNamespace(shuffle=shuffle)
        return bool(place(**kwargs))

    with patch.object(env, "create_parking_spots", place_selected):
        oracle.reset(seed=123)
    for spot, expected in zip(
        state.road_objects, env.road.objects, strict=True
    ):
        np.testing.assert_allclose(
            [spot.x, spot.y], expected.position, atol=1e-9
        )
        np.testing.assert_allclose(spot.heading, expected.heading, atol=1e-9)
    return oracle


def straight_road_config(**overrides: Any) -> dict[str, Any]:
    """Start with an empty road and a fixed lane for controlled rollouts."""
    return {
        "vehicles_count": 0,
        "lanes_count": 3,
        "initial_lane_id": 1,
        "duration": 200,
        "simulation_frequency": 15,
        "policy_frequency": 1,
        **overrides,
    }


def make_straight_road_oracle(
    oracle_env_id: str, config: dict[str, Any]
) -> gym.Env:
    """Apply the same traffic, frequencies and time limits to highway-env."""
    oracle_config: dict[str, Any] = {
        "lanes_count": config["lanes_count"],
        "vehicles_count": config["vehicles_count"],
        "duration": config["duration"],
        "simulation_frequency": config["simulation_frequency"],
        "policy_frequency": config["policy_frequency"],
        "offscreen_rendering": True,
    }
    if config["initial_lane_id"] >= 0:
        oracle_config["initial_lane_id"] = config["initial_lane_id"]
    return gym.make(
        oracle_env_id,
        render_mode="rgb_array",
        config=oracle_config,
        max_episode_steps=config.get("max_episode_steps"),
    )


def _patch_oracle_road(oracle: gym.Env, debug_state: Any) -> None:
    from highway_env.road.lane import (
        CircularLane,
        LineType,
        SineLane,
        StraightLane,
    )
    from highway_env.road.road import RoadNetwork
    from highway_env.vehicle.objects import Landmark, Obstacle

    env = cast(Any, oracle.unwrapped)
    road_lanes = list(getattr(debug_state, "road_lanes", ()))
    if road_lanes:
        line_types = (
            LineType.NONE,
            LineType.STRIPED,
            LineType.CONTINUOUS,
            LineType.CONTINUOUS_LINE,
        )
        network = RoadNetwork()
        for source in road_lanes:
            line_pair = (
                line_types[int(source.line_type0)],
                line_types[int(source.line_type1)],
            )
            common = {
                "width": float(source.width),
                "line_types": line_pair,
                "forbidden": bool(source.forbidden),
                "speed_limit": float(source.speed_limit),
                "priority": int(source.priority),
            }
            if int(source.kind) == 2:
                lane = CircularLane(
                    np.asarray(
                        [source.center_x, source.center_y],
                        dtype=np.float64,
                    ),
                    float(source.radius),
                    float(source.start_phase),
                    float(source.end_phase),
                    clockwise=bool(source.clockwise),
                    **common,
                )
            elif int(source.kind) == 1:
                lane = SineLane(
                    np.asarray(
                        [source.start_x, source.start_y], dtype=np.float64
                    ),
                    np.asarray([source.end_x, source.end_y], dtype=np.float64),
                    float(source.amplitude),
                    float(source.pulsation),
                    float(source.phase),
                    **common,
                )
            else:
                lane = StraightLane(
                    np.asarray(
                        [source.start_x, source.start_y], dtype=np.float64
                    ),
                    np.asarray([source.end_x, source.end_y], dtype=np.float64),
                    **common,
                )
            network.add_lane(str(getattr(source, "from")), str(source.to), lane)
        env.road.network = network

    road_objects = list(getattr(debug_state, "road_objects", ()))
    if road_objects:
        objects = []
        for source in road_objects:
            object_cls = Landmark if int(source.kind) == 1 else Obstacle
            object_ = object_cls(
                env.road,
                np.asarray([source.x, source.y], dtype=np.float64),
                heading=float(source.heading),
                speed=float(source.speed),
            )
            object_.LENGTH = float(source.length)
            object_.WIDTH = float(source.width)
            object_.collidable = bool(source.collidable)
            object_.solid = bool(source.solid)
            object_.check_collisions = bool(source.check_collisions)
            object_.crashed = bool(source.crashed)
            object_.hit = bool(source.hit)
            object_.lane_index = env.road.network.get_closest_lane_index(
                object_.position, object_.heading
            )
            object_.lane = env.road.network.get_lane(object_.lane_index)
            objects.append(object_)
        env.road.objects = objects


def assert_render_matches(pool: Any, oracle: Any, label: str) -> None:
    """Check both scene content and location, allowing rasterized edges."""
    actual = pool.render()[0]
    expected = oracle.render()
    assert actual.shape == expected.shape, label
    assert actual.dtype == expected.dtype == np.uint8, label
    if np.array_equal(actual, expected):
        return

    # Across 1,642 frame pairs the largest mean error was 0.51/255.
    # Allow a one-level color shift as well, but check small objects locally.
    delta = np.abs(actual.astype(np.int16) - expected)
    assert delta.mean() <= 2, f"{label}: RGB mean error {delta.mean()}"
    y, x = (delta > 8).any(axis=-1).nonzero()
    # A rotated parking spot can hide part of a one-pixel curb. Measure
    # the remaining contrast after allowing two pixels of edge movement,
    # in both directions. Budget the equivalent of 16 black-to-white pixels.
    # Removing just the goal line scored 29, the vehicle 41 and the goal 165.
    offsets = np.arange(-2, 3)
    rows = np.clip(y[:, None] + offsets, 0, actual.shape[0] - 1)
    cols = np.clip(x[:, None] + offsets, 0, actual.shape[1] - 1)
    for source, target in ((actual, expected), (expected, actual)):
        colors = source[y, x].astype(np.int16)[:, None, None, :]
        neighbors = target[rows[:, :, None], cols[:, None, :]]
        difference = np.abs(colors - neighbors)
        matches = (difference <= 8).all(axis=-1).any(axis=(1, 2))
        residual = difference[~matches].sum(axis=-1).min(axis=(1, 2))
        error = residual.sum() / (3 * 255)
        assert error <= 16, f"{label}: local RGB error {error:.2f}"


def sync_highway(oracle: gym.Env, pool: Any) -> None:
    """Copy the native road and traffic before comparing transitions."""
    from highway_env.vehicle.behavior import IDMVehicle
    from highway_env.vehicle.controller import MDPVehicle
    from highway_env.vehicle.kinematics import Vehicle
    from highway_env.vehicle.objects import Landmark

    env = cast(Any, oracle.unwrapped)
    debug_state = pool.debug_states([0])[0]
    _patch_oracle_road(oracle, debug_state)
    road = env.road
    vehicles = []
    controlled_vehicles = []
    landmarks = []
    is_parking = str(getattr(debug_state, "scenario", "")).startswith("parking")
    is_lane_keeping = str(getattr(debug_state, "scenario", "")).startswith(
        "lane_keeping"
    )
    is_plain_continuous = str(getattr(debug_state, "scenario", "")).startswith((
        "racetrack",
        "lane_keeping",
    ))
    for i, source in enumerate(debug_state.vehicles):
        lane_index = (
            str(getattr(source, "lane_from", "0")),
            str(getattr(source, "lane_to", "1")),
            int(source.lane_index),
        )
        target_lane_index = (
            str(getattr(source, "target_lane_from", "0")),
            str(getattr(source, "target_lane_to", "1")),
            int(source.target_lane_index),
        )
        kind = int(source.kind)
        if is_lane_keeping and i == 0:
            vehicle = env.vehicle
            vehicle.road = road
            controlled_vehicles.append(vehicle)
        elif is_parking or (is_plain_continuous and i == 0):
            vehicle = Vehicle(
                road,
                np.asarray([source.x, source.y], dtype=np.float64),
                heading=float(source.heading),
                speed=float(source.speed),
            )
            if is_plain_continuous:
                controlled_vehicles.append(vehicle)
        elif kind in (0, 2):
            vehicle = MDPVehicle(
                road,
                np.asarray([source.x, source.y], dtype=np.float64),
                heading=float(source.heading),
                speed=float(source.speed),
                target_lane_index=target_lane_index,
                target_speed=float(source.target_speed),
                target_speeds=np.asarray(
                    [
                        source.target_speed0,
                        source.target_speed1,
                        source.target_speed2,
                    ],
                    dtype=np.float64,
                ),
            )
            vehicle.speed_index = int(source.speed_index)
            vehicle.target_speed = float(source.target_speed)
            if i == 0:
                env.vehicle = vehicle
            controlled_vehicles.append(vehicle)
        else:
            vehicle = IDMVehicle(
                road,
                np.asarray([source.x, source.y], dtype=np.float64),
                heading=float(source.heading),
                speed=float(source.speed),
                target_lane_index=target_lane_index,
                target_speed=float(source.target_speed),
                timer=float(source.timer),
            )
            vehicle.DELTA = float(source.idm_delta)
            vehicle.enable_lane_change = bool(
                getattr(source, "enable_lane_change", True)
            )
            if i == 0:
                env.vehicle = vehicle
        vehicle.lane_index = lane_index
        vehicle.lane = road.network.get_lane(lane_index)
        vehicle.target_lane_index = target_lane_index
        vehicle.speed = float(source.speed)
        vehicle.heading = float(source.heading)
        vehicle.position = np.asarray([source.x, source.y], dtype=np.float64)
        vehicle.action = {"steering": 0.0, "acceleration": 0.0}
        if getattr(source, "route_from", []):
            vehicle.route = [
                (
                    str(route_from),
                    str(route_to),
                    None if int(route_id) < 0 else int(route_id),
                )
                for route_from, route_to, route_id in zip(
                    source.route_from,
                    source.route_to,
                    source.route_id,
                    strict=True,
                )
            ]
        vehicle.crashed = bool(source.crashed)
        vehicle.check_collisions = bool(source.check_collisions)
        if bool(getattr(source, "has_goal", False)):
            goal = Landmark(
                road,
                np.asarray([source.goal_x, source.goal_y], dtype=np.float64),
                heading=float(source.goal_heading),
                speed=float(source.goal_speed),
            )
            vehicle.goal = goal
            landmarks.append(goal)
            if i == 0:
                env.vehicle = vehicle
                env.controlled_vehicles = [vehicle]
        vehicles.append(vehicle)
    road.vehicles = vehicles
    if controlled_vehicles:
        env.vehicle = controlled_vehicles[0]
        env.controlled_vehicles = controlled_vehicles
        action_type = getattr(env, "action_type", None)
        agents_action_types = getattr(action_type, "agents_action_types", ())
        if agents_action_types:
            for action_type, vehicle in zip(
                agents_action_types, controlled_vehicles, strict=False
            ):
                action_type.controlled_vehicle = vehicle
        elif action_type is not None and hasattr(
            action_type, "controlled_vehicle"
        ):
            action_type.controlled_vehicle = controlled_vehicles[0]
        agents_observation_types = getattr(
            env.observation_type, "agents_observation_types", ()
        )
        for obs_type, vehicle in zip(
            agents_observation_types, controlled_vehicles, strict=False
        ):
            obs_type.observer_vehicle = vehicle
    if landmarks and not getattr(debug_state, "road_objects", ()):
        road.objects = [
            obj for obj in road.objects if obj.__class__.__name__ != "Landmark"
        ] + landmarks
    env.time = float(debug_state.time)
    frames = int(
        debug_state.simulation_frequency // debug_state.policy_frequency
    )
    env.steps = int(debug_state.elapsed_step) * frames
    env.done = bool(vehicles[0].crashed) if vehicles else False
