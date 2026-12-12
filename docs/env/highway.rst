Highway
#######

EnvPool runs all tasks registered by `highway-env 1.12.2
<https://github.com/Farama-Foundation/HighwayEnv/tree/v1.12.2>`_ in C++.
Each task accepts its upstream ID and the corresponding EnvPool ID below.


Render Compare
--------------

Representative Highway tasks after reset and
two idle/default actions.
Each panel shows EnvPool on the left and the official ``highway-env`` pygame
renderer on the right.

.. image:: ../_static/render_samples/highway_official_compare.png
    :width: 900px
    :align: center


Options
-------

* ``task_id (str)``: any task listed in `Available Tasks`_;
* ``num_envs (int)``: how many environments you would like to create;
* ``batch_size (int)``: the expected batch size for return result, default to
  ``num_envs``;
* ``num_threads (int)``: the maximum thread number for executing the actual
  ``env.step``, default to ``batch_size``;
* ``seed (int | Sequence[int])``: the environment seed. When a sequence is
  provided, it must contain exactly one seed per environment. Default to
  ``42``;

All Highway tasks honor shorter ``max_episode_steps`` limits. A pure timeout
keeps the ``dm_env`` discount at 1. Continuous tasks reject non-finite
controls before advancing any environment in the batch.

``LaneKeeping-v0`` and ``TwoWay-v0`` default to 200 and 15 decisions,
respectively, regardless of ``policy_frequency``. Set ``max_episode_steps``
to change these limits.

``Highway-v0`` and ``HighwayFast-v0`` additionally expose these straight-road
options:

* Episodes last up to ``duration * policy_frequency`` decisions, by default
  ``40`` for ``Highway-v0`` and ``30`` for ``HighwayFast-v0``. A shorter
  ``max_episode_steps`` truncates the episode earlier.
* ``lanes_count (int)``: number of parallel lanes, default to ``4``;
* ``vehicles_count (int)``: number of traffic vehicles, default to ``50``;
* ``observation_vehicles_count (int)``: number of rows in the kinematic
  observation, default to ``5``;
* ``simulation_frequency (int)``: physics update frequency in Hertz, default
  to ``15``;
* ``policy_frequency (int)``: agent action frequency in Hertz, default to
  ``1``;
* ``initial_lane_id (int)``: fixed ego start lane, or ``-1`` for a random
  start lane;
* ``ego_spacing (float)`` and ``vehicles_density (float)``: initial traffic
  spacing controls;
* ``collision_reward (float)``, ``right_lane_reward (float)``,
  ``high_speed_reward (float)``, ``reward_speed_low (float)``,
  ``reward_speed_high (float)``, and ``normalize_reward (bool)``: reward
  shaping options;
* ``offroad_terminal (bool)``: terminate when the ego vehicle leaves the road,
  default to ``False``;
* ``screen_width (int)``, ``screen_height (int)``,
  ``centering_position_x (float)``, ``centering_position_y (float)``, and
  ``scaling (float)``: renderer camera options.


Random roads
------------

``RandomRoad-v0`` implements the experimental generator's default layout.
It creates a single curved lane with two closed ends and two parking spots.
The pool seed controls the road. An independent ``parking_seed`` (default 0)
selects the start and goal on each road. EnvPool retries unusable or looping
layouts. Custom junction networks and Python lane objects are unsupported.

The two continuous controls are acceleration and steering. The observation
contains ``lane_lidar``, ``lidar``, ``navigation`` and ``relative_goal``.
There is no other traffic, so the vehicle sensor reports an empty scene
and navigation points to the goal. Parking or hitting a curb terminates
the episode. The info fields ``parked`` and ``crashed`` distinguish the two.
The task truncates strictly after ``max_timesteps`` seconds, or after
``max_episode_steps`` decisions if that comes first.

The alignment test gives the official environment the native road center line
and the choice of segments for the parking spots. It reconstructs the
curbs and spots and simulates each drive until parking, collision or timeout.
When a sensor ray is parallel to a curb, the upstream solver can report
a hit at both origins. The test discards that hit if the origins differ.

.. figure:: ../_static/render_samples/random_road_official_compare.png
    :width: 700px
    :align: center
    :alt: A car leaving a green parking spot, with sensor rays and a blue goal

    EnvPool (left) and highway-env (right) after two actions on the same
    road. Black rays measure the distance to the curb. The yellow line
    points to the blue parking spot.


Observation Space
-----------------

For ``Highway-v0`` and ``HighwayFast-v0``, the Gymnasium wrapper returns a
``(observation_vehicles_count, 5)`` float array. Columns follow upstream's
kinematic observation convention:
``presence``, ``x``, ``y``, ``vx``, and ``vy``. Coordinates are centered on the
ego vehicle and normalized to roughly ``[-1, 1]``.

These tasks also expose two info fields:

* ``info["speed"]``: ego vehicle speed in meters per second;
* ``info["crashed"]``: whether the ego vehicle has crashed.

In ``Exit-v0`` and ``Exit-v1``, ``info["is_success"]`` is true while
the car targets the exit lane or the ramp. Driving continues until a
crash or the time limit. In the Parking tasks, reaching the goal sets
the same flag and terminates the episode.

In ``LaneKeeping-v0``, leaving the initial straight lane switches the
reference to the curved lane for the rest of the episode. Each decision
returns the observation before the car moves and the reward after
``simulation_frequency // policy_frequency`` physics steps.

``TwoWay-v0`` returns a time-to-collision grid with axes for speed, lane
and time. The grid covers five seconds, with ``policy_frequency`` entries
per second. ``UTurn-v0`` and ``UTurn-v1`` use the same layout and cover
16 seconds.


Action Space
------------

For ``Highway-v0`` and ``HighwayFast-v0``, the action space is discrete with
five meta-actions:

* ``0``: ``LANE_LEFT``
* ``1``: ``IDLE``
* ``2``: ``LANE_RIGHT``
* ``3``: ``FASTER``
* ``4``: ``SLOWER``


Available Tasks
---------------

* ``Highway-v0``; alias: ``highway-v0``
* ``HighwayFast-v0``; alias: ``highway-fast-v0``
* ``Exit-v0``; alias: ``exit-v0``
* ``Exit-v1``; alias: ``exit-v1``
* ``Intersection-v0``; alias: ``intersection-v0``
* ``Intersection-v1``; alias: ``intersection-v1``
* ``Intersection-v2``; alias: ``intersection-v2``
* ``IntersectionMultiAgent-v0``; alias: ``intersection-multi-agent-v0``
* ``IntersectionMultiAgent-v1``; alias: ``intersection-multi-agent-v1``
* ``IntersectionMultiAgent-v2``; alias: ``intersection-multi-agent-v2``
* ``LaneKeeping-v0``; alias: ``lane-keeping-v0``
* ``Merge-v0``; alias: ``merge-v0``
* ``Merge-v1``; alias: ``merge-v1``
* ``MergeGeneric-v0``; alias: ``merge-generic-v0``
* ``MergeGeneric-v1``; alias: ``merge-generic-v1``
* ``Parking-v0``; alias: ``parking-v0``
* ``ParkingActionRepeat-v0``; alias: ``parking-ActionRepeat-v0``
* ``ParkingParked-v0``; alias: ``parking-parked-v0``
* ``Racetrack-v0``; alias: ``racetrack-v0``
* ``Racetrack-v1``; alias: ``racetrack-v1``
* ``RacetrackLarge-v0``; alias: ``racetrack-large-v0``
* ``RacetrackLarge-v1``; alias: ``racetrack-large-v1``
* ``RacetrackOval-v0``; alias: ``racetrack-oval-v0``
* ``RacetrackOval-v1``; alias: ``racetrack-oval-v1``
* ``RandomRoad-v0`` (alias ``random-road-v0``)
* ``Roundabout-v0``; alias: ``roundabout-v0``
* ``Roundabout-v1``; alias: ``roundabout-v1``
* ``RoundaboutGeneric-v0``; alias: ``roundabout-generic-v0``
* ``RoundaboutGeneric-v1``; alias: ``roundabout-generic-v1``
* ``TwoWay-v0``; alias: ``two-way-v0``
* ``UTurn-v0``; alias: ``u-turn-v0``
* ``UTurn-v1``; alias: ``u-turn-v1``


Correctness Tests
-----------------

* Every ID in the pinned upstream registry is checked for matching action
  and observation spaces. Native pools replay the same actions from the same
  seed and check observations, rewards, end flags, info and rendered frames.
* The transition checks initialize the upstream road, vehicles and goals from
  native state. Both environments then step independently. The straight-road
  checks include changes in lane count, traffic and policy frequency.
* Render checks bound mean RGB error to 2 out of 255, then check both
  images for nearby matching colors. Within a two-pixel radius, any
  residual error must total at most 16 black-to-white pixel differences.
  This allows a rotated parking spot to partly cover a thin curb while
  detecting missing objects even on a large canvas. Batch selection and
  rendering without changing state are checked separately.
