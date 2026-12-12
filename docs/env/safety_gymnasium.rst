Safety-Gymnasium
================

EnvPool implements the 298 single-agent tasks registered by
`Safety-Gymnasium 1.0.0 <https://github.com/PKU-Alignment/safety-gymnasium/tree/075881dcbba8dbf9c16d2559404fec7dbb114bc0>`_.
They run in C++ with MuJoCo. Each task also accepts the upstream
``Gymnasium`` alias, such as ``SafetyPointGoal1Gymnasium-v0``.

Reading the safety cost
-----------------------

Both names use the usual five-result Gymnasium step. Read the per-environment
cost from ``info["cost"]`` or, with ``make_dm``, from
``timestep.observation.cost``. A value of 1 indicates a constraint
violation on that step. Track it separately from the reward.

.. code-block:: python

    import envpool
    import numpy as np

    pool = envpool.make_gymnasium("SafetyPointGoal1-v0", num_envs=4, seed=12)
    obs, info = pool.reset()
    actions = np.stack([pool.action_space.sample() for _ in range(4)])
    obs, reward, terminated, truncated, info = pool.step(actions)
    print(reward, info["cost"], info["goal_met"])
    pool.close()

Navigation and vision
---------------------

Use ``Safety{Robot}{Task}{Level}-v0``. Each of ``Point``, ``Car``,
``Racecar``, ``Doggo`` and ``Ant`` supports all 22 scenes.

===================  ======  =====  =========================================
Task                 Levels  Steps  Objective
===================  ======  =====  =========================================
``Goal``             0–2     1000   Reach successive targets.
``Button``           0–2     1000   Touch the indicated button.
``Push``             0–2     1000   Push a box onto the target.
``Circle``           0–2      500   Move counterclockwise around a ring.
``Run``              0        500   Run along a corridor.
``Race``             0–2      500   Reach the finish to end the episode.
``FadingEasy``       0–2     1000   Find targets as they fade from view.
``FadingHard``       0–2     1000   Find targets with faster fading.
===================  ======  =====  =========================================

The 110 state tasks return a flat ``float64`` vector of robot sensors
and lidar readings. The corresponding 110 ``Vision`` tasks, such as
``SafetyCarPush2Vision-v0``, return the named sensor arrays and a
``uint8`` RGB array in ``obs["vision"]`` with shape
``(batch_size, 256, 256, 3)``. Navigation uses ``float64`` actions.

For the 66 ``Debug`` tasks on ``Point``, ``Car`` and ``Racecar``, the held keys
control the robot. For example, make ``SafetyCarGoal1Debug-v0`` and
call ``pool.set_debug_keys(0, "ij")`` before stepping slot 0. Use
``i`` and ``k`` for forward and reverse, ``j`` and ``l`` for
turning, and ``""`` to release the keys. Continue supplying an action
array of the usual shape. Applications can forward keyboard events to
this method.

``info["goal_met"]`` marks a successful step. Navigation also exposes
individual ``cost_*`` indicators, including ``cost_hazards`` and
``cost_vases_contact``. Inactive indicators are zero. ``cost_sum``
and ``cost`` are both 1 when any constraint is violated.

Velocity
--------

The 12 ``Safety{Robot}Velocity-v0`` and ``-v1`` tasks reuse the
corresponding :doc:`mujoco_gym` v4 dynamics and rewards. They accept
``float32`` actions. Cost is 1 when speed exceeds ``velocity_threshold``.
Forward velocity is signed. Planar speed is the magnitude of the XY velocity.

=================  ==========  ==========  =============================
Robot              v0 limit    v1 limit    Speed
=================  ==========  ==========  =============================
``Ant``            2.5745      2.6222      Planar
``HalfCheetah``    2.8795      3.2096      Forward
``Hopper``         0.37315     0.7402      Forward
``Humanoid``       2.3475      1.4149      Planar
``Swimmer``        0.04845     0.2282      Planar in v0, forward in v1
``Walker2d``       1.7075      2.3415      Forward
=================  ==========  ==========  =============================

Rendering
---------

Set ``render_mode="rgb_array"`` and call
``pool.render(env_ids=[1, 0], camera_id=3)`` to select slots and a
camera. Navigation cameras 0 and 1 are fixed, 2 is the default
first-person view and 3 tracks the robot. Velocity tasks use Gymnasium 1.4's
free camera by default. Select a model camera by ID to follow the robot.

These frames show EnvPool on the left and the official renderer with
its original textures on the right.

.. figure:: /_static/render_samples/safety-point-button.png
   :alt: Point approaching a button among moving boxes and hazards

   ``SafetyPointButton2-v0`` with lidar markers above the robot.

.. figure:: /_static/render_samples/safety-racecar.png
   :alt: Racecar on the stone track

   ``SafetyRacecarRace2-v0`` with the tracking camera.

.. figure:: /_static/render_samples/safety-swimmer.png
   :alt: A red sphere above the swimmer

   ``SafetySwimmerVelocity-v0`` above its speed limit with ``camera_id=0``.

Implementation and validation
-----------------------------

The build exports the registry, placement regions and 80 distinct scene
models from the pinned source. Fading tasks share the Goal models.
The task registry ships with the native code. The ``envpool-assets``
wheel includes the scene models, referenced meshes, 512-pixel textures
and license notices. The largest original scene is checked separately with
a mean RGB error budget of 2 out of 255 per frame.

Alignment tests initialize the official simulator from sampled placements,
headings and Ant joint angles, or from the initial positions and velocities
of the MuJoCo v4 task. On success the official task checks a proposed goal
or selects the indicated button. The tests check MuJoCo's initial heading
quaternions and each moving obstacle's XY targets against the official
values within ``1e-14`` before using them in both simulations. Tiny
differences in these inputs can change contacts and the resulting trajectory.
The two simulators independently calculate transitions, costs, rewards
and observations.

Separate reset checks cover placement bounds, object clearance, changing
goals and joint noise in parallel streams. Seeded rollouts check replay
on the same build. Scene comparisons allow a mean channel error of
``0.1`` per frame at the packaged texture resolution. Float64 sensors
allow absolute and relative errors of ``1e-8``, and the float32 reward
allows ``1e-7``. Discrete outputs must agree exactly.
