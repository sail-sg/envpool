Box2D
=====

EnvPool's Box2D implementation follows ``box2d==2.4.2``. The current Python
baseline checks compare against Gymnasium ``1.4.0`` Box2D environments backed
by the ``box2d`` wheel.


Render Compare
--------------

Representative first-frame compares for Box2D tasks that support rendering. In
each panel, EnvPool is on the left and the Gymnasium reference renderer is on
the right.

.. image:: ../_static/render_samples/box2d_official_compare.png
    :width: 900px
    :align: center


BipedalWalker-v3, BipedalWalkerHardcore-v3
------------------------------------------

This is a simple 4-joint walker robot environment. There are two versions:
- Normal, with slightly uneven terrain;
- Hardcore, with ladders, stumps, pitfalls.

To solve the normal version, you need to get 300 points in 1600 time steps.
To solve the hardcore version, you need 300 points in 2000 time steps.

Action Space
~~~~~~~~~~~~

Each action has four values in ``[-1, 1]`` for the hip and knee of each leg.
The sign selects the direction of the motor and the magnitude limits its torque.

Observation Space
~~~~~~~~~~~~~~~~~

The 24 values describe the hull angle, angular velocity, horizontal and vertical
speed, joint angles and speeds, foot contacts and ten lidar readings. The
observation does not include the walker's absolute position.

Rewards
~~~~~~~

Reward is given for moving forward, totaling 300+ points up to the far end.
If the robot falls, it gets -100. Applying motor torque costs a small
amount of points. A more optimal agent will get a better score.

Starting State
~~~~~~~~~~~~~~

The walker starts standing at the left end of the terrain with the hull
horizontal, and both legs in the same position with a slight knee angle.

Episode Termination
~~~~~~~~~~~~~~~~~~~

The episode will terminate if the hull gets in contact with the ground or
if the walker exceeds the right end of the terrain length.


CarRacing-v3
------------

The easiest control task to learn from pixels - a top-down racing environment.
The generated track is random every episode.

Action Space
~~~~~~~~~~~~

There are 3 actions: steering (-1 for full left, 1 for full right), gas
(0 ~ 1), and breaking (0 ~ 1).

Observation Space
~~~~~~~~~~~~~~~~~

State consists of 3 channel 96x96 pixels.

Rewards
~~~~~~~

The reward is -0.1 every frame and +1000/N for every track tile visited, where
N is the total number of tiles visited in the track. For example, if you have
finished in 732 frames, your reward is 1000 - 0.1\*732 = 926.8 points.

Starting State
~~~~~~~~~~~~~~

The car starts at rest in the center of the road.

Episode Termination
~~~~~~~~~~~~~~~~~~~

The episode finishes when all of the tiles are visited. The car can also go
outside of the playfield - that is, far off the track, in which case it will
receive -100 reward and die.

LunarLander-v3, LunarLanderContinuous-v3
----------------------------------------

Guide the lander to the pad at (0, 0). The first two values in the
observation give its position relative to the pad. Fuel is unlimited.

Action Space
~~~~~~~~~~~~

``LunarLander-v3`` defaults to four discrete actions. Action 0 applies
no thrust. Actions 1, 2 and 3 fire the left, main and right engines at
full power, respectively.

``LunarLanderContinuous-v3`` defaults to two controls in ``[-1, 1]``.
The first fires the main engine when positive. The second fires the
left engine below ``-0.5`` or the right engine above ``0.5``.

Either ID accepts ``continuous=True`` or ``continuous=False`` to override its
default. For example, ``envpool.make_gymnasium("LunarLander-v3",
continuous=True)`` selects the same controls as ``LunarLanderContinuous-v3``.
The ``-v2`` aliases support the same option.

Observation Space
~~~~~~~~~~~~~~~~~

There are 8 states: the coordinates of the lander in ``x`` and ``y``, its
linear velocities in ``x`` and ``y``, its angle, its angular velocity, and two
booleans that represent whether each leg is in contact with the ground or not.

Rewards
~~~~~~~

Reward for moving from the top of the screen to the landing pad and coming to
rest is about 100-140 points. If the lander moves away from the landing pad,
it loses reward. If the lander crashes, it receives an additional -100 points.
If it comes to rest, it receives an additional +100 points. Each leg with
ground contact is +10 points. At full power, the main engine costs 0.3
points per step and each side engine costs 0.03. These costs scale with
engine power. A score of 200 solves the task.

Starting State
~~~~~~~~~~~~~~

The lander starts at the top center of the viewport with a random initial
force applied to its center of mass.

Episode Termination
~~~~~~~~~~~~~~~~~~~

The episode finishes if:

1. the lander crashes (the lander body gets in contact with the moon);
2. the lander gets outside of the viewport (``x`` coordinate is greater than
   1);
3. the lander is not awake. From the `Box2D docs
   <https://box2d.org/documentation/md__d_1__git_hub_box2d_docs_dynamics.html#autotoc_md61>`_,
   a body which is not awake is a body which doesn't move and doesn't collide
   with any other body:

   When Box2D determines that a body (or group of bodies) has come to rest,
   the body enters a sleep state which has very little CPU overhead. If a
   body is awake and collides with a sleeping body, then the sleeping body
   wakes up. Bodies will also wake up if a joint or contact attached to
   them is destroyed.


Notes on Box2D versions
-----------------------

``box2d_align_test.py`` checks EnvPool against the current Gymnasium
``v3`` Box2D baselines.

Older EnvPool releases used Gym's historical baseline with dependency
``box2d-py==2.3.5`` (see
https://github.com/openai/box2d-py/tree/2.3.5) for these comparisons. If you
need to reproduce that historical setup, please checkout commit
``4de47ebb6615052c67fdfbbe9bc3e9b1d5692f99`` and build the wheel from there.
