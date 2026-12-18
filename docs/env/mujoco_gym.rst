Mujoco (gym)
============

We use ``mujoco==3.11.0`` as the codebase.
See https://github.com/google-deepmind/mujoco/tree/3.11.0

The implementation follows Gymnasium \*-v4/\*-v5 environments, see
`reference <https://github.com/Farama-Foundation/Gymnasium/tree/v1.4.0/gymnasium/envs/mujoco>`_.

EnvPool exposes all eleven tasks in v4 and v5 along with their historical
v2 or v3 IDs.

.. note::

   As in Gymnasium, Ant, Humanoid and HumanoidStandup now compute external
   contact forces in v4. This populates the humanoids' contact observations
   and restores the stand-up impact penalty. Ant-v4 only uses the forces
   when requested. Set ``post_constraint=False`` to leave external forces
   at zero as in EnvPool 1.3.0. This remains the default for v2 and v3.

All tasks report the time limit independently of termination. A fall on the
last step can set both Gymnasium flags. In dm_env the discount is 1 for a
time limit alone and 0 for a fall that ends the episode.

The `rule-based controllers
<https://github.com/sail-sg/envpool/tree/main/examples/heuristic>`_ cover
all eleven v5 tasks with default settings. Each takes a batch of public
observations and the zero-based episode step. For example, ``Hopper()``
runs Hopper-v5.


Render Compare
--------------

The default view for v5 tasks follows Gymnasium 1.4. It initializes a free
camera on the first render and applies the task's camera settings. This also
affects pixel observations. To select a model camera, pass its numeric ID as
``render_camera_id`` when creating the environment or ``camera_id`` to
``render()``. Older IDs retain their previous default view.

Each pair shows EnvPool on the left and Gymnasium 1.4 on the right after
reset, with the same initial joint positions and velocities.

.. image:: ../_static/render_samples/mujoco_gym_official_compare.png
    :width: 900px
    :align: center


Ant-v4/v5
---------

`gymnasium Ant-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v4.py>`_

`gymnasium Ant-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/ant_v5.py>`_

- The v4 observation has 27 elements, 13 for ``qpos[2:]`` and 14 for
  ``qvel``. The v5 observation has 105 elements including 78 clipped
  contact forces for the 13 moving bodies.
- Action space: ``(8)``, with range ``[-1, 1]``;
- ``frame_skip``: 5;
- ``max_episode_steps``: 1000;
- ``reward_threshold``: 6000.0;

The contact penalty uses all clipped forces. If the clipping range
excludes zero, even the world body's zero forces incur a penalty.
In Ant-v5, ``use_contact_force=False`` hides those forces from the observation
and leaves the reward unchanged. Set ``contact_cost_weight=0`` to turn off
the penalty.

With ``use_contact_force=True``, Ant-v4 appends 84 clipped forces and
subtracts the contact cost. EnvPool reports the contact penalty in
``info["reward_contact"]`` and the control penalty in
``info["reward_ctrl"]``. Gymnasium 1.4's v4 overwrites the latter key
with the contact penalty. Ant-v3 keeps the 111-dimensional observation.


HalfCheetah-v4/v5
-----------------

`gymnasium HalfCheetah-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v4.py>`_

`gymnasium HalfCheetah-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/half_cheetah_v5.py>`_

- Observation space: ``(17)``, first 8 elements for ``qpos[1:]``, next 9
  elements for ``qvel``;
- Action space: ``(6)``, with range ``[-1, 1]``;
- ``frame_skip``: 5;
- ``max_episode_steps``: 1000;
- ``reward_threshold``: 4800.0;


Hopper-v4/v5
------------

`gymnasium Hopper-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v4.py>`_

`gymnasium Hopper-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/hopper_v5.py>`_

- Observation space: ``(11)``, first 5 elements for ``qpos[1:]``, next 6
  elements for ``qvel``;
- Action space: ``(3)``, with range ``[-1, 1]``;
- ``frame_skip``: 4;
- ``max_episode_steps``: 1000;
- ``reward_threshold``: 6000.0;


Humanoid-v4/v5, HumanoidStandup-v4/v5
-------------------------------------

`gymnasium Humanoid-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/humanoid_v4.py>`_

`gymnasium Humanoid-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/humanoid_v5.py>`_

`gymnasium HumanoidStandup-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/humanoidstandup_v4.py>`_

`gymnasium HumanoidStandup-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/humanoidstandup_v5.py>`_

- The v4 observation has 376 elements. The first 45 are ``qpos[2:]``
  and ``qvel``, followed by ``cinert``, ``cvel``, ``qfrc_actuator``
  and ``cfrc_ext``. The v5 observation has 348 elements after omitting
  the world body and six root actuator forces.
- Action space: ``(17)``, with range ``[-0.4, 0.4]``;
- ``frame_skip``: 5;
- ``max_episode_steps``: 1000;


InvertedDoublePendulum-v4/v5
----------------------------

`gymnasium InvertedDoublePendulum-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/inverted_double_pendulum_v4.py>`_

`gymnasium InvertedDoublePendulum-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/inverted_double_pendulum_v5.py>`_

- Both versions return the cart position, two sines, two cosines and
  three velocities. Version 4 appends three constraint forces for a total
  of 11 elements. Version 5 appends only the cart force for a total of 9.
- Action space: ``(1)``, with range ``[-1, 1]``;
- ``frame_skip``: 5;
- ``max_episode_steps``: 1000;
- ``reward_threshold``: 9100.0;


InvertedPendulum-v4/v5
----------------------

`gymnasium InvertedPendulum-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/inverted_pendulum_v4.py>`_

`gymnasium InvertedPendulum-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/inverted_pendulum_v5.py>`_

- Observation space: ``(4)``, first 2 elements for ``qpos``, next 2 elements
  for ``qvel``;
- Action space: ``(1)``, with range ``[-3, 3]``;
- ``frame_skip``: 2;
- ``max_episode_steps``: 1000;
- ``reward_threshold``: 950.0;


Pusher-v4/v5
------------

`gymnasium Pusher-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/pusher_v4.py>`_

`gymnasium Pusher-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/pusher_v5.py>`_

- Observation space: ``(23)``, first 7 elements for ``qpos[:7]``, next 7
  elements for ``qvel[:7]``, next 3 elements for ``tips_arm``, next 3
  elements for ``object``, next 3 elements for ``goal``;
- Action space: ``(7)``, with range ``[-2, 2]``;
- ``frame_skip``: 5;
- ``max_episode_steps``: 100;
- ``reward_threshold``: 0.0;

Pusher-v2 and v4 retain ``pusher.xml``, measure distance before stepping
and report an unweighted ``info["reward_ctrl"]``. With MuJoCo 3 the
original puck `barely moves
<https://github.com/Farama-Foundation/Gymnasium/issues/950>`_.
Gymnasium blocks v4 on this engine. EnvPool still runs both IDs.
Use v5 for a movable puck. It measures distance after stepping and reports
the weighted control penalty. To keep the older reward with the v5 model,
pass ``xml_file="pusher_v5.xml"`` explicitly to v2 or v4.


Reacher-v4/v5
-------------

`gymnasium Reacher-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/reacher_v4.py>`_

`gymnasium Reacher-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/reacher_v5.py>`_

- Both versions return the cosine and sine of each joint angle, the goal,
  the joint velocities and the fingertip displacement from the goal.
  Version 4 has 11 elements. Version 5 drops the z displacement for a
  total of 10 and measures the distance penalty after stepping.
- Action space: ``(2)``, with range ``[-1, 1]``;
- ``frame_skip``: 2;
- ``max_episode_steps``: 50;
- ``reward_threshold``: -3.75;


Swimmer-v4/v5
-------------

`gymnasium Swimmer-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/swimmer_v4.py>`_

`gymnasium Swimmer-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/swimmer_v5.py>`_

- Observation space: ``(8)``, first 3 elements for ``qpos[2:]``, next 5
  elements for ``qvel``;
- Action space: ``(2)``, with range ``[-1, 1]``;
- ``frame_skip``: 4;
- ``max_episode_steps``: 1000;
- ``reward_threshold``: 360.0;


Walker2d-v4/v5
--------------

`gymnasium Walker2d-v4 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v4.py>`_

`gymnasium Walker2d-v5 source code
<https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/walker2d_v5.py>`_

- Observation space: ``(17)``, first 8 elements for ``qpos[1:]``, next 9
  elements for ``qvel``;
- Action space: ``(6)``, with range ``[-1, 1]``;
- ``frame_skip``: 4;
- ``max_episode_steps``: 1000;
