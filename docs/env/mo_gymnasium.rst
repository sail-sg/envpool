MO-Gymnasium
============

EnvPool implements all 40 task IDs from
`MO-Gymnasium 1.3.3 <https://github.com/Farama-Foundation/MO-Gymnasium/tree/v1.3.3>`_.
The C++ environments return a separate reward for each objective.

Reading vector rewards
----------------------

Each row of the ``float32`` reward array belongs to one environment.
``pool.reward_space`` describes a single row and ``pool.reward_dim``
gives the number of columns. With ``make_dm``, use
``pool.reward_spec()`` and ``timestep.reward``. Termination,
truncation and discount still have one value per environment.

.. code-block:: python

    import envpool
    import numpy as np

    pool = envpool.make_gymnasium("deep-sea-treasure-v0", num_envs=2)
    pool.reset()
    obs, reward, terminated, truncated, info = pool.step(
        np.array([1, 3], dtype=np.int32)
    )
    print(reward)      # [[ 0.7 -1. ] [ 0.  -1. ]]
    print(terminated)  # [ True False]
    pool.close()

The first submarine dives straight down to a treasure worth 0.7.
The second moves right. Both pay one unit of time. To optimize a
weighted sum, use ``reward @ weights`` with one weight per objective.

``pool.config["max_episode_steps"]`` gives the effective step limit.
FishWood ends at 200 steps, the water reservoir at ``time_limit``
(default 100), and Highway at ``duration * policy_frequency``.
Passing a shorter ``max_episode_steps`` truncates the episode earlier.

For the following tasks, EnvPool widens the spaces declared by
MO-Gymnasium 1.3.3 so that Gymnasium and dm_env accept all reachable values.

* In all three Deep Sea Treasure variants, each move costs one unit of
  time. The next call to ``step`` after an episode ends resets the slot and
  returns zero for both objectives.
* BreakableBottles reports the number of dropped bottles at each location
  in an integer Box. Several bottles can land on the same tile. Picking up
  the last dropped bottle with ``unbreakable_bottles=True`` earns +1 on the
  litter objective.
* Mining uses 0.055 units of fuel per frame in all three ``minecart`` tasks.
  The lower bound stays at -1 for up to 18 frames. For longer skips it
  equals the mining penalty, which is -1.1 at ``frame_skip=20``.

Tasks and objective order
-------------------------

The following 25 IDs share the dynamics and renderers of EnvPool's
:doc:`classic_control`, :doc:`box2d`, :doc:`highway` and
:doc:`mujoco_gym` tasks. The LunarLander and Highway tasks also
expose the original scalar reward in ``info["original_reward"]``.
Both LunarLander IDs accept ``continuous=True`` or ``continuous=False``
to switch action spaces while keeping the same four reward components.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - ID
     - Reward columns
   * - ``mo-mountaincar-v0``
     - Time, left push, right push
   * - ``mo-mountaincar-timemove-v0``
     - Time, push
   * - ``mo-mountaincar-timespeed-v0``
     - Time, speed
   * - ``mo-mountaincar-3d-v0``
     - Time, push, speed
   * - ``mo-mountaincarcontinuous-v0``
     - Time, negative squared force
   * - ``mo-lunar-lander-v3``, ``mo-lunar-lander-continuous-v3``
     - Landing outcome, shaping, main engine cost, side engine cost
   * - ``mo-highway-v0``, ``mo-highway-fast-v0``
     - Speed, right lane, collision penalty
   * - ``mo-ant-v4``, ``mo-ant-v5``
     - X velocity, Y velocity, control cost
   * - ``mo-ant-2d-v4``, ``mo-ant-2obj-v5``
     - X and Y velocities, each with the weighted control cost
   * - ``mo-hopper-v4``, ``mo-hopper-v5``
     - X velocity, height gain, control cost
   * - ``mo-hopper-2d-v4``, ``mo-hopper-2obj-v5``
     - X velocity and height gain, each with the weighted control cost
   * - ``mo-halfcheetah-v4``, ``mo-halfcheetah-v5``
     - Forward motion, control cost
   * - ``mo-humanoid-v4``, ``mo-humanoid-v5``
     - X velocity, control cost
   * - ``mo-swimmer-v4``, ``mo-swimmer-v5``
     - X velocity, control cost
   * - ``mo-walker2d-v4``, ``mo-walker2d-v5``
     - X velocity, control cost

Cost entries are negative. Health and contact terms apply to every
objective when the upstream task includes them. HalfCheetah v4 uses
weighted costs and v5 uses the unweighted squared control norm.

For MO-Ant v4, enabling ``use_contact_force`` makes the upstream task
use the contact penalty as ``info["reward_ctrl"]``. The three-objective
variant divides it by ``ctrl_cost_weight``, which must be nonzero in this
mode. In v5, ``use_contact_force`` controls the observation only.
Set ``contact_cost_weight=0`` to disable the contact penalty in v5.

The other 15 IDs have their own task rules. Both Reacher versions
use EnvPool's MuJoCo engine and the four-target model from MO-Gymnasium.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - ID
     - Reward columns
   * - ``mo-reacher-v4``, ``mo-reacher-v5``
     - Proximity to each of four targets before applying one of nine
       discrete torque pairs
   * - ``deep-sea-treasure-v0``, ``deep-sea-treasure-concave-v0``,
       ``deep-sea-treasure-mirrored-v0``
     - Treasure value, time penalty
   * - ``four-room-v0``
     - Three types of collectibles. Reaching the exit rewards all three.
   * - ``fruit-tree-v0``
     - Six values of the leaf reached at ``depth`` 5, 6 or 7
   * - ``fishwood-v0``
     - Fish, wood
   * - ``resource-gathering-v0``
     - Attack penalty, gold, gems
   * - ``breakable-bottles-v0``
     - Time penalty, bottles delivered, change in litter penalty
   * - ``water-reservoir-v0``
     - Upstream flooding, irrigation deficit. Set ``nO=3`` to add
       the hydroelectric power deficit or ``nO=4`` to also include
       downstream flooding.
   * - ``minecart-v0``, ``minecart-rgb-v0``,
       ``minecart-deterministic-v0``
     - Two ores sold, fuel cost
   * - ``mo-supermario-v0``
     - Horizontal progress, time, death, coins, enemy score

Super Mario Bros.
-----------------

The wheel includes the native NES emulator. Supply a compatible local
cartridge with ``rom_path="/path/to/super-mario-bros-pixel.nes"``.
EnvPool also discovers the pixel cartridge from an existing installation
of ``gym-super-mario-bros==7.4.0``. The wheel contains no ROM.

The default task starts in World 1-1. An action is an eight-button
bit mask. For example, 130 runs right and 131 also jumps. The five
objectives use the upstream scale of 5/150. ``info["status"]`` uses
0 for small Mario, 1 for tall Mario and 2 for fireball Mario.

Rendering
---------

The 39 visual tasks support ``render_mode="rgb_array"`` and
``pool.render(env_ids=[1, 0])``. FishWood exposes the location and
elapsed steps as data. Its upstream renderer returns text.
The pairs below show EnvPool on the left and MO-Gymnasium on the
right after the same actions.

.. figure:: /_static/render_samples/mo-deep-sea.png
   :alt: Submarine approaching the treasure worth 19.6 in both renderers

   ``deep-sea-treasure-v0`` after 12 moves.

.. figure:: /_static/render_samples/mo-minecart.png
   :alt: A loaded cart returning to the depot in both renderers

   ``minecart-v0`` after mining both ores.

.. figure:: /_static/render_samples/mo-reacher.png
   :alt: Two-joint arm and its four targets in both renderers

   ``mo-reacher-v5`` after 11 torque commands.

Randomness and validation
-------------------------

The same EnvPool seed and actions reproduce a sequence of episodes.
Reacher v4 randomizes the velocities of three targets at reset.
In v5 all four targets start at rest. Each mining task randomizes the
orientation of the mine sprites once per environment. Its RGB
reset observation shows the empty cart at the depot.

The tests synchronize the initial MuJoCo state or highway traffic.
For LunarLander, Gymnasium builds its own terrain and lander from
the native height samples and launch force. During a rollout the
tests supply engine dispersion, event draws, reservoir inflow or
standard normal ore samples as needed.
The oracle independently updates the state, computes rewards and
decides when the episode ends. Separate native tests check the
randomized components, outcome frequencies and replay across resets.
