Crafter
========

In `Crafter 1.8.3 <https://github.com/danijar/crafter/tree/e04542a2159f1aad3d4c5ad52e8185717380ee3a>`_,
the player explores a new world each episode, gathers resources,
makes tools and survives the night. Both tasks have 17 discrete actions
and 22 achievements.

.. list-table::
   :header-rows: 1

   * - Task
     - Alias
     - Reward returned by ``step``
   * - ``CrafterReward-v1``
     - ``Crafter/Reward-v1``
     - One point for a step that unlocks any new achievement, plus the
       change in health divided by ten
   * - ``CrafterNoReward-v1``
     - ``Crafter/NoReward-v1``
     - Zero

Both tasks report the original reward in ``info["reward"]``.
Use ``info["achievements"]`` to count repeated successes and
``info["inventory"]`` to inspect supplies and player status.

.. code-block:: python

    import envpool
    import numpy as np

    pool = envpool.make_gymnasium(
        "CrafterNoReward-v1", num_envs=4, seed=32, render_mode="rgb_array"
    )
    obs, info = pool.reset()
    obs, reward, terminated, truncated, info = pool.step(
        np.array([1, 2, 3, 4], dtype=np.int32)
    )
    wood = info["inventory"]["wood"]
    frames = pool.render(env_ids=[0, 3])
    pool.close()

World and observation
---------------------

The default ``area=(64, 64)`` sets the map dimensions. The player starts
at the center facing down. ``info["player_pos"]`` gives the coordinates
``(x, y)`` in the full map ``info["semantic"]``, which uses that same
axis order. A creature or other object takes the place of the material
beneath it in this map.

The ``view=(9, 9)`` window includes two inventory rows by default.
``size=(64, 64)`` sets the RGB image dimensions. All three pairs use
width first. A single integer for ``view`` or ``size`` sets both axes.
Each observation is a ``uint8`` image in
``(height, width, 3)`` order. The renderer centers whole tiles and
pads spare pixels with black. Each tile needs at least two pixels on
each axis, and the inventory must leave at least one row for the world.

Death terminates the episode with zero discount. The default
``max_episode_steps=10000`` truncates play with a discount of one if
the player survives. The next step resets the finished slot.

Relationship to Craftax Classic
-------------------------------

Crafter and :doc:`Craftax Classic <craftax>` share native player actions,
survival timers, textures and rendering code. Crafter generates terrain
with OpenSimplex noise and updates nearby creatures in turn. Plants ripen
after 301 active updates. Building a furnace costs four stones in Crafter
and one in Classic. Classic also has a different observation format.

The C++ extension runs without Python game dependencies. Replaying a seed
and actions on the same build reproduces the native trajectory. Both games
use their own random generators. On shared terrain the tests collect wood,
place a table and unlock ``make_wood_pickaxe``. The farming scenario
synchronizes the sapling count once before planting. The two games advance
combat independently. The tests compare health and rewards on two zombie
hits, the five turns in contact between them and the impact of a skeleton's
arrow.

During exploration the tests and comparison images align roaming creatures
by position outside combat. The image generator stops before an enemy can
attack. Other checks cover terrain, movement, population changes, drops
and lighting.

.. figure:: /_static/render_samples/crafter_official_compare.png
   :alt: Crafter at reset and during exploration in EnvPool and the official game

   Each pair shows EnvPool on the left and official Crafter on the right
   with ``size=(216, 216)``.

Regenerate the image with the test build, which exposes the terrain under
objects. The comparison allows one RGB level for rounding during lighting
and compositing.

.. code-block:: bash

   bazel run --config=test //scripts:render_compare -- \
     --family=crafter --seed=32 --columns=2 --max-ignored-abs-diff=1 \
     --source-width=216 --source-height=216 --tile-width=216 --tile-height=216
