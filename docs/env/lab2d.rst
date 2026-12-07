DeepMind Lab2D
==============

EnvPool runs the built-in games from
`Lab2D 1.0.2 <https://github.com/google-deepmind/lab2d/tree/release_v1.0.2/dmlab2d/lib/game_scripts/levels>`_
through its native C API. Each match has its own Lua VM. The same engine
runs :doc:`meltingpot`. Games with similar names in the two collections
can have different maps, rules, player views and action sets.

Games and controls
------------------

The default is one player. Set ``num_players`` to add players to each
match. The three multiplayer games take a vector of integer controls per
player in the order given by ``pool.config["level"].controls``. The
Gymnasium action space gives the range of each control. In the two
single-player games, ``MOVE`` is a single integer. Values 0 through 4
mean stay, north, east, south and west.

.. csv-table::
   :header: "ID", "Players", "Controls"

   ``Lab2D/chase_eat``, 1, ``MOVE``
   ``Lab2D/pushbox``, 1, ``MOVE``
   ``Lab2D/clean_up``, 1–20, ``move turn fireClean fireFine``
   ``Lab2D/commons_harvest``, 1–20, ``move turn zap``
   ``Lab2D/commons_harvest:probabilistic_apples``, 1–20, ``move turn zap``
   ``Lab2D/running_with_scissors``, 1–15, ``move turn fireZap``
   ``Lab2D/running_with_scissors:debug``, 1–2, ``move turn fireZap``
   ``Lab2D/running_with_scissors:no_paper``, 1–15, ``move turn fireZap``
   ``Lab2D/running_with_scissors:no_rock``, 1–15, ``move turn fireZap``
   ``Lab2D/running_with_scissors:no_scissors``, 1–15, ``move turn fireZap``

Player views and world frames
-----------------------------

.. code-block:: python

    import envpool
    import numpy as np

    pool = envpool.make_gymnasium(
        "Lab2D/commons_harvest", num_envs=2, num_players=5,
        render_mode="rgb_array", seed=5,
    )
    obs, info = pool.reset()
    actions = np.stack([pool.action_space.sample() for _ in info["players"]["id"]])
    obs, rewards, terminated, truncated, info = pool.step(actions)
    views = obs["RGB"]                 # (10, 88, 88, 3)
    worlds = pool.render([1, 0])       # (2, 208, 224, 3)
    pool.close()

Observations and rewards have one row per player. ``info["players"]["env_id"]``
identifies the match and ``info["players"]["id"]`` the zero-based seat.
The two end flags have one row per match. The game's own ending is a
termination. A shorter ``max_episode_steps`` truncates the match. The
next step of a finished match starts a new episode.

``RGB`` is a byte image with channels last. Other observations include
``LAYER`` and, depending on the game, ``STEPS``, ``POSITION``,
``CONTRIB`` or ``INVENTORY``. Global counters and text maps are in
``info["WORLD"]`` or ``info["GLOBAL"]``. Decode a row of ``TEXT`` with
``row.tobytes().decode("ascii")``. The ``dm_env`` API includes these
fields in the observation. XLA is unavailable for both collections because
the channel types and shapes are determined by the game at load time.

The five-player harvest below shows EnvPool on the left and Lab2D on the
right after 23 steps.

.. image:: ../_static/render_samples/lab2d-harvest.png
   :alt: Five players harvesting apples in EnvPool and Lab2D
   :width: 684px
