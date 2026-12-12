PettingZoo
==========

EnvPool runs all 38 games in the
`PettingZoo 1.28.0 registry <https://github.com/Farama-Foundation/PettingZoo/blob/1.28.0/pettingzoo/env_registry/__init__.py>`_
in C++. Each game accepts its EnvPool ID and the original PettingZoo ID.
For example, ``PettingZoo/Atari/Pong-v3`` and ``atari/pong-v3`` select
the same two-player game. The additional ``mpe/`` IDs registered by
:doc:`MPE2 <mpe2>` use its existing EnvPool bindings. The single-player :doc:`Atari <atari>` tasks
have their own IDs and image processing options. Both use the ROMs
in ``envpool-assets``. The four multiplayer-only cartridges live in
``pettingzoo/roms`` so they stay out of the single-player registry.

Playing a match
---------------

``num_envs`` counts independent matches. Observations and rewards have
one row per player. ``info["players"]["env_id"]`` identifies the match
for each row and ``info["players"]["id"]`` is the zero-based index in
PettingZoo's ``possible_agents`` order. A match keeps all its rows until
reset. Actions for eliminated players are ignored. Check
``info["players"]["terminated"]`` and ``info["players"]["truncated"]``
for individual players, and the two flags returned by ``step`` for
whole matches.

In synchronous mode, results follow the order of the submitted match
IDs, including when you step a subset of matches. After ``send()`` or
``async_reset()``, wait for ``recv()`` to return a match before rendering,
resetting or stepping it again. You can still use other idle matches.

**Parallel games** take one action per player per step. This applies to
Atari, Butterfly, SISL and Rock Paper Scissors. For example, four matches
of Pistonball have 80 piston controls and four global frames.

.. code-block:: python

    import envpool
    import numpy as np

    pool = envpool.make_gymnasium(
        "butterfly/pistonball-v6", num_envs=4, seed=32, render_mode="rgb_array"
    )
    obs, info = pool.reset()
    ids = info["players"]["env_id"]
    actions = np.zeros((len(ids), 1), dtype=np.float32)
    obs, reward, terminated, truncated, info = pool.step(
        {"players": {"env_id": ids, "action": actions}}, env_id=info["env_id"]
    )
    frames = pool.render(env_ids=[0, 3])
    pool.close()

**Turn-based games** take one action per match. One step advances just the
current player's turn. The remaining eight Classic games use this interface.
Read ``info["current_player"]`` and select that player's action mask.
This also works for poker, where all observers receive the actor's mask.

.. code-block:: python

    import envpool
    import numpy as np

    pool = envpool.make_gymnasium("classic/chess-v6", num_envs=4)
    obs, info = pool.reset()
    masks = info["players"]["action_mask"].reshape(4, 2, -1)
    legal = masks[np.arange(4), info["current_player"]]
    actions = legal.argmax(axis=1).astype(np.int32)
    obs, reward, terminated, truncated, info = pool.step(
        actions, env_id=info["env_id"]
    )
    pool.close()

The next step after a match ends resets that slot. There is no extra
``None`` turn for a dead player. Pass ``max_cycles`` to set a parallel
game's length. An explicit ``max_episode_steps`` takes precedence.
Multiwalker v10 truncates the remaining players at the cycle limit.
The v9 ID still treats the limit as a termination.

Games and defaults
------------------

The tables show per-player spaces. An integer in the action column is
the number of discrete choices. Continuous controls are ``float32``
vectors in ``[-1, 1]``. Each image below shows an EnvPool frame on the
left and the official frame after the same moves on the right.

Atari
~~~~~

The multiplayer Arcade Learning Environment runs the original cartridges
with two or four controllers. The default observation is the full RGB
screen. Use ``obs_type="grayscale_image"`` for one channel or
``obs_type="ram"`` for 128 bytes. ``full_action_space=True`` enables all
18 actions. Game-specific options such as ``num_players`` and
``game_version`` select the cartridge mode.

.. csv-table::
   :header: "Task ID", "Players", "Observation", "Actions"
   :widths: 52 10 22 16

   ``PettingZoo/Atari/BasketballPong-v3``, 2, 210 × 160 × 3, 6
   ``PettingZoo/Atari/Boxing-v2``, 2, 210 × 160 × 3, 18
   ``PettingZoo/Atari/CombatPlane-v2``, 2, 256 × 160 × 3, 18
   ``PettingZoo/Atari/CombatTank-v2``, 2, 256 × 160 × 3, 18
   ``PettingZoo/Atari/DoubleDunk-v3``, 2, 210 × 160 × 3, 18
   ``PettingZoo/Atari/EntombedCompetitive-v3``, 2, 210 × 160 × 3, 18
   ``PettingZoo/Atari/EntombedCooperative-v3``, 2, 210 × 160 × 3, 18
   ``PettingZoo/Atari/FlagCapture-v2``, 2, 210 × 160 × 3, 10
   ``PettingZoo/Atari/Foozpong-v3``, 4, 210 × 160 × 3, 6
   ``PettingZoo/Atari/IceHockey-v2``, 2, 210 × 160 × 3, 18
   ``PettingZoo/Atari/Joust-v3``, 2, 210 × 160 × 3, 18
   ``PettingZoo/Atari/MarioBros-v3``, 2, 210 × 160 × 3, 18
   ``PettingZoo/Atari/MazeCraze-v3``, 2, 250 × 160 × 3, 18
   ``PettingZoo/Atari/Othello-v3``, 2, 210 × 160 × 3, 10
   ``PettingZoo/Atari/Pong-v3``, 2, 210 × 160 × 3, 6
   ``PettingZoo/Atari/Quadrapong-v4``, 4, 210 × 160 × 3, 6
   ``PettingZoo/Atari/SpaceInvaders-v2``, 2, 210 × 160 × 3, 6
   ``PettingZoo/Atari/SpaceWar-v2``, 2, 250 × 160 × 3, 18
   ``PettingZoo/Atari/Surround-v2``, 2, 210 × 160 × 3, 5
   ``PettingZoo/Atari/Tennis-v3``, 2, 210 × 160 × 3, 18
   ``PettingZoo/Atari/VideoCheckers-v4``, 2, 210 × 160 × 3, 5
   ``PettingZoo/Atari/VolleyballPong-v3``, 4, 210 × 160 × 3, 6
   ``PettingZoo/Atari/Warlords-v3``, 4, 210 × 160 × 3, 6
   ``PettingZoo/Atari/WizardOfWor-v3``, 2, 210 × 160 × 3, 9

.. image:: ../_static/render_samples/pettingzoo-warlords.png
   :alt: Warlords after 300 frames in EnvPool and PettingZoo
   :align: center

Butterfly
~~~~~~~~~

``continuous=False`` gives each piston three discrete controls.
Knights Archers Zombies supports ``obs_method`` values ``vector``,
``vector-masked``, ``vector-sequence`` and ``image``. Sequence observations
have trailing zero rows up to the maximum number of entities so that
different matches can share a batch. Image observations are local
512 by 512 RGB views.

.. csv-table::
   :header: "Task ID", "Players", "Observation", "Actions"
   :widths: 52 10 22 16

   ``PettingZoo/Butterfly/CooperativePong-v6``, 2, 280 × 480 × 3, 3
   ``PettingZoo/Butterfly/KnightsArchersZombies-v11``, 4, 27 × 5, 6
   ``PettingZoo/Butterfly/Pistonball-v6``, 20, 457 × 120 × 3, 1 continuous

.. image:: ../_static/render_samples/pettingzoo-pistonball.png
   :alt: Pistonball after 33 cycles in EnvPool and PettingZoo
   :align: center

Classic
~~~~~~~

Chess, Go, Connect Four and Tic Tac Toe share board logic with
:doc:`Pgx <pgx>`. Use the action numbers and observation planes of the
PettingZoo game. Chess and Go return boolean planes. Go uses simple ko
and ends after two passes. In Go v6 a tie scores zero for both players.
Go v5 still awards ties to White. For Hanabi, ``players`` sets the number of
hands and ``observation_type`` selects ``minimal``, ``card_knowledge``
or ``seer``. The additional ``v0_belief`` mode uses :doc:`jaxmarl`'s
card probabilities.

.. csv-table::
   :header: "Task ID", "Players", "Observation", "Actions"
   :widths: 52 10 22 16

   ``PettingZoo/Classic/Chess-v6``, 2, 8 × 8 × 111, 4672
   ``PettingZoo/Classic/ConnectFour-v3``, 2, 6 × 7 × 2, 7
   ``PettingZoo/Classic/Go-v6``, 2, 19 × 19 × 17, 362
   ``PettingZoo/Classic/Hanabi-v5``, 2, 658, 20
   ``PettingZoo/Classic/LeducHoldem-v4``, 2, 36, 4
   ``PettingZoo/Classic/RPS-v2``, 2, Scalar, 3
   ``PettingZoo/Classic/TexasHoldem-v4``, 2, 72, 4
   ``PettingZoo/Classic/TexasHoldemNoLimit-v6``, 2, 54, 5
   ``PettingZoo/Classic/TicTacToe-v3``, 2, 3 × 3 × 2, 9

.. image:: ../_static/render_samples/pettingzoo-chess.png
   :alt: Chess after eight moves of the Spanish opening
   :align: center

SISL
~~~~

Multiwalker shares the walker bodies, terrain and sensors with
:doc:`Box2D <box2d>`. Each walker also observes its neighbors and the
package the team carries. In Pursuit, ``n_pursuers`` controls the team
size and ``obs_range`` sets the side length of the local map.
Pursuit v6 accepts ``center_box_size=(width, height)`` in grid cells.
Use ``(0, 0)`` for an open map. Omitting it keeps the obstacle from v5.
Pursuit v6 draws square agents with a count in the center of each cell.
Pursuit v5 keeps the circular markers.
Both ID spellings remain available for the previous versions of Go,
Multiwalker and Pursuit.

.. csv-table::
   :header: "Task ID", "Players", "Observation", "Actions"
   :widths: 52 10 22 16

   ``PettingZoo/SISL/Multiwalker-v10``, 3, 31, 4 continuous
   ``PettingZoo/SISL/Pursuit-v6``, 8, 7 × 7 × 3, 5

.. image:: ../_static/render_samples/pettingzoo-multiwalker.png
   :alt: Three walkers carrying the package after 18 cycles
   :align: center

Validation
----------

The tests check the registry against PettingZoo and play every game
against its official implementation. Depending on the game, the tests
synchronize the initial deal, body positions or terrain, or replay
individual chance events such as a zombie spawn. The official games
compute their own moves, observations, rewards and endings. Separate
tests exercise native resets and rollouts across seeds and parallel
matches without synchronizing either game's state.
