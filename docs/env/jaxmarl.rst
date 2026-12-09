JaxMARL
========

EnvPool runs the base games from
`JaxMARL 0.2.0 <https://github.com/bold-lab-ai/JaxMARL/tree/v0.2.0>`_
in C++. Playing them requires no JAX installation, model downloads, or
game assets. The optional MABrax backend and the separate JaxRobotarium
package are outside this collection.

The ``JaxMARL/`` IDs use the upstream game and scenario names. Eight
particle games and Hanabi use existing EnvPool IDs, listed below. You can
list the new IDs with ``[t for t in envpool.list_all_envs() if
t.startswith("JaxMARL/")]``.

SMAX
----

SMAX simulates two squads on a 32 by 32 battlefield. It runs independently
of StarCraft II. Use ``JaxMARL/HeuristicEnemySMAX`` to control the allies
against a built-in opponent. Use ``JaxMARL/SMAX`` to control both squads.
Both default to five marines per side. Append a map name to select its
rosters, or set ``num_allies`` and ``num_enemies`` on the bare ID.

.. code-block:: python

    import envpool
    import numpy as np

    pool = envpool.make_gymnasium(
        "JaxMARL/HeuristicEnemySMAX/3m", num_envs=2, seed=7,
        render_mode="rgb_array",
    )
    rng = np.random.default_rng(7)
    obs, info = pool.reset()
    for _ in range(16):
        mask = info["players"]["action_mask"]  # (6, 8)
        moves = np.array([rng.choice(np.flatnonzero(row)) for row in mask])
        obs, reward, terminated, truncated, info = pool.step(moves)
    frames = pool.render([1, 0])               # (2, 640, 640, 3)
    pool.close()

Each match contributes one row per controlled unit, allies first.
``info["players"]["env_id"]`` identifies the match and
``info["players"]["id"]`` identifies the unit. Dead units keep their rows
and have zero observations. Use ``info["players"]["terminated"]`` to
reset a dead unit's recurrent state. It still earns its team's rewards.
``terminated`` and ``truncated`` apply to the match. With ``make_dm``,
every unit keeps a discount of 1 until a squad is eliminated, when all
discounts become 0. A time limit alone leaves them at 1.

The default time limit is 101 actions, since the upstream simulation checks
the previous step count. The next step of a finished match resets it.

Both modes accept the same 14 maps.

* Equal squads include ``3m``, ``8m``, ``25m``, ``2s3z`` and ``3s5z``.
* Unequal squads include ``5m_vs_6m``, ``10m_vs_11m``, ``27m_vs_30m``,
  ``3s5z_vs_3s6z``, ``3s_vs_5z`` and ``6h_vs_8z``.
* ``smacv2_5_units``, ``smacv2_10_units`` and ``smacv2_20_units``
  sample matching rosters and mirrored or surrounding formations.

Actions 0 through 4 mean north, east, south, west and wait. Attack actions
start at 5. Ally target indices run forward through the enemy squad. Enemy
target indices run backward through the allies. The mask excludes padding
on unequal teams. With ``action_type="continuous"``, supply four values
in [0, 1] for target selection probability, movement probability, radius
and angle in turns.

The default observation has 13 features per other unit and 10 for the
acting unit. ``observation_type="conic"`` groups other units into 32
angular sectors with two slots each. ``info["world_state"]`` contains
10 features for each unit followed by its team's and type's indices in
two separate arrays. Set ``see_enemy_actions=False`` to hide opponents'
previous controls from local observations. ``use_self_play_reward=True``
selects win/loss rewards. Other options include ``won_battle_bonus``,
``walls_cause_death``, ``enemy_shoots`` and ``attack_mode`` (closest or random).

Upstream ``LearnedPolicyEnemySMAX`` takes a user-supplied policy and
parameters. Use the two-sided ``SMAX`` ID and feed the policy's actions
into the enemy rows of each match. Both squads use the same action type.
Policy inference stays with the caller.

The images on this page show EnvPool on the left and JaxMARL on the right
at matching game states. Here both views are cropped to the combat area
after six actions in ``3s5z``.

.. image:: ../_static/render_samples/jaxmarl-smax.png
   :alt: Two squads exchanging fire
   :width: 492px

Reusing particle games and Hanabi
---------------------------------

For the following :doc:`mpe2` tasks, set ``max_episode_steps=26`` for
JaxMARL's default horizon. Tag and World Comm also use
``landmark_range=1.0``. Set ``continuous_actions=True`` for World Comm.

.. csv-table::
   :header: "JaxMARL name", "EnvPool ID"

   ``MPE_simple_v3``, ``MPE2/Simple-v3``
   ``MPE_simple_tag_v3``, ``MPE2/SimpleTag-v3``
   ``MPE_simple_world_comm_v3``, ``MPE2/SimpleWorldComm-v3``
   ``MPE_simple_spread_v3``, ``MPE2/SimpleSpread-v3``
   ``MPE_simple_speaker_listener_v4``, ``MPE2/SimpleSpeakerListener-v4``
   ``MPE_simple_push_v3``, ``MPE2/SimplePush-v3``
   ``MPE_simple_adversary_v3``, ``MPE2/SimpleAdversary-v3``
   ``MPE_simple_reference_v3``, ``MPE2/SimpleReference-v3``

Five games share the MPE2 engine and renderer but differ in rules.

* ``JaxMARL/MPE_simple_crypto_v3`` orders the players Eve, Alice, Bob.
  The goal and key use 255 for the selected color. This changes the
  squared-error reward. Shorter observations use the usual MPE2 padding.
* ``JaxMARL/MPE_simple_facmac_v1`` uses three hunters and one
  computer-controlled prey. The ``MPE_simple_facmac_3a_v1``,
  ``MPE_simple_facmac_6a_v1`` and ``MPE_simple_facmac_9a_v1`` variants
  under the same prefix use a different prey policy and one prey per three
  hunters. Supply five continuous controls per row, including placeholders
  for the prey. The prey policy supplies their movement.

For ``hanabi``, use ``PettingZoo/Classic/Hanabi-v5`` with
``observation_type="v0_belief"``. This weights each possible card by its
remaining count after public discards and plays. To match JaxMARL's hand
size, keep the default of 5 for two or three players and set ``hand_size=4``
for ``players=4`` or ``players=5``. Use the :doc:`pettingzoo`
turn-based interface and act for ``info["current_player"]``. Omit the
upstream no-op for inactive seats. The final turn returns the updated
observation and an empty action mask. If cards remain, the player draws
a replacement even after losing the last life or completing all the
fireworks. This draw advances the match's random stream, so later resets
can deal different hands from the other observation modes. Replaying the
same seed and moves in ``v0_belief`` reproduces those hands.

Overcooked
----------

The bare ``JaxMARL/overcooked`` and ``JaxMARL/overcooked_v2`` IDs select
``cramped_room``. Append the layout name to select one of five original
kitchens or 23 V2 kitchens. Most have two chefs. V2's ``long_room`` has
one. The default horizon is 400 steps. Player observations are tile planes
with channels last. ``info["shaped_reward"]`` is separate from the shared
delivery reward.

Actions 0 through 3 mean up, down, right and left in the original game.
In V2 they mean right, down, left and up. Action 4 waits and 5 interacts.
Both games support ``random_reset``. V2 also supports
``random_agent_positions``, ``agent_view_size``,
``start_cooking_interaction``, ``negative_rewards``,
``sample_recipe_on_delivery`` and ``indicate_successful_delivery``.

.. image:: ../_static/render_samples/jaxmarl-overcooked.png
   :alt: Two chefs preparing a meal in the cramped kitchen
   :width: 498px

JaxNav
------

``JaxMARL/jaxnav`` samples an 11 by 11 map, starts and goals for two
robots. Set ``num_agents`` to change the population. The 18 named
evaluation courses, such as ``JaxMARL/jaxnav/CircleCross``, have fixed
starts, goals and populations. All use upstream's ``Grid-Rand-Poly``
polygon robots. The circular backend selected by the upstream singleton
helper has no collision implementation for stepping these courses.

Actions are forward and angular velocity. ``act_type="Discrete"`` uses
15 predefined controls. Observations include ``lidar_num_beams`` range
readings (200 by default), velocity, goal distance and direction, and
the reward sharing weight. ``rew_lambda``, ``share_only_sparse`` and
``evaporating`` control reward sharing and what happens to finished
robots. The default horizon is 500 steps. ``GoalR``, ``MapC``,
``AgentC`` and ``TimeO`` in ``info`` report goals, wall contacts,
robot contacts and timeouts.

With ``evaporating=True``, a robot terminates when it reaches its goal or
collides. Otherwise all robots terminate together. In ``make_dm``, each
robot's discount drops to 0 when it terminates. Active robots keep a
discount of 1 at the time limit.

.. image:: ../_static/render_samples/jaxmarl-jaxnav.png
   :alt: Robots crossing a room to reach opposite goals
   :width: 652px

STORM, Coin Game and Switch Riddle
----------------------------------

``JaxMARL/storm``, ``JaxMARL/storm_2p`` and ``JaxMARL/storm_np`` share
board movement, resource collection and a configurable payoff matrix.
The first two have five actions and a separate inventory observation.
``storm_np`` has eight actions and a single observation array. Use
``storm_2p`` for a two-player payoff game. In 0.2.0 the two-player
``storm`` freezes the participants but overwrites the interaction reward
with zero. The image shows the board and inventory of ``storm_2p``.

.. image:: ../_static/render_samples/jaxmarl-storm.png
   :alt: Players and their inventories in the two-player game
   :width: 652px

``JaxMARL/coin_game`` has two players on a wrapping 3 by 3 board.
``cnn``, ``egocentric``, ``shared_rewards`` and ``payoff_matrix`` change
the views and incentives. Both Coin Game and STORM use
``num_inner_steps`` and ``num_outer_steps``. An inner boundary returns
the new board and sets ``info["inner_episode_done"]``.

.. image:: ../_static/render_samples/jaxmarl-coin.png
   :alt: The two players and their coins on a three by three board
   :width: 332px

``JaxMARL/switch_riddle`` selects one of ``num_agents`` players to enter
a room. Only that player's action matters. Actions 0, 1 and 2 leave
the bulb alone, toggle it or declare that everyone has visited. A
declaration ends the game. The time limit is ``4 * num_agents - 6``.
This game has no RGB renderer.

Reproducibility
---------------

Recreating a pool with the same seed and actions reproduces its matches.
EnvPool uses its native random streams. The tests compare transitions
against JaxMARL after sharing sampled inputs such as SMAX shot timers and
FACMAC prey candidates. Separate tests check sampling and uninterrupted
native rollouts. Scenario tables are generated from the pinned upstream
registries.
