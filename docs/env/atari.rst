Atari
=====

We use ``ale_py==0.12.1`` as the codebase.
See https://github.com/Farama-Foundation/Arcade-Learning-Environment/tree/v0.12.1


Render Compare
--------------

Representative first-frame compares for Atari tasks that support rendering. In
each panel, EnvPool is on the left and the exact raw-RGB oracle used by the
test suite is on the right.

.. image:: ../_static/render_samples/atari_oracle_compare.png
    :width: 900px
    :align: center


Env Wrappers
------------

By default, reset runs 1–30 startup frames. If FIRE is available, the
last startup action is FIRE. Each step repeats your action for up to
four game frames. For each pixel, EnvPool keeps the brighter value
from the last two grayscale frames. If the game ends early, it uses
the final frame alone. It resizes the result to 84 × 84 using area
interpolation. The policy sees the four most recent images in order. See
`issue #14 <https://github.com/sail-sg/envpool/issues/14>`_
for the history of these settings.

EnvPool resizes the full ALE screen. For example, you can still see the
bottom exit in Adventure at 84 × 84. If you leave the render dimensions
unset, ``render()`` gives you the native RGB frame, 250 × 160 for Adventure.

.. note::

    A policy trained on EnvPool 1.3.0 has only seen the top 210 rows.
    This affects the 13 taller games marked under `Available Tasks`_.
    Observation shapes are unchanged, but even objects within those
    rows will appear at different heights in a resized image.

    To replay a policy trained on the old default observations, set
    ``img_width=160`` and ``img_height`` to the listed native height.
    Take ``obs[..., :210, :]`` and resize each plane to 84 × 84 with
    ``cv2.INTER_AREA``. The frames are already pooled and stacked.


Options
-------

* ``task_id (str)``: see available tasks below;
* ``num_envs (int)``: how many environments you would like to create;
* ``batch_size (int)``: the expected batch size for return result, default to
  ``num_envs``;
* ``num_threads (int)``: the maximum thread number for executing the actual
  ``env.step``, default to ``batch_size``;
* ``seed (int | Sequence[int])``: the environment seed. When a sequence is
  provided, it must contain exactly one seed per environment. Default to
  ``42``;
* ``max_episode_steps (int)``: the maximum number of steps for one episode,
  default to ``27000``, which corresponds to 108000 frames or roughly 30
  minutes of game-play (`Hessel et al. 2018, Table 3
  <https://arxiv.org/pdf/1710.02298.pdf>`_) at four frames per step;
* ``img_height (int)``: the desired observation image height, default to
  ``84``;
* ``img_width (int)``: the desired observation image width, default to ``84``;
* ``stack_num (int)``: the number of frames to stack for a single observation,
  default to ``4``;
* ``gray_scale (bool)``: whether to use gray scale env wrapper, default to
  ``True``;
* ``mode (int)``: the ALE game mode to use, default to ``-1`` which keeps the
  game's built-in default mode;
* ``difficulty (int)``: the ALE game difficulty to use, default to ``-1``
  which keeps the game's built-in default difficulty;
* ``frame_skip (int)`` repeats the action for up to this many frames
  (default ``4``). The last two frames are max-pooled. With one frame or
  an early game-over, the observation uses the final frame.
* ``noop_max (int)``: the maximum number of no-op action being executed when
  calling a single ``env.reset``, default to ``30``;
* ``episodic_life (bool)`` ends the episode on loss of a life. If the game
  can continue, automatic reset keeps the remaining lives and the elapsed
  game steps. Explicit reset starts a new game. Defaults to ``False``.
* ``zero_discount_on_life_loss (bool)`` sets the dm_env discount to zero
  even if a lost life does not end the episode. Defaults to ``False``.
* ``reward_clip (bool)``: whether to change the reward to ``sign(reward)``,
  default to ``False``;
* ``repeat_action_probability (float)``: the action repeat probability in ALE
  configuration, default to 0 (no action repeat to perform deterministic
  result);
* ``use_inter_area_resize (bool)``: whether to use ``cv::INTER_AREA`` for
  image resize, default to ``True``.
* ``use_fire_reset (bool)``: whether to use ``fire-reset`` wrapper, default to
  ``True``.
* ``full_action_space (bool)``: whether to use full action space of ALE of 18
  actions, default to ``False``.

Gymnasium reports the step limit as ``truncated`` independently of
``terminated``. Both are true when the episode ends on the last allowed
step. ``info["terminated"]`` reports only an actual ALE game-over. In
dm_env a time limit alone gives a LAST step with discount 1. Game-over and
episodic life loss give a LAST step with discount 0.


Observation Space
-----------------

The observation image size should be ``(stack_num, img_height, img_width)``,
``(4, 84, 84)`` by default. For a single frame, it has been gray-scaled and
resized inside the c++ code.


Action Space
------------

By default each game uses its minimal set of discrete actions.
Set ``full_action_space=True`` to use all 18 ALE actions.

All single-player IDs also accept ``continuous=True``. The action is a
``float32`` vector ``[radius, angle, fire]``. Radius and fire range from
0 to 1. The angle ranges from :math:`-\pi` to :math:`\pi` radians,
with zero pointing right and :math:`\pi/2` pointing up.

As in `ALE <https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.12.1/src/ale/python/env.py>`_,
horizontal and vertical stick components select from all 18 actions.
A component must exceed ``continuous_action_threshold`` in magnitude to
engage. Fire must exceed the same threshold, which defaults to 0.5.
Paddle games such as Breakout also use the radius to control movement speed.
EnvPool clips the radius to the range from 0 to 1 and rejects non-finite
actions before stepping any game in the batch.

.. code-block:: python

    import envpool
    import numpy as np

    env = envpool.make_gymnasium("Breakout-v5", continuous=True)
    env.reset()
    env.step(np.array([[0.7, 0.0, 1.0]], dtype=np.float32))


Playing from raw frames
-----------------------

To match ALE's ``MontezumaRevengeNoFrameskip-v4`` in EnvPool, use the
existing ID and request one full-color frame per step.

.. code-block:: python

    import envpool

    env = envpool.make_gymnasium(
        "MontezumaRevenge-v5",
        frame_skip=1,
        stack_num=1,
        gray_scale=False,
        img_height=210,
        img_width=160,
        noop_max=0,
        use_fire_reset=False,
        max_episode_steps=108000,
    )
    obs, _ = env.reset()
    assert obs.shape == (1, 3, 210, 160)
    env.close()

You can also use these settings with ``Pong-v5``, ``Breakout-v5``,
``Bowling-v5``, ``Enduro-v5``, ``Qbert-v5``, ``MsPacman-v5``, ``Seaquest-v5``,
``SpaceInvaders-v5`` and ``HauntedHouse-v5``. These games all have a 210 × 160 screen.
You choose the very first action. The step limit keeps the same 30 minutes
of game time at one frame per step.

`See how this affects scores and level progress
<https://github.com/sail-sg/envpool/blob/main/examples/heuristic/atari.md>`_.
To run the RGB player, try
``python examples/heuristic MontezumaRevenge-v5 --raw --episodes 1``.

Available Tasks
---------------

Unless marked, the native screen has 210 rows.

* ``Adventure-v5`` (250 rows)
* ``AirRaid-v5`` (250 rows)
* ``Alien-v5``
* ``Amidar-v5``
* ``Assault-v5``
* ``Asterix-v5``
* ``Asteroids-v5``
* ``Atlantis-v5``
* ``Atlantis2-v5``
* ``Backgammon-v5``
* ``BankHeist-v5``
* ``BasicMath-v5``
* ``BattleZone-v5``
* ``BeamRider-v5``
* ``Berzerk-v5``
* ``Blackjack-v5``
* ``Bowling-v5``
* ``Boxing-v5``
* ``Breakout-v5``
* ``Carnival-v5`` (214 rows)
* ``Casino-v5``
* ``Centipede-v5``
* ``ChopperCommand-v5``
* ``CrazyClimber-v5``
* ``Crossbow-v5``
* ``Darkchambers-v5``
* ``Defender-v5``
* ``DemonAttack-v5``
* ``DonkeyKong-v5``
* ``DoubleDunk-v5``
* ``Earthworld-v5``
* ``ElevatorAction-v5``
* ``Enduro-v5``
* ``Entombed-v5``
* ``Et-v5``
* ``FishingDerby-v5``
* ``FlagCapture-v5``
* ``Freeway-v5``
* ``Frogger-v5``
* ``Frostbite-v5``
* ``Galaxian-v5``
* ``Gopher-v5``
* ``Gravitar-v5``
* ``Hangman-v5``
* ``HauntedHouse-v5``
* ``Hero-v5``
* ``HumanCannonball-v5``
* ``IceHockey-v5``
* ``Jamesbond-v5``
* ``JourneyEscape-v5`` (230 rows)
* ``Kaboom-v5``
* ``Kangaroo-v5``
* ``KeystoneKapers-v5`` (250 rows)
* ``KingKong-v5`` (250 rows)
* ``Klax-v5`` (250 rows)
* ``Koolaid-v5``
* ``Krull-v5``
* ``KungFuMaster-v5``
* ``LaserGates-v5`` (250 rows)
* ``LostLuggage-v5``
* ``MarioBros-v5``
* ``MiniatureGolf-v5``
* ``MontezumaRevenge-v5``
* ``MrDo-v5`` (250 rows)
* ``MsPacman-v5``
* ``NameThisGame-v5``
* ``Othello-v5``
* ``Pacman-v5`` (250 rows)
* ``Phoenix-v5``
* ``Pitfall-v5``
* ``Pitfall2-v5``
* ``Pong-v5``
* ``Pooyan-v5`` (220 rows)
* ``PrivateEye-v5``
* ``Qbert-v5``
* ``Riverraid-v5``
* ``RoadRunner-v5``
* ``Robotank-v5``
* ``Seaquest-v5``
* ``SirLancelot-v5`` (250 rows)
* ``Skiing-v5``
* ``Solaris-v5``
* ``SpaceInvaders-v5``
* ``SpaceWar-v5`` (250 rows)
* ``StarGunner-v5``
* ``Superman-v5``
* ``Surround-v5``
* ``Tennis-v5``
* ``Tetris-v5``
* ``TicTacToe3d-v5``
* ``TimePilot-v5``
* ``Trondead-v5``
* ``Turmoil-v5``
* ``Tutankham-v5``
* ``UpNDown-v5``
* ``Venture-v5``
* ``VideoCheckers-v5``
* ``VideoChess-v5``
* ``VideoCube-v5``
* ``VideoPinball-v5``
* ``WizardOfWor-v5``
* ``WordZapper-v5``
* ``YarsRevenge-v5``
* ``Zaxxon-v5``
