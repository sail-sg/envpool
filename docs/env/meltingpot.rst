Melting Pot
===========

EnvPool uses the :doc:`lab2d` engine for the 49
`substrates <https://github.com/google-deepmind/meltingpot/tree/v2.4.1/meltingpot/configs/substrates>`_
and 312
`scenarios <https://github.com/google-deepmind/meltingpot/tree/v2.4.1/meltingpot/configs/scenarios>`_
in Melting Pot 2.4.1. A substrate is a multiplayer game used for training.
A scenario specifies the roles, the seats under evaluation (focal players)
and the possible background policies for the remaining seats.

Training
--------

Prefix an upstream name with ``MeltingPot/``. Use ``envpool.list_all_envs()``
to find all registered names, including the numbered scenarios.

.. code-block:: python

    import envpool
    import numpy as np

    pool = envpool.make_gymnasium("MeltingPot/clean_up", num_envs=4, seed=42)
    obs, info = pool.reset()
    players = info["players"]
    actions = np.zeros(len(players["id"]), dtype=np.int32)
    obs, rewards, terminated, truncated, info = pool.step(actions)
    pool.close()

The four matches above have seven players each. Each of the 28 action
indices selects one entry in the upstream action set. Rewards and
observations have the same player order. Termination and truncation are
per match, as in Lab2D. In asynchronous mode, send actions with the match
IDs from the batch you received.

``obs`` contains ``RGB``, the game's individual channels and
``COLLECTIVE_REWARD``, the sum of all players' rewards in the match.
Use ``render_mode="rgb_array"`` and ``pool.render(env_ids)`` to get
``WORLD.RGB`` once per match. This avoids copying the world frame to
every player on every step.

Each substrate uses its default roles. ``roles`` can also select a role
assignment from one of that substrate's scenarios. The pinned builders
provide 68 distinct assignments across the collection. Arbitrary custom
assignments and game scripts are outside this catalog. In ``coins``, each
match retains its sampled board dimensions and color pair across resets.

Evaluation
----------

A scenario uses fixed roles. The native pool takes **joint actions** for
all seats, including background players. Each reset samples a background
policy independently for each non-focal seat. In Gymnasium,
``info["players"]["bot_id"]`` is -1 for focal players. Otherwise it
indexes ``pool.config["bots"][seat]``. Only the scenario's permitted
channels appear in ``obs``. Additional individual channels needed by bots
appear in ``info["background"]`` with zeros in focal rows.

For an evaluation with the official opponents, install
`dm-meltingpot 2.4.1 <https://pypi.org/project/dm-meltingpot/2.4.1/>`_
in the evaluator's Python environment. Its installer downloads the trained
models. Pass ``bot.build`` to ``ScenarioBots`` and supply only focal actions.
The example evaluates a policy that always takes action 0.

.. code-block:: python

    import envpool
    import numpy as np
    from envpool.lab2d.policies import ScenarioBots
    from meltingpot import bot

    pool = envpool.make_dm("MeltingPot/coins_0", seed=7)
    ts = pool.reset()
    focal = ts.observation.players.bot_id < 0
    returns = np.zeros(focal.sum())
    with ScenarioBots(pool, bot.build) as bots:
        while not ts.last()[0]:
            actions = np.zeros(focal.sum(), dtype=np.int32)
            ts = pool.step(bots.actions(ts, actions))
            returns += ts.reward[focal]
    pool.close()

The ``dm_env`` observation also carries match metadata and bot inputs.
Feed only the permitted observation channels from focal rows to the policy
being evaluated. ``ScenarioBots`` loads policies on demand, keeps separate
recurrent state for each seat in each match and closes the policies on
context exit. EnvPool's seed controls the game and the choice of bots.
The external policies control their own randomness.

The wheel includes the game scripts and generated settings. Training and
joint-action play have no TensorFlow or model dependency. One fix to the
upstream factory script initializes the hopper's declared waiting state.
Without it, delivering a cube can abort the Lab2D process.

World views
-----------

Each pair shows EnvPool on the left and Melting Pot on the right after
40 steps with the same inputs.

.. image:: ../_static/render_samples/meltingpot-cleanup.png
   :alt: Clean Up in EnvPool and Melting Pot
   :width: 732px

.. image:: ../_static/render_samples/meltingpot-cooking.png
   :alt: Collaborative Cooking in EnvPool and Melting Pot
   :width: 672px

.. image:: ../_static/render_samples/meltingpot-territory.png
   :alt: Territory in EnvPool and Melting Pot
   :width: 688px
