WujiHand
========

EnvPool supports the three training tasks in
`wuji-mjlab v2026.12.8 <https://github.com/wuji-technology/wuji-mjlab/tree/v2026.12.8>`_.
They use :doc:`mjlab`'s native CPU simulator and renderer. The hand models
and physics graphs come with ``envpool-assets-mjlab``. Only PenSpin needs
an additional input, a group of recorded motions.

Each action contains 20 joint controls. Observations are dictionaries with
``policy`` and ``critic`` entries. The table gives vector lengths per hand.
Actions and observations use ``float32``. Each ID also works without ``-v0``.

.. csv-table::
   :header: "EnvPool ID", "Policy", "Critic", "Control rate", "Step limit"

   "``WujiHand_Reorient-v0``", 207, 413, 20 Hz, 1000
   "``WujiHand2_Reorient-v0``", 69, 413, 50 Hz, 2500
   "``WujiHand2_PenSpin-v0``", 155, 301, 50 Hz, 3000

.. code-block:: python

   import envpool
   import numpy as np

   env = envpool.make_gymnasium(
       "WujiHand2_Reorient-v0", num_envs=4, seed=7, render_mode="rgb_array"
   )
   obs, info = env.reset()
   action = np.zeros((4, 20), dtype=np.float32)
   obs, reward, terminated, truncated, info = env.step(action)
   frames = env.render(env_ids=[1, 0])
   env.close()

Cube reorientation
------------------

Turn a cube to a target orientation and hold it there. Success earns a
bonus and leads to a new target within the same episode. The hand holds
its rest pose for the first 0.4 seconds, then smooths the requested joint
offsets. The policy sees noisy joint angles, position errors, cube pose
and action history. The first hand stacks three frames per term. Hand 2
uses one. Both critics have additional motion, contact and dynamics data.
Each hand has its own geometry, gains, sensors and success timing.

The episode terminates if the cube stays outside the fingers long enough
or the simulation becomes unstable. Reaching the step limit truncates it.
These tasks use different hands, controls and rewards from
``LeapCubeReorient-v1`` in :doc:`mujoco_playground`.

Pen spinning
------------

Download the `official asset archive
<https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.8/wuji-mjlab-v2026.12.8-assets.zip>`_
and extract the ``pen_spin/data/rawdata/clips/03_continuous_multi_axis``
directory. Keep its ``index.json`` and nine ``clip_*.npz`` files together.
Pass the path to the index in ``motion_file``. EnvPool checks each clip's
SHA-256 and shares the decoded arrays across environments. You can also
use another single 50 Hz group in the same WUJI format. The wheels exclude
motion recordings and policy weights.

.. code-block:: python

   from pathlib import Path

   import envpool

   clips = Path("wuji-mjlab-v2026.12.8-assets/pen_spin/data/rawdata/clips")
   env = envpool.make_gymnasium(
       "WujiHand2_PenSpin-v0",
       motion_file=str(clips / "03_continuous_multi_axis" / "index.json"),
       num_envs=4,
       seed=7,
   )
   obs, info = env.reset()
   env.close()

Actions adjust the reference joint targets. The policy sees the reference,
joint measurements and a delayed, noisy estimate of the pen's endpoints.
Tracking rewards use the hand pose, pen position and shaft direction. The
episode terminates for position error above 5 cm, shaft direction error of
at least 60 degrees or unstable physics. A clip ending or a step limit
truncates the episode. A pure truncation keeps the ``dm_env`` discount at 1.

Reproducibility and validation
------------------------------

Each environment has its own random stream, training progress and
curriculum state. This includes PenSpin's adaptive start-frame sampling.
The training horizons follow the pinned WUJI runners. WUJI aggregates
curriculum updates over a training batch. EnvPool updates them per slot,
so one slot's resets cannot change the training progress of another.

The tests transfer sampled model parameters, starting poses and goals to
the official CPU tasks. They compare each transition from the same
integrator state, including motor targets, clean observations, rewards
and both episode flags. Separate checks cover reference placement, reset
variation, multi-step replay and rendering. They check the sampled hand and
object properties independently. PenSpin's observed endpoints reveal both
the camera calibration change between episodes and the smaller frame jitter.
A second cube rollout uses a wider success threshold and postpones drops
to exercise the hold bonus, goal changes and disturbances on both hands.
One PenSpin training test shortens the wait before the first force pulse.
It checks force decay, the torque limit along the rotating pen shaft and
whether resets favor failed motion segments.

.. figure:: /_static/render_samples/mjlab-wuji.png
   :alt: Both WUJI hands with cubes and Hand 2 with a pen

   EnvPool (left) and WUJI (right) after the first control step.
