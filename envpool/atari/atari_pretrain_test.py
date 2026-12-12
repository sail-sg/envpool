# Copyright 2021 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evaluate the online networks from the Tianshou QR-DQN checkpoints."""

from pathlib import Path

import numpy as np
import torch
from absl import logging
from absl.testing import absltest
from torch import nn

import envpool.atari.registration  # noqa: F401
from envpool.registration import make_gym


def _network(task: str, actions: int) -> nn.Sequential:
    net = nn.Sequential(
        nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3),
            nn.ReLU(),
            nn.Flatten(),
        ),
        nn.Linear(64 * 7 * 7, 512),
        nn.ReLU(),
        nn.Linear(512, actions * 200),
    )
    path = Path("envpool/atari") / f"policy-{task.lower()}.pth"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict({
        key.removeprefix("model.net."): value
        for key, value in checkpoint.items()
        if key.startswith("model.net.")
    })
    return net.eval()


class _AtariPretrainTest(absltest.TestCase):
    @torch.inference_mode()
    def eval_qrdqn(self, task: str, minimum_score: float) -> None:
        env = make_gym(f"{task}-v5", num_envs=10, seed=0)
        actions = int(env.action_space.n)
        net = _network(task, actions)
        rng = np.random.RandomState(0)
        obs, info = env.reset()
        ids = info["env_id"]
        reward = np.zeros(len(ids))
        for _ in range(env.config["max_episode_steps"]):
            if rng.rand() < 5e-3:
                act = rng.randint(actions, size=len(ids))
            else:
                quantiles = net(torch.as_tensor(obs, dtype=torch.float32))
                act = (
                    quantiles.view(-1, actions, 200).mean(-1).argmax(-1).numpy()
                )
            obs, rew, terminated, truncated, info = env.step(act, ids)
            ids = info["env_id"]
            reward[ids] += rew
            active = ~(terminated | truncated)
            obs, ids = obs[active], ids[active]
            if not len(ids):
                break
        self.assertLen(ids, 0)
        logging.info("Mean reward of %s = %f", task, reward.mean())
        self.assertGreaterEqual(reward.mean(), minimum_score)

    def test_pong(self) -> None:
        self.eval_qrdqn("Pong", 20)

    def test_breakout(self) -> None:
        self.eval_qrdqn("Breakout", 360)


if __name__ == "__main__":
    absltest.main()
