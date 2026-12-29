# Copyright 2026 Garena Online Private Limited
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

"""Play one complete 2018 speedrun.

The archived SDK example shares only the framebuffer, mapped read-only
here. One byte means there's another frame ready. Signal the chosen
buttons before allowing the SDK to write another image to the buffer.
"""

import json
import mmap
import socket
import sys
import time
from pathlib import Path

import numpy as np

from .runner import CIG2018


def play(screen_fd: int, channel_fd: int) -> None:
    """Respond to each image until the referee ends the game."""
    player = CIG2018()
    cfg = str(Path(__file__).with_name("contestant.cfg"))
    with (
        socket.socket(fileno=channel_fd) as channel,
        mmap.mmap(screen_fd, 0, access=mmap.ACCESS_READ) as pixels,
    ):
        image: np.ndarray = np.ndarray((3, 1080, 1920), np.uint8, buffer=pixels)
        channel.sendall(json.dumps(cfg).encode() + b"\n")
        step = 0
        while True:
            try:
                if not channel.recv(1):
                    return
            except (
                ConnectionResetError
            ):  # Referee ended game with a decision in flight.
                return
            start = time.process_time()
            try:
                action = player(image, step)
            except ValueError as exc:
                # The SDK may already have stopped reading at level end.
                raise ValueError(f"Decision {step}. {exc}") from exc
            response = (
                action.tolist(),
                player.dead,
                time.process_time() - start,
            )
            step += 1
            try:
                channel.sendall(json.dumps(response).encode() + b"\n")
            except (
                BrokenPipeError,
                ConnectionResetError,
            ):  # Level can end while we're thinking.
                break


if __name__ == "__main__":
    play(int(sys.argv[1]), int(sys.argv[2]))
