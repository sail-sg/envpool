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

"""Enter one single-player speedrun with the ViZDoom 1.1.6 contestant SDK."""

import argparse
import json
import mmap
import os
import select
import socket
import subprocess
import tempfile
import typing
from collections import Counter
from pathlib import Path

import numpy as np
import vizdoom as vz


def play(
    game: vz.DoomGame,
    screen: np.ndarray,
    channel: socket.socket,
    replies: typing.BinaryIO,
    synchronous: bool,
) -> dict:
    """Hold buttons until the next decision. Never restart the match clock."""
    next_choice = missed = 0
    dead_intervals = []  # type: typing.List[typing.Tuple[int, typing.Optional[int]]]
    late = Counter()  # type: Counter[int]
    keys = [0.0] * len(game.get_available_buttons())
    previous = None
    was_dead = False
    due = None
    costs = []
    stamps = []
    while not game.is_episode_finished():
        s = game.get_state()  # type: typing.Optional[vz.GameState]
        if s is None:
            if game.is_episode_finished():
                break
            raise RuntimeError("No screen")
        tic = s.tic
        if tic != previous:
            if previous is not None:
                missed += max(0, tic - previous - 1)
            previous = tic
            if (
                due is not None
                and tic >= due
                and (synchronous or select.select([channel], [], [], 0)[0])
            ):
                response = replies.readline()
                if not response:
                    raise EOFError(
                        "Player disconnected during decision {}. "
                        "See player stderr.".format(len(stamps) - 1)
                    )
                keys, dead, elapsed = json.loads(response.decode())
                costs.append(elapsed)
                late[tic - due] += 1
                due = None
                # Timestamp the HUD frame that prompted this response.
                if dead and not was_dead:
                    dead_intervals.append((stamps[-1], None))
                elif was_dead and not dead:
                    dead_intervals[-1] = dead_intervals[-1][0], stamps[-1]
                was_dead = dead
            game.set_action(keys)
            if due is None and tic >= next_choice:
                if (
                    s.depth_buffer is not None
                    or s.labels_buffer is not None
                    or s.automap_buffer is not None
                    or (s.game_variables is not None and len(s.game_variables))
                ):
                    raise ValueError("Expected RGB only")
                frame = s.screen_buffer
                if not (
                    isinstance(frame, np.ndarray)
                    and frame.shape == screen.shape
                    and frame.dtype == screen.dtype
                ):
                    raise ValueError(
                        "Expected {} {} RGB at tic {}".format(
                            screen.shape, screen.dtype, tic
                        )
                    )
                screen[:] = frame
                channel.sendall(b"!")
                due = tic + 2
                next_choice = tic + 4
                stamps.append(tic)
        game.advance_action()

    return dict(
        policy_cpu=sum(costs) / max(1, len(costs)),
        spacing=Counter(map(int, np.diff(stamps))),
        late=late,
        tics=game.get_episode_time(),
        active=previous,
        decisions=len(stamps),
        missed=missed,
        deaths=len(dead_intervals),
        dead_intervals=dead_intervals,
    )


def main() -> None:
    """Connect the archived Linux SDK to an installed EnvPool player."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wad", help="Same level bundle as the server")
    parser.add_argument(
        "level", help="Selected level in the bundle, e.g. MAP07"
    )
    parser.add_argument(
        "--iwad", required=True, help="Path to your freedoom2.wad"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--practice",
        type=int,
        metavar="SEED",
        help="Solo, synchronous. No referee.",
    )
    mode.add_argument(
        "--port", type=int, default=5029, help="Local server port"
    )
    parser.add_argument(
        "--python",
        required=True,
        help="Python with the EnvPool wheel installed",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in [1, 65535]")

    link, other = socket.socketpair()
    with link, other, tempfile.TemporaryFile() as buffer:
        buffer.truncate(3 * 1080 * 1920)
        fds = (buffer.fileno(), other.fileno())
        # E.g., the SDK's Python 3.5 can have its own PYTHONHOME and
        # libraries. Don't pass those on to the Python playing the game.
        env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "HOME", "SystemRoot", "LANG")
        }
        env["OPENBLAS_NUM_THREADS"] = "1"
        cmd = [
            args.python,
            "-I",
            "-m",
            "envpool.vizdoom.speedrun",
            *map(str, fds),
        ]
        with subprocess.Popen(cmd, pass_fds=fds, env=env) as process:
            other.close()
            with link, link.makefile("rb") as replies:
                cfg = replies.readline()
                if not cfg:
                    raise EOFError("Player couldn't start")
                with mmap.mmap(buffer.fileno(), 0) as memory:
                    race(args, json.loads(cfg.decode()), memory, link, replies)
        if process.returncode:
            raise RuntimeError(
                "Player exited with status {}".format(process.returncode)
            )


def race(
    args: argparse.Namespace,
    cfg: str,
    memory: mmap.mmap,
    link: socket.socket,
    replies: typing.BinaryIO,
) -> None:
    """Start one level; deaths and respawns are part of the same episode."""
    screen = np.ndarray((3, 1080, 1920), np.uint8, buffer=memory)  # type: np.ndarray
    game = vz.DoomGame()
    game.load_config(cfg)
    game.set_doom_game_path(str(Path(args.iwad).resolve()))
    game.set_doom_scenario_path(str(Path(args.wad).resolve()))
    game.set_doom_map(args.level)
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_episode_timeout(0)
    if args.practice is None:
        game.set_mode(vz.Mode.ASYNC_PLAYER)
        game.add_game_args(
            "-join 127.0.0.1:{} +name Player +colorset 0 -nomusic".format(
                args.port
            )
        )
    else:
        with socket.socket(type=socket.SOCK_DGRAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        game.set_mode(vz.Mode.PLAYER)
        game.set_seed(args.practice)
        game.add_game_args(
            "-host 1 -port {} +timelimit 5 +sv_forcerespawn 1 +sv_noautoaim 1 "
            "+sv_respawnprotect 1 +sv_spawnfarthest 1 +sv_crouch 1 -nomusic".format(
                port
            )
        )
    try:
        game.init()
        result = play(game, screen, link, replies, args.practice is not None)
        print(json.dumps(result), flush=True)
    finally:
        game.close()


if __name__ == "__main__":
    main()
