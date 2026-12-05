# Copyright 2026 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pack a family's pinned PNG sprites and font into the native renderer."""

from collections.abc import Iterable
from pathlib import Path


def write_sprites(paths: Iterable[Path], font: Path, output: Path) -> None:
    """Embed only the specified assets, deduplicating shared sprites."""
    images = {}
    for path in sorted(paths):
        png = path.read_bytes()
        if images.setdefault(path.stem, png) != png:
            raise ValueError(f"Conflicting sprite names: {path}")
    (output / "sprites.inc").write_text(
        "\n".join(
            f'{{"{name}", Decode({{{",".join(map(str, image))}}})}},'
            for name, image in images.items()
        )
    )
    data = font.read_bytes()
    (output / "font.inc").write_text(
        f"inline constexpr std::array<unsigned char, {len(data)}> kFont = {{"
        + ",".join(map(str, data))
        + "};\n"
    )
