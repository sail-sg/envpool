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

"""Spatial filters for locating sprites in an Atari observation."""

from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache
from itertools import groupby, product
from math import gcd

import numpy as np

# 0–9 and space, photographed on the Skiing timer.
ACTIVISION_DIGITS = bytes.fromhex(
    "3c66666666663c00 3878181818187e00 7c46063c60607e00"
    "3c46060c06463c00 0c1c2c4c7e0c0c00 7e60607c06467c00"
    "3c62607c66663c00 7e42060c18181800 3c66663c66663c00"
    "3c66663e06463c00 0000000000000000"
)

# From Enduro's dashboard. Both Pitfall games also use this 1 and 2.
ENDURO_DIGITS = (
    ACTIVISION_DIGITS[:8]
    + bytes.fromhex("1838181818183c00 3c46063c60607e00 3c460c0c06463c00")
    + ACTIVISION_DIGITS[32:]
)


def _strokes(glyph: bytes) -> bytes:
    # A stroke can be doubled vertically (e.g., on Freeway's scoreboard).
    return bytes(row for row, _ in groupby(glyph)).strip(b"\0")


_DIGITS = {
    _strokes(font[8 * i : 8 * i + 8]): ch
    for font in (ACTIVISION_DIGITS, ENDURO_DIGITS)
    for i, ch in enumerate("0123456789 ")
}


def read_display(
    ink: np.ndarray, top: int, *left: int, extra: dict[str, str] | None = None
) -> str:
    """Read 8 × 8 digits at native resolution, using '?' for unknown glyphs.

    For game-specific symbols, map the eight packed hex rows to a character.
    """
    text = []
    for x in left:
        glyph = np.packbits(ink[top : top + 8, x : x + 8]).tobytes()
        digit = _DIGITS.get(_strokes(glyph), "?")
        text.append(extra.get(glyph.hex(), digit) if extra else digit)
    return "".join(text)


def coverage(starts: np.ndarray, width: int, screen: int) -> np.ndarray:
    """Fraction of each of the 84 output pixels painted by a sprite."""
    edges = np.linspace(0, screen, 85, dtype=np.float32) - starts[..., None]
    return np.diff(edges.clip(0, width)).astype(np.float32) * (84 / screen)


@lru_cache(1)
def _playfield_filter() -> np.ndarray:
    cells = coverage(np.arange(0, 160, 4), 4, 160)
    q, _ = np.linalg.qr(cells.T)
    return (np.eye(84) - q @ q.T).astype(np.float32)


def playfield_residual(rows: np.ndarray) -> np.ndarray:
    """Remove the Atari playfield from full-width DQN scan lines.

    Each playfield block is four TV pixels wide. After resizing, a
    row of blocks is still a linear combination of the 40 footprints,
    up to rounding. Subtract its projection to reveal finer details,
    e.g. a flagpole. Sprites aligned to the same grid can disappear too.
    """
    return rows @ _playfield_filter()


def _print_axis(
    edge: np.ndarray, n: int, pitch: int, screen: int
) -> tuple[np.ndarray, np.ndarray]:
    # Sprites on a lane share an edge. Project each such row or column once.
    edge, index = np.unique(edge, return_inverse=True)
    lo = (edge * 84 + screen - 1) // screen
    hi = (edge + pitch * n) * 84 // screen
    sample = lo[:, None] + np.arange((hi - lo).min())
    ink = coverage(edge[:, None] + pitch * np.arange(n), pitch, screen)
    weights = np.take_along_axis(ink, sample[:, None], axis=2)
    return sample[index], weights[index]


def print_tiles(
    tiles: np.ndarray,
    left: np.ndarray,
    top: np.ndarray,
    row_height: int = 1,
    *,
    screen_height: int = 210,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project photos and read only pixels entirely inside their borders.

    Pass tiles as (photo, row, column). Include a leading position axis
    if the photos depend on where they're taken, e.g. over a ladder.
    """
    x, u = _print_axis(left, tiles.shape[-1], 1, 160)
    y, v = _print_axis(top, tiles.shape[-2], row_height, screen_height)
    stamps = v[:, None].swapaxes(2, 3) @ tiles @ u[:, None]
    return y[:, :, None], x[:, None, :], stamps


def bitmap(ink: bytes | str, shape: tuple[int, ...]) -> np.ndarray:
    """Read a row-major monochrome image, most significant bit first."""
    packed = bytes.fromhex(ink) if isinstance(ink, str) else ink
    return np.unpackbits(np.frombuffer(packed, np.uint8)).reshape(shape)


def print_glyphs(
    glyphs: bytes,
    left: np.ndarray,
    top: np.ndarray,
    row_height: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Print 8 × 8 silhouettes at observation scale at each screen position.

    Return y and x indices entirely inside each box, and the fraction
    of each pixel covered by ink. Ignore pixels shared with other glyphs.
    """
    bits = bitmap(glyphs, (-1, 8, 8))
    return print_tiles(bits, left, top, row_height)


def glyph_reader(
    glyphs: bytes, left: int, top: int, fg: int, bg: int = 0
) -> Callable[[np.ndarray], int]:
    """Identify one of several fixed symbols, e.g. a score digit or held item."""
    (y,), (x,), (ink,) = print_glyphs(glyphs, np.array([left]), np.array([top]))
    stamps = bg + (fg - bg) * ink
    return lambda image: int(np.abs(stamps - image[y, x]).sum((1, 2)).argmin())


def _alignments(size: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    # E.g. moving a sprite 40 native pixels across the screen moves
    # its picture exactly 21 pixels in the observation.
    edge = np.arange(min(size // gcd(size, 84), size - n + 1))
    sample, weights = _print_axis(edge, n, 1, size)
    if not sample.shape[1]:
        raise ValueError("Include more background around this tiny sprite.")
    return weights, edge * 84 - size * sample[:, 0]


def _pair(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    return (high.astype(np.int64) << 8) | low


# Half a gray level for rounding to uint8. Allow a further 0.03 for
# roundoff when calculating areas from float32 pixel boundaries.
_ROUNDING = 0.53


def _bounds(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.ceil(values - _ROUNDING).clip(0, 255).astype(np.uint8)
    hi = np.floor(values + _ROUNDING).clip(0, 255).astype(np.uint8)
    return lo, hi


def roundings(values: np.ndarray) -> np.ndarray:
    """Enumerate readings of a few pixels, allowing rounding in either direction."""
    lo, hi = _bounds(values)
    choices = list(product((True, False), repeat=values.shape[1]))
    return np.where(choices, lo[:, None], hi[:, None])


@lru_cache
def _inks(shade: int) -> np.ndarray:
    """Possible shades after pooling and resizing one row on black.

    A DQN pixel is five half-scanlines high and spans two or
    three TV columns. Where two samples share a TV column,
    they must agree on how many of its half-scanlines were lit.
    Carry a bit for each possible count (0 to 5) into the next pixel.
    """
    i = np.arange(21)  # 40 TV columns become 21 observation columns.
    left = i * 40 // 21
    last = (i + 1) * 40 // 21 - left
    area = coverage(left[:, None] + np.arange(3), 1, 160)[i, :, i]
    lit = np.indices((6,) * 3).reshape(3, -1)
    samples = roundings((shade / 5 * (area @ lit)).reshape(-1, 1))
    gray = samples.reshape(len(i), lit.shape[1], -1).transpose(2, 0, 1)
    paths = np.zeros((len(i), 6, 256), np.uint8)
    np.bitwise_or.at(paths, (i[:, None], lit[0], gray), 1 << lit[last])
    mask = (np.arange(64)[:, None] & (1 << np.arange(6))) != 0
    return np.bitwise_or.reduce(paths[:, None] * mask[:, :, None], axis=2)


def monochrome_rows(mark: np.ndarray, left: int, shade: int) -> bool:
    """Check whether each row could come from a sprite in one shade on black.

    Use the left column of the patch in the 84-pixel image. Adjacent
    columns must agree on the TV pixels they share. Rows are checked
    independently, so a match needn't imply the entire patch is feasible.
    """
    table = _inks(shade)
    counts: int | np.ndarray = 63
    for i, column in enumerate(mark.T, start=left):
        reachable = table[i % 21, counts, column]
        if not reachable.all():
            return False
        counts = reachable
    return True


def _readings(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct probe readings and the stamp each came from."""
    readings, high = _bounds(values)
    ids = np.arange(len(readings))
    for j in range(values.shape[1]):
        both = readings[:, j] != high[ids, j]
        other = readings[both]
        other[:, j] = high[ids[both], j]
        readings = np.concatenate((readings, other))
        ids = np.concatenate((ids, ids[both]))
    return readings, ids


Cell = tuple[int, int, str, np.ndarray]


def fixed_display(
    cells: Iterable[Cell], *, screen_height: int = 210
) -> Callable[[np.ndarray], str]:
    """Read a row of fixed symbols. Return '*' for an unclear symbol.

    Supply each cell's left, top, labels and grayscale photos. Labels
    can repeat, e.g. 'A' for any of the aces. Choose pixels until we
    can tell every pair of different labels apart even after rounding.
    """
    points: list[tuple[int, int]] = []
    readings = []
    for left, top, names, tiles in cells:
        (y,), (x,), (ink,) = print_tiles(
            tiles,
            np.array([left]),
            np.array([top]),
            screen_height=screen_height,
        )
        patches = ink.reshape(len(names), -1)
        a = np.array(list(names))
        i, j = np.nonzero(a[:, None] != a)
        separates = np.abs(patches[i] - patches[j]) >= 3
        probes = []
        while len(separates):
            best = int(separates.sum(0).argmax())
            if not separates[:, best].any():
                raise ValueError(f"Ambiguous symbols at ({left}, {top})")
            probes.append(best)
            separates = separates[~separates[:, best]]
        start = len(points)
        points.extend(
            zip(
                *(p.ravel()[probes] for p in np.broadcast_arrays(y, x)),
                strict=True,
            )
        )
        colors = roundings(patches[:, probes])
        lookup = {
            p.tobytes(): name
            for name, group in zip(names, colors, strict=True)
            for p in group
        }
        readings.append((slice(start, len(points)), lookup))
    rows, cols = np.array(points).T

    @lru_cache(128)
    def read(pixels: bytes) -> str:
        return "".join(
            lookup.get(pixels[span], "*") for span, lookup in readings
        )

    return lambda frame: read(frame[rows, cols].tobytes())


def pooled_poses(photos: np.ndarray, background: int) -> np.ndarray:
    """Pair each sprite photo with the blank background or a nearby pose."""
    _, h, w = photos.shape
    blank = np.full_like(photos[:1], background)
    last = np.pad(
        np.vstack([photos, blank]),
        ((0, 0), (1, 1), (1, 1)),
        constant_values=background,
    )
    before = np.vstack([
        last[:, i : i + h, j : j + w] for i in range(3) for j in range(3)
    ])
    result: np.ndarray = np.maximum(photos[:, None], before).reshape(-1, h, w)
    return result


class SpriteLocator:
    """Find a small photographed sprite anywhere in an 84 × 84 image.

    Useful for games where one native pixel can decide a catch. Looks
    for clear sightings, so expect to miss some poses, occlusions, etc.
    """

    def __init__(
        self,
        photos: np.ndarray,
        height: int = 210,
        *,
        tops: np.ndarray | None = None,
    ) -> None:
        """Print each grayscale photo at each possible pixel alignment.

        Photos include a little background. For moving objects, photograph
        what would survive pooling two consecutive game frames.
        For objects on lanes you can scan just those native rows.
        """
        rows, self.dy = _alignments(height, photos.shape[1])
        cols, self.dx = _alignments(160, photos.shape[2])
        self.weights = rows, cols
        atlas = (
            rows.swapaxes(1, 2)[:, None, None] @ photos @ cols[None, :, None]
        )
        self.layout = atlas.shape[:3]
        h, w = atlas.shape[-2:]
        self.stamps = atlas.reshape(-1, h * w)
        self.offsets = (84 * np.arange(h)[:, None] + np.arange(w)).ravel()
        self.height = height

        # Index the atlas by four pixels. Pick each to look as
        # different as possible from those we've already chosen.
        chosen = [int(self.stamps.var(axis=0).argmax())]
        nearest = np.full(h * w, np.inf)
        for _ in range(3):
            diff = self.stamps - self.stamps[:, [chosen[-1]]]
            np.minimum(nearest, np.mean(diff**2, axis=0), out=nearest)
            chosen.append(int(nearest.argmax()))
        self.scan = self.allowed = None
        if tops is not None:
            tops = np.asarray(tops)
            if np.any((tops < 0) | (tops > height - photos.shape[1])):
                raise ValueError("Keep the entire photo on screen.")
            self.allowed = np.zeros(height, bool)
            self.allowed[tops] = True
            # Probe each observation row once, even when several TV
            # rows map to it. Check the permitted TV rows at the match.
            y = np.flatnonzero(self.allowed)
            self.scan = np.unique((y * 84 + height - 1) // height)
        self.probes = [
            (
                slice(y, y + 85 - h) if self.scan is None else self.scan + y,
                slice(x, x + 85 - w),
            )
            for y, x in (divmod(i, w) for i in chosen)
        ]

        probes, ids = _readings(self.stamps[:, chosen])
        codes = probes.astype(np.int64) @ (256 ** np.arange(3, -1, -1))
        n = len(self.stamps)
        entries = codes * n + ids
        varied = np.ptp(probes, axis=-1) > 0
        self.keys, self.ids = divmod(np.unique(entries[varied]), n)
        self.starts = np.zeros(65536, bool)
        self.starts[self.keys >> 16] = True

    def project(
        self, photo: np.ndarray, left: int, top: int
    ) -> tuple[slice, slice, np.ndarray]:
        """Print a pose of the same size at a known TV position.

        Return row and column slices and their grayscale values at
        observation scale. Keep the whole photo on screen.
        """
        rows, cols = self.weights
        y = (top * 84 + self.height - 1) // self.height
        x = (left * 84 + 159) // 160
        ink = rows[top % len(rows)].T @ photo @ cols[left % len(cols)]
        h, w = ink.shape
        return slice(y, y + h), slice(x, x + w), ink

    def __call__(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return native top, left and photo index of every match."""
        a, b, c, d = (image[pixel] for pixel in self.probes)
        first = _pair(a, b)
        j, x = np.nonzero(self.starts[first] & ((a != b) | (a != c) | (a != d)))
        code = (first[j, x] << 16) | _pair(c[j, x], d[j, x])

        # One row per (image site, matching atlas entry).
        end = self.keys.searchsorted(code, "right")
        count = end - self.keys.searchsorted(code)
        site = np.repeat(np.arange(len(code)), count)
        if not site.size:
            return site, site, site
        stamp = self.ids[(end - count.cumsum())[site] + np.arange(len(site))]

        # Require a whole-pixel native position and verify the printed patch.
        row, col, pose = np.unravel_index(stamp, self.layout)
        y = j if self.scan is None else self.scan[j]
        top, dy = divmod(self.height * y[site] + self.dy[row], 84)
        left, dx = divmod(160 * x[site] + self.dx[col], 84)
        fits = (dy == 0) & (dx == 0)
        if self.allowed is not None:
            fits &= (top >= 0) & self.allowed[top]
        aligned = np.flatnonzero(fits)
        start = (84 * y + x)[site[aligned]]
        observed = image.ravel()[start[:, None] + self.offsets]
        error = np.abs(observed - self.stamps[stamp[aligned]])
        hit = aligned[np.all(error <= _ROUNDING, axis=1)]
        if self.allowed is not None and hit.size > 1:
            # Report these in native row order.
            hit = hit[top[hit].argsort(kind="stable")]
        return top[hit], left[hit], pose[hit]


def phase_detector(
    centers: np.ndarray, pitch: int
) -> Callable[[np.ndarray], float]:
    """Locate a repeating pattern from the indices of its lit pixels."""
    # One turn spans one letter, alien column, etc. Even a partial row
    # tells us where the grid lines up.
    turns = np.exp(centers * (2j * np.pi / pitch))

    def phase(indices: np.ndarray) -> float:
        return float(np.angle(turns[indices].sum()) * (pitch / (2 * np.pi)))

    return phase


def _reduce_rows(rows: np.ndarray, size: int, op: np.ufunc) -> np.ndarray:
    if size <= 1:
        return rows
    n, odd = divmod(size, 2)
    half = _reduce_rows(rows, n, op)
    pairs = op(half[:-n], half[n:])
    # For an odd window, take one more row from the original image.
    return op(pairs[:-1], rows[2 * n :]) if odd else pairs


def window_reduce(
    pixels: np.ndarray, height: int, width: int, op: np.ufunc
) -> np.ndarray:
    """Reduce each overlapping rectangle in logarithmic passes."""
    rows = _reduce_rows(pixels, height, op)
    if width == 1:
        return rows
    return _reduce_rows(rows.swapaxes(0, 1), width, op).swapaxes(0, 1)


def spans(mask: np.ndarray) -> np.ndarray:
    """Return [start, stop) for each run of True in a line."""
    padded = np.concatenate(([False], mask, [False]))
    return np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)


def _label_runs(
    y: np.ndarray, x: np.ndarray, dx: int, dy: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For nonempty points, return run starts, rows, extents and root indices."""
    split = np.empty(len(x), bool)
    split[0] = True
    split[1:] = (y[1:] != y[:-1]) | ((x[1:] - x[:-1]) > dx)
    row, left = y[split], x[split]
    right = np.concatenate((x[:-1][split[1:]], x[-1:]))

    # Only compare runs with those in the preceding dy rows.
    first = row.searchsorted(row - dy)
    count = row.searchsorted(row) - first
    total = count.cumsum()
    labels = np.arange(len(row))
    current = labels.repeat(count)
    prev = np.arange(total[-1]) + (first + count - total)[current]
    overlap = (left[current] <= right[prev] + dx) & (
        left[prev] <= right[current] + dx
    )
    i, j = current[overlap], prev[overlap]

    while True:
        a, b = labels[i], labels[j]
        if np.array_equal(a, b):
            # Each root is the index of its component's first run.
            return split, row, left, right, labels
        np.minimum.at(labels, np.maximum(a, b), np.minimum(a, b))
        labels = labels[labels]


def groups(
    y: np.ndarray, x: np.ndarray, dx: int = 1, dy: int = 1
) -> np.ndarray:
    """Label sparse foreground pixels in row order, such as from np.nonzero.

    Two pixels are neighbors if they differ by at most dx columns and dy
    rows. This lets one sprite span interlaced scanlines.
    """
    if not x.size:
        return np.empty(0, dtype=np.intp)
    split, row, _, _, labels = _label_runs(y, x, dx, dy)
    roots = labels == np.arange(row.size)
    dense = (roots.cumsum(dtype=np.intp) - 1)[labels]
    return dense[split.cumsum() - 1]


def boxes(
    mask: np.ndarray, gap: int = 1
) -> Iterator[tuple[int, int, int, int]]:
    """Yield each foreground sprite's left, top, width and height."""
    y, x = np.nonzero(mask)
    if not x.size:
        return
    _, row, left, right, label = _label_runs(y, x, gap, gap)
    # Fold the bounds into the first run. Its row already gives the top.
    bottom = row.copy()
    np.minimum.at(left, label, left)
    np.maximum.at(right, label, right)
    np.maximum.at(bottom, label, row)
    first = label == np.arange(row.size)
    yield from zip(
        left[first].tolist(),
        row[first].tolist(),
        (right - left + 1)[first].tolist(),
        (bottom - row + 1)[first].tolist(),
        strict=True,
    )


def associate[T](
    before: int,
    after: int,
    candidates: Iterable[tuple[float, int, int, T]],
) -> tuple[list[tuple[int, int, T]], list[int], list[int]]:
    """Match sightings in ascending (error, old index, new index) order.

    Return the matches, missing old indices and unmatched new indices.
    Each match keeps the measurement supplied in its candidate.
    """
    missing = set(range(before))
    fresh = set(range(after))
    pairs = []
    for _, i, j, measurement in sorted(candidates, key=lambda p: p[:3]):
        if i in missing and j in fresh:
            pairs.append((i, j, measurement))
            missing.remove(i)
            fresh.remove(j)
    return pairs, sorted(missing), sorted(fresh)
