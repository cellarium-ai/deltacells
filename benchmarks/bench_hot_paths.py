# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Time each hot path of reading on its own, per call: parsing a tile, reading the indptr from the start of a tile, decoding,
gathering, ``get_batch`` (from a cached tile, across two cached tiles, and streamed across more tiles than
``max_prefetch_tiles``) and ``batch_nnz``.

    python benchmarks/bench_hot_paths.py DATASET [--repeats 7] [--json]

The other benchmarks report throughput. This one is for small changes in the Python code around the C core (a few hundred
nanoseconds on a parse that takes ten microseconds), which only show up when two versions of the code are timed alternately in
one session: ``compare_versions.py`` does that with this script. Each time is the median over ``--repeats`` of a loop that runs
for at least ``TARGET_SECONDS``. Tiles are read from local disk (warm page cache). The dataset needs at least 3 tiles; the
synthetic one of ``make benchmark`` has 5.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import deltacells
from deltacells import DeltaCellsDataset, LocalBackend, Tile
from deltacells.format import CHUNK_ENTRY_SIZE, HEADER_SIZE
from deltacells.manifest import MANIFEST_NAME, Manifest
from deltacells.reader import read_tile_prefix_indptr

TARGET_SECONDS = 0.05  # each timed loop runs at least this long, so that very short calls are timed over many runs


def per_call(fn: Callable[[], object], repeats: int) -> float:
    """Median seconds per call of ``fn``. The first call warms up (it may fetch and decode tiles); the second sets how many
    calls each timed loop makes."""
    fn()
    t0 = time.perf_counter()
    fn()
    number = max(1, round(TARGET_SECONDS / max(time.perf_counter() - t0, 1e-9)))
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(number):
            fn()
        times.append((time.perf_counter() - t0) / number)
    return statistics.median(times)


def measure(path: str, repeats: int) -> dict[str, float]:
    """Seconds per call of each hot path, by name."""
    backend = LocalBackend(path)
    manifest = Manifest.from_json(bytes(backend.read(MANIFEST_NAME)))
    if manifest.n_tiles < 3:
        raise ValueError(f"{path} has {manifest.n_tiles} tiles; this benchmark needs at least 3")
    rng = np.random.default_rng(0)
    out: dict[str, float] = {}

    blob = backend.read(Manifest.tile_name(0))
    tile = Tile(blob)
    info = tile.info
    prefix = blob[: HEADER_SIZE + CHUNK_ENTRY_SIZE * info.n_chunks + 8 * (info.n_cells + 1)].tobytes()
    out["parse a tile: Tile(blob)"] = per_call(lambda: Tile(blob), repeats)
    out["indptr from a tile's start: read_tile_prefix_indptr"] = per_call(
        lambda: read_tile_prefix_indptr(prefix, n_cells=info.n_cells, n_genes=info.n_genes), repeats
    )

    out_i, out_v = np.empty(info.nnz, np.int32), np.empty(info.nnz, np.int32)
    scratch = np.empty(4 * info.scratch_nbytes, np.uint8)
    with ThreadPoolExecutor(4) as pool:
        for threads in (1, 4):
            out[f"decode a tile, {threads} thread(s), reused buffers"] = per_call(
                lambda: tile.decode(
                    out_indices=out_i, out_values=out_v, scratch=scratch, threads=threads, executor=pool
                ),
                repeats,
            )
    decoded = tile.decode()
    n_gather = min(5000, info.n_cells)
    rows = rng.permutation(info.n_cells)[:n_gather]
    out[f"gather {n_gather} cells of a decoded tile"] = per_call(lambda: decoded.gather(rows), repeats)

    with DeltaCellsDataset(path) as ds:
        size = manifest.tile_cells[0]
        few, many = np.arange(8), rng.integers(0, size, min(5000, size))
        half = min(1000, size // 2)
        span = np.arange(size - half, size + half)  # the end of tile 0 and the start of tile 1
        out["get_batch: 8 cells of a cached tile (fixed cost)"] = per_call(lambda: ds.get_batch(few), repeats)
        out[f"get_batch: {len(many)} cells of a cached tile"] = per_call(lambda: ds.get_batch(many), repeats)
        out[f"get_batch: {len(span)} cells across 2 cached tiles"] = per_call(lambda: ds.get_batch(span), repeats)

    # more tiles than max_prefetch_tiles: streamed (the indptr of each tile is read first, then the tiles one by one)
    with DeltaCellsDataset(path, max_prefetch_tiles=2, max_cached_tiles=1) as ds:
        starts = manifest.limits - np.asarray(
            manifest.tile_cells
        )  # not Manifest.starts: also run against older versions
        every = np.concatenate([np.arange(a, a + min(100, n)) for a, n in zip(starts, manifest.tile_cells)])
        name = f"{len(every)} cells, {manifest.n_tiles} tiles"
        out[f"batch_nnz, streamed: {name}"] = per_call(lambda: ds.batch_nnz(every), repeats)
        out[f"get_batch, streamed: {name}"] = per_call(lambda: ds.get_batch(every), repeats)
    return out


def format_seconds(s: float) -> str:
    return f"{s * 1e6:.2f} us" if s < 1e-3 else f"{s * 1e3:.2f} ms"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--json", action="store_true", help="Print {module, seconds: {path: seconds per call}} as JSON."
    )
    args = parser.parse_args(argv)

    seconds = measure(args.dataset, args.repeats)
    if args.json:
        print(json.dumps({"module": deltacells.__file__, "seconds": seconds}))
        return 0
    print(f"time per call, median of {args.repeats} ({deltacells.__file__})")
    for name, s in seconds.items():
        print(f"  {name:58s} {format_seconds(s):>12s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
