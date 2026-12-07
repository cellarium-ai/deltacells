# Developing deltacells

## Build

The package has one C extension (`src/deltacells/_core.c`) that links against **libzstd** (headers and library). The build
looks for it in `$ZSTD_ROOT`, `$CONDA_PREFIX`, `sys.prefix`, Homebrew, `/usr/local` and `/usr`.

```bash
conda install zstd            # or: brew install zstd / apt install libzstd-dev
pip install -e ".[test]"      # editable install (builds the extension); the obs features need pyarrow and pandas (extra: obs)
# or, without installing, build the extension next to the sources:
python setup.py build_ext --inplace
```

`DELTACELLS_STATIC_ZSTD=1` links `libzstd.a` statically (self-contained wheels). Supported: Linux and macOS, little-endian,
Python >= 3.10.

## Test

```bash
pytest tests                  # from this directory
pytest deltacells/tests       # from a parent repository, after an in-place build or an install
```

`tests/conftest.py` makes the tests importable straight after `build_ext --inplace`, and skips collecting them when the package
is not available, so a parent repository's `pytest` run does not fail on a machine without the extension. Tests that need
`torch` or `anndata` are skipped when those are missing.

`make lint` (ruff), `make typecheck` (mypy) and `make test` are what CI runs (`.github/workflows/ci.yml`).

## Documentation

The documentation is a Sphinx project (Markdown pages in `docs/source`, the Book theme), published at
https://cellarium-ai.github.io/deltacells/ by `.github/workflows/docs.yml` on every push to `main`. To build it locally:

```bash
pip install -e ".[docs]"
make docs                     # the output is in docs/build/html; warnings are errors
python -m http.server -d docs/build/html    # then open http://localhost:8000 (open it over http, not as a file)
```

The figures of the encoding page are generated from a real shard by `docs/make_figures.py` (it needs matplotlib and anndata) and
the PNGs are committed, so building the docs needs no data.

## Releasing

To release, create a GitHub release with a new tag (`v1.2.3` or `1.2.3`): the tag is the version, and nothing in the repository is
edited. The version is not stored anywhere in the sources: [setuptools-scm](https://setuptools-scm.readthedocs.io) reads it from
git when the package is built, so a checkout between tags is `<next version>.devN`, and `deltacells.__version__` reports the
installed version (reinstall after pulling new tags to update it in an editable install).

Publishing the release runs `.github/workflows/pypi.yml`: it builds the sdist, builds the wheels from it (Linux x86_64 /
aarch64 and macOS arm64, CPython 3.10-3.13, libzstd linked statically; see `[tool.cibuildwheel]` in `pyproject.toml`), checks
that they all have the tag's version and uploads them to PyPI with trusted publishing. This needs the `pypi` environment in the
GitHub repository and this workflow listed as a trusted publisher on PyPI. Run the workflow by hand to build the artifacts
without publishing.

## Benchmarks

```bash
python benchmarks/make_synthetic.py /tmp/syn --n-cells 50000 --n-genes 30000     # synthetic data, no h5ad needed
deltacells convert --h5ad-glob "shards/*.h5ad" --output /tmp/real                # or convert real shards
python benchmarks/bench_hot_paths.py /tmp/real                                  # time per call of each hot path (parse, decode, get_batch, ...)
python benchmarks/bench_decode.py /tmp/real
python benchmarks/make_synthetic.py /tmp/syn --obs-columns 20                    # synthetic data with obs
python benchmarks/bench_obs.py /tmp/real --columns cell_type,donor_id             # obs: bytes read, localization time, lookup latency
python benchmarks/compare_formats.py shard.h5ad                                  # h5ad vs TileDB-SOMA vs BPCells vs deltacells, one shard
benchmarks/bpcells_decode/build.sh                                               # optional: BPCells' own C++ decoder for that comparison
python benchmarks/bench_pipeline.py /tmp/real --workers 0,1,2,4
python benchmarks/bench_pipeline.py /tmp/real --workers 2 --bandwidth-mbps 150 --latency-ms 50   # emulate a remote store
python benchmarks/bench_compression.py /tmp/real --levels 3,12,19 --chunks 1,8
python benchmarks/check_against_h5ad.py /tmp/real "shards/*.h5ad"                # cell-by-cell comparison with the source
```

`make benchmark` runs all of these that need no real data (synthetic data, then hot-path, decode, compression, obs and pipeline
benchmarks); see the comment above that target in the `Makefile` for the settings (`BENCH_DIR`, `BENCH_CELLS`, `BENCH_GENES`, ...).

To check that a change makes nothing slower, compare the working tree with another revision:

```bash
make benchmark-compare                 # against main; or BASE=v0.1.2, BENCH_ROUNDS=10
python benchmarks/compare_versions.py /tmp/syn --base main --rounds 6
```

`compare_versions.py` exports the base revision with `git archive` into a temporary directory, builds its C extension there, and
runs `bench_hot_paths.py` alternately with the base and with the working tree (uncommitted changes included), each run in a fresh
process. Alternating in one session matters: the same code can measure several percent faster or slower in another session. It
prints, for each path, the median of each version, their ratio, their spreads and the p-value of an exact Mann-Whitney test, and
flags the paths with p < 0.01. Identical code still gets a flag in about one comparison in ten, so rerun when a path is flagged.

Benchmarking notes: run on an otherwise idle machine (the pipeline benchmark needs a few GB of free RAM per worker); the
`bench_pipeline` timing stops at the last received batch so that DataLoader worker shutdown is not counted, and very small
datasets give very short timed windows.

## Layout of the code

| file | role |
|---|---|
| `src/deltacells/_core.c` | decode a chunk, gather rows, compress a stream (all release the GIL) |
| `format.py` | binary layout constants, header / chunk-table parsing and validation |
| `writer.py` | `encode_tile`, `write_tile`, `DatasetWriter`, `permute_columns` |
| `reader.py` | `Tile` (parse, verify, decode), `DecodedTile`, `SparseBatch`, row gather |
| `manifest.py` | `Manifest` (dataset JSON) |
| `backends.py` | `LocalBackend`, `GCSBackend` (repeats a download that fails its checksum), `ThrottledBackend` |
| `dataset.py` | `DeltaCellsDataset`: tile prefetch, decoded-tile cache with buffer reuse, `get_batch`, `obs`, `var` |
| `obs.py` | per-cell metadata: `ObsSchema`, tile-aligned parquet shards, `ObsStore` (localization to a per-column Arrow cache, `take`, `to_pandas`) |
| `convert.py`, `cli.py` | h5ad conversion and the `deltacells` command |
| `examples/` | a reference `IterableDataset` and a runnable example |
| `benchmarks/bpcells_decode/` | C++ harness timing BPCells' decoders directly (downloads a pinned BPCells at build time; nothing vendored) |

## Changing the format

Bump `VERSION` in `format.py` and `manifest.py`, keep readers rejecting versions they do not know, and update `docs/source/format.md`
and the tests in `tests/test_format.py`.
