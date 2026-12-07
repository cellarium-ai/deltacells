# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import struct

import numpy as np
import pytest
from conftest import make_counts

import deltacells
from deltacells import FormatError, Tile, encode_tile
from deltacells.format import CHUNK_ENTRY_SIZE, HEADER_SIZE, MAGIC, ChunkInfo, pack_chunk, parse_tile_info
from deltacells.reader import read_tile_prefix_indptr


@pytest.fixture
def blob():
    return encode_tile(make_counts(200, 80, seed=1), n_chunks=4, level=3)


def test_header_layout(blob):
    assert blob[:8] == MAGIC
    info = parse_tile_info(blob)
    assert info.n_cells == 200 and info.n_genes == 80 and info.n_chunks == 4
    assert info.total_size == len(blob)
    assert info.indptr_off % 8 == 0 and all(c.gaps_off % 8 == 0 and c.vals_off % 8 == 0 for c in info.chunks)
    assert info.indptr_off >= HEADER_SIZE + 4 * CHUNK_ENTRY_SIZE
    # chunks tile the cells and nonzeros contiguously
    assert info.chunks[0].cell_lo == 0 and info.chunks[-1].cell_hi == 200
    assert all(a.cell_hi == b.cell_lo and a.nnz_hi == b.nnz_lo for a, b in zip(info.chunks, info.chunks[1:]))


def test_bad_magic(blob):
    with pytest.raises(FormatError, match="magic"):
        Tile(b"XXXXXXXX" + blob[8:])


def test_unsupported_version(blob):
    b = bytearray(blob)
    b[8] = 99
    with pytest.raises(FormatError, match="version"):
        Tile(bytes(b))


def test_nonzero_flags_rejected(blob):
    b = bytearray(blob)
    b[12] = 1
    with pytest.raises(FormatError, match="flags"):
        Tile(bytes(b))


@pytest.mark.parametrize("cut", [0, 10, HEADER_SIZE, HEADER_SIZE + 10, -1, -100])
def test_truncated(blob, cut):
    with pytest.raises(FormatError):
        Tile(blob[:cut])


def test_trailing_garbage_rejected(blob):
    with pytest.raises(FormatError, match="size mismatch"):
        Tile(blob + b"\x00" * 8)


def test_non_contiguous_chunk_table_rejected(blob):
    b = bytearray(blob)
    # second chunk's cell_lo += 1
    off = HEADER_SIZE + CHUNK_ENTRY_SIZE
    b[off : off + 8] = (int.from_bytes(b[off : off + 8], "little") + 1).to_bytes(8, "little")
    with pytest.raises(FormatError, match="contiguous"):
        Tile(bytes(b))


def test_stream_offset_outside_blob_rejected(blob):
    b = bytearray(blob)
    off = HEADER_SIZE + 32  # first chunk gaps_off
    b[off : off + 8] = (len(blob) + 8).to_bytes(8, "little")
    with pytest.raises(FormatError, match="outside"):
        Tile(bytes(b))


def test_inconsistent_indptr_rejected(blob):
    info = parse_tile_info(blob)
    b = bytearray(blob)
    off = info.indptr_off + 8 * 5
    b[off : off + 8] = (10**9).to_bytes(8, "little")
    with pytest.raises(FormatError):
        Tile(bytes(b))


def test_crc_detects_payload_corruption(blob):
    Tile(blob, verify=True)  # intact: fine
    info = parse_tile_info(blob)
    b = bytearray(blob)
    b[info.chunks[1].vals_off + 3] ^= 0xFF
    with pytest.raises(FormatError, match="CRC"):
        Tile(bytes(b), verify=True)


def test_garbage_stream_raises_not_crashes(blob):
    info = parse_tile_info(blob)
    b = bytearray(blob)
    c = info.chunks[2]
    b[c.gaps_off : c.gaps_off + c.gaps_len] = bytes(
        np.random.default_rng(0).integers(0, 256, c.gaps_len, dtype=np.uint8)
    )
    tile = Tile(bytes(b))  # structurally valid
    with pytest.raises(ValueError, match="corrupt"):
        tile.decode()


def test_wrong_decompressed_size_detected():
    # a valid zstd frame of the wrong length in place of a stream
    pytest.importorskip("numcodecs")
    from numcodecs import Zstd

    blob = bytearray(encode_tile(make_counts(40, 30, seed=2), n_chunks=1, level=3))
    info = parse_tile_info(bytes(blob))
    c = info.chunks[0]
    bad = Zstd(3).encode(b"\x01" * 7)
    assert len(bad) <= c.gaps_len
    blob[c.gaps_off : c.gaps_off + len(bad)] = bad
    with pytest.raises(ValueError, match="corrupt"):
        Tile(bytes(blob)).decode()


def _add_u64(b: bytearray, off: int, delta: int) -> None:
    b[off : off + 8] = (int.from_bytes(b[off : off + 8], "little") + delta).to_bytes(8, "little")


def _bad_magic(b, info):
    b[:8] = b"XXXXXXXX"


def _bad_version(b, info):
    b[8] = 99


def _bad_flags(b, info):
    b[12] = 1


def _chunk_gap(b, info):
    _add_u64(b, HEADER_SIZE + CHUNK_ENTRY_SIZE, 1)  # cell_lo of chunk 1


def _chunks_too_short(b, info):
    _add_u64(b, HEADER_SIZE + (info.n_chunks - 1) * CHUNK_ENTRY_SIZE + 8, -1)  # cell_hi of the last chunk


def _bad_indptr(b, info):
    off = info.indptr_off + 8 * 5
    b[off : off + 8] = (10**9).to_bytes(8, "little")


def _chunk_boundary_off_indptr(b, info):
    _add_u64(b, HEADER_SIZE + 24, 1)  # nnz_hi of chunk 0 ...
    _add_u64(
        b, HEADER_SIZE + CHUNK_ENTRY_SIZE + 16, 1
    )  # ... and nnz_lo of chunk 1: contiguous, but not where indptr says


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (_bad_magic, "magic"),
        (_bad_version, "version"),
        (_bad_flags, "flags"),
        (_chunk_gap, "contiguous"),
        (_chunks_too_short, "do not cover"),
        (_bad_indptr, "invalid indptr"),
        (_chunk_boundary_off_indptr, "does not match the chunk table"),
    ],
)
def test_whole_tile_and_prefix_reject_alike(blob, corrupt, message):
    """The checks that the whole-tile and the prefix parsers share give the same errors."""
    info = parse_tile_info(blob)
    b = bytearray(blob)
    corrupt(b, info)
    with pytest.raises(FormatError, match=message):
        Tile(bytes(b))
    prefix = bytes(b[: info.indptr_off + 8 * (info.n_cells + 1)])
    with pytest.raises(FormatError, match=message):
        read_tile_prefix_indptr(prefix, n_cells=info.n_cells, n_genes=info.n_genes, size=len(blob))


def test_prefix_indptr_matches_tile(blob):
    info = parse_tile_info(blob)
    prefix = blob[: info.indptr_off + 8 * (info.n_cells + 1)]
    indptr = read_tile_prefix_indptr(prefix, n_cells=info.n_cells, n_genes=info.n_genes, size=len(blob))
    assert indptr.dtype == np.int64 and np.array_equal(indptr, Tile(blob).indptr)


def test_chunk_entry_field_order():
    """The fields of ``ChunkInfo`` are in the on-disk order of a chunk-table entry (``pack_chunk`` relies on it)."""
    names = ["cell_lo", "cell_hi", "nnz_lo", "nnz_hi", "gaps_off", "gaps_len", "vals_off", "vals_len"]
    names += ["vexc_off", "vexc_len", "gexc_off", "gexc_len"]
    c = ChunkInfo(*range(1, 13))
    raw = pack_chunk(c)
    assert len(raw) == CHUNK_ENTRY_SIZE
    assert struct.unpack("<12Q", raw) == tuple(range(1, 13))
    assert [getattr(c, n) for n in names] == list(range(1, 13))
    assert c.nnz == 4 - 3
    assert ChunkInfo(0, 1, 0, 5, 8, 4, 16, 4)[8:] == (0, 0, 0, 0)  # no exception frames by default


def test_public_names():
    for name in deltacells.__all__:
        assert hasattr(deltacells, name)
