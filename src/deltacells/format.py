# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The deltacells tile format (version 2). See ``docs/source/format.md`` for the full specification.

A tile is one self-contained blob holding a block of cells (rows) of a count matrix in CSR form::

    header (64 bytes) | chunk table (n_chunks * 96 bytes) | indptr (int64 * (n_cells + 1)) | compressed streams

Within each chunk of consecutive cells, the nonzeros are stored as two zstd-compressed streams of uint16 values
(byte-planar: all low bytes, then all high bytes): the per-cell *gaps* between consecutive gene indices (the first
gap of a cell is its first gene index) and the counts. The rare values and gaps that do not fit in a uint16 are stored as
65535 in the stream and listed, exactly, in a small per-chunk *exception frame*. All integers are little-endian.
"""

import struct
import sys
import zlib
from dataclasses import dataclass
from typing import NamedTuple

MAGIC = b"DELTACEL"
VERSION = 2
HEADER_SIZE = 64
CHUNK_ENTRY_SIZE = 96
MAX_GENES = 2**31  # gene indices are int32 once decoded
MAX_VALUE = 2**31 - 1  # counts are int32 once decoded
STREAM_MAX = 65535  # the largest value or gap a uint16 stream holds; larger ones become exceptions

# magic, version, flags, n_cells, nnz, n_genes, n_chunks, indptr_off, total_size, crc32, reserved
_HEADER = struct.Struct("<8sIIQQIIQQII")
# cell_lo, cell_hi, nnz_lo, nnz_hi, gaps_off, gaps_len, vals_off, vals_len, vexc_off, vexc_len, gexc_off, gexc_len
_CHUNK = struct.Struct("<12Q")
assert _HEADER.size == HEADER_SIZE and _CHUNK.size == CHUNK_ENTRY_SIZE


def exception_limit(nnz: int) -> int:
    """The most value exceptions (and, separately, gap exceptions) the writer accepts in a tile of ``nnz`` nonzeros.

    Exceptions are meant to be rare: each costs ~35 ns to decode, so beyond about 0.5% of the nonzeros they would slow decoding
    noticeably, and data with that many counts above 65535 (or cells with that many gaps above 65535) is not what this format is for.
    """
    return max(1024, nnz // 200)


if sys.byteorder != "little":  # pragma: no cover
    raise ImportError("deltacells requires a little-endian host")


class FormatError(ValueError):
    """The blob is not a valid deltacells tile (wrong magic/version, truncated, inconsistent tables, ...)."""


class ChunkInfo(NamedTuple):
    """One entry of the chunk table. The fields are in the order of the entry on disk (see ``_CHUNK``), so that
    ``_CHUNK.pack(*chunk)`` writes it and ``ChunkInfo._make(_CHUNK.unpack_from(...))`` reads it.

    A ``NamedTuple`` rather than a frozen dataclass: it is just as immutable, and about five times faster to build (a frozen
    dataclass sets each field through ``object.__setattr__``), which is most of the cost of parsing a tile.
    """

    cell_lo: int
    cell_hi: int
    nnz_lo: int
    nnz_hi: int
    gaps_off: int
    gaps_len: int
    vals_off: int
    vals_len: int
    vexc_off: int = 0  # exception frame of the values (0 bytes long: the chunk has none)
    vexc_len: int = 0
    gexc_off: int = 0  # exception frame of the gaps
    gexc_len: int = 0

    @property
    def nnz(self) -> int:
        return self.nnz_hi - self.nnz_lo


@dataclass(frozen=True)
class TileInfo:
    version: int
    flags: int
    n_cells: int
    nnz: int
    n_genes: int
    indptr_off: int
    total_size: int
    crc32: int
    chunks: tuple[ChunkInfo, ...]

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    @property
    def max_chunk_nnz(self) -> int:
        return max((c.nnz for c in self.chunks), default=0)

    @property
    def scratch_nbytes(self) -> int:
        """Scratch bytes one decoding thread needs (two byte-planar uint16 streams of the largest chunk)."""
        return 4 * self.max_chunk_nnz


def align8(n: int) -> int:
    return (n + 7) & ~7


def pack_header(
    *, n_cells: int, nnz: int, n_genes: int, n_chunks: int, indptr_off: int, total_size: int, crc32: int
) -> bytes:
    return _HEADER.pack(MAGIC, VERSION, 0, n_cells, nnz, n_genes, n_chunks, indptr_off, total_size, crc32, 0)


def pack_chunk(chunk: ChunkInfo) -> bytes:
    return _CHUNK.pack(*chunk)


def byte_view(buf) -> memoryview:
    """A flat memoryview of the bytes of ``buf`` (any bytes-like object, such as ``bytes``, an ``ndarray`` or an ``mmap``)."""
    mv = memoryview(buf)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    return mv


def _unpack_header(mv: memoryview) -> tuple:
    """The fields of the header (``mv`` holds at least ``HEADER_SIZE`` bytes), after checking its magic, version and flags."""
    fields = _HEADER.unpack_from(mv, 0)
    if fields[0] != MAGIC:
        raise FormatError("bad magic: not a deltacells tile")
    if fields[1] != VERSION:
        raise FormatError(f"unsupported tile format version {fields[1]} (this build reads version {VERSION})")
    if fields[2] != 0:
        raise FormatError(f"unsupported flags {fields[2]:#x}")
    return fields


def _read_chunks(
    mv: memoryview, n_chunks: int, n_cells: int, nnz: int, streams_within: tuple[int, int] | None = None
) -> tuple[ChunkInfo, ...]:
    """The chunk table, checked to cover all ``n_cells`` cells and ``nnz`` nonzeros contiguously. With ``streams_within =
    (lo, size)``, also check that every stream of a chunk is 8-byte aligned and lies in ``[lo, size)``."""
    lo, size = streams_within or (0, 0)  # unpacked once, outside the loop
    chunks = []
    cell, pos = 0, 0
    for i in range(n_chunks):
        c = ChunkInfo._make(_CHUNK.unpack_from(mv, HEADER_SIZE + i * CHUNK_ENTRY_SIZE))
        if c.cell_lo != cell or c.cell_hi < c.cell_lo or c.nnz_lo != pos or c.nnz_hi < c.nnz_lo:
            raise FormatError(f"chunk {i} is not contiguous with the previous chunk")
        if streams_within is not None:
            streams = [(c.gaps_off, c.gaps_len), (c.vals_off, c.vals_len)]
            streams += [(o, n) for o, n in ((c.vexc_off, c.vexc_len), (c.gexc_off, c.gexc_len)) if n]
            for off, length in streams:
                if off % 8 != 0 or off < lo or off > size or length > size - off:
                    raise FormatError(f"chunk {i} stream lies outside the blob")
        cell, pos = c.cell_hi, c.nnz_hi
        chunks.append(c)
    if cell != n_cells or pos != nnz:
        raise FormatError("chunks do not cover all cells / nonzeros")
    return tuple(chunks)


def parse_tile_info(buf) -> TileInfo:
    """Parse and validate the header and chunk table of a tile blob (any bytes-like object)."""
    mv = byte_view(buf)
    size = len(mv)
    if size < HEADER_SIZE:
        raise FormatError("blob is smaller than the tile header")
    _, version, flags, n_cells, nnz, n_genes, n_chunks, indptr_off, total_size, crc32, _ = _unpack_header(mv)
    if total_size != size:
        raise FormatError(f"size mismatch: header says {total_size} bytes, blob has {size} (truncated or padded?)")
    if n_genes == 0 or n_genes > MAX_GENES:
        raise FormatError(f"invalid n_genes {n_genes}")
    table_end = HEADER_SIZE + n_chunks * CHUNK_ENTRY_SIZE
    indptr_end = indptr_off + 8 * (n_cells + 1)
    if table_end > size or indptr_off % 8 != 0 or indptr_off < table_end or indptr_end > size:
        raise FormatError("inconsistent chunk table / indptr offsets")
    chunks = _read_chunks(mv, n_chunks, n_cells, nnz, streams_within=(indptr_end, size))
    return TileInfo(version, flags, n_cells, nnz, n_genes, indptr_off, total_size, crc32, chunks)


def parse_tile_prefix(
    buf, *, n_cells: int, n_genes: int, size: int | None = None
) -> tuple[int, int, tuple[ChunkInfo, ...]]:
    """Parse and validate the start of a tile blob: its header, chunk table and indptr, which are contiguous. Returns
    ``(nnz, indptr_off, chunks)``.

    ``n_cells``, ``n_genes`` and (if given) the total ``size`` of the blob are what the manifest says of the tile. This is
    what can be checked of a tile when only its start has been read (to learn the lengths of its cells without reading all
    of it); what needs the rest of the blob, that every stream lies inside it, is checked by :func:`parse_tile_info` when the
    whole tile is parsed.
    """
    mv = byte_view(buf)
    if len(mv) < HEADER_SIZE:
        raise FormatError("the start of the tile is smaller than the tile header")
    _, _, _, h_cells, nnz, h_genes, n_chunks, indptr_off, total_size, _, _ = _unpack_header(mv)
    if h_cells != n_cells or h_genes != n_genes:
        raise FormatError(
            f"the tile has {h_cells} cells and {h_genes} genes, the manifest says {n_cells} and {n_genes}"
        )
    if size is not None and total_size != size:
        raise FormatError(f"the tile header says {total_size} bytes, the manifest says {size}")
    table_end = HEADER_SIZE + n_chunks * CHUNK_ENTRY_SIZE
    indptr_end = indptr_off + 8 * (n_cells + 1)
    if n_chunks < 1 or indptr_off % 8 != 0 or indptr_off < table_end:
        raise FormatError("inconsistent chunk table / indptr offsets")
    if indptr_end > len(mv):
        raise FormatError(f"the start of the tile has {len(mv)} bytes, but its indptr ends at byte {indptr_end}")
    return nnz, indptr_off, _read_chunks(mv, n_chunks, n_cells, nnz)


def payload_crc32(buf) -> int:
    """CRC32 of everything after the 64-byte header."""
    return zlib.crc32(memoryview(buf)[HEADER_SIZE:]) & 0xFFFFFFFF
