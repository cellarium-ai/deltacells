# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""Where tiles live. A backend reads whole named objects (a tile is one object, so one GET per tile)."""

from __future__ import annotations

import io
import logging
import os
import random
import threading
import time
import weakref
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from deltacells._remote import (
    check_protocol,
    credentials_hint,
    filesystem_options,
    is_credential_error,
    make_filesystem,
    split_url,
)

logger = logging.getLogger(__name__)

# The live backends that hold a client or filesystem, to reset in a forked process (see ``_reset_backends_after_fork``).
_RESET_AFTER_FORK: weakref.WeakSet[GCSBackend | FsspecBackend] = weakref.WeakSet()


class Backend(ABC):
    """Read-only access to the objects of a dataset (``manifest.json``, ``tiles/tile_000000.dct``, ...)."""

    ranged_reads: bool = False
    """Whether :meth:`read_range` is a real ranged read (reading only those bytes), not the default that reads the whole
    object. A backend that overrides ``read_range`` this way sets it to ``True``. A batch of cells that touches more tiles
    than ``max_prefetch_tiles`` is read by first reading the start of each tile, which needs it."""

    @abstractmethod
    def read(self, name: str):
        """Return the object's bytes as a bytes-like object (``bytes`` or a uint8 ``ndarray``)."""

    @abstractmethod
    def exists(self, name: str) -> bool: ...

    def size(self, name: str) -> int:
        """Size of the object in bytes."""
        return len(self.read(name))

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        """``length`` bytes starting at ``offset`` (fewer if the object ends first). Backends should override this with a real
        ranged read; the default reads the whole object."""
        return bytes(memoryview(self.read(name))[offset : offset + length])

    def describe(self) -> str:
        return type(self).__name__


class LocalBackend(Backend):
    """Tiles in a local directory."""

    ranged_reads = True

    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(os.path.expanduser(root))

    def read(self, name: str) -> np.ndarray:
        return np.fromfile(os.path.join(self.root, name), dtype=np.uint8)

    def exists(self, name: str) -> bool:
        return os.path.exists(os.path.join(self.root, name))

    def size(self, name: str) -> int:
        return os.path.getsize(os.path.join(self.root, name))

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        with open(os.path.join(self.root, name), "rb") as f:
            f.seek(offset)
            return f.read(length)

    def describe(self) -> str:
        return f"local:{self.root}"


class CorruptGCSDownloadError(OSError):
    """A Google Cloud Storage download failed its checksum on every attempt.

    The message names the ``gs://`` object, the number of attempts and the checksums reported by the client. It is deliberately
    constructed from a single string: that is how a ``torch`` ``DataLoader`` rebuilds an exception raised in a worker process
    (``type(e)(message)``), so the message still arrives, readable, in the main process.
    """


def _data_corruption_types() -> tuple[type[BaseException], ...]:
    """The exception class(es) ``google-cloud-storage`` raises when a download does not match its checksum (none if it is
    not installed, in which case a client passed in by the caller can not raise them either)."""
    types: list[type[BaseException]] = []
    try:
        from google.cloud.storage.exceptions import DataCorruption

        types.append(DataCorruption)
    except ImportError:  # pragma: no cover  (older google-cloud-storage, or none)
        pass
    try:
        from google.resumable_media import DataCorruption as ResumableDataCorruption

        types.append(ResumableDataCorruption)
    except ImportError:  # pragma: no cover
        pass
    return tuple(types)


class GCSBackend(Backend):
    """Tiles under ``gs://bucket/prefix`` (requires ``google-cloud-storage``; credentials as for that library).

    The client is created lazily and not pickled, so a dataset using this backend can be sent to DataLoader workers. A forked
    process (a DataLoader worker on Linux) does the same: a client that this backend made is dropped in the forked process,
    which makes its own on first use, so that processes do not share the client's open connections. (A client that was passed
    in cannot be made again, so it is kept; use one that is safe to fork, or let the backend make its own.)
    Note: only exercised by this package's test-suite with fake clients (no network access there); the throttled-backend
    tests and benchmarks emulate a remote store.

    A download whose checksum does not match is almost always a transient transfer glitch, but ``google-cloud-storage`` does
    not retry it (it retries connection errors and 5xx responses only). ``read`` and ``read_range`` therefore download the
    object again, up to ``max_attempts`` times in all, pausing about 0.5 s, 1 s, 2 s, ... in between (each pause randomly
    lengthened by up to 50%), and log a warning for each repeat. If every attempt fails, :class:`CorruptGCSDownloadError` is
    raised, naming the object. Any other error is raised at once.
    """

    ranged_reads = True

    def __init__(self, bucket: str, prefix: str = "", client=None, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.bucket_name, self.prefix = bucket, prefix.strip("/")
        self.max_attempts = max_attempts
        self._client = client
        self._owns_client = client is None  # whether this object makes the client (so it can make another)
        self._bucket: Any = None
        _RESET_AFTER_FORK.add(self)

    def _blob(self, name: str):
        if self._bucket is None:
            if self._client is None:
                try:
                    from google.cloud import storage
                except ImportError as e:  # pragma: no cover
                    raise ImportError("GCSBackend needs google-cloud-storage (pip install google-cloud-storage)") from e
                self._client = storage.Client()
            self._bucket = self._client.bucket(self.bucket_name)
        return self._bucket.blob(f"{self.prefix}/{name}" if self.prefix else name)

    def _download(self, name: str, **kwargs) -> bytes:
        """``download_as_bytes`` of the object, repeated if the checksum of what arrived does not match."""
        corruption = _data_corruption_types()
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self._blob(name).download_as_bytes(**kwargs)
            except corruption as e:
                where = f"{self.describe().rstrip('/')}/{name}"
                if attempt == self.max_attempts:
                    raise CorruptGCSDownloadError(
                        f"{where}: the download failed its checksum on all {attempt} attempts. Last error: {e}"
                    ) from e
                pause = 0.5 * 2 ** (attempt - 1) * (1 + 0.5 * random.random())
                logger.warning(
                    "%s: the download failed its checksum (attempt %d of %d); trying again in %.1f s. Error: %s",
                    where,
                    attempt,
                    self.max_attempts,
                    pause,
                    e,
                )
                time.sleep(pause)
        raise AssertionError("unreachable")  # pragma: no cover

    def read(self, name: str) -> bytes:
        return self._download(name)

    def exists(self, name: str) -> bool:
        return self._blob(name).exists()

    def size(self, name: str) -> int:
        blob = self._blob(name)
        blob.reload()
        return int(blob.size)

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        return self._download(name, start=offset, end=offset + length - 1)  # `end` is inclusive

    def describe(self) -> str:
        return f"gs://{self.bucket_name}/{self.prefix}"

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_client"] = None
        state["_bucket"] = None
        return state

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        self._owns_client = True  # the client that was given (if any) was not pickled: this object makes its own
        _RESET_AFTER_FORK.add(self)

    def _reset_after_fork(self) -> None:
        if self._owns_client:
            self._client = None
            self._bucket = None


def _cat(fs: Any, path: str) -> bytes:
    return fs.cat_file(path)


def _cat_range(fs: Any, path: str, start: int, end: int) -> bytes:
    return fs.cat_file(path, start=start, end=end)


def _exists(fs: Any, path: str) -> bool:
    return fs.exists(path)


def _size(fs: Any, path: str) -> int:
    return int(fs.size(path))


class FsspecBackend(Backend):
    """Tiles under ``protocol://root`` on any storage that fsspec supports: ``s3://bucket/prefix`` (requires ``s3fs``),
    ``memory://...``, and so on. The object ``name`` is at ``root/name``.

    The filesystem is made on first use, with ``storage_options`` and fsspec's own configuration (the
    ``FSSPEC_<PROTOCOL>_<OPTION>`` environment variables, such as ``FSSPEC_S3_REQUESTER_PAYS=true``, and
    ``~/.config/fsspec``). For S3 the credentials are those of the default AWS credential chain, as for the ``aws`` command;
    when there are none at all (and no option says how to authenticate), requests are anonymous, which reads public buckets.

    If an operation is refused because of the credentials (missing, expired, or not allowed), the backend makes a new
    filesystem, which reads the credentials there are now, and tries once more. So after renewing expired credentials (for
    example ``aws sso login`` in a terminal), the next read in the same process works. If it is refused again,
    ``PermissionError`` is raised, naming the object and saying what to check. Other errors are raised as they are: s3fs and
    gcsfs already retry throttling, 5xx responses and connection errors.

    Like :class:`GCSBackend`, the filesystem is not pickled, and a filesystem that this backend made is dropped in a forked
    process (a DataLoader worker on Linux), which makes its own on first use. A ``filesystem`` that was passed in (for tests)
    is kept in a forked process, used as is, and not made again after a refusal.
    """

    ranged_reads = True

    def __init__(self, url: str, storage_options: dict | None = None, filesystem: Any = None) -> None:
        protocol, root = split_url(url)
        if filesystem is None:
            check_protocol(protocol)
        self.protocol, self.root = protocol, root.rstrip("/")
        self.storage_options = dict(storage_options or {})
        self._fs = filesystem
        self._owns_fs = filesystem is None  # whether this object makes the filesystem (so it can make another)
        # The options the filesystem is made with, and whether they are the S3 anonymous fallback: decided once (and again
        # after a refusal), and pickled, so that DataLoader workers do not each look for AWS credentials.
        self._options: dict | None = None
        self._anonymous = False
        self._lock = threading.Lock()
        _RESET_AFTER_FORK.add(self)

    def _filesystem(self) -> Any:
        fs = self._fs
        if fs is not None:
            return fs
        with self._lock:  # the IO threads may all get here at once
            if self._fs is None:
                if self._options is None:
                    self._options, self._anonymous = filesystem_options(self.protocol, self.storage_options)
                self._fs = make_filesystem(self.protocol, self._options, cached=False)
            return self._fs

    def _renew(self, refused: Any) -> Any:
        """A new filesystem after ``refused`` was refused the credentials (unless another thread has made one already)."""
        with self._lock:
            if self._fs is refused:
                self._options, self._anonymous = filesystem_options(self.protocol, self.storage_options, fresh=True)
                self._fs = make_filesystem(self.protocol, self._options, cached=False)
            return self._fs

    def _call(self, name: str, op, *args):
        """``op(fs, path, *args)``, made once more with a new filesystem if the credentials were refused."""
        path = f"{self.root}/{name}"
        fs = self._filesystem()
        try:
            return op(fs, path, *args)
        except Exception as e:
            if isinstance(e, FileNotFoundError) or not is_credential_error(e):
                raise
            error = e
        if self._owns_fs:
            try:
                return op(self._renew(fs), path, *args)
            except Exception as e:
                if isinstance(e, FileNotFoundError) or not is_credential_error(e):
                    raise
                error = e
        raise PermissionError(
            f"{self.describe()}/{name}: access was refused: {error}\n"
            f"{credentials_hint(self.describe(), anonymous=self._anonymous)}"
        ) from error

    def read(self, name: str) -> bytes:
        return self._call(name, _cat)

    def exists(self, name: str) -> bool:
        return self._call(name, _exists)

    def size(self, name: str) -> int:
        return self._call(name, _size)

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        return self._call(name, _cat_range, offset, offset + length)  # fsspec's `end` is exclusive

    def describe(self) -> str:
        return f"{self.protocol}://{self.root}"

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fs"] = None
        del state["_lock"]
        return state

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        self._owns_fs = True  # the filesystem that was given (if any) was not pickled: this object makes its own
        self._lock = threading.Lock()
        _RESET_AFTER_FORK.add(self)

    def _reset_after_fork(self) -> None:
        self._lock = threading.Lock()  # another thread of the parent may have held it at the fork
        if self._owns_fs:
            self._fs = None


def _reset_backends_after_fork() -> None:
    """Make a forked process drop the clients and filesystems that its inherited backends made (see :class:`GCSBackend` and
    :class:`FsspecBackend`), so that it does not share their open connections with its parent. Exceptions are only printed
    in an at-fork hook, so log them instead."""
    for backend in list(_RESET_AFTER_FORK):
        try:
            backend._reset_after_fork()
        except Exception:  # pragma: no cover
            logger.exception("could not reset a %s in a forked process", type(backend).__name__)


if hasattr(os, "register_at_fork"):  # not on Windows, where there is no fork
    os.register_at_fork(after_in_child=_reset_backends_after_fork)


class ThrottledBackend(Backend):
    """Wrap a backend and delay each read to emulate a remote store: ``latency_s`` plus ``nbytes / bandwidth_bytes_per_s``.

    The delay is per read (per thread), so concurrent reads overlap the way independent connections do; bandwidth is therefore
    *per stream*, not aggregate. Meant for tests and benchmarks.
    """

    def __init__(self, inner: Backend, *, latency_s: float = 0.0, bandwidth_bytes_per_s: float | None = None) -> None:
        self.inner, self.latency_s, self.bandwidth = inner, latency_s, bandwidth_bytes_per_s
        self.ranged_reads = inner.ranged_reads

    def _wait(self, t0: float, nbytes: int) -> None:
        """Sleep until the read that started at ``t0`` (``time.perf_counter``) and returned ``nbytes`` has taken its delay."""
        delay = self.latency_s + (nbytes / self.bandwidth if self.bandwidth else 0.0)
        remaining = delay - (time.perf_counter() - t0)
        if remaining > 0:
            time.sleep(remaining)

    def read(self, name: str):
        t0 = time.perf_counter()
        data = self.inner.read(name)
        self._wait(t0, len(data))
        return data

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        t0 = time.perf_counter()
        data = self.inner.read_range(name, offset, length)
        self._wait(t0, len(data))
        return data

    def size(self, name: str) -> int:
        return self.inner.size(name)

    def exists(self, name: str) -> bool:
        return self.inner.exists(name)

    def describe(self) -> str:
        bw = f"{self.bandwidth / 1e6:.0f} MB/s" if self.bandwidth else "unlimited"
        return f"throttled({self.inner.describe()}, latency={self.latency_s * 1e3:.0f} ms, {bw})"


class CountingBackend(Backend):
    """Wrap a backend and count what is read (for tests and benchmarks): ``bytes_read``, ``n_reads`` (whole-object reads),
    ``n_range_reads`` and the ``log`` of ``(name, offset, length)`` ranged reads (``offset`` is ``None`` for whole reads)."""

    def __init__(self, inner: Backend) -> None:
        self.inner = inner
        self.ranged_reads = inner.ranged_reads
        self.reset()

    def reset(self) -> None:
        self.bytes_read = 0
        self.n_reads = 0
        self.n_range_reads = 0
        self.log: list[tuple[str, int | None, int]] = []

    def read(self, name: str):
        data = self.inner.read(name)
        self.n_reads += 1
        self.bytes_read += len(data)
        self.log.append((name, None, len(data)))
        return data

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        data = self.inner.read_range(name, offset, length)
        self.n_range_reads += 1
        self.bytes_read += len(data)
        self.log.append((name, offset, len(data)))
        return data

    def size(self, name: str) -> int:
        return self.inner.size(name)

    def exists(self, name: str) -> bool:
        return self.inner.exists(name)

    def describe(self) -> str:
        return f"counting({self.inner.describe()})"


class RangeFile(io.RawIOBase):
    """A read-only seekable file object over one backend object, fetching exactly the ranges that are read (no read-ahead).

    Hand it to ``pyarrow.parquet.ParquetFile`` to read only the footer and the requested column chunks of a remote file.
    """

    def __init__(self, backend: Backend, name: str, size: int | None = None) -> None:
        self.backend, self.name = backend, name
        self._size = backend.size(name) if size is None else size
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._size - self._pos
        size = max(0, min(size, self._size - self._pos))
        data = self.backend.read_range(self.name, self._pos, size) if size else b""
        self._pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def open_backend(uri: str | Backend, storage_options: dict | None = None) -> Backend:
    """The :class:`Backend` for ``uri``: a local path or ``file://`` URI gives a :class:`LocalBackend`, ``gs://bucket/prefix``
    a :class:`GCSBackend`, and any other ``protocol://`` that fsspec supports (``s3://bucket/prefix``, ...) an
    :class:`FsspecBackend` made with ``storage_options``. A :class:`Backend` is returned as it is.

    Raises ``ValueError`` for a protocol that fsspec does not know, ``ImportError`` (saying what to install) when its package
    is missing, and ``ValueError`` for ``storage_options`` where they do not apply (a Backend, a local path, or ``gs://``,
    whose backend takes its credentials from google-cloud-storage).
    """
    if isinstance(uri, Backend):
        if storage_options:
            raise ValueError(
                "storage_options apply only to a URI: make the Backend that is passed in with them instead"
            )
        return uri
    uri = str(uri)
    if uri.startswith("file://"):
        uri = uri[len("file://") :]
    if "://" not in uri:
        if storage_options:
            raise ValueError(f"storage_options do not apply to a local path ({uri!r}); leave them out")
        return LocalBackend(uri)
    if uri.startswith("gs://"):
        if storage_options:
            raise ValueError(
                "storage_options do not apply to gs:// datasets, which are read with google-cloud-storage and its "
                "Application Default Credentials; leave them out"
            )
        bucket, _, prefix = uri[len("gs://") :].partition("/")
        return GCSBackend(bucket, prefix)
    return FsspecBackend(uri, storage_options)
