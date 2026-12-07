# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""Reading a dataset from any fsspec storage (:class:`FsspecBackend`), tested with the in-memory filesystem
(``memory://``). S3 itself is tested against a moto server in ``test_s3.py``."""

import os
import pickle
import threading
import uuid

import numpy as np
import pytest
from conftest import make_counts, run_in_forked_child, same

fsspec = pytest.importorskip("fsspec")

import deltacells.backends as backends_module  # noqa: E402
from deltacells import DatasetWriter, FsspecBackend, GCSBackend, open_backend, open_dataset  # noqa: E402
from deltacells._remote import GCS_HINT, credentials_hint  # noqa: E402
from deltacells.sink import CREDENTIALS_HINT  # noqa: E402

TILE, N_CELLS, N_GENES = 20, 150, 25  # 8 tiles, the last one smaller


@pytest.fixture
def memory_url():
    """A fresh ``memory://`` prefix, removed afterwards (the in-memory store is shared by the whole process)."""
    bucket = f"bkt-{uuid.uuid4().hex[:8]}"
    yield f"memory://{bucket}/ds"
    fs = fsspec.filesystem("memory")
    if fs.exists(bucket):
        fs.rm(bucket, recursive=True)


def put(url, name, data):
    fsspec.filesystem("memory").pipe(f"{url.partition('://')[2]}/{name}", data)


def test_reads_exists_size_and_describe(memory_url):
    put(memory_url, "a/x.bin", b"0123456789")
    b = FsspecBackend(memory_url + "/")  # a trailing slash is ignored
    assert b.describe() == memory_url and b.ranged_reads
    assert b.read("a/x.bin") == b"0123456789" and isinstance(b.read("a/x.bin"), bytes)
    assert b.exists("a/x.bin") and not b.exists("a/nope")
    assert b.size("a/x.bin") == 10 and isinstance(b.size("a/x.bin"), int)
    with pytest.raises(FileNotFoundError):
        b.read("a/nope")


@pytest.mark.parametrize(
    "offset, length, expected",
    [(2, 3, b"234"), (6, 4, b"6789"), (6, 100, b"6789"), (3, 0, b""), (3, -1, b""), (12, 5, b"")],
)
def test_read_range(memory_url, offset, length, expected):
    put(memory_url, "x.bin", b"0123456789")
    assert FsspecBackend(memory_url).read_range("x.bin", offset, length) == expected  # past the end: fewer bytes


def test_open_backend_dispatch(tmp_path, monkeypatch):
    assert isinstance(open_backend("memory://bkt/ds"), FsspecBackend)
    assert isinstance(open_backend("gs://bkt/p"), GCSBackend)
    with pytest.raises(ValueError, match="storage_options do not apply to gs://"):
        open_backend("gs://bkt/p", {"project": "x"})
    with pytest.raises(ValueError, match="local path"):
        open_backend(str(tmp_path), {"anon": True})
    with pytest.raises(ValueError, match="Backend"):
        open_backend(FsspecBackend("memory://bkt/ds"), {"anon": True})
    assert isinstance(open_backend(str(tmp_path), {}), backends_module.LocalBackend)  # empty options are no options
    with pytest.raises(ValueError, match="nosuch"):
        open_backend("nosuch://bkt/p")

    def missing(protocol):
        raise ImportError(f"Install s3fs to access {protocol}")

    monkeypatch.setattr(fsspec, "get_filesystem_class", missing)
    with pytest.raises(ImportError, match=r'pip install "deltacells\[s3\]"'):
        open_backend("s3://bkt/p")
    with pytest.raises(ImportError, match="Install s3fs to access abfs"):  # other protocols: what fsspec says
        open_backend("abfs://bkt/p")


def test_open_backend_s3_needs_nothing_until_it_reads():
    pytest.importorskip("s3fs")
    s3 = open_backend("s3://bkt/some/prefix/", {"requester_pays": True})
    assert isinstance(s3, FsspecBackend) and s3.describe() == "s3://bkt/some/prefix" and s3._fs is None
    assert s3.storage_options == {"requester_pays": True}


@pytest.fixture(scope="module")
def local_dataset(tmp_path_factory):
    """A small dataset with obs, written locally: (root, the matrix)."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from deltacells.obs import ObsSchema

    root = str(tmp_path_factory.mktemp("fsspec") / "ds")
    full = make_counts(N_CELLS, N_GENES, density=0.2, seed=5)
    rng = np.random.default_rng(5)
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(rng.choice(["t", "b", "nk"], N_CELLS)),
            "n_counts": np.asarray(full.sum(axis=1)).ravel().astype(np.float32),
        }
    )
    with DatasetWriter(
        root, n_genes=N_GENES, tile_size=TILE, obs_schema=ObsSchema.infer([obs]), obs_tiles_per_file=3, n_chunks=2
    ) as w:
        for lo in range(0, N_CELLS, TILE):
            w.add_tile(full[lo : lo + TILE], obs=obs.iloc[lo : lo + TILE])
    return root, full


def upload(root, url):
    fs = fsspec.filesystem("memory")
    for directory, _, files in os.walk(root):
        for f in files:
            local = os.path.join(directory, f)
            fs.put_file(local, f"{url.partition('://')[2]}/{os.path.relpath(local, root)}")


def test_a_dataset_reads_the_same_from_memory_as_from_disk(local_dataset, memory_url, tmp_path):
    root, full = local_dataset
    upload(root, memory_url)
    columns = ["cell_type", "n_counts"]
    remote = open_dataset(memory_url, obs_columns=columns, cache_dir=str(tmp_path / "remote"), max_prefetch_tiles=2)
    local = open_dataset(root, obs_columns=columns, cache_dir=str(tmp_path / "local"))
    assert isinstance(remote.backend, FsspecBackend)
    every = np.arange(N_CELLS)
    for cells in (every[:30], every[::-1], np.random.default_rng(0).integers(0, N_CELLS, 200)):
        assert same(remote.get_batch(cells).to_scipy(), full[cells])
    assert remote.stats["streaming_batches"] >= 2  # batches over more than 2 tiles: the ranged-read prefix path
    for c in columns:
        assert np.array_equal(remote.obs.take(every, [c])[c], local.obs.take(every, [c])[c])


def test_pickled_backend_leaves_the_filesystem_behind_and_makes_its_own(memory_url):
    put(memory_url, "x", b"abc")
    b = FsspecBackend(memory_url)
    assert b.read("x") == b"abc" and b._fs is not None
    blob = pickle.dumps(b)
    assert b"MemoryFileSystem" not in blob
    c = pickle.loads(blob)
    assert c._fs is None and c.read("x") == b"abc" and c._fs is not b._fs


def test_forked_process_makes_its_own_filesystem_but_keeps_a_given_one(memory_url):
    put(memory_url, "x", b"abc")
    made = FsspecBackend(memory_url)
    assert made.read("x") == b"abc"
    parent_fs = made._fs
    assert run_in_forked_child(lambda: (made._fs is None, made.read("x"))) == (True, b"abc")
    assert made._fs is parent_fs

    given_fs = fsspec.filesystem("memory")
    given = FsspecBackend(memory_url, filesystem=given_fs)
    assert run_in_forked_child(lambda: (given._fs is given_fs, given.read("x"))) == (True, b"abc")


def test_concurrent_first_use_makes_one_filesystem(memory_url, monkeypatch):
    put(memory_url, "x", b"abc")
    made = []
    real = backends_module.make_filesystem

    def counting(*args, **kwargs):
        made.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(backends_module, "make_filesystem", counting)
    b = FsspecBackend(memory_url)
    start = threading.Barrier(16)
    results = []

    def read():
        start.wait()
        results.append(b.read("x"))

    threads = [threading.Thread(target=read) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [b"abc"] * 16 and len(made) == 1


class Refusing:
    """A filesystem whose reads fail with ``errors`` (one per read, in turn) and then succeed."""

    def __init__(self, errors):
        self.errors = errors
        self.reads = 0

    def cat_file(self, path, start=None, end=None):
        self.reads += 1
        if self.errors:
            raise self.errors.pop(0)
        return b"abc"


def refusing_backend(monkeypatch, errors):
    """A backend whose filesystems are :class:`Refusing`, sharing ``errors``; returns it and the filesystems made."""
    made = []

    def make(protocol, options, *, cached):
        made.append(Refusing(errors))
        return made[-1]

    monkeypatch.setattr(backends_module, "make_filesystem", make)
    return FsspecBackend("memory://bkt/ds"), made


def test_a_refusal_makes_a_new_filesystem_and_tries_again(monkeypatch):
    b, made = refusing_backend(monkeypatch, [PermissionError("expired")])
    assert b.read("x") == b"abc" and len(made) == 2 and made[1].reads == 1
    assert b.read("x") == b"abc" and len(made) == 2  # the new one is kept


def test_a_second_refusal_names_the_object_and_says_what_to_check(monkeypatch):
    b, made = refusing_backend(monkeypatch, [PermissionError("no"), PermissionError("still no")])
    with pytest.raises(
        PermissionError, match=r"(?s)memory://bkt/ds/tiles/x: access was refused: still no\n.*memory://"
    ):
        b.read("tiles/x")
    assert len(made) == 2


def test_a_given_filesystem_is_not_made_again_after_a_refusal():
    fs = Refusing([PermissionError("no")])
    with pytest.raises(PermissionError, match="access was refused: no"):
        FsspecBackend("memory://bkt/ds", filesystem=fs).read("x")
    assert fs.reads == 1


@pytest.mark.parametrize("error", [FileNotFoundError("gone"), ValueError("bad"), ConnectionError("reset")])
def test_other_errors_are_raised_at_once(monkeypatch, error):
    b, made = refusing_backend(monkeypatch, [error])
    with pytest.raises(type(error), match=str(error)):
        b.read("x")
    assert len(made) == 1 and made[0].reads == 1


def test_botocore_credential_errors_are_refusals(monkeypatch):
    exceptions = pytest.importorskip("botocore.exceptions")
    expired = PermissionError("The provided token has expired")  # as s3fs raises a ClientError (translate_boto_error)
    expired.__cause__ = exceptions.ClientError({"Error": {"Code": "ExpiredToken", "Message": "expired"}}, "GetObject")
    for error in (exceptions.NoCredentialsError(), exceptions.SSOTokenLoadError(error_msg="no token"), expired):
        b, made = refusing_backend(monkeypatch, [error])
        assert b.read("x") == b"abc" and len(made) == 2


def test_credentials_hint_per_protocol():
    assert CREDENTIALS_HINT == GCS_HINT == credentials_hint("gs://b/p")
    assert "gcloud auth application-default login" in CREDENTIALS_HINT
    s3 = credentials_hint("s3://b/p")
    assert "aws sso login" in s3 and "AWS_PROFILE" in s3 and "FSSPEC_S3_REQUESTER_PAYS" in s3
    assert "No AWS credentials were found" not in s3
    assert credentials_hint("s3a://b/p", anonymous=True).startswith("No AWS credentials were found")
    other = credentials_hint("abfs://b/p")
    assert "abfs://" in other and "FSSPEC_ABFS_<OPTION>" in other and "storage_options" in other
