# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""``s3://`` datasets, tested against a local moto S3 server (no network).

Every test runs with the AWS environment isolated (fixture ``aws``): no ``AWS_*`` or ``FSSPEC_*`` variables, no AWS config,
credentials or legacy ``~/.boto`` file, no instance metadata, and an empty fsspec configuration. So the default AWS credential
chain finds nothing unless a test sets ``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY``. The code under test reaches moto
through ``AWS_ENDPOINT_URL_S3`` (botocore's endpoint variable for S3), unchanged.
"""

import os
import uuid

import numpy as np
import pytest
from conftest import make_counts, same

fsspec_config = pytest.importorskip("fsspec.config")
s3fs = pytest.importorskip("s3fs")
moto_server = pytest.importorskip("moto.server")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

import deltacells.backends as backends_module  # noqa: E402
from deltacells import (  # noqa: E402
    DatasetWriter,
    FsspecBackend,
    _remote,  # noqa: E402
    open_dataset,
)
from deltacells._remote import filesystem_options, make_filesystem  # noqa: E402
from deltacells.obs import ObsSchema  # noqa: E402
from deltacells.sink import FsspecSink  # noqa: E402

TILE, N_CELLS, N_GENES = 20, 90, 15
KEYS = {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing"}  # moto accepts any


@pytest.fixture(scope="module")
def endpoint():
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    yield f"http://{host}:{port}"
    server.stop()


@pytest.fixture
def aws(monkeypatch, tmp_path, endpoint):
    """The isolated AWS environment, with S3 at the moto server and no credentials."""
    for name in list(os.environ):
        if name.startswith(("AWS_", "FSSPEC_")):
            monkeypatch.delenv(name)
    for name in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE", "BOTO_CONFIG"):
        monkeypatch.setenv(name, str(tmp_path / "does-not-exist"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", endpoint)
    monkeypatch.setattr(fsspec_config, "conf", {})
    monkeypatch.setattr(_remote, "_DECIDED", {})
    s3fs.S3FileSystem.clear_instance_cache()
    yield monkeypatch
    s3fs.S3FileSystem.clear_instance_cache()


def admin(public: bool = False):
    """A filesystem with credentials, to set up buckets (``public``: every object written is readable by anyone)."""
    extra = {"ACL": "public-read"} if public else {}
    return s3fs.S3FileSystem(key="testing", secret="testing", s3_additional_kwargs=extra, skip_instance_cache=True)


def new_bucket(public: bool = False) -> str:
    name = f"bkt-{uuid.uuid4().hex[:10]}"
    admin().mkdir(name, acl="public-read" if public else "private")
    return name


@pytest.fixture(scope="module")
def local_dataset(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("s3") / "ds")
    full = make_counts(N_CELLS, N_GENES, density=0.25, seed=9)
    obs = pd.DataFrame({"cell_type": pd.Categorical(np.random.default_rng(9).choice(["x", "y"], N_CELLS))})
    with DatasetWriter(root, n_genes=N_GENES, tile_size=TILE, obs_schema=ObsSchema.infer([obs]), n_chunks=2) as w:
        for lo in range(0, N_CELLS, TILE):
            w.add_tile(full[lo : lo + TILE], obs=obs.iloc[lo : lo + TILE])
    return root, full, obs


def upload(root, url, public=False):
    fs = admin(public)
    for directory, _, files in os.walk(root):
        for f in files:
            local = os.path.join(directory, f)
            fs.put_file(local, f"{url[len('s3://') :]}/{os.path.relpath(local, root)}")


def check_reads(ds, full, obs):
    every = np.arange(N_CELLS)
    assert same(ds.get_batch(every[::-1]).to_scipy(), full[::-1])
    codes = ds.obs.take(every, ["cell_type"])["cell_type"]
    assert np.array_equal(np.asarray(ds.obs.categories("cell_type"))[codes], obs["cell_type"].to_numpy())


# ---------------------------------------------------------------------------------------------- the anonymous fallback


def test_no_credentials_means_anonymous(aws):
    assert filesystem_options("s3") == ({"anon": True}, True)
    b = FsspecBackend("s3://bkt/ds")
    b._filesystem()
    assert b._anonymous and b._fs.anon


def test_credentials_in_the_environment_are_used(aws):
    for k, v in KEYS.items():
        aws.setenv(k, v)
    assert filesystem_options("s3") == ({}, False)


@pytest.mark.parametrize("configured", ["storage_options", "fsspec_config"])
def test_an_option_that_says_how_to_authenticate_is_not_second_guessed(aws, configured):
    def never():
        raise AssertionError("the credential chain was looked at")

    aws.setattr(_remote, "_aws_credentials_found", never)
    if configured == "storage_options":
        assert filesystem_options("s3", {"anon": False}) == ({"anon": False}, False)
    else:
        fsspec_config.conf["s3"] = {"anon": False}
        assert filesystem_options("s3") == ({}, False)
        assert make_filesystem("s3", {}, cached=False).anon is False  # fsspec applies its configuration


def test_requester_pays_from_the_fsspec_configuration_keeps_the_fallback(aws):
    fsspec_config.conf["s3"] = {"requester_pays": True}  # as FSSPEC_S3_REQUESTER_PAYS=true sets it
    options, anonymous = filesystem_options("s3")
    assert anonymous and options == {"anon": True}
    fs = make_filesystem("s3", options, cached=False)
    assert fs.anon and fs.req_kw == {"RequestPayer": "requester"}


# ---------------------------------------------------------------------------------------------- reading and writing


def test_a_dataset_reads_back_from_s3(aws, local_dataset, tmp_path):
    root, full, obs = local_dataset
    url = f"s3://{new_bucket()}/ds"
    upload(root, url)
    for k, v in KEYS.items():
        aws.setenv(k, v)
    ds = open_dataset(url, obs_columns=["cell_type"], cache_dir=str(tmp_path), max_prefetch_tiles=2)
    assert isinstance(ds.backend, FsspecBackend) and not ds.backend._anonymous
    check_reads(ds, full, obs)
    assert ds.stats["streaming_batches"] == 1


def test_a_public_dataset_reads_without_credentials(aws, local_dataset, tmp_path):
    root, full, obs = local_dataset
    url = f"s3://{new_bucket(public=True)}/ds"
    upload(root, url, public=True)
    ds = open_dataset(url, obs_columns=["cell_type"], cache_dir=str(tmp_path))
    assert ds.backend._anonymous
    check_reads(ds, full, obs)


def test_a_private_dataset_without_credentials_says_none_were_found(aws, local_dataset):
    url = f"s3://{new_bucket()}/ds"
    upload(local_dataset[0], url)
    with pytest.raises(PermissionError, match=r"(?s)manifest.json: access was refused.*No AWS credentials were found"):
        open_dataset(url)


def test_logging_in_after_a_refusal_needs_no_restart(aws, local_dataset):
    url = f"s3://{new_bucket()}/ds"
    upload(local_dataset[0], url)
    b = FsspecBackend(url)
    seen = []
    real = backends_module._cat

    def log_in_then_read(fs, path):  # the user logs in (in a terminal) while the first, anonymous, read is refused
        seen.append(fs.anon)
        if len(seen) == 1:
            for k, v in KEYS.items():
                aws.setenv(k, v)
        return real(fs, path)

    aws.setattr(backends_module, "_cat", log_in_then_read)
    assert b.read("manifest.json").startswith(b"{")
    assert seen == [True, False] and not b._anonymous


class RefusesWrites:
    """An S3 filesystem that refuses uploads as S3 does an anonymous one (moto does not enforce ACLs on writes)."""

    def __init__(self):
        self.fs = admin()

    def put_file(self, local, remote):
        raise PermissionError("Access Denied")

    def __getattr__(self, name):
        return getattr(self.fs, name)


def test_writing_without_credentials_says_none_were_found(aws):
    with pytest.raises(PermissionError, match=r"(?s)was refused.*No AWS credentials were found.*aws sso login"):
        FsspecSink(f"s3://{new_bucket()}/out", RefusesWrites()).probe()
    for k, v in KEYS.items():  # with credentials, the refusal is not blamed on their absence
        aws.setenv(k, v)
    with pytest.raises(PermissionError, match="was refused") as refused:
        FsspecSink(f"s3://{new_bucket()}/out", RefusesWrites()).probe()
    assert "No AWS credentials" not in str(refused.value) and "aws sso login" in str(refused.value)


def h5ad(tmp_path, name, x, seed):
    anndata = pytest.importorskip("anndata")
    obs = pd.DataFrame(
        {"donor": pd.Categorical([f"d{seed}"] * x.shape[0])}, index=[f"{name}{i}" for i in range(x.shape[0])]
    )
    var = pd.DataFrame(index=[f"g{j}" for j in range(N_GENES)])
    path = str(tmp_path / f"{name}.h5ad")
    anndata.AnnData(X=x, obs=obs, var=var).write_h5ad(path)
    return path


def test_convert_from_and_to_s3(aws, tmp_path):
    from deltacells.convert import convert_h5ad

    for k, v in KEYS.items():
        aws.setenv(k, v)
    parts = [make_counts(n, N_GENES, density=0.3, seed=s) for s, n in enumerate((35, 28))]
    local = [h5ad(tmp_path, f"part{k}", x, k) for k, x in enumerate(parts)]
    bucket = new_bucket()
    inputs = []
    for path in local:
        inputs.append(f"s3://{bucket}/h5ad/{os.path.basename(path)}")
        admin().put_file(path, inputs[-1][len("s3://") :])
    expected = np.vstack([x.toarray() for x in parts])

    convert_h5ad(local, f"s3://{bucket}/from-local", tile_size=TILE, sort_genes=False, workers=1, log=None)
    convert_h5ad(inputs, str(tmp_path / "from-s3"), tile_size=TILE, sort_genes=False, workers=1, log=None)
    for url in (f"s3://{bucket}/from-local", str(tmp_path / "from-s3")):
        ds = open_dataset(url, cache_dir=str(tmp_path / "cache"))
        assert same(ds.get_batch(np.arange(len(expected))).to_scipy(), expected)
