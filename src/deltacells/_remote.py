# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""Remote storage through fsspec, shared by reading (:mod:`deltacells.backends`) and writing (:mod:`deltacells.sink`):
URLs, checking a protocol, the options a filesystem is made with, recognising a refusal of the credentials, and what to say
about it.

deltacells never takes credentials as arguments. A filesystem is made with ``storage_options`` (if any) and fsspec's own
configuration (the ``FSSPEC_<PROTOCOL>_<OPTION>`` environment variables and ``~/.config/fsspec``), which fsspec applies under
the explicit options. For S3 the credentials are those of the default AWS credential chain, as for the ``aws`` command; when
there are none at all, the request is made anonymously, so that public buckets can be read with no setup.
"""

from __future__ import annotations

import functools
import json
from typing import Any

S3_PROTOCOLS = ("s3", "s3a")
# options that say how to authenticate to S3: if any is set, the anonymous fallback is not considered
_S3_AUTH_OPTIONS = ("anon", "key", "secret", "token", "profile", "session")
# codes of a botocore ClientError that mean the credentials were refused or are no longer valid (a HEAD request has no body,
# so an expired token can come back as a bare 400)
_REFUSED_CODES = frozenset(
    ["ExpiredToken", "ExpiredTokenException", "InvalidAccessKeyId", "InvalidToken", "SignatureDoesNotMatch"]
    + ["TokenRefreshRequired", "RequestExpired", "AccessDenied", "403", "400"]
)

GCS_HINT = (
    "Check the credentials: for gs:// paths deltacells uses the Google Application Default Credentials, not the login of "
    "gcloud or gsutil. On a Compute Engine VM these are the VM's service account by default, and its access scopes may allow "
    "reading but not writing. Run `gcloud auth application-default login` to use your own account instead."
)
S3_HINT = (
    "Check the credentials: for s3:// paths deltacells uses the default AWS credential chain, as the aws command does: the "
    "AWS_* environment variables, then ~/.aws/config and ~/.aws/credentials for the profile AWS_PROFILE (or default), then "
    "the machine's role. If the credentials expired, renew them (for example `aws sso login`) and try again: there is no need "
    "to restart Python. If you use `aws --profile NAME`, set AWS_PROFILE=NAME. For a requester-pays bucket, set "
    "FSSPEC_S3_REQUESTER_PAYS=true (you pay for the transfer)."
)
S3_ANONYMOUS = (
    "No AWS credentials were found, so the request was made anonymously, which only works for reading public buckets. "
)


def is_remote(path: str) -> bool:
    """Whether ``path`` is a URL (``s3://...``, ``gs://...``) rather than a local path."""
    return "://" in path


def split_url(url: str) -> tuple[str, str]:
    """``("s3", "bucket/prefix")`` for ``s3://bucket/prefix``."""
    protocol, _, path = url.partition("://")
    return protocol, path


def check_protocol(protocol: str) -> None:
    """Raise now if fsspec cannot make a filesystem for ``protocol``: ``ValueError`` if it does not know it, ``ImportError``
    (saying what to install) if the package that implements it is missing."""
    try:
        import fsspec
    except ImportError as e:  # pragma: no cover
        raise ImportError(f"{protocol}:// paths need fsspec (pip install fsspec)") from e
    try:
        fsspec.get_filesystem_class(protocol)
    except ValueError as e:
        raise ValueError(f"unsupported URI scheme {protocol}://: fsspec does not know the protocol {protocol!r}") from e
    except ImportError as e:
        if protocol in S3_PROTOCOLS:
            hint = 'pip install "deltacells[s3]"'
        elif protocol == "gs":
            hint = 'pip install "deltacells[gcs]"'
        else:
            hint = str(e)
        raise ImportError(f"{protocol}:// paths need a package that is not installed: {hint}") from e


# The options decided for each (protocol, storage_options), so that the AWS credential chain, which can take a second when it
# finds nothing, is looked at once per process and not for every file. ``fresh=True`` decides again (after a refusal).
_DECIDED: dict[tuple[str, str], tuple[dict, bool]] = {}


def filesystem_options(protocol: str, storage_options: dict | None = None, *, fresh: bool = False) -> tuple[dict, bool]:
    """The options to make a filesystem for ``protocol`` with, and whether the S3 anonymous fallback is in them.

    The options are ``storage_options``; fsspec adds its own configuration under them when the filesystem is made. For S3 (and
    S3A), when no option says how to authenticate, neither in ``storage_options`` nor in fsspec's configuration, and the AWS
    credential chain finds no credentials, ``anon=True`` is added: public buckets can then be read with no setup.
    """
    key = (protocol, json.dumps(storage_options or {}, sort_keys=True, default=repr))
    decided = None if fresh else _DECIDED.get(key)
    if decided is None:
        options = dict(storage_options or {})
        anonymous = protocol in S3_PROTOCOLS and not _s3_auth_configured(options) and not _aws_credentials_found()
        if anonymous:
            options["anon"] = True
        decided = _DECIDED[key] = (options, anonymous)
    return dict(decided[0]), decided[1]


def _s3_auth_configured(options: dict) -> bool:
    import fsspec.config

    configured = dict(options)
    for protocol in S3_PROTOCOLS:  # fsspec applies the configuration of each name of the filesystem class
        configured.update(fsspec.config.conf.get(protocol, {}))
    return any(k in configured for k in _S3_AUTH_OPTIONS)


def _aws_credentials_found() -> bool:
    import botocore.session

    return botocore.session.get_session().get_credentials() is not None


@functools.lru_cache(maxsize=1)
def _botocore_errors() -> tuple[tuple[type[BaseException], ...], type[BaseException] | None]:
    """botocore's exceptions that mean the credentials are missing or no longer valid, and its ``ClientError`` (none if
    botocore is not installed, in which case nothing can raise them)."""
    try:
        import botocore.exceptions as be
    except ImportError:
        return (), None
    names = ["NoCredentialsError", "PartialCredentialsError", "CredentialRetrievalError", "TokenRetrievalError"]
    names += ["SSOError", "NoAuthTokenError", "RefreshWithMFAUnsupportedError"]
    return tuple(getattr(be, n) for n in names if hasattr(be, n)), be.ClientError


def is_credential_error(error: BaseException) -> bool:
    """Whether ``error``, or an exception it was raised from (``__cause__`` / ``__context__``), is the storage refusing the
    credentials, or the credentials being missing or expired. Trying again with the same credentials does not change that."""
    credential_errors, client_error = _botocore_errors()
    seen: set[int] = set()
    todo: list[BaseException | None] = [error]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, PermissionError) or isinstance(e, credential_errors):
            return True
        # gcsfs: an HttpError with a ``code``, or an OSError whose message starts with Forbidden (a 403)
        if getattr(e, "code", None) in (401, 403):
            return True
        if isinstance(e, OSError) and str(e).startswith(("Forbidden", "Unauthorized")):
            return True
        if client_error is not None and isinstance(e, client_error):
            if getattr(e, "response", {}).get("Error", {}).get("Code") in _REFUSED_CODES:
                return True
        todo += [e.__cause__, e.__context__]
    return False


def credentials_hint(url: str, *, anonymous: bool = False) -> str:
    """What to check when the storage of ``url`` refused the credentials; ``anonymous``: the request was anonymous because
    no AWS credentials were found (the S3 fallback)."""
    protocol = split_url(url)[0]
    if protocol == "gs":
        return GCS_HINT
    if protocol in S3_PROTOCOLS:
        return (S3_ANONYMOUS if anonymous else "") + S3_HINT
    return (
        f"Check the credentials: the {protocol}:// filesystem refused them. See the documentation of fsspec's implementation "
        f"for {protocol}://; its options can be given as storage_options or as FSSPEC_{protocol.upper()}_<OPTION> "
        "environment variables."
    )


def forget_credentials(url: str, storage_options: dict | None = None) -> bool:
    """After the storage of ``url`` refused the credentials: decide the options again and drop fsspec's cached filesystems of
    that protocol, so that the next filesystem made uses the credentials there are now (renewed ones, or ones that appeared
    after an anonymous start). Returns whether the request was (and would again be) anonymous."""
    protocol = split_url(url)[0]
    _, anonymous = filesystem_options(protocol, storage_options, fresh=True)
    try:
        import fsspec

        fsspec.get_filesystem_class(protocol).clear_instance_cache()
    except (ImportError, ValueError):  # pragma: no cover  (a filesystem that was passed in, for a test)
        pass
    return anonymous


def make_filesystem(protocol: str, options: dict, *, cached: bool) -> Any:
    """``fsspec.filesystem(protocol, **options)``; with ``cached=False``, a new instance even if fsspec has one for these
    options (fsspec's configuration is applied either way)."""
    import fsspec

    if cached:
        return fsspec.filesystem(protocol, **options)
    return fsspec.filesystem(protocol, skip_instance_cache=True, **options)
