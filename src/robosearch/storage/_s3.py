"""The ``s3://`` backend of the data lake (ADR-0015): client construction and error scrubbing.

L2 private module; only ``storage`` uses it. ``s3fs`` / ``botocore`` are imported lazily, so the
default install (no ``s3`` extra) and every ``file://`` path never load them.

**Where client options come from.** ``Settings.s3_storage_options()`` (process settings,
``get_settings()``) is the only source of endpoint and credentials. Everything else that could
silently change them is shut off here:

* the AWS configuration chain: the botocore session reads no ``AWS_*`` variable and no file
  (``~/.aws/config``, ``~/.aws/credentials``, ``~/.aws/models``), so a developer's cloud profile
  can be neither used nor even opened, and no instance-metadata lookup happens;
* fsspec's own configuration (``FSSPEC_S3_*``, ``~/.config/fsspec``): every connection argument
  is passed explicitly, which wins over it;
* HTTP proxy variables, for a loopback endpoint.

**Errors.** Endpoints and credentials must never reach logs, manifests or persisted files
(CLAUDE.md 8, invariant 14), but HTTP client errors quote the URL. :func:`scrubbed_errors`
replaces such an exception by one of the same *kind* (``FileNotFoundError``, ``PermissionError``,
other ``OSError``; anything else becomes :class:`~robosearch.storage.errors.StorageError`) with a
redacted message and no printed cause.
"""

from __future__ import annotations

import contextlib
import importlib
import ipaddress
import os
import secrets
import threading
from collections.abc import Callable
from types import TracebackType
from typing import Any, Final, cast
from urllib.parse import urlsplit

from robosearch.settings import ServiceConfigError, Settings, get_settings
from robosearch.storage.errors import StorageError

__all__ = [
    "async_filesystem",
    "filesystem",
    "get_object",
    "put_if",
    "read_versioned",
    "require_conditional_writes",
    "reset_clients",
    "scrubbed_errors",
]

_CLIENT_PACKAGES: Final[frozenset[str]] = frozenset({"s3fs", "botocore", "aiobotocore", "aiohttp"})
_MIN_SECRET_LENGTH: Final[int] = 3
_REDACTED: Final[str] = "<redacted>"
_CONFLICTS: Final[frozenset[str]] = frozenset(
    {"PreconditionFailed", "ConditionalRequestConflict"}  # HTTP 412 / 409
)

_lock = threading.Lock()
_clients: dict[tuple[object, ...], Any] = {}
_loader: Any = None
_conditional: set[tuple[str | None, str]] = set()  # (endpoint, bucket) that honour conditions


# ------------------------------------------------------------------------------ construction
def _import(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise StorageError(
            "install s3fs (the 's3' extra: uv sync --extra s3) to use s3:// URIs"
        ) from exc


def _is_loopback(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _isolated_session() -> Any:
    """An ``AioSession`` that reads neither the environment nor any AWS file.

    Every botocore session variable keeps its built-in default but loses its environment
    variable and config-file key; the two files point at ``os.devnull`` and the service models
    are loaded from the botocore package only. The model loader is shared between sessions (it
    only caches the packaged JSON), which makes a new client cost milliseconds instead of ~70.
    """
    global _loader
    session_module = _import("aiobotocore.session")
    provider = _import("botocore.configprovider")
    loaders = _import("botocore.loaders")
    defaults = cast("dict[str, tuple[Any, ...]]", provider.BOTOCORE_DEFAUT_SESSION_VARIABLES)
    variables: dict[str, tuple[Any, ...]] = {
        name: (None, None, spec[2], spec[3]) for name, spec in defaults.items()
    }
    variables["config_file"] = (None, None, os.devnull, None)
    variables["credentials_file"] = (None, None, os.devnull, None)
    session: Any = session_module.AioSession(session_vars=variables)
    with _lock:
        if _loader is None:
            _loader = loaders.Loader(
                extra_search_paths=[loaders.Loader.BUILTIN_DATA_PATH],
                include_default_search_paths=False,
            )
    session.register_component("data_loader", _loader)
    return session


def _client_options(settings: Settings) -> dict[str, Any]:
    try:
        options: dict[str, Any] = dict(settings.s3_storage_options())
    except ServiceConfigError as exc:
        raise StorageError(str(exc)) from None
    options.setdefault("key", None)  # explicit values win over fsspec's configuration files
    options.setdefault("secret", None)
    for name in ("token", "endpoint_url", "username", "password"):
        options[name] = None
    options["requester_pays"] = False
    options["s3_additional_kwargs"] = {}
    endpoint = settings.s3_endpoint_url or ""
    options["config_kwargs"] = {"proxies": {}} if _is_loopback(endpoint) else {}
    return options


def _new_filesystem(settings: Settings, *, asynchronous: bool) -> Any:
    module = _import("s3fs")
    options = _client_options(settings)
    return module.S3FileSystem(
        **options,
        session=_isolated_session(),
        asynchronous=asynchronous,
        skip_instance_cache=True,
    )


def filesystem() -> Any:
    """The process-wide synchronous client (an ``fsspec`` filesystem with scrubbed errors).

    Raises :class:`StorageError` when ``s3fs`` is not installed or no endpoint is configured.
    """
    settings = get_settings()
    secret = settings.s3_secret_access_key
    key_id = settings.s3_access_key_id
    identity: tuple[object, ...] = (
        os.getpid(),
        settings.s3_endpoint_url,
        settings.s3_region,
        None if key_id is None else hash(key_id.get_secret_value()),
        None if secret is None else hash(secret.get_secret_value()),
    )
    with _lock:
        cached = _clients.get(identity)
    if cached is None:
        client = _ScrubbingFileSystem(_new_filesystem(settings, asynchronous=False))
        with _lock:
            cached = _clients.setdefault(identity, client)
    return cached


def async_filesystem() -> Any:
    """A new ``asynchronous=True`` client for one zarr ``FsspecStore`` (the caller closes it).

    It is never shared: an async client is bound to the event loop that first uses it.
    """
    return _new_filesystem(get_settings(), asynchronous=True)


def reset_clients() -> None:
    """Forget the cached clients and server checks (tests that change the configuration)."""
    with _lock:
        _clients.clear()
        _conditional.clear()


# --------------------------------------------------------------------------- versioned objects
async def get_object(client: Any, key: str) -> tuple[bytes, str]:
    """Bytes of the object ``bucket/key`` and the ETag of exactly those bytes (one GET)."""
    bucket, name, _ = client.split_path(key)

    async def fetch() -> tuple[bytes, str]:
        response: Any = await client._call_s3("get_object", Bucket=bucket, Key=name)
        body: Any = response["Body"]
        try:
            return bytes(await body.read()), str(response["ETag"])
        finally:
            body.close()

    retried: Any = _import("s3fs.core")._error_wrapper  # retries a broken body, as s3fs does
    return cast("tuple[bytes, str]", await retried(fetch, retries=client.retries))


def _error_code(exc: BaseException) -> str | None:
    current: BaseException | None = exc
    while current is not None:
        response: Any = getattr(current, "response", None)
        if isinstance(response, dict):
            return str(cast("dict[str, Any]", response).get("Error", {}).get("Code"))
        current = current.__cause__
    return None


async def _put_if(client: Any, key: str, data: bytes, etag: str | None) -> bool:
    bucket, name, _ = client.split_path(key)
    condition = {"IfNoneMatch": "*"} if etag is None else {"IfMatch": etag}
    try:
        await client._call_s3("put_object", Bucket=bucket, Key=name, Body=data, **condition)
    except Exception as exc:
        code = _error_code(exc)
        if code in _CONFLICTS or (etag is not None and code == "NoSuchKey"):
            return False
        raise
    return True


def _run_sync(function: Callable[..., Any], *args: object) -> Any:
    """Run a coroutine function on the loop of the process-wide client."""
    client: Any = filesystem()._inner
    runner: Any = importlib.import_module("fsspec.asyn").sync
    with scrubbed_errors():
        return runner(client.loop, function, client, *args)


def read_versioned(key: str) -> tuple[bytes, str]:
    """:func:`get_object` on the synchronous client (``FileNotFoundError`` if absent)."""
    return cast("tuple[bytes, str]", _run_sync(get_object, key))


def put_if(key: str, data: bytes, etag: str | None) -> bool:
    """Conditional single-object write: ``etag=None`` creates only if absent (``If-None-Match:
    *``), otherwise replaces only that version (``If-Match``). ``False`` when the condition does
    not hold; nothing is written then. Requires a server that honours conditional requests
    (``storage.uri`` checks that)."""
    return cast("bool", _run_sync(_put_if, key, data, etag))


def require_conditional_writes(key: str) -> None:
    """Once per process and bucket, before the first conditional write: the server must refuse a
    write whose condition does not hold. A server that silently ignores the headers would let
    concurrent writers overwrite each other, so it is a :class:`StorageError`.

    Checked on a throw-away object beside ``key`` (removed again), never on ``key`` itself.
    """
    server = (get_settings().s3_endpoint_url, key.split("/", 1)[0])
    if server in _conditional:
        return
    probe = f"{key}.conditional-check-{secrets.token_hex(8)}"
    try:
        honoured = (
            put_if(probe, b"1", None)
            and not put_if(probe, b"2", None)  # If-None-Match on an existing object
            and not put_if(probe, b"3", '"00000000000000000000000000000000"')  # stale If-Match
        )
    finally:
        with contextlib.suppress(FileNotFoundError):
            filesystem().rm_file(probe)
    if not honoured:
        raise StorageError(
            "this S3 server ignores conditional writes (If-Match / If-None-Match): concurrent "
            "writers of one lake would silently lose data; use a server that honours them "
            "(ADR-0015)"
        )
    with _lock:
        _conditional.add(server)


# ------------------------------------------------------------------------------ error hygiene
def _sensitive_values() -> list[str]:
    settings = get_settings()
    values: list[str] = []
    if settings.s3_endpoint_url is not None:
        values += [settings.s3_endpoint_url, urlsplit(settings.s3_endpoint_url).netloc]
    for secret in (settings.s3_secret_access_key, settings.s3_access_key_id):
        if secret is not None:
            values.append(secret.get_secret_value())
    return [v for v in values if len(v) >= _MIN_SECRET_LENGTH]


def _chain(exc: BaseException) -> list[BaseException]:
    """``exc`` and every exception a traceback of it would show: causes, and contexts that are
    not suppressed (``raise ... from``)."""
    seen: list[BaseException] = []
    todo: list[BaseException | None] = [exc]
    while todo:
        current = todo.pop()
        if current is None or any(current is s for s in seen):
            continue
        seen.append(current)
        todo.append(current.__cause__)
        if not current.__suppress_context__:
            todo.append(current.__context__)
    return seen


def _scrubbed(exc: Exception) -> Exception:
    """``exc`` itself when it is safe to show, else a redacted replacement of the same kind."""
    values = _sensitive_values()
    foreign = type(exc).__module__.split(".", 1)[0] in _CLIENT_PACKAGES
    leaks = any(value in f"{e} {e!r}" for e in _chain(exc) for value in values)
    if not (foreign or leaks):
        return exc
    message = str(exc)
    for value in values:
        message = message.replace(value, _REDACTED)
    if isinstance(exc, OSError):
        for kind in (FileNotFoundError, PermissionError, TimeoutError, ConnectionError):
            if isinstance(exc, kind):
                return kind(message)
        return OSError(message)
    return StorageError(f"S3 request failed ({type(exc).__name__}): {message}")


class _Scrubber:
    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if isinstance(exc, Exception):
            clean = _scrubbed(exc)
            if clean is not exc:
                raise clean from None


def scrubbed_errors() -> _Scrubber:
    """Context manager: no endpoint or credential escapes through an exception raised inside."""
    return _Scrubber()


class _ScrubbingFileSystem:
    """Proxy of an fsspec filesystem whose method calls run under :func:`scrubbed_errors`."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        value: Any = getattr(self._inner, name)
        if not callable(value):
            return value
        method = cast("Callable[..., Any]", value)

        def call(*args: Any, **kwargs: Any) -> Any:
            with scrubbed_errors():
                return method(*args, **kwargs)

        return call
