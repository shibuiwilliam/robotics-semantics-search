"""Shared fixtures of the ``s3`` integration tests (ADR-0015). Holds no test of its own.

The tests need the S3-compatible server of ``docker-compose.yml`` (anonymous, loopback) and the
``s3`` extra; when either is missing they FAIL. Each test gets a random bucket which is removed
afterwards; no other bucket is touched.

Every test also runs under a guard that proves the client is isolated:

* ``HOME`` is a throw-away directory holding decoy AWS files, and the environment names a ghost
  AWS profile, decoy keys, a non-loopback AWS endpoint and proxy, and an fsspec override;
* an audit hook (installed in this process and, through ``sitecustomize``, in every spawned
  interpreter) records and blocks any connection or name lookup that is not loopback, and any
  access to a file below ``.aws``.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import sys
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from robosearch.settings import clear_settings_cache
from robosearch.storage import _s3

DEFAULT_ENDPOINT = "http://127.0.0.1:8333"
GUARD_LOG_ENV = "S3_TEST_GUARD_LOG"
BLACKHOLE = "http://192.0.2.1:9"  # TEST-NET-1: never routable; any use of it is a violation

GUARD_SOURCE = textwrap.dedent(
    '''
    """Audit hook of the s3 tests: loopback only, and nobody opens anything below ``.aws``."""
    import ipaddress
    import os
    import sys

    _ENV = "S3_TEST_GUARD_LOG"


    def _loopback(host):
        if isinstance(host, bytes):
            host = host.decode("ascii", "replace")
        if host in (None, "", "localhost"):
            return True
        try:
            return ipaddress.ip_address(str(host).split("%", 1)[0]).is_loopback
        except ValueError:
            return False


    def _hook(event, args):
        log = os.environ.get(_ENV)
        if not log:
            return
        found = None
        if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
            address = args[-1]
            if isinstance(address, tuple) and not _loopback(address[0]):
                found = f"{event} {address[0]}"
        elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
            if not _loopback(args[0]):
                found = f"{event} {args[0]!r}"
        elif event in ("open", "os.listdir", "os.scandir") and args:
            target = args[0]
            if isinstance(target, (str, bytes, os.PathLike)):
                text = os.fsdecode(target)
                if ".aws" in text.split(os.sep):
                    found = f"{event} {text}"
        if found is not None:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"{os.getpid()} {found}\\n")
            raise RuntimeError(f"blocked by the s3 test guard: {found}")


    def install():
        if not getattr(sys, "_robosearch_s3_guard", False):
            sys._robosearch_s3_guard = True
            sys.addaudithook(_hook)
        log = os.environ.get(_ENV)
        if log:
            with open(log + ".pids", "a", encoding="utf-8") as handle:
                handle.write(f"{os.getpid()}\\n")


    install()
    '''
)


@dataclass(frozen=True)
class Guard:
    log: Path

    def violations(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []

    def guarded_pids(self) -> set[str]:
        return set(Path(f"{self.log}.pids").read_text(encoding="utf-8").split())


@dataclass(frozen=True)
class S3Bucket:
    name: str
    endpoint: str
    guard: Guard

    @property
    def lake_uri(self) -> str:
        return f"s3://{self.name}/lake"

    def client(self) -> Any:
        return _s3.filesystem()

    def objects(self, prefix: str = "") -> dict[str, tuple[int, str, str]]:
        """``key below the bucket -> (size, ETag, last modified)`` of every object."""
        root = f"{self.name}/{prefix}".rstrip("/")
        listing: dict[str, dict[str, Any]] = self.client().find(root, detail=True)
        return {
            key[len(self.name) + 1 :]: (
                int(info["size"]),
                str(info.get("ETag")),
                str(info.get("LastModified")),
            )
            for key, info in sorted(listing.items())
            if info["type"] != "directory"  # the server keeps emptied folders
        }

    def tree(self, uri: str) -> dict[str, bytes]:
        """``relative key -> bytes`` of every object below ``uri``."""
        client = self.client()
        root = uri.removeprefix("s3://")
        prefix = uri.removeprefix(f"s3://{self.name}/")
        return {
            key[len(prefix) + 1 :]: client.cat_file(f"{self.name}/{key}")
            for key in self.objects(prefix)
            if f"{self.name}/{key}".startswith(f"{root}/")
        }


def decoy_aws_environment(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything an AWS-style client could pick up by accident, pointing somewhere wrong."""
    aws = home / ".aws"
    aws.mkdir(parents=True)
    (aws / "credentials").write_text(
        "[default]\naws_access_key_id = DECOYKEYID\naws_secret_access_key = DECOYSECRET\n"
    )
    (aws / "config").write_text(f"[default]\nregion = eu-west-9\nendpoint_url = {BLACKHOLE}\n")
    values = {
        "HOME": str(home),
        "AWS_PROFILE": "ghost-profile",
        "AWS_ACCESS_KEY_ID": "DECOYKEYID",
        "AWS_SECRET_ACCESS_KEY": "DECOYSECRET",
        "AWS_ENDPOINT_URL": BLACKHOLE,
        "AWS_ENDPOINT_URL_S3": BLACKHOLE,
        "AWS_CONFIG_FILE": str(aws / "config"),
        "AWS_SHARED_CREDENTIALS_FILE": str(aws / "credentials"),
        "AWS_DEFAULTS_MODE": "auto",
        "HTTP_PROXY": BLACKHOLE,
        "HTTPS_PROXY": BLACKHOLE,
        "http_proxy": BLACKHOLE,
        "https_proxy": BLACKHOLE,
        "FSSPEC_S3_ENDPOINT_URL": BLACKHOLE,
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)


def install_guard(directory: Path, monkeypatch: pytest.MonkeyPatch) -> Guard:
    """Guard this process and every interpreter it starts from now on."""
    code = directory / "guard-code"
    code.mkdir()
    (code / "sitecustomize.py").write_text(GUARD_SOURCE, encoding="utf-8")
    log = directory / "guard.log"
    monkeypatch.setenv(GUARD_LOG_ENV, str(log))
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", str(code) if not inherited else f"{code}{os.pathsep}{inherited}"
    )
    namespace: dict[str, Any] = {"__name__": "robosearch_s3_guard"}
    exec(compile(GUARD_SOURCE, str(code / "sitecustomize.py"), "exec"), namespace)
    assert getattr(sys, "_robosearch_s3_guard", False)
    return Guard(log)


def remove_bucket(name: str) -> None:
    """Delete every object of the bucket ``name`` (one this test created), then the bucket."""
    client = _s3.filesystem()
    keys: list[str] = client.find(name)
    for key in keys:
        client.rm_file(key)
    client.rm(name, recursive=True)


@pytest.fixture
def s3_bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[S3Bucket]:
    """A fresh bucket on the loopback server, with the isolation guard active.

    The test fails (never skips) when the server or ``s3fs`` is unavailable.
    """
    endpoint = os.environ.get("S3_TEST_ENDPOINT", DEFAULT_ENDPOINT)
    decoy_aws_environment(tmp_path / "home", monkeypatch)
    guard = install_guard(tmp_path, monkeypatch)
    monkeypatch.setenv("ROBOSEARCH_S3_ENDPOINT_URL", endpoint)
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "2")
    clear_settings_cache()
    _s3.reset_clients()
    name = f"rs-p5c1-test-{secrets.token_hex(8)}"
    created = False
    try:
        try:
            _s3.filesystem().mkdir(name)
        except Exception as exc:
            pytest.fail(
                f"the S3 test server is unavailable ({type(exc).__name__}: {exc}); start it with "
                "`docker compose --profile s3 up -d --wait`",
                pytrace=False,
            )
        created = True
        yield S3Bucket(name, endpoint, guard)
    finally:
        if created:
            monkeypatch.setenv("ROBOSEARCH_S3_ENDPOINT_URL", endpoint)
            clear_settings_cache()
            remove_bucket(name)
            with contextlib.suppress(FileNotFoundError):
                assert not _s3.filesystem().exists(name)
        _s3.reset_clients()
        clear_settings_cache()
    violations = guard.violations()
    assert violations == [], f"non-loopback network or ~/.aws access: {violations}"
