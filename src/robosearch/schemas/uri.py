"""`StorageURI`: a validated URI string (CLAUDE.md invariant 14, PLAN D-002).

The type is a plain ``str`` at runtime and in JSON; validation happens when a model field
annotated with ``StorageURI`` is validated. Resolution to a filesystem (fsspec) lives in
``storage/uri.py`` (L2), not here.

Canonical form (anything else is rejected, never silently normalized):

* scheme is lower-case and one of ``file``, ``s3``, ``gs``;
* ``file:///abs/path`` (empty authority or ``localhost``; relative ``file://rel`` is rejected
  because ``rel`` would parse as a host name), ``s3://bucket/key``, ``gs://bucket/key``;
* no whitespace and no control characters anywhere: a space must be written ``%20``.
  Percent-encoding is accepted and is the canonical form of special characters, so keys that
  contain ``?`` or ``#`` must use ``%3F`` / ``%23`` (queries and fragments are rejected);
* every ``%`` starts a valid ``%XX`` escape; the percent-DECODED path is validated segment by
  segment: it must be valid UTF-8 and contain no ``/``, NUL, control or Unicode format (Cf)
  characters, and no ``.``/``..`` segments (so ``..%2f..``, ``%2e%2e``, ``%00`` all fail);
* object paths have no empty segments (``//``) and no trailing slash;
* ``s3``/``gs`` authorities are plain lower-case bucket names (no userinfo, port or ``%``).

``file:///é`` and ``file:///%C3%A9`` are both accepted (they denote the same path);
:func:`local_path_from_uri` is the canonical decoder and :func:`uri_from_local_path` the
canonical encoder.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Annotated, Final
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from pydantic import AfterValidator, TypeAdapter

ALLOWED_SCHEMES: Final[tuple[str, ...]] = ("file", "s3", "gs")
LOCAL_SCHEMES: Final[frozenset[str]] = frozenset({"file"})


_BAD_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")


def _has_forbidden_char(value: str) -> bool:
    return any(
        ch.isspace() or ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) == "Cf"
        for ch in value
    )


def validate_storage_uri(value: str) -> str:
    """Return ``value`` unchanged if it is a valid storage URI, else raise ``ValueError``."""
    if not value:
        raise ValueError("storage URI must be a non-empty string")
    if _has_forbidden_char(value):
        raise ValueError(
            f"storage URI must not contain whitespace, control or format characters "
            f"(percent-encode them, e.g. space -> %20): {value!r}"
        )
    if _BAD_PERCENT.search(value):
        raise ValueError(f"storage URI contains a '%' not followed by two hex digits: {value!r}")
    if "://" not in value:
        raise ValueError(f"storage URI must contain a scheme, e.g. file:///...: {value!r}")
    raw_scheme = value.split("://", 1)[0]
    if raw_scheme != raw_scheme.lower():
        raise ValueError(f"storage URI scheme must be lower-case: {value!r}")
    parts = urlsplit(value)
    scheme = parts.scheme
    if scheme not in ALLOWED_SCHEMES:
        raise ValueError(f"unsupported storage URI scheme {scheme!r}; allowed: {ALLOWED_SCHEMES}")
    if parts.query or parts.fragment or "?" in value or "#" in value:
        raise ValueError(
            f"storage URI must not carry a query or fragment (encode '?' as %3F, '#' as %23): "
            f"{value!r}"
        )
    path = parts.path
    if path.strip("/") == "":
        raise ValueError(f"storage URI has an empty path: {value!r}")
    for segment in path[1:].split("/"):  # urlsplit guarantees a leading slash here
        if segment == "":
            raise ValueError(
                f"storage URI path has an empty segment or a trailing slash: {value!r}"
            )
        try:
            decoded = unquote(segment, errors="strict")
        except UnicodeDecodeError:
            raise ValueError(
                f"storage URI path is not valid percent-encoded UTF-8: {value!r}"
            ) from None
        if "/" in decoded:
            raise ValueError(f"storage URI path segment decodes to a '/': {value!r}")
        if _has_forbidden_char(decoded.replace(" ", "_")):
            raise ValueError(
                f"storage URI path decodes to control/format characters or whitespace "
                f"other than a space: {value!r}"
            )
        if decoded in (".", ".."):
            raise ValueError(f"storage URI path must not contain '.' or '..' segments: {value!r}")
    netloc = parts.netloc
    if scheme == "file":
        if netloc not in ("", "localhost"):
            raise ValueError(f"file URI must be file:///absolute/path (got host {netloc!r})")
    else:
        if not netloc:
            raise ValueError(f"{scheme} URI requires a bucket: {value!r}")
        if "@" in netloc or ":" in netloc or "%" in netloc:
            raise ValueError(f"{scheme} URI authority must be a bare bucket name: {value!r}")
        if netloc != netloc.lower():
            raise ValueError(f"{scheme} URI bucket must be lower-case: {value!r}")
    return value


StorageURI = Annotated[str, AfterValidator(validate_storage_uri)]
"""A ``str`` validated by :func:`validate_storage_uri` when used as a model field type."""

_ADAPTER: Final[TypeAdapter[str]] = TypeAdapter(StorageURI)


def parse_storage_uri(value: str) -> str:
    """Validate ``value`` standalone (outside a model) and return it."""
    return _ADAPTER.validate_python(value)


def uri_scheme(uri: str) -> str:
    """Scheme of an already validated URI (always lower-case)."""
    return urlsplit(uri).scheme


def is_local(uri: str) -> bool:
    """True when the (validated) URI points at the local filesystem (``file://``)."""
    return uri_scheme(uri) in LOCAL_SCHEMES


def uri_from_local_path(path: Path) -> str:
    """Absolute local ``path`` -> validated percent-encoded ``file:///...`` URI.

    Raises ``ValueError`` for relative paths, and for paths containing ``..`` segments or
    control characters (which the URI validator rejects).
    """
    if not path.is_absolute():
        raise ValueError(f"path must be absolute: {path}")
    return parse_storage_uri(path.as_uri())


def local_path_from_uri(uri: str) -> Path:
    """Inverse of :func:`uri_from_local_path` (``file`` scheme only)."""
    parse_storage_uri(uri)
    if not is_local(uri):
        raise ValueError(f"not a file URI: {uri!r}")
    return Path(url2pathname(urlsplit(uri).path))
