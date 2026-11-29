"""``index_build.json``: build facts of an index that the ``IndexManifest`` has no field for.

It sits beside ``index_manifest.json`` (the manifest schema is a frozen contract, ADR-0010) and
records the digest of the embedding-affecting provider options
(:func:`~robosearch.pipeline._embed.integrity.embedding_options_digest`): E5-style query/passage
prefixes, pooling and max length change the vectors without changing ``model@revision`` or dims.
The query side compares its own digest with :func:`read_embedding_options_digest`.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Final, cast

__all__ = ["SIDECAR_FILE_NAME", "read_embedding_options_digest", "write_sidecar"]

SIDECAR_FILE_NAME: Final[str] = "index_build.json"
_KEY: Final[str] = "embedding_options_sha256"
_VERSION: Final[int] = 1


def write_sidecar(index_path: Path, embedding_options_sha256: str) -> None:
    """Atomically (temp file + ``os.replace``) write the sidecar next to the manifest."""
    payload = {"version": _VERSION, _KEY: embedding_options_sha256}
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    index_path.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=index_path, prefix=".index_build.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, index_path / SIDECAR_FILE_NAME)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def read_embedding_options_digest(index_path: Path) -> str | None:
    """The recorded digest; ``None`` when the sidecar is absent or unreadable (older index)."""
    try:
        raw: object = json.loads((index_path / SIDECAR_FILE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    value = cast("dict[str, object]", raw).get(_KEY)
    return value if isinstance(value, str) else None
