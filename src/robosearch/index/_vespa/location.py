"""The local directory of one Vespa index (ADR-0014).

``<location>/``
    ``writer.lock``          ``flock``-ed for the lifetime of an open backend (one process).
    ``vespa_index.json``     the pointer: layout version, index id and schema name. Written
                             before anything is sent to the server, removed last by a reset.
    ``index_manifest.json``  embedding-space manifest; written LAST when an index is created and
                             removed FIRST by a reset, so a directory without it is not an index.

No endpoint is stored: the server comes from the settings.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from pydantic import BaseModel, ConfigDict, Field

from robosearch.index._local.errors import IndexCorruptedError
from robosearch.index._local.layout import (
    DB_FILE,
    MANIFEST_FILE,
    TANTIVY_DIR,
    fsync_dir,
    write_atomic,
)
from robosearch.index.base import VESPA_POINTER_FILE
from robosearch.schemas import IndexManifest

from .layout import VectorLayout

__all__ = [
    "LAYOUT_VERSION",
    "REBUILD_HINT",
    "IndexNotOwnedError",
    "PointerTarget",
    "VespaPointer",
    "owner_token",
    "read_manifest",
    "read_pointer",
    "read_pointer_target",
    "refuse_local_index",
    "remove_file",
    "write_manifest",
    "write_pointer",
]

LAYOUT_VERSION: Final[int] = 1
_INDEX_ID: Final[str] = r"^[0-9a-f]{32}$"
REBUILD_HINT: Final[str] = "reset it and rebuild it from the data lake (index --rebuild)"


class IndexNotOwnedError(ValueError):
    """The index directory is not the one its data on the server belongs to."""


def owner_token(directory: Path) -> str:
    """Binds an index's server data to one local directory: a SHA-256 of its resolved path and
    its inode (the path itself is never sent).

    A copy has another path and inode, a directory moved elsewhere another path, and one deleted
    and restored at the same path another inode: none of them owns the data. Moving a directory
    back within its filesystem restores both.
    """
    resolved = directory.resolve()
    identity = os.fsencode(resolved) + b"\x00" + str(resolved.stat().st_ino).encode("ascii")
    return hashlib.sha256(identity).hexdigest()


class VespaPointer(BaseModel):
    """``vespa_index.json``."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_by_name=True, serialize_by_alias=True
    )

    layout_version: int
    index_id: str = Field(pattern=_INDEX_ID)
    schema_name: str = Field(alias="schema", min_length=1)


@dataclass(frozen=True, slots=True)
class PointerTarget:
    """Which server documents a pointer names: all a reset needs, in any layout version."""

    index_id: str
    schema_name: str


def read_pointer_target(directory: Path) -> PointerTarget | None:
    """The index id and segment schema of the pointer, whatever else it holds; ``None`` when
    they cannot be read."""
    try:
        data: object = json.loads((directory / VESPA_POINTER_FILE).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        values = cast("dict[str, Any]", data)
        index_id: object = values.get("index_id")
        schema: object = values.get("schema")
        if not isinstance(index_id, str) or not isinstance(schema, str):
            return None
        VectorLayout.from_schema_name(schema)  # only ever a segment schema
    except (OSError, ValueError):
        return None
    if re.fullmatch(_INDEX_ID, index_id) is None:
        return None
    return PointerTarget(index_id, schema)


def refuse_local_index(directory: Path) -> None:
    """A directory holding files of the local backend is never touched (``ValueError``)."""
    found = [name for name in (DB_FILE, TANTIVY_DIR) if (directory / name).exists()]
    if found:
        raise ValueError(
            f"index directory {directory.name!r} holds a local index ({', '.join(found)}); "
            "use another index name for the Vespa backend"
        )


def read_pointer(directory: Path) -> VespaPointer:
    try:
        pointer = VespaPointer.model_validate_json(
            (directory / VESPA_POINTER_FILE).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise IndexCorruptedError(
            f"unreadable {VESPA_POINTER_FILE} in index {directory.name!r} "
            f"({type(exc).__name__}); {REBUILD_HINT}"
        ) from None
    if pointer.layout_version != LAYOUT_VERSION:
        raise IndexCorruptedError(
            f"index {directory.name!r} has layout version {pointer.layout_version}, this code "
            f"reads {LAYOUT_VERSION}; {REBUILD_HINT}"
        )
    return pointer


def write_pointer(directory: Path, pointer: VespaPointer) -> None:
    write_atomic(directory / VESPA_POINTER_FILE, pointer.model_dump_json(by_alias=True, indent=2))


def read_manifest(directory: Path) -> IndexManifest:
    try:
        return IndexManifest.model_validate_json(
            (directory / MANIFEST_FILE).read_text(encoding="utf-8")
        )
    except ValueError as exc:
        raise IndexCorruptedError(f"unreadable {MANIFEST_FILE}: {exc}") from exc


def write_manifest(directory: Path, manifest: IndexManifest) -> None:
    write_atomic(directory / MANIFEST_FILE, manifest.model_dump_json(indent=2))


def remove_file(directory: Path, name: str) -> None:
    """Durably remove a file and its temporary sibling (absent is fine)."""
    for path in (directory / name, directory / (name + ".tmp")):
        path.unlink(missing_ok=True)
    fsync_dir(directory)
