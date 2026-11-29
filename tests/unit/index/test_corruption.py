"""A damaged index is refused with ``IndexCorruptedError`` and is never modified by ``open``."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import duckdb
import pytest

from robosearch.index._local.layout import DB_FILE, MANIFEST_FILE, SIDECAR_FILE
from robosearch.index.local_backend import IndexCorruptedError
from tests.unit.index.support import docs_n, open_index

Damage = Callable[[duckdb.DuckDBPyConnection], object]


def _sql(statement: str) -> Damage:
    return lambda con: con.execute(statement)


def _fingerprint(index: Path) -> dict[str, str]:
    """Content hash of every file of the index except the (always rewritten) lock file."""
    out: dict[str, str] = {}
    for p in sorted(index.rglob("*")):
        if p.is_file() and p.name != "writer.lock":
            out[str(p.relative_to(index))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _build(index: Path) -> None:
    with open_index(index) as backend:
        backend.feed(docs_n(30))


DAMAGES: dict[str, Damage] = {
    "layout_version": _sql("UPDATE meta SET value = '99' WHERE key = 'layout_version'"),
    "layout_version_missing": _sql("DELETE FROM meta WHERE key = 'layout_version'"),
    "truncated_vector_blob": _sql("UPDATE docs SET v_text_emb = unhex('0102') WHERE ordinal = 3"),
    "unknown_event_token": _sql(
        "UPDATE docs SET t_events = 'NOT_AN_EVENT FORCE_SPIKE_Z' WHERE ordinal = 0"
    ),
    "hole_in_ordinals": _sql("DELETE FROM docs WHERE ordinal = 3"),
    "ordinals_not_starting_at_zero": _sql("UPDATE docs SET ordinal = ordinal + 1"),
}


@pytest.mark.parametrize("damage", sorted(DAMAGES))
def test_damaged_database_is_refused_and_left_untouched(tmp_path: Path, damage: str) -> None:
    index = tmp_path / "idx"
    _build(index)
    con = duckdb.connect(str(index / DB_FILE))
    DAMAGES[damage](con)
    con.close()
    before = _fingerprint(index)
    with pytest.raises(IndexCorruptedError):
        open_index(index, create=False)
    assert _fingerprint(index) == before, "open() must not modify a damaged index"
    with pytest.raises(IndexCorruptedError):  # the writer lock was released: same error again
        open_index(index, create=False)


def test_garbage_database_file_is_corruption(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    _build(index)
    (index / DB_FILE).write_bytes(b"garbage" * 100)
    (index / (DB_FILE + ".wal")).unlink(missing_ok=True)
    before = _fingerprint(index)
    with pytest.raises(IndexCorruptedError, match="not a valid DuckDB"):
        open_index(index, create=False)
    assert _fingerprint(index) == before


def test_unreadable_manifest_is_corruption(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    _build(index)
    (index / MANIFEST_FILE).write_text("{ not json")
    before = _fingerprint(index)
    with pytest.raises(IndexCorruptedError, match=MANIFEST_FILE):
        open_index(index, create=False)
    assert _fingerprint(index) == before


def test_a_stale_sidecar_does_not_mask_corruption(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    _build(index)
    con = duckdb.connect(str(index / DB_FILE))
    con.execute("DELETE FROM docs WHERE ordinal = 3")
    con.close()
    with pytest.raises(IndexCorruptedError):
        open_index(index, create=False)
    (index / SIDECAR_FILE).write_text("0")
    with pytest.raises(IndexCorruptedError):
        open_index(index, create=False)
