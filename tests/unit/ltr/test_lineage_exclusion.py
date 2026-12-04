"""Optional lineage fields ``training_exclusion`` and ``null_ensemble_sha256`` (ADR-0019 D-3, D-7):
omitted when empty / absent, so the bytes and seals of every older lineage stay identical."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._export.lineage import LINEAGE_FILE, Lineage, LineageError, read_lineage

from .test_promotion_support import ANOMALY, GateWorld

pytestmark = pytest.mark.unit


def _fields(tmp_path: Path) -> tuple[dict[str, Any], bytes, Path]:
    world = GateWorld(tmp_path)
    # an OLD-style lineage: no null ensemble named (the support publishes one by default since
    # ADR-0019 D-3) and no training exclusion
    version = world.candidate("weak", nulls=False)
    directory = world.paths.candidates / ANOMALY.value / version
    raw = (directory / LINEAGE_FILE).read_bytes()
    body = json.loads(raw)
    fields = {k: v for k, v in body.items() if k not in ("schema", "lineage_sha256")}
    return fields, raw, directory


def test_an_old_lineage_has_neither_field_and_loads(tmp_path: Path) -> None:
    fields, _raw, directory = _fields(tmp_path)
    assert "training_exclusion" not in fields and "null_ensemble_sha256" not in fields
    lineage = read_lineage(directory)
    assert lineage is not None
    assert lineage.training_exclusion == () and lineage.null_ensemble_sha256 is None


def test_the_bytes_and_the_seal_are_unchanged_when_both_fields_are_empty(tmp_path: Path) -> None:
    fields, raw, _ = _fields(tmp_path)
    plain = Lineage.sealed(fields)
    assert plain.to_json().encode() == raw
    explicit = Lineage.sealed({**fields, "training_exclusion": [], "null_ensemble_sha256": None})
    assert explicit.to_json().encode() == raw
    assert explicit.lineage_sha256 == plain.lineage_sha256 == json.loads(raw)["lineage_sha256"]
    body = json.loads(explicit.to_json())
    assert "training_exclusion" not in body and "null_ensemble_sha256" not in body


def test_a_training_exclusion_is_written_sealed_and_read_back(tmp_path: Path) -> None:
    fields, raw, directory = _fields(tmp_path)
    exclusion = ["has_robot_emb", "has_video_emb"]
    lineage = Lineage.sealed({**fields, "training_exclusion": exclusion})
    assert lineage.lineage_sha256 != json.loads(raw)["lineage_sha256"]
    assert json.loads(lineage.to_json())["training_exclusion"] == exclusion
    (directory / LINEAGE_FILE).write_text(lineage.to_json())
    again = read_lineage(directory)
    assert again is not None and again.training_exclusion == tuple(exclusion)
    body = json.loads(lineage.to_json())
    body["training_exclusion"] = ["has_video_emb"]  # an edit of the exclusion breaks the seal
    (directory / LINEAGE_FILE).write_text(json.dumps(body))
    with pytest.raises(LineageError, match="altered"):
        read_lineage(directory)
    with pytest.raises(ValueError, match="sorted"):
        Lineage.sealed({**fields, "training_exclusion": ["has_video_emb", "has_robot_emb"]})
    with pytest.raises(ValueError, match="sorted"):
        Lineage.sealed({**fields, "training_exclusion": ["has_video_emb", "has_video_emb"]})


def test_the_null_ensemble_hash_is_optional_sealed_and_checked_for_shape(tmp_path: Path) -> None:
    fields, raw, directory = _fields(tmp_path)
    digest = "ab" * 32
    lineage = Lineage.sealed({**fields, "null_ensemble_sha256": digest})
    assert json.loads(lineage.to_json())["null_ensemble_sha256"] == digest
    assert lineage.lineage_sha256 != json.loads(raw)["lineage_sha256"]
    (directory / LINEAGE_FILE).write_text(lineage.to_json())
    again = read_lineage(directory)
    assert again is not None and again.null_ensemble_sha256 == digest
    with pytest.raises(ValueError):
        Lineage.sealed({**fields, "null_ensemble_sha256": "not-a-hash"})
