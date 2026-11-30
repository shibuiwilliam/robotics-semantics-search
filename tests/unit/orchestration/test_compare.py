"""The pure comparison of two pipeline runs (ADR-0017, "A scheduled run reproduces the manual
smoke pipeline")."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import pytest

from robosearch.orchestration.compare import (
    IndexDocument,
    IndexSnapshot,
    RunEvidence,
    ShardTally,
    Verdict,
    compare_runs,
    snapshot_from_dump,
)

pytestmark = pytest.mark.unit

STAGES = ("pass1", "pass2", "annotate", "index")


def _manifest(provider: str = "mock") -> dict[str, Any]:
    return {
        "schema_version": 3,
        "feature_spec_hash": "ab" * 32,
        "corpus_name": "r",
        "vector_fields": [
            {"field": "text_emb", "provider": provider, "model": "m", "revision": "r", "dims": 2}
        ],
    }


def _document(caption: str = "c", vector: tuple[float, ...] = (0.5, 0.25)) -> IndexDocument:
    return IndexDocument(
        fields={"auto_caption_en": caption, "uris": {"zarr_uri": "lake:episodes/e/t.zarr"}},
        vectors={"text_emb": vector, "video_emb_wrist": None},
    )


def _evidence(
    *,
    provider: str = "mock",
    documents: Mapping[str, IndexDocument] | None = None,
    fingerprint: str = "f" * 64,
) -> RunEvidence:
    docs = {"s1": _document(), "s2": _document("d")} if documents is None else dict(documents)
    return RunEvidence(
        exit_codes=dict.fromkeys(STAGES, 0),
        shards={stage: ShardTally(total=2, done=2) for stage in STAGES},
        fingerprint=fingerprint,
        index=IndexSnapshot(count=len(docs), manifest=_manifest(provider), documents=docs),
    )


def test_identical_runs_are_equal() -> None:
    report = compare_runs(_evidence(), _evidence())
    assert report.verdict is Verdict.EQUAL and report.differences == ()
    assert (report.segments_a, report.segments_b) == (2, 2)
    assert report.mock_embeddings
    assert report.to_dict()["verdict"] == "equal"


Change = Callable[[RunEvidence], RunEvidence]


def _shards(e: RunEvidence, tally: ShardTally) -> RunEvidence:
    return replace(e, shards={**e.shards, "pass2": tally})


def _manifest_of(e: RunEvidence, provider: str) -> RunEvidence:
    return replace(e, index=replace(e.index, manifest=_manifest(provider)))


CHANGES: list[tuple[Change, str]] = [
    (lambda e: replace(e, exit_codes={**e.exit_codes, "index": 1}), "exited 1"),
    (lambda e: replace(e, exit_codes={"pass1": 0}), "no exit code"),
    (lambda e: _shards(e, ShardTally(total=2, done=1)), "1 of 2 shards"),
    (lambda e: _shards(e, ShardTally(total=0, done=0)), "no shard"),
    (lambda e: replace(e, shards={}), "no run manifest"),
    (lambda e: replace(e, fingerprint="0" * 64), "fingerprint"),
    (lambda e: replace(e, index=replace(e.index, count=3)), "count"),
    (lambda e: _manifest_of(e, "hf_local"), "manifest"),
]


@pytest.mark.parametrize(("change", "needle"), CHANGES)
def test_every_condition_can_make_the_runs_unequal(change: Change, needle: str) -> None:
    report = compare_runs(_evidence(), change(_evidence()))
    assert report.verdict is Verdict.UNEQUAL
    assert any(needle in line for line in report.differences), report.differences


def test_a_failure_in_the_first_run_counts_too() -> None:
    bad = replace(_evidence(), exit_codes=dict.fromkeys(STAGES, 2))
    assert compare_runs(bad, bad).verdict is Verdict.UNEQUAL


def test_other_segment_ids_are_unequal() -> None:
    other = _evidence(documents={"s1": _document(), "s3": _document("d")})
    report = compare_runs(_evidence(), other)
    assert report.verdict is Verdict.UNEQUAL
    assert any("s2" in line and "s3" in line for line in report.differences)


def test_a_changed_document_field_is_named() -> None:
    other = _evidence(documents={"s1": _document("changed"), "s2": _document("d")})
    report = compare_runs(_evidence(), other)
    assert report.verdict is Verdict.UNEQUAL
    assert any("s1" in line and "auto_caption_en" in line for line in report.differences)


@pytest.mark.parametrize(
    "vector",
    [
        (math.nextafter(0.5, 1.0), 0.25),
        (0.5, 0.25, 0.0),
    ],
)
def test_vectors_are_compared_bit_for_bit(vector: tuple[float, ...]) -> None:
    other = _evidence(documents={"s1": _document(vector=vector), "s2": _document("d")})
    report = compare_runs(_evidence(), other)
    assert report.verdict is Verdict.UNEQUAL
    assert any("text_emb" in line for line in report.differences)


def test_signed_zero_is_a_difference_and_so_is_a_missing_vector() -> None:
    zero = _evidence(documents={"s1": _document(vector=(0.0, 1.0))})
    negative = _evidence(documents={"s1": _document(vector=(-0.0, 1.0))})
    assert compare_runs(zero, negative).verdict is Verdict.UNEQUAL
    missing = IndexDocument(fields=_document().fields, vectors={"text_emb": None})
    report = compare_runs(
        _evidence(documents={"s1": _document()}), _evidence(documents={"s1": missing})
    )
    assert report.verdict is Verdict.UNEQUAL


def test_an_empty_index_is_never_equal() -> None:
    empty = _evidence(documents={})
    assert compare_runs(empty, empty).verdict is Verdict.UNEQUAL


def test_real_models_get_differences_but_no_equality_claim() -> None:
    a = _evidence(provider="hf_local")
    b = _evidence(
        provider="hf_local",
        documents={"s1": _document(vector=(0.5, 0.375)), "s2": _document("d", (0.5625, 0.25))},
    )
    report = compare_runs(a, b)
    assert report.verdict is Verdict.NO_CLAIM and not report.mock_embeddings
    assert report.vector_max_abs_diff == {"text_emb": 0.125}
    same = compare_runs(a, a)
    assert same.verdict is Verdict.NO_CLAIM  # identical, but still no claim
    assert same.vector_max_abs_diff == {"text_emb": 0.0}


def test_real_models_with_another_corpus_are_unequal() -> None:
    a = _evidence(provider="hf_local")
    b = _evidence(provider="hf_local", fingerprint="0" * 64)
    assert compare_runs(a, b).verdict is Verdict.UNEQUAL


def test_snapshot_from_dump_reads_the_cli_output() -> None:
    dump = {
        "layout": 1,
        "count": 1,
        "manifest": _manifest(),
        "documents": {"s1": {"fields": {"a": 1}, "vectors": {"text_emb": [1.0], "x": None}}},
    }
    snapshot = snapshot_from_dump(dump)
    assert snapshot.count == 1
    assert snapshot.documents["s1"].vectors == {"text_emb": (1.0,), "x": None}
    with pytest.raises(ValueError):
        snapshot_from_dump({**dump, "layout": 99})
    with pytest.raises(ValueError):
        snapshot_from_dump({"layout": 1})


@pytest.mark.parametrize(
    ("key", "other"),
    [
        ("schema_version", 4),
        ("feature_spec_hash", "cd" * 32),
        ("corpus_name", "another-corpus"),
        ("vector_fields", []),
    ],
)
def test_each_manifest_identity_key_is_compared(key: str, other: object) -> None:
    base = _evidence()
    manifest = {**base.index.manifest, key: other}
    changed = replace(base, index=replace(base.index, manifest=manifest))
    report = compare_runs(base, changed)
    assert report.verdict is Verdict.UNEQUAL
    assert f"index manifest differs in {key}" in report.differences


def test_one_real_vector_field_among_mock_ones_is_enough_for_no_claim() -> None:
    base = _evidence()
    fields = [
        {"field": "text_emb", "provider": "mock"},
        {"field": "video_emb_wrist", "provider": "hf_local"},
    ]
    manifest = {**base.index.manifest, "vector_fields": fields}
    mixed = replace(base, index=replace(base.index, manifest=manifest))
    report = compare_runs(mixed, mixed)
    assert report.verdict is Verdict.NO_CLAIM and not report.mock_embeddings
    # and a mock run compared with it makes no claim either (their manifests differ anyway)
    assert not compare_runs(base, mixed).mock_embeddings
