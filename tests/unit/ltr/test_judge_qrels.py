"""Tier2Qrels view and agreement utilities (kappa against hand-computed values)."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import pytest

from robosearch.ltr._labels.judge_cache import (
    JudgeIdentity,
    Judgment,
    JudgmentCache,
    Tier2Qrels,
    agreement,
    cohen_kappa,
)
from robosearch.schemas.feature_log import query_hash_of

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
IDENT = JudgeIdentity(
    provider="mock", model="m", revision="r", prompt_version="pv", options_hash="00000000"
)
Q1, Q2 = query_hash_of("one"), query_hash_of("two")


def _ok(q: str, s: str, g: int, stratum: str = "top") -> Judgment:
    return Judgment.ok(
        query_hash=q,
        segment_id=s,
        grade=g,
        rationale="r",
        identity=IDENT,
        timestamp=NOW,
        stratum=stratum,
    )


def _failed(q: str, s: str) -> Judgment:
    return Judgment.failed(
        query_hash=q, segment_id=s, error="boom", attempts=3, identity=IDENT, timestamp=NOW
    )


def _cache(tmp_path: Path) -> JudgmentCache:
    cache = JudgmentCache(tmp_path, IDENT)
    cache.append(
        [
            _ok(Q1, "a", 4),
            _ok(Q1, "b", 0, "hard_negative"),
            _ok(Q2, "a", 2, "mid"),
            _failed(Q2, "b"),
        ]
    )
    return cache


# ----------------------------------------------------------------------------- qrels
def test_qrels_from_cache_counts_failed_and_never_grades_them(tmp_path: Path) -> None:
    qrels = Tier2Qrels.from_cache(_cache(tmp_path))
    assert qrels.n_graded == 3 and qrels.n_failed == 1
    assert qrels.grade(Q1, "a") == 4 and qrels.grade(Q2, "a") == 2
    assert qrels.grade(Q2, "b") is None  # failed: absent, never a made-up grade
    assert qrels.grade(Q1, "zzz") is None
    assert qrels.by_query()[Q1] == {"a": 4, "b": 0}
    assert qrels.strata_counts() == {"top": 1, "hard_negative": 1, "mid": 1}
    assert dict(qrels.items())[(Q1, "b")] == 0
    assert qrels.identity == IDENT


def test_qrels_coverage_statistics(tmp_path: Path) -> None:
    qrels = Tier2Qrels.from_cache(_cache(tmp_path))
    expected = [(Q1, "a"), (Q1, "b"), (Q2, "a"), (Q2, "b"), (Q2, "missing")]
    cov = qrels.coverage(expected)
    assert cov == {
        "n_expected": 5,
        "n_graded": 3,
        "n_failed": 1,
        "n_missing": 1,
        "coverage": pytest.approx(0.6),
    }
    assert qrels.coverage([])["coverage"] == 0.0


def test_qrels_jsonl_roundtrip(tmp_path: Path) -> None:
    qrels = Tier2Qrels.from_cache(_cache(tmp_path / "cache"))
    path = tmp_path / "out" / "qrels.jsonl"
    qrels.write(path)
    back = Tier2Qrels.read(path)
    assert back == qrels
    assert back.n_failed == 1 and back.identity == IDENT
    lines = path.read_text().splitlines()
    assert len(lines) == 1 + 4  # header + one row per judged pair (failed included)


def test_qrels_read_rejects_garbage(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    with pytest.raises(ValueError):
        Tier2Qrels.read(bad)
    with pytest.raises(ValueError):
        Tier2Qrels.read(tmp_path / "missing.jsonl")


# ----------------------------------------------------------------------------- kappa
A = [0, 1, 2, 3, 4, 2]
B = [0, 2, 2, 3, 3, 2]


def test_kappa_perfect_and_extreme_cases() -> None:
    assert cohen_kappa([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) == pytest.approx(1.0)
    assert cohen_kappa([0, 4], [4, 0]) == pytest.approx(-1.0)  # hand: 1 - 1.0 / 0.5
    assert cohen_kappa([1, 1], [3, 3]) == pytest.approx(0.0)  # hand: 1 - 0.25 / 0.25
    assert cohen_kappa([2, 2, 2], [2, 2, 2]) == 1.0  # degenerate, identical


def test_kappa_hand_computed_values() -> None:
    # hand: observed 2/16 / 6 = 1/48, expected 96 / 16 / 36 = 1/6 -> 1 - 1/8
    assert cohen_kappa(A, B) == pytest.approx(0.875)
    assert cohen_kappa(A, B, weights="quadratic") == pytest.approx(0.875)
    # hand: observed 0.5/6, expected 46/4/36
    assert cohen_kappa(A, B, weights="linear") == pytest.approx(1 - (0.5 / 6) / (46 / 4 / 36))
    # hand: observed 2/6, expected 1 - 9/36
    assert cohen_kappa(A, B, weights="none") == pytest.approx(1 - (2 / 6) / 0.75)
    assert cohen_kappa(B, A) == pytest.approx(cohen_kappa(A, B))


def test_kappa_input_validation() -> None:
    with pytest.raises(ValueError, match="empty"):
        cohen_kappa([], [])
    with pytest.raises(ValueError, match="length"):
        cohen_kappa([1], [1, 2])
    with pytest.raises(ValueError, match="range"):
        cohen_kappa([5], [1])
    with pytest.raises(ValueError, match="range"):
        cohen_kappa([-1], [1])
    with pytest.raises(ValueError, match="weights"):
        cohen_kappa([1], [1], weights="cubic")  # type: ignore[arg-type]


def test_kappa_is_never_nan() -> None:
    for a, b in (([0], [0]), ([4, 4], [4, 4]), ([0, 0, 1], [1, 1, 0])):
        assert math.isfinite(cohen_kappa(a, b))


def test_agreement_on_overlapping_pairs() -> None:
    first = {(Q1, f"s{i}"): g for i, g in enumerate(A)}
    second = {(Q1, f"s{i}"): g for i, g in enumerate(B)}
    second[(Q2, "only-b")] = 4
    first[(Q2, "only-a")] = 0
    out = agreement(first, second)
    assert out.n_overlap == 6
    assert out.kappa == pytest.approx(0.875)
    assert out.exact == pytest.approx(4 / 6)
    assert out.within_one == pytest.approx(1.0)
    empty = agreement({(Q1, "x"): 1}, {(Q2, "y"): 1})
    assert empty.n_overlap == 0 and empty.kappa is None
