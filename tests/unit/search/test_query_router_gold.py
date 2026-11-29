"""Gold JA/EN query set: file validity and router accuracy per subset (P2-12 acceptance)."""

from __future__ import annotations

import pytest

from robosearch.search.query_router import QueryRouter

from .gold_support import GoldQuery, Verdict, accuracy_by_subset, check, load_gold

THRESHOLDS = {
    "numeric": 0.95,
    "event": 0.90,
    "enum": 0.90,
    "lexical": 0.90,
    "mixed": 0.90,
    "invalid": 1.0,
}


@pytest.fixture(scope="module")
def gold() -> list[GoldQuery]:
    return load_gold()


@pytest.fixture(scope="module")
def verdicts(gold: list[GoldQuery], router: QueryRouter) -> list[Verdict]:
    out: list[Verdict] = []
    for query in gold:
        plan, diag = router.route_with_diagnostics(query.text)
        out.append(check(query, plan, safe_default=diag.safe_default))
    return out


def test_gold_set_shape(gold: list[GoldQuery]) -> None:
    assert len(gold) >= 100
    assert len({q.id for q in gold}) == len(gold), "duplicate ids"
    ja = [q for q in gold if q.lang == "ja"]
    en = [q for q in gold if q.lang == "en"]
    assert len(ja) >= 40 and len(en) >= 40
    assert sum(1 for q in gold if q.subset == "numeric") >= 40
    for subset in ("numeric", "event", "enum", "lexical", "mixed"):
        langs = {q.lang for q in gold if q.subset == subset}
        assert {"ja", "en"} <= langs, f"{subset} must cover both languages"
    assert {q.subset for q in gold} == set(THRESHOLDS)


def test_gold_texts_are_not_copies_of_each_other(gold: list[GoldQuery]) -> None:
    texts = [q.text for q in gold]
    assert len(set(texts)) == len(texts)


@pytest.mark.parametrize("subset", sorted(THRESHOLDS))
def test_accuracy_per_subset(verdicts: list[Verdict], subset: str) -> None:
    ok, total = accuracy_by_subset(verdicts)[subset]
    misses = [
        f"{v.query.id} {v.query.text!r}: {'; '.join(v.failures)}"
        for v in verdicts
        if v.query.subset == subset and not v.ok
    ]
    assert ok / total >= THRESHOLDS[subset], "\n".join(misses)


def test_numeric_subset_is_exact(verdicts: list[Verdict]) -> None:
    """Stronger than the 95 % bar: every numeric query is currently reproduced exactly."""
    misses = [
        f"{v.query.id}: {v.failures}" for v in verdicts if v.query.subset == "numeric" and not v.ok
    ]
    assert not misses, "\n".join(misses)


def test_event_subset_orders_and_slop(verdicts: list[Verdict]) -> None:
    events = [v for v in verdicts if v.query.subset == "event"]
    wrong = [v.query.id for v in events if any(f.startswith("event_query") for f in v.failures)]
    assert not wrong, wrong
