"""Self-tests of the contract suite's oracles and corpus (backend independent, no index).

They guard against vacuous contract tests: every channel's match set on the standard corpus must
be non-trivial, and the oracles must agree with hand-computed cases.
"""

from __future__ import annotations

import pytest

from robosearch.schemas import RangeFilter
from tests.integration.contract_support import (
    ALL_LEGS,
    ann_recall,
    make_doc,
    make_request,
    oracle_cosines,
    oracle_event_match,
    oracle_filter,
    oracle_members,
    oracle_words,
    standard_corpus,
    temporal_iou,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_every_leg_has_a_non_trivial_match_set(leg: str) -> None:
    corpus = standard_corpus()
    members = oracle_members(make_request(leg), corpus)
    assert 20 < len(members) <= len(corpus)
    if not leg.startswith("ann_text") and leg != "param_only" and "canonical" not in leg:
        assert len(members) < len(corpus), "the leg matches every document: tests would be vacuous"


def test_corpus_is_deterministic_and_valid() -> None:
    a, b = standard_corpus(), standard_corpus()
    assert a is b and len(a) == 320
    assert len({d.segment_id for d in a}) == 320
    assert len({d.episode_id for d in a}) == 40


@pytest.mark.parametrize(
    ("tokens", "query", "slop", "ordered", "expected"),
    [
        (["A", "B"], ["A", "B"], 0, True, True),
        (["A", "X", "B"], ["A", "B"], 0, True, False),
        (["A", "X", "B"], ["A", "B"], 1, True, True),
        (["B", "A"], ["A", "B"], 5, True, False),
        (["B", "A"], ["A", "B"], 0, False, True),
        (["A", "A", "B"], ["A", "B"], 0, True, True),
        (["A", "B", "A"], ["A", "A"], 0, True, False),
        (["A", "B", "A"], ["A", "A"], 1, True, True),
        (["A"], ["A", "A"], 9, True, False),
        ([], ["A"], 9, True, False),
        (["A", "B", "C"], ["A", "B", "C"], 0, True, True),
        (["A", "C", "B"], ["A", "B", "C"], 3, True, False),
    ],
)
def test_oracle_event_match_hand_cases(
    tokens: list[str], query: list[str], slop: int, ordered: bool, expected: bool
) -> None:
    assert oracle_event_match(tokens, query, slop, ordered=ordered) is expected


def test_oracle_filter_bounds_and_nullable_fields() -> None:
    doc = make_doc(1, overrides={"params.object_mass_kg": 2.5})
    assert oracle_filter(doc, RangeFilter(field="params.object_mass_kg", gte=2.5))
    assert oracle_filter(doc, RangeFilter(field="params.object_mass_kg", lte=2.5))
    assert not oracle_filter(doc, RangeFilter(field="params.object_mass_kg", gte=2.5000001))
    assert not oracle_filter(doc, RangeFilter(field="phase_label", eq="APPROACH"))
    assert oracle_filter(doc, RangeFilter(field="params.ctrl_mode", eq="position"))


def test_oracle_cosines_and_recall_helpers() -> None:
    docs = [
        make_doc(1, overrides={"vectors.text_emb": [1.0] + [0.0] * 15}),
        make_doc(2, overrides={"vectors.text_emb": [0.0, 1.0] + [0.0] * 14}),
        make_doc(3, overrides={"vectors.text_emb": [0.0] * 16}),
    ]
    scores = oracle_cosines(docs, "text_emb", [2.0] + [0.0] * 15)
    assert scores[docs[0].segment_id] == pytest.approx(1.0)
    assert scores[docs[1].segment_id] == pytest.approx(0.0)
    assert scores[docs[2].segment_id] == 0.0
    ids = [d.segment_id for d in docs]
    assert ann_recall([ids[0]], scores, 1) == 1.0
    assert ann_recall([ids[2]], scores, 1) == 0.0
    assert oracle_words("TANGENTIAL_SLIP omega3") == {"tangential", "slip", "omega3"}


def test_temporal_iou() -> None:
    assert temporal_iou((0.0, 2.0), (0.5, 2.5)) == pytest.approx(1.5 / 2.5)
    assert temporal_iou((0.0, 1.0), (2.0, 3.0)) == 0.0
