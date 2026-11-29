"""The A/B wrapper reranker alone (ADR-0013 D-11): deterministic split, finalize routing, close."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from robosearch.api.ab import AbExperiment, AbReranker, assignment_of
from robosearch.schemas import (
    AssignmentArm,
    CandidatePayload,
    ParsedSearchPlan,
    RankingProfile,
    assignment_bucket,
)
from robosearch.search.ranker import (
    IdentityReranker,
    QueryContext,
    RerankedCandidate,
    Reranker,
)

pytestmark = pytest.mark.unit

SENSOR = RankingProfile.sensor_anomaly_debug
SCENE = RankingProfile.scene_discovery
EXPERIMENT_ID = "0123456789ab"


class Recording:
    """A ``Reranker`` that records which query ids it was asked about."""

    def __init__(self, name: str, *, close_error: bool = False) -> None:
        self.name = name
        self.close_error = close_error
        self.reranked: list[str] = []
        self.finalized: list[tuple[str, tuple[str, ...]]] = []
        self.closed = 0

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        del candidates
        self.reranked.append(ctx.query_id)
        return [RerankedCandidate("s", 1.0, model_version=self.name)]

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        self.finalized.append((ctx.query_id, tuple(displayed_ids)))

    def close(self) -> None:
        self.closed += 1
        if self.close_error:
            raise RuntimeError("cannot close")


def context(query_id: str, profile: RankingProfile = SENSOR) -> QueryContext:
    return QueryContext(
        query_id=query_id, plan=ParsedSearchPlan(ranking_profile=profile), query_vectors={}
    )


def wrapper(share_bp: int) -> tuple[AbReranker, Recording, Recording]:
    treatment, control = Recording("new"), Recording("old")
    experiment = AbExperiment(EXPERIMENT_ID, share_bp, "old", "new")
    return AbReranker(treatment, control, {SENSOR: experiment}), treatment, control


def expected_treatment(query_id: str, share_bp: int) -> bool:
    """The ADR formula, written out independently of the helper under test."""
    digest = hashlib.sha256(f"{EXPERIMENT_ID}|{query_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10_000 < share_bp


QUERY_IDS = [f"query-{n:05d}" for n in range(4000)]


@pytest.mark.parametrize("share_bp", [1, 1000, 5000, 9999])
def test_the_split_is_a_pure_function_of_the_experiment_and_query_id(share_bp: int) -> None:
    first, treatment, control = wrapper(share_bp)
    second, _, _ = wrapper(share_bp)
    for query_id in QUERY_IDS:
        [scored] = first.rerank(context(query_id), [])
        expected = "new" if expected_treatment(query_id, share_bp) else "old"
        assert scored.model_version == expected
        assignment = second.assignment(SENSOR, query_id)  # another instance, same answer
        assert assignment is not None
        assert assignment.bucket == assignment_bucket(EXPERIMENT_ID, query_id)
        assert (assignment.arm is AssignmentArm.treatment) == (expected == "new")
    share = len(treatment.reranked) / len(QUERY_IDS)
    assert abs(share - share_bp / 10_000) < 0.025
    assert len(treatment.reranked) + len(control.reranked) == len(QUERY_IDS)


def test_finalize_reaches_the_arm_that_reranked_without_any_state() -> None:
    ab, treatment, control = wrapper(5000)
    ids = QUERY_IDS[:200]
    for query_id in ids:
        ab.rerank(context(query_id), [])
    for query_id in reversed(ids):  # any order: nothing is remembered per query
        ab.finalize(context(query_id), [query_id])
    for arm in (treatment, control):
        assert arm.reranked  # both arms saw traffic
        assert sorted(q for q, _ in arm.finalized) == sorted(arm.reranked)
        assert all(displayed == (q,) for q, displayed in arm.finalized)
    # a finalize without a rerank still goes to the arm of the id
    other, t2, c2 = wrapper(5000)
    other.finalize(context(ids[0]), [])
    target = t2 if expected_treatment(ids[0], 5000) else c2
    assert [q for q, _ in target.finalized] == [ids[0]]


def test_a_profile_without_an_experiment_uses_the_base_reranker() -> None:
    ab, treatment, control = wrapper(1)
    for query_id in QUERY_IDS[:50]:
        ab.rerank(context(query_id, SCENE), [])
        ab.finalize(context(query_id, SCENE), [])
    assert len(treatment.reranked) == len(treatment.finalized) == 50
    assert control.reranked == [] and control.finalized == []
    assert ab.assignment(SCENE, "q") is None


def test_the_assignment_record_is_valid_and_carries_both_versions() -> None:
    ab, _, _ = wrapper(5000)
    now = datetime(2026, 11, 29, tzinfo=UTC)
    arms: set[AssignmentArm] = set()
    for query_id in QUERY_IDS[:100]:
        assignment = ab.assignment(SENSOR, query_id)
        assert assignment is not None
        record = assignment.record(now)  # the L1 model re-validates bucket and arm
        assert (record.query_id, record.timestamp, record.ranking_profile) == (
            query_id,
            now,
            SENSOR,
        )
        assert (record.control_model_version, record.treatment_model_version) == ("old", "new")
        assert record.model_version == ("new" if record.arm is AssignmentArm.treatment else "old")
        arms.add(record.arm)
    assert arms == {AssignmentArm.control, AssignmentArm.treatment}
    with pytest.raises(ValueError, match="query_id"):
        wrong = ab.assignment(SENSOR, "not a valid id")
        assert wrong is not None
        wrong.record(now)


def test_close_closes_both_arms_even_when_one_fails() -> None:
    treatment, control = Recording("new"), Recording("old", close_error=True)
    ab = AbReranker(treatment, control, {})
    ab.close()
    assert (treatment.closed, control.closed) == (1, 1)
    AbReranker(IdentityReranker(), IdentityReranker(), {}).close()  # arms without close()


def test_it_is_a_reranker_and_only_it_has_assignments() -> None:
    ab, _, _ = wrapper(5000)
    checked: Any = ab
    assert isinstance(checked, Reranker)
    assert assignment_of(ab, SENSOR, "q") is not None
    assert assignment_of(IdentityReranker(), SENSOR, "q") is None
    assert ab.experiments[SENSOR].experiment_id == EXPERIMENT_ID
