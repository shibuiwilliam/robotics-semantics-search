"""Orchestrator argument handling pinned by the RV-2 mutation review.

Each test names the behaviour it protects: caller-supplied ``query_id`` (the feedback join key),
``similar_to_segment(profile=...)``, non-finite query vectors, blank lexical queries, the
profile switches of every channel, the SAX leg and the parameter-target precedence.
"""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.schemas import (
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    RecallChannel,
    SaxField,
    SoftBoost,
    VectorQuery,
)
from robosearch.search._orchestrator.config import ProfilesConfig, load_profiles_config
from robosearch.search._orchestrator.params import derive_param_targets
from tests.unit.search.test_orchestrator_support import (
    FakeBackend,
    doc,
    hits,
    make_backend,
    make_orchestrator,
    profiles_with,
)

TEXT_KEY = QueryVectorKey.text_to_text_emb
ANN_TEXT = "ann_text:text_to_text_emb"


def _ids(n: int) -> list[str]:
    return [doc(i, episode=i).segment_id for i in range(n)]


def _corpus(n: int, **script: list[object]) -> FakeBackend:
    return make_backend([doc(i, episode=i) for i in range(n)], script=script)  # type: ignore[arg-type]


def _status(response_legs: object) -> dict[str, str]:
    return {d.leg_id: d.status for d in response_legs}  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------- query_id
def test_a_caller_supplied_query_id_is_the_query_id_everywhere() -> None:
    ids = _ids(3)
    backend = _corpus(3, bm25f=hits(*ids))  # type: ignore[arg-type]
    with make_orchestrator(backend) as o:
        searched = o.search(plan=ParsedSearchPlan(lexical_query="alpha"), query_id="q-feedback-1")
        similar = o.similar_to_segment(ids[0], query_id="q-feedback-2")
        generated = o.search(plan=ParsedSearchPlan(lexical_query="alpha"))
        blank = o.search(plan=ParsedSearchPlan(lexical_query="alpha"), query_id="")
    assert searched.query_id == "q-feedback-1" == searched.context.query_id
    assert searched.to_result().query_id == "q-feedback-1"
    assert similar.query_id == "q-feedback-2" == similar.context.query_id
    assert generated.query_id and generated.query_id != blank.query_id  # fresh ids otherwise
    assert blank.query_id  # an empty string is "not supplied"


# ---------------------------------------------------------------------------- similar profile
def _profiles_with_top_k(**top_k: int) -> ProfilesConfig:
    base = load_profiles_config()
    updated = dict(base.profiles)
    for name, k in top_k.items():
        updated[RankingProfile(name)] = base.get(name).model_copy(update={"top_k": k})
    return base.model_copy(update={"profiles": updated})


def test_similar_to_segment_profile_argument_selects_the_profile_and_its_top_k() -> None:
    ids = _ids(9)
    backend = _corpus(9, param_only=hits(*ids))  # type: ignore[arg-type]
    profiles = _profiles_with_top_k(scene_discovery=6, sensor_anomaly_debug=2)
    with make_orchestrator(backend, profiles=profiles) as o:
        default = o.similar_to_segment(ids[0])
        chosen = o.similar_to_segment(ids[0], profile=RankingProfile.sensor_anomaly_debug)
        by_name = o.similar_to_segment(ids[0], profile="sensor_anomaly_debug")
    assert default.ranking_profile is RankingProfile.scene_discovery  # similar_to_segment default
    assert len(default.candidates) == 6
    for response in (chosen, by_name):
        assert response.ranking_profile is RankingProfile.sensor_anomaly_debug
        assert response.plan.ranking_profile is RankingProfile.sensor_anomaly_debug
        assert response.context.plan.ranking_profile is RankingProfile.sensor_anomaly_debug
        assert len(response.candidates) == 2  # the profile's top_k


# ---------------------------------------------------------------------------- query vectors
def test_a_vector_that_overflows_float32_never_reaches_the_backend() -> None:
    # 1e39 is a finite float64 (it passes the schema) but becomes inf as float32
    explicit = [1e39] + [0.0] * 15
    plan = ParsedSearchPlan(
        lexical_query="alpha", vector_queries=(VectorQuery(key=TEXT_KEY, vector=explicit),)
    )
    ids = _ids(1)
    backend = _corpus(1, bm25f=hits(*ids))  # type: ignore[arg-type]
    with make_orchestrator(backend) as o:
        response = o.search(plan=plan)
    assert backend.legs_requested() == ["bm25f"]  # no ANN request, so no leg degrades silently
    skipped = {d.leg_id: d for d in response.legs}[ANN_TEXT]
    assert skipped.status == "skipped" and "not finite" in (skipped.reason or "")
    assert TEXT_KEY not in response.context.query_vectors


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_schema_bypassing_non_finite_vector_is_rejected_at_the_orchestrator(bad: float) -> None:
    query = VectorQuery.model_construct(key=TEXT_KEY, vector=[bad] + [1.0] * 15, embed_text=None)
    # model_copy does not validate: this is how a non-finite value could get past the schema
    plan = ParsedSearchPlan(lexical_query="alpha").model_copy(update={"vector_queries": (query,)})
    backend = _corpus(1, bm25f=hits(*_ids(1)))  # type: ignore[arg-type]
    with make_orchestrator(backend) as o:
        response = o.search(plan=plan)
    assert backend.legs_requested() == ["bm25f"]
    reason = {d.leg_id: d for d in response.legs}[ANN_TEXT].reason or ""
    assert "not finite" in reason
    assert all(np.isfinite(v).all() for v in response.context.query_vectors.values())


# ---------------------------------------------------------------------------- legs
@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_a_blank_lexical_query_builds_no_bm25f_leg(blank: str) -> None:
    ids = _ids(2)
    backend = _corpus(2, param_only=hits(*ids))  # type: ignore[arg-type]
    plan = ParsedSearchPlan(
        lexical_query=blank, hard_filters=(RangeFilter(field="params.task_success", eq=True),)
    )
    with make_orchestrator(backend) as o:
        response = o.search(plan=plan)
    assert backend.legs_requested() == ["param_only"]  # filter-only fallback, no crash
    assert "bm25f" not in _status(response.legs)  # not even a skipped diagnostic


def test_profile_disabled_channels_are_skipped_not_run() -> None:
    plan = ParsedSearchPlan(
        lexical_query="alpha",
        event_query=EventQuery(tokens=(PhysicsEventType.OBJECT_DROP,), max_gap=0),
        vector_queries=(VectorQuery(key=TEXT_KEY, embed_text="alpha"),),
    )
    only_param = profiles_with(channels=(RecallChannel.param_only,))
    ids = _ids(2)
    backend = _corpus(2, bm25f=hits(*ids), event_phrase=hits(*ids))  # type: ignore[arg-type]
    from tests.unit.search.test_orchestrator_support import AlignedText

    with make_orchestrator(backend, profiles=only_param, text_embedder=AlignedText()) as o:
        response = o.search(plan=plan)
    assert backend.requests == []  # nothing runnable: no request reached the backend
    assert _status(response.legs) == {
        "bm25f": "skipped",
        "event_phrase": "skipped",
        ANN_TEXT: "skipped",
    }
    for d in response.legs:
        assert "disabled by the profile" in (d.reason or "")


@pytest.mark.parametrize(
    ("disabled", "leg"),
    [
        (RecallChannel.bm25f, "bm25f"),
        (RecallChannel.event_phrase, "event_phrase"),
        (RecallChannel.sax_ngram, "sax_ngram"),
    ],
)
def test_each_lexical_channel_has_its_own_profile_switch(disabled: RecallChannel, leg: str) -> None:
    plan = ParsedSearchPlan(
        lexical_query="alpha",
        event_query=EventQuery(tokens=(PhysicsEventType.OBJECT_DROP,), max_gap=0),
    )
    sax = {SaxField.force: "abc bcd"}
    channels = tuple(c for c in RecallChannel if c is not disabled)
    ids = _ids(2)
    backend = _corpus(2, bm25f=hits(*ids), event_phrase=hits(*ids), sax_ngram=hits(*ids))  # type: ignore[arg-type]
    with make_orchestrator(backend, profiles=profiles_with(channels=channels)) as o:
        response = o.search(plan=plan, sax_tokens=sax)
    expected = {"bm25f", "event_phrase", "sax_ngram"} - {leg}
    assert set(backend.legs_requested()) == expected
    assert _status(response.legs)[leg] == "skipped"


def test_sax_tokens_build_a_sax_ngram_leg_that_takes_part_in_fusion() -> None:
    ids = _ids(3)
    backend = _corpus(3, sax_ngram=hits(ids[2], ids[0]), bm25f=hits(ids[0]))  # type: ignore[arg-type]
    sax = {SaxField.force: "abc bcd", SaxField.slip: "FLAT_0"}
    with make_orchestrator(backend) as o:
        response = o.search(plan=ParsedSearchPlan(lexical_query="alpha"), sax_tokens=sax)
        without = o.search(plan=ParsedSearchPlan(lexical_query="alpha"))
    request = next(r for r in backend.requests if r.leg_id == "sax_ngram")
    assert dict(request.sax_tokens) == sax and request.k == 200
    assert _status(response.legs)["sax_ngram"] == "ok"
    # ids[0]: sax rank 2 + bm25f rank 1 beats ids[2]: sax rank 1 only
    assert response.displayed_ids[0] == ids[0] and ids[2] in response.displayed_ids
    assert "sax_ngram" not in _status(without.legs)  # no tokens, no leg


# ---------------------------------------------------------------------------- param targets
def test_param_target_first_definition_wins_hard_before_soft() -> None:
    plan = ParsedSearchPlan(
        hard_filters=(
            RangeFilter(field="params.robot_model", eq="franka_panda"),
            RangeFilter(field="params.robot_model", eq="ur5e_2f85"),  # later: ignored
        ),
        soft_boosts=(
            SoftBoost(filter=RangeFilter(field="params.robot_model", eq="other")),
            SoftBoost(filter=RangeFilter(field="params.task_type", eq="insertion")),
            SoftBoost(filter=RangeFilter(field="params.task_type", eq="pick_place")),
        ),
    )
    assert derive_param_targets(plan) == {"robot_model": "franka_panda", "task_type": "insertion"}


def test_a_multi_value_in_filter_defines_no_target_and_lets_a_later_one_fill_the_key() -> None:
    plan = ParsedSearchPlan(
        hard_filters=(
            RangeFilter.model_validate(
                {"field": "params.robot_model", "in": ["franka_panda", "ur5e_2f85"]}
            ),
        ),
    )
    assert derive_param_targets(plan) == {}  # ambiguous: no single target
    with_soft = plan.model_copy(
        update={"soft_boosts": (SoftBoost(filter=RangeFilter(field="params.robot_model", eq="x")),)}
    )
    assert derive_param_targets(with_soft) == {"robot_model": "x"}
    single = ParsedSearchPlan(
        hard_filters=(
            RangeFilter.model_validate({"field": "params.robot_model", "in": ["franka_panda"]}),
        )
    )
    assert derive_param_targets(single) == {"robot_model": "franka_panda"}
