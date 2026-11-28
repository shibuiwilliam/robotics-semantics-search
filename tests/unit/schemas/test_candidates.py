"""CandidatePayload / ScoredId / TsMatch / CandidateInputs / FeedReport (moved from L2)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    BM25F_COMPONENTS,
    SAX_COMPONENT_KEY,
    CandidateInputs,
    CandidatePayload,
    FeedReport,
    RecallChannel,
    SaxField,
    ScoredId,
    TsMatch,
)

from ._builders import make_candidate, make_segment

pytestmark = pytest.mark.unit

BM, ANN = str(RecallChannel.bm25f), "ann_text:text_to_text_emb"


def test_derived_properties_default() -> None:
    c = make_candidate("s1")
    assert (c.channel_hit_count, c.has_video_emb, c.has_robot_emb, c.has_dtw) == (
        0,
        False,
        False,
        False,
    )
    assert c.segment_id == "s1"


@pytest.mark.parametrize(("wrist", "third"), [(True, False), (False, True), (True, True)])
def test_has_video_emb_is_or_of_wrist_and_third(wrist: bool, third: bool) -> None:
    assert make_candidate("s", video_wrist=wrist, video_third=third).has_video_emb


def test_has_robot_emb_and_dtw_and_hits() -> None:
    c = make_candidate(
        "s",
        robot_emb=True,
        channels={BM: (2.5, 1), ANN: (0.9, 4)},
        ts_match=TsMatch(distance=0.2, match_start_sec=1.0, match_end_sec=2.0),
    )
    assert c.has_robot_emb and c.has_dtw and not c.has_video_emb
    assert c.channel_hit_count == 2


def test_candidate_validation() -> None:
    seg = make_segment()
    with pytest.raises(ValidationError):
        CandidatePayload(segment=seg, channel_scores={BM: float("nan")}, channel_ranks={BM: 1})
    with pytest.raises(ValidationError):
        CandidatePayload(segment=seg, channel_scores={BM: 1.0}, channel_ranks={BM: 0})
    with pytest.raises(ValidationError):
        CandidatePayload(segment=seg, rrf_score=float("inf"))
    with pytest.raises(ValidationError, match="same channels"):
        CandidatePayload(segment=seg, channel_scores={BM: 1.0}, channel_ranks={})
    with pytest.raises(ValidationError):
        CandidatePayload.model_validate({"segment": seg, "bogus": 1})
    c = CandidatePayload(segment=seg)
    with pytest.raises(ValidationError):
        c.rrf_score = 1.0  # pyright: ignore[reportAttributeAccessIssue]  # frozen-model test


def test_candidate_payload_roundtrip_and_inputs() -> None:
    ts = TsMatch(
        distance=0.2,
        match_start_sec=1.0,
        match_end_sec=2.0,
        channel_distances={"total_normal_force_n": 0.1, "ee_lin_vel_norm": 0.3},
        xcorr_peak={"total_normal_force_n": 0.95},
    )
    c = make_candidate("s1", 0.5, channels={BM: (2.5, 1), ANN: (0.9, 4)}, ts_match=ts)
    assert CandidatePayload.model_validate_json(c.model_dump_json()) == c
    inputs = c.inputs()
    assert isinstance(inputs, CandidateInputs)
    assert inputs.segment_id == "s1" and inputs.rrf_score == 0.5 and inputs.ts_match == ts
    assert inputs.channel_ranks == {BM: 1, ANN: 4}
    assert CandidateInputs.model_validate_json(inputs.model_dump_json()) == inputs


def test_component_vocabulary_is_frozen() -> None:
    assert BM25F_COMPONENTS == ("task", "events", "caption", "entities")
    assert {
        SaxField.force: "sax_force",
        SaxField.slip: "sax_slip",
        SaxField.torque: "sax_torque",
        SaxField.ee_vel: "sax_ee_vel",
    } == SAX_COMPONENT_KEY
    assert set(SAX_COMPONENT_KEY) == set(SaxField)


def test_channel_components_carried_and_copied() -> None:
    comps = {BM: {"task": 1.0, "events": 0.5, "caption": 0.25, "entities": 0.1}}
    c = CandidatePayload(
        segment=make_segment("s1"),
        channel_scores={BM: 2.0, ANN: 0.9},
        channel_ranks={BM: 1, ANN: 3},
        channel_components=comps,
    )
    assert CandidatePayload.model_validate_json(c.model_dump_json()) == c
    inputs = c.inputs()
    assert inputs.channel_components == comps
    comps[BM]["task"] = 99.0  # copies, not aliases
    assert inputs.channel_components[BM]["task"] == 1.0
    sax = CandidateInputs(
        segment_id="s",
        channel_scores={"sax_ngram": 1.0},
        channel_ranks={"sax_ngram": 2},
        channel_components={"sax_ngram": {"sax_force": 0.5, "sax_slip": 0.2}},
    )
    assert CandidateInputs.model_validate_json(sax.model_dump_json()) == sax
    assert CandidateInputs(segment_id="s").channel_components == {}


@pytest.mark.parametrize(
    "components",
    [
        {"ann_text:text_to_text_emb": {"task": 1.0}},  # leg not in channel_scores
        {BM: {"taks": 1.0}},  # typo
        {BM: {"sax_force_": 1.0}},
        {BM: {"task": float("nan")}},
        {BM: {"task": float("inf")}},
        {"nope": {"task": 1.0}},
    ],
)
def test_channel_components_rejections(components: dict[str, dict[str, float]]) -> None:
    with pytest.raises(ValidationError):
        CandidateInputs(
            segment_id="s",
            channel_scores={BM: 1.0},
            channel_ranks={BM: 1},
            channel_components=components,
        )
    with pytest.raises(ValidationError):
        CandidatePayload(
            segment=make_segment(),
            channel_scores={BM: 1.0},
            channel_ranks={BM: 1},
            channel_components=components,
        )


@pytest.mark.parametrize(
    "leg",
    [
        "bm26",
        "",
        "ann_text",  # ANN needs a key
        "ann_text:",
        "ann_text:motion_to_robot",  # key of another channel
        "ann_text:nope",
        "bm25f:text_to_text_emb",  # non-ANN must not carry a key
        "bm25f:",
        "ANN_TEXT:text_to_text_emb",
        "ann_text:text_to_text_emb:x",
        " bm25f",
    ],
)
def test_leg_id_grammar_enforced_on_all_leg_keyed_dicts(leg: str) -> None:
    with pytest.raises(ValidationError):
        CandidateInputs(segment_id="s", channel_scores={leg: 1.0}, channel_ranks={leg: 1})
    with pytest.raises(ValidationError):
        CandidatePayload(segment=make_segment(), channel_scores={leg: 1.0}, channel_ranks={leg: 1})


def test_leg_id_parsing() -> None:
    from robosearch.schemas import QueryVectorKey, parse_leg_id, validate_leg_id

    assert parse_leg_id("bm25f") == (RecallChannel.bm25f, None)
    assert parse_leg_id("ann_motion_robot:motion_to_robot") == (
        RecallChannel.ann_motion_robot,
        QueryVectorKey.motion_to_robot,
    )
    assert validate_leg_id("param_only") == "param_only"
    with pytest.raises(ValueError, match="requires"):
        parse_leg_id("ann_video_wrist")


def test_channel_hit_count_counts_distinct_channels() -> None:
    c = make_candidate(
        "s",
        channels={
            "ann_text:text_to_text_emb": (0.9, 1),
            "ann_text:example_text_to_text_emb": (0.8, 2),
            "bm25f": (3.0, 1),
        },
    )
    assert c.channel_hit_count == 2
    assert c.inputs().channel_hit_count == 2


def test_candidate_inputs_validation() -> None:
    with pytest.raises(ValidationError, match="same channels"):
        CandidateInputs(segment_id="s", channel_scores={BM: 1.0})
    with pytest.raises(ValidationError):
        CandidateInputs(segment_id="", channel_scores={}, channel_ranks={})
    with pytest.raises(ValidationError):
        CandidateInputs(segment_id="s", channel_scores={"": 1.0}, channel_ranks={"": 1})
    with pytest.raises(ValidationError):
        CandidateInputs.model_validate({"segment_id": "s", "bogus": 1})
    with pytest.raises(ValidationError):
        CandidateInputs(segment_id="s", rrf_score=float("nan"))


def test_scored_id_components() -> None:
    s = ScoredId(segment_id="a", score=1.5, components={"caption": 1.0, "entities": 0.5})
    assert ScoredId.model_validate_json(s.model_dump_json()) == s
    assert ScoredId(segment_id="a", score=1.0).components == {}
    with pytest.raises(ValidationError):
        ScoredId(segment_id="a", score=1.0, components={"caption": float("nan")})
    with pytest.raises(ValidationError, match="unknown component keys"):
        ScoredId(segment_id="a", score=1.0, components={"captoin": 1.0})
    with pytest.raises(ValidationError, match="unknown component keys"):
        ScoredId(segment_id="a", score=1.0, components={"sax_force_x": 1.0})
    ok = ScoredId(
        segment_id="a",
        score=1.0,
        components={k: 0.1 for k in (*BM25F_COMPONENTS, *SAX_COMPONENT_KEY.values())},
    )
    assert ScoredId.model_validate_json(ok.model_dump_json()) == ok
    with pytest.raises(ValidationError):
        ScoredId(segment_id="a", score=float("inf"))
    with pytest.raises(ValidationError):
        ScoredId(segment_id="", score=1.0)


def test_ts_match_validation() -> None:
    with pytest.raises(ValidationError):
        TsMatch(distance=-0.1, match_start_sec=0.0, match_end_sec=1.0)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            TsMatch(distance=bad, match_start_sec=0.0, match_end_sec=1.0)
    with pytest.raises(ValidationError, match="greater"):
        TsMatch(distance=0.1, match_start_sec=1.0, match_end_sec=1.0)
    with pytest.raises(ValidationError):
        TsMatch(distance=0.1, match_start_sec=2.0, match_end_sec=1.0)
    with pytest.raises(ValidationError, match="unknown canonical channel"):
        TsMatch(
            distance=0.1, match_start_sec=0.0, match_end_sec=1.0, channel_distances={"force": 1.0}
        )
    with pytest.raises(ValidationError, match="unknown canonical channel"):
        TsMatch(distance=0.1, match_start_sec=0.0, match_end_sec=1.0, xcorr_peak={"x": 1.0})
    with pytest.raises(ValidationError):
        TsMatch(
            distance=0.1,
            match_start_sec=0.0,
            match_end_sec=1.0,
            channel_distances={"total_normal_force_n": float("nan")},
        )


def test_feed_report() -> None:
    with pytest.raises(ValidationError):
        FeedReport(n_docs=-1)
    assert FeedReport(n_docs=3).errors == ()
    r = FeedReport(n_docs=2, n_failed=1, errors=("doc x: bad",))
    assert FeedReport.model_validate_json(r.model_dump_json()) == r
