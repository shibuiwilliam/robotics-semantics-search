from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    CHANNEL_VECTOR_KEYS,
    VECTOR_KEY_TARGET_FIELD,
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RecallChannel,
    RecallRequest,
    SaxField,
    SegmentVectors,
    parse_leg_id,
)

pytestmark = pytest.mark.unit

ANN_CHANNELS = {c for c in RecallChannel if c.value.startswith("ann_")}


def test_recall_channel_exact_values() -> None:
    assert {c.value for c in RecallChannel} == {
        "bm25f",
        "event_phrase",
        "sax_ngram",
        "ann_text",
        "ann_video_wrist",
        "ann_video_third",
        "ann_motion_canonical",
        "ann_motion_robot",
        "param_only",
    }
    assert len(RecallChannel) == 9
    assert RecallChannel("bm25f") is RecallChannel.bm25f


def test_query_vector_key_exact_values() -> None:
    assert [k.value for k in QueryVectorKey] == [
        "text_to_text_emb",
        "example_text_to_text_emb",
        "text_to_video_wrist",
        "text_to_video_third",
        "example_video_to_video_wrist",
        "example_video_to_video_third",
        "motion_to_canonical",
        "motion_to_robot",
    ]


def test_maps_are_consistent_with_segment_vectors() -> None:
    fields = set(SegmentVectors.model_fields)
    assert set(VECTOR_KEY_TARGET_FIELD) == set(QueryVectorKey)
    assert set(VECTOR_KEY_TARGET_FIELD.values()) <= fields
    assert set(CHANNEL_VECTOR_KEYS) == ANN_CHANNELS
    keys = [k for ks in CHANNEL_VECTOR_KEYS.values() for k in ks]
    assert sorted(keys) == sorted(QueryVectorKey)  # every key belongs to exactly one channel
    expected_field = {
        RecallChannel.ann_text: "text_emb",
        RecallChannel.ann_video_wrist: "video_emb_wrist",
        RecallChannel.ann_video_third: "video_emb_third_person",
        RecallChannel.ann_motion_canonical: "motion_sensor_emb_canonical",
        RecallChannel.ann_motion_robot: "motion_sensor_emb_robot",
    }
    for channel, channel_keys in CHANNEL_VECTOR_KEYS.items():
        assert {VECTOR_KEY_TARGET_FIELD[k] for k in channel_keys} == {expected_field[channel]}
    assert CHANNEL_VECTOR_KEYS[RecallChannel.ann_text] == (
        QueryVectorKey.text_to_text_emb,
        QueryVectorKey.example_text_to_text_emb,
    )


PLAN = ParsedSearchPlan(
    lexical_query="slip after force spike",
    event_query=EventQuery(
        tokens=(PhysicsEventType.FORCE_SPIKE_Z, PhysicsEventType.TANGENTIAL_SLIP)
    ),
)


def _req(**kw: Any) -> RecallRequest:
    base: dict[str, Any] = {"channel": RecallChannel.bm25f, "k": 10, "plan": PLAN}
    return RecallRequest.model_validate(base | kw)


def test_valid_requests_roundtrip() -> None:
    for req in (
        _req(),
        _req(channel=RecallChannel.event_phrase),
        _req(channel=RecallChannel.param_only),
        _req(
            channel=RecallChannel.ann_text,
            vector_key=QueryVectorKey.example_text_to_text_emb,
            vector=(0.1, 0.2),
        ),
        _req(
            channel=RecallChannel.ann_motion_robot,
            vector_key=QueryVectorKey.motion_to_robot,
            vector=(0.5,),
        ),
        _req(
            channel=RecallChannel.sax_ngram,
            sax_tokens={SaxField.force: "abc bcd", SaxField.ee_vel: "FLAT_0"},
        ),
    ):
        assert RecallRequest.model_validate_json(req.model_dump_json()) == req


def test_leg_id() -> None:
    assert _req().leg_id == "bm25f"
    ann = _req(
        channel=RecallChannel.ann_video_wrist,
        vector_key=QueryVectorKey.text_to_video_wrist,
        vector=(1.0,),
    )
    assert ann.leg_id == "ann_video_wrist:text_to_video_wrist"
    assert isinstance(ann.leg_id, str)
    assert _req(channel=RecallChannel.sax_ngram, sax_tokens={SaxField.slip: "abc"}).leg_id == (
        "sax_ngram"
    )
    # every leg id a request produces satisfies the leg-id grammar
    assert parse_leg_id(ann.leg_id) == (RecallChannel.ann_video_wrist, ann.vector_key)


@pytest.mark.parametrize("channel", sorted(ANN_CHANNELS))
def test_ann_channels_require_vector_and_matching_key(channel: RecallChannel) -> None:
    good_key = CHANNEL_VECTOR_KEYS[channel][0]
    bad_key = next(k for k in QueryVectorKey if k not in CHANNEL_VECTOR_KEYS[channel])
    with pytest.raises(ValidationError, match="vector"):
        _req(channel=channel)
    with pytest.raises(ValidationError, match="vector"):
        _req(channel=channel, vector_key=good_key)
    with pytest.raises(ValidationError, match="vector"):
        _req(channel=channel, vector_key=good_key, vector=())
    with pytest.raises(ValidationError, match="vector_key"):
        _req(channel=channel, vector=(1.0,))
    with pytest.raises(ValidationError, match="vector_key"):
        _req(channel=channel, vector=(1.0,), vector_key=bad_key)
    with pytest.raises(ValidationError):
        _req(channel=channel, vector=(float("nan"),), vector_key=good_key)


@pytest.mark.parametrize(
    "channel",
    [RecallChannel.bm25f, RecallChannel.event_phrase, RecallChannel.param_only],
)
def test_non_ann_channels_reject_vectors(channel: RecallChannel) -> None:
    with pytest.raises(ValidationError, match="must not carry"):
        _req(channel=channel, vector=(1.0,))
    with pytest.raises(ValidationError, match="must not carry"):
        _req(channel=channel, vector_key=QueryVectorKey.text_to_text_emb)


def test_sax_ngram_requires_valid_tokens() -> None:
    sax = RecallChannel.sax_ngram
    with pytest.raises(ValidationError, match="sax_tokens"):
        _req(channel=sax)
    with pytest.raises(ValidationError, match="non-empty"):
        _req(channel=sax, sax_tokens={SaxField.force: ""})
    with pytest.raises(ValidationError):
        _req(channel=sax, sax_tokens={SaxField.force: "ABC"})
    with pytest.raises(ValidationError):
        _req(channel=sax, sax_tokens={SaxField.force: "abcd"})
    with pytest.raises(ValidationError):
        _req(channel=sax, sax_tokens={"nope": "abc"})
    with pytest.raises(ValidationError):
        _req(channel=sax, vector=(1.0,), sax_tokens={SaxField.force: "abc"})


def test_k_and_extras() -> None:
    with pytest.raises(ValidationError):
        _req(k=0)
    with pytest.raises(ValidationError):
        _req(bogus=1)
    with pytest.raises(ValidationError):
        _req(channel="bm26")


def test_bm25f_and_event_phrase_need_their_plan_parts() -> None:
    with pytest.raises(ValidationError, match="lexical_query"):
        _req(plan=ParsedSearchPlan())
    with pytest.raises(ValidationError, match="lexical_query"):
        _req(plan=ParsedSearchPlan(lexical_query="   "))
    with pytest.raises(ValidationError, match="event_query"):
        _req(channel=RecallChannel.event_phrase, plan=ParsedSearchPlan(lexical_query="x"))
    # other channels do not need them
    _req(channel=RecallChannel.param_only, plan=ParsedSearchPlan())
    _req(
        channel=RecallChannel.sax_ngram,
        plan=ParsedSearchPlan(),
        sax_tokens={SaxField.force: "abc"},
    )
    _req(
        channel=RecallChannel.ann_text,
        plan=ParsedSearchPlan(),
        vector_key=QueryVectorKey.text_to_text_emb,
        vector=(1.0,),
    )


@pytest.mark.parametrize(
    "channel",
    [
        RecallChannel.bm25f,
        RecallChannel.event_phrase,
        RecallChannel.param_only,
        RecallChannel.ann_text,
    ],
)
def test_sax_tokens_only_for_sax_ngram(channel: RecallChannel) -> None:
    extra: dict[str, Any] = {}
    if channel is RecallChannel.ann_text:
        extra = {"vector_key": QueryVectorKey.text_to_text_emb, "vector": (1.0,)}
    with pytest.raises(ValidationError, match="only allowed for sax_ngram"):
        _req(channel=channel, sax_tokens={SaxField.force: "abc"}, **extra)


@pytest.mark.parametrize("vector", [(0.0,), (0.0, 0.0, -0.0)])
def test_zero_norm_ann_vector_rejected(vector: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError, match="zero-norm"):
        _req(
            channel=RecallChannel.ann_text,
            vector_key=QueryVectorKey.text_to_text_emb,
            vector=vector,
        )
    _req(
        channel=RecallChannel.ann_text,
        vector_key=QueryVectorKey.text_to_text_emb,
        vector=(0.0, 1e-9),
    )
