from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    EpisodeRecord,
    PhaseLabel,
    SegmentDocument,
    SegmentParams,
    SegmentType,
    SegmentVectors,
    SensorStats,
    StorageURIs,
)

from ._examples import episode_data, segment_data

pytestmark = pytest.mark.unit


def test_segment_roundtrip() -> None:
    doc = SegmentDocument.model_validate(segment_data())
    assert doc.segment_type is SegmentType.sliding_2s
    assert SegmentDocument.model_validate_json(doc.model_dump_json()) == doc


def test_event_phase_segment_with_all_vectors_roundtrip() -> None:
    data = segment_data()
    data["segment_type"] = "event_phase"
    data["phase_label"] = "GRASP_LIFT"
    data["caption_source"] = "vlm"
    data["vectors"] = {
        "text_emb": [0.1, 0.2],
        "video_emb_wrist": [0.3, 0.4, 0.5],
        "video_emb_third_person": [0.6, 0.7, 0.8],
        "motion_sensor_emb_canonical": [0.9],
        "motion_sensor_emb_robot": [1.0, 1.1],
    }
    data["uris"]["video_wrist_uri"] = "file:///data/lake/video/w.mp4"
    data["uris"]["video_third_person_uri"] = "s3://bucket/t.mp4"
    data["uris"]["video_depth_uri"] = "gs://bucket/d.zarr"
    doc = SegmentDocument.model_validate(data)
    assert doc.phase_label is PhaseLabel.GRASP_LIFT
    assert SegmentDocument.model_validate_json(doc.model_dump_json()) == doc


def test_submodels_roundtrip() -> None:
    d = segment_data()
    for model, payload in (
        (SegmentParams, d["params"]),
        (SensorStats, d["sensor_stats"]),
        (StorageURIs, d["uris"]),
        (SegmentVectors, d["vectors"]),
    ):
        obj = model.model_validate(payload)
        assert model.model_validate_json(obj.model_dump_json()) == obj


def test_sensor_stats_has_the_spec_names() -> None:
    assert set(SensorStats.model_fields) == {
        "peak_contact_force_n",
        "mean_contact_force_n",
        "max_joint_torque_ratio",
        "peak_slip_velocity_mps",
        "ee_path_length_m",
        "jerk_rms_mps3",
        "power_mean_w",
        "sensor_snr_db",
        "anomaly_score",
        "torque_sat_ratio",
        "segment_entropy",
    }


def test_params_from_episode() -> None:
    ep = EpisodeRecord.model_validate(episode_data())
    assert SegmentParams.from_episode(ep) == SegmentParams.model_validate(segment_data()["params"])


def test_params_carry_episode_outcomes() -> None:
    ep = EpisodeRecord.model_validate(
        episode_data() | {"task_success": True, "failure_mode": "none"}
    )
    p = SegmentParams.from_episode(ep)
    assert p.task_success is True and p.failure_mode.value == "none"
    assert p.physics_stability_score == ep.physics_stability_score


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("physics_stability_score", 1.5),
        ("physics_stability_score", float("nan")),
        ("task_success", True),  # failure_mode is 'slip' in the example
        ("failure_mode", "explosion"),
    ],
)
def test_params_outcome_rejections(key: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        SegmentParams.model_validate(segment_data()["params"] | {key: value})


@pytest.mark.parametrize("key", ["torque_sat_ratio", "segment_entropy"])
@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_sensor_stats_unit_interval_rejections(key: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        SensorStats.model_validate(segment_data()["sensor_stats"] | {key: bad})


@pytest.mark.parametrize(("start", "end"), [(3.0, 3.0), (3.0, 1.0)])
def test_end_must_exceed_start(start: float, end: float) -> None:
    with pytest.raises(ValidationError, match="end_sec"):
        SegmentDocument.model_validate(segment_data() | {"start_sec": start, "end_sec": end})


def test_empty_segment_id_rejected() -> None:
    with pytest.raises(ValidationError):
        SegmentDocument.model_validate(segment_data() | {"segment_id": ""})


def test_event_phase_requires_label() -> None:
    with pytest.raises(ValidationError, match="phase_label"):
        SegmentDocument.model_validate(segment_data() | {"segment_type": "event_phase"})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_vector_rejected(bad: float) -> None:
    data = segment_data()
    data["vectors"]["text_emb"] = [0.1, bad, 0.3]
    with pytest.raises(ValidationError):
        SegmentDocument.model_validate(data)


def test_non_finite_vector_in_json_rejected() -> None:
    raw = SegmentDocument.model_validate(segment_data()).model_dump_json()
    poisoned = raw.replace("[0.1,-0.2,0.3,0.4]", "[0.1,NaN,0.3,0.4]")
    assert poisoned != raw
    with pytest.raises(ValidationError):
        SegmentDocument.model_validate_json(poisoned)


def test_empty_vector_rejected() -> None:
    with pytest.raises(ValidationError):
        SegmentVectors(text_emb=[], motion_sensor_emb_canonical=[1.0])
    with pytest.raises(ValidationError):
        SegmentVectors(text_emb=[1.0], motion_sensor_emb_canonical=[])


def test_vector_dims_are_not_fixed() -> None:
    for n in (1, 256, 1024):
        v = SegmentVectors(text_emb=[0.0] * n, motion_sensor_emb_canonical=[0.0] * (n + 1))
        assert len(v.text_emb) == n and len(v.motion_sensor_emb_canonical) == n + 1


def test_text_and_canonical_motion_vectors_are_required() -> None:
    for missing in ("text_emb", "motion_sensor_emb_canonical"):
        vec = {k: v for k, v in segment_data()["vectors"].items() if k != missing}
        with pytest.raises(ValidationError):
            SegmentVectors.model_validate(vec)
        with pytest.raises(ValidationError):
            SegmentVectors.model_validate(vec | {missing: None})
    with pytest.raises(ValidationError):
        SegmentDocument.model_validate({k: v for k, v in segment_data().items() if k != "vectors"})


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("sensor_stats", "peak_contact_force_n"), float("nan")),
        (("sensor_stats", "peak_contact_force_n"), -1.0),
        (("uris", "zarr_uri"), "http://x/y"),
        (("uris", "video_wrist_uri"), "ftp://x/y"),
        (("params", "object_mass_kg"), 0.0),
        (("caption_source", ""), "gpt"),
    ],
)
def test_nested_rejections(path: tuple[str, str], value: Any) -> None:
    data = segment_data()
    if path[1] == "":
        data[path[0]] = value
    else:
        data[path[0]][path[1]] = value
    with pytest.raises(ValidationError):
        SegmentDocument.model_validate(data)


@pytest.mark.parametrize(
    "tokens",
    [
        "NOT_AN_EVENT",
        "CONTACT_START  FORCE_SPIKE_Z",  # double space
        " CONTACT_START",
        "CONTACT_START ",
        "contact_start",
        "CONTACT_START,FORCE_SPIKE_Z",
        "CONTACT_START\tFORCE_SPIKE_Z",
    ],
)
def test_bad_event_sequence_tokens_rejected(tokens: str) -> None:
    with pytest.raises(ValidationError, match="event_sequence_tokens"):
        SegmentDocument.model_validate(segment_data() | {"event_sequence_tokens": tokens})


@pytest.mark.parametrize("tokens", ["", "OBJECT_DROP", "CONTACT_START FORCE_SPIKE_Z GRASP_LOSS"])
def test_good_event_sequence_tokens_accepted(tokens: str) -> None:
    doc = SegmentDocument.model_validate(segment_data() | {"event_sequence_tokens": tokens})
    assert doc.event_sequence_tokens == tokens


@pytest.mark.parametrize("field", ["force", "slip", "torque", "ee_vel"])
@pytest.mark.parametrize(
    "bad",
    ["abcd", "ab", "abc  bcd", "ABC", "abi", "FLAT_0 abc", "FLAT_1", "abc,bcd", " abc", "abc "],
)
def test_bad_sax_tokens_rejected(field: str, bad: str) -> None:
    with pytest.raises(ValidationError):
        SegmentDocument.model_validate(segment_data() | {f"sax_tokens_{field}": bad})


@pytest.mark.parametrize("good", ["", "FLAT_0", "abc", "abc bcd cde", "hgf fed"])
def test_good_sax_tokens_accepted(good: str) -> None:
    doc = SegmentDocument.model_validate(segment_data() | {"sax_tokens_slip": good})
    assert doc.sax_tokens_slip == good


def test_four_sax_fields_are_required() -> None:
    for field in ("force", "slip", "torque", "ee_vel"):
        data = segment_data()
        del data[f"sax_tokens_{field}"]
        with pytest.raises(ValidationError):
            SegmentDocument.model_validate(data)


@pytest.mark.parametrize("field", ["auto_caption_en", "auto_caption_ja"])
def test_empty_caption_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        SegmentDocument.model_validate(segment_data() | {field: ""})


def test_segment_is_frozen_but_not_hashable() -> None:
    doc = SegmentDocument.model_validate(segment_data())
    with pytest.raises(ValidationError):
        doc.segment_id = "x"  # pyright: ignore[reportAttributeAccessIssue]  # frozen-model test
    with pytest.raises(TypeError):
        hash(doc)


def test_video_vectors_require_matching_uris() -> None:
    data = segment_data()
    data["vectors"]["video_emb_wrist"] = [0.1]
    with pytest.raises(ValidationError, match="video_wrist_uri"):
        SegmentDocument.model_validate(data)
    data["uris"]["video_wrist_uri"] = "file:///data/w.mp4"
    SegmentDocument.model_validate(data)
    data["vectors"]["video_emb_third_person"] = [0.1]
    with pytest.raises(ValidationError, match="video_third_person_uri"):
        SegmentDocument.model_validate(data)
    data["uris"]["video_third_person_uri"] = "file:///data/t.mp4"
    SegmentDocument.model_validate(data)
    # a uri without a vector is allowed (e.g. video exists but is not embedded yet)
    only_uri = segment_data()
    only_uri["uris"]["video_depth_uri"] = "file:///data/d.zarr"
    SegmentDocument.model_validate(only_uri)


@pytest.mark.parametrize("field", ["auto_caption_en", "auto_caption_ja"])
@pytest.mark.parametrize("blank", ["   ", "\t\n", "\u3000"])
def test_whitespace_only_caption_rejected_and_captions_stripped(field: str, blank: str) -> None:
    with pytest.raises(ValidationError):
        SegmentDocument.model_validate(segment_data() | {field: blank})
    doc = SegmentDocument.model_validate(segment_data() | {field: "  hello  "})
    assert getattr(doc, field) == "hello"
