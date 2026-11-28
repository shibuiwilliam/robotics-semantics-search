from __future__ import annotations

import copy
import hashlib
import json
import pickle
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from robosearch.schemas import (
    FEATURE_SPEC,
    FILTERABLE_FIELDS,
    ITEM_STATIC_FEATURE_SOURCES,
    PARAM_TARGET_FEATURES,
    PRESENCE_FLAG_OF,
    CandidateInputs,
    FeatureDef,
    FeatureLog,
    FilterKind,
    FrozenFeatures,
    LTRFeatureVector,
    Modality,
    ParsedSearchPlan,
    QueryLogRecord,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    SegmentDocument,
    SegmentParams,
    SensorStats,
    TsMatch,
    VectorQuery,
    feature_names,
    feature_spec_hash,
    query_hash_of,
)

pytestmark = pytest.mark.unit

# CLAUDE.md section 4.6 "Features", verbatim (cross-modality gap named per PLAN P0-02).
REQUIRED_FEATURES = {
    # lexical / symbolic
    "bm25_caption",
    "bm25_entities",
    "bm25_sax_force",
    "event_jaccard",
    "event_levenshtein_norm",
    "event_order_match",
    # dense
    "cos_text_caption",
    "cos_text_video_wrist",
    "cos_text_video_third",
    "cos_video_video_wrist",
    "cos_motion_canonical",
    "cos_motion_robot",
    # exact TS
    "subseq_dtw_canonical",
    "subseq_dtw_force",
    "xcorr_peak_force",
    "duration_ratio",
    # parameter proximity
    "delta_mass_abs",
    "delta_friction_abs",
    "robot_model_exact",
    "ctrl_mode_exact",
    "task_type_exact",
    # item quality
    "task_success_flag",
    "physics_stability_score",
    "sensor_snr_db",
    "anomaly_score",
    "torque_sat_ratio",
    "segment_entropy",
    # cross-modality
    "cross_modal_gap_text_video_vs_motion",
    "rrf_rank_score",
    "channel_hit_count",
}
PRESENCE_FLAGS = {
    "has_video_emb",
    "has_robot_emb",
    "has_dtw",
    "has_query_text",
    "has_param_targets",
    "has_example_video",
}


def _is_binary(name: str) -> bool:
    return name.startswith("has_") or name.endswith(("_exact", "_flag"))


def _features(value: float = 0.5, flags: float = 1.0) -> dict[str, float]:
    """A valid vector: continuous features = ``value``, binary ones/presence flags = ``flags``."""
    return {n: (flags if _is_binary(n) else value) for n in feature_names()}


def test_feature_spec_is_exactly_required_plus_flags() -> None:
    names = [f.name for f in FEATURE_SPEC]
    assert len(names) == len(set(names))
    assert set(names) == REQUIRED_FEATURES | PRESENCE_FLAGS
    assert len(names) == len(REQUIRED_FEATURES) + 6 == 36
    assert tuple(names) == feature_names()


def test_presence_flags_last_in_order_and_modalities_consistent() -> None:
    assert feature_names()[-6:] == (
        "has_video_emb",
        "has_robot_emb",
        "has_dtw",
        "has_query_text",
        "has_param_targets",
        "has_example_video",
    )
    by_name = {f.name: f for f in FEATURE_SPEC}
    m = Modality
    assert by_name["cos_motion_robot"].requires_modality == (m.robot_emb,)
    assert by_name["subseq_dtw_canonical"].requires_modality == (m.dtw,)
    assert by_name["cos_text_video_wrist"].requires_modality == (m.video_emb, m.query_text)
    assert by_name["cos_video_video_wrist"].requires_modality == (m.video_emb, m.example_video)
    assert by_name["cross_modal_gap_text_video_vs_motion"].requires_modality == (
        m.video_emb,
        m.query_text,
    )
    assert by_name["bm25_caption"].requires_modality == (m.query_text,)
    assert by_name["delta_mass_abs"].requires_modality == (m.param_targets,)
    assert by_name["event_jaccard"].requires_modality == ()
    for flag in PRESENCE_FLAGS:
        assert by_name[flag].group.value == "presence"
    assert set(PRESENCE_FLAG_OF) == set(Modality)
    assert set(PRESENCE_FLAG_OF.values()) == PRESENCE_FLAGS
    assert (
        "0.0 when has_video_emb is 0" in by_name["cross_modal_gap_text_video_vs_motion"].description
    )
    assert "DISTINCT" in by_name["channel_hit_count"].description
    assert "ts_query_waveform" in by_name["duration_ratio"].description


def test_param_target_vocabulary_matches_filterable_fields() -> None:
    assert PARAM_TARGET_FEATURES == {
        "object_mass_kg": "params.object_mass_kg",
        "surface_friction": "params.surface_friction",
        "robot_model": "params.robot_model",
        "ctrl_mode": "params.ctrl_mode",
        "task_type": "params.task_type",
    }
    kinds = {
        "params.object_mass_kg": FilterKind.numeric,
        "params.surface_friction": FilterKind.numeric,
        "params.robot_model": FilterKind.string,
        "params.ctrl_mode": FilterKind.enum,
        "params.task_type": FilterKind.string,
    }
    for path in PARAM_TARGET_FEATURES.values():
        assert FILTERABLE_FIELDS[path] is kinds[path]


def test_feature_spec_hash_is_stable_and_covers_the_whole_contract() -> None:
    def digest(lines: list[str]) -> str:
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()

    def line(f: FeatureDef) -> str:
        return f"{f.name}|{f.group.value}|{','.join(m.value for m in f.requires_modality)}"

    def all_lines() -> list[str]:
        return [
            *(line(f) for f in FEATURE_SPEC),
            *(f"flag|{m.value}|{flag}" for m, flag in PRESENCE_FLAG_OF.items()),
            *(f"static|{n}|{s}" for n, s in ITEM_STATIC_FEATURE_SOURCES.items()),
        ]

    assert feature_spec_hash() == digest(all_lines()) == feature_spec_hash()
    assert len(feature_spec_hash()) == 64
    assert feature_spec_hash() != digest(list(feature_names()))  # names alone are not enough
    assert feature_spec_hash() != digest([line(f) for f in FEATURE_SPEC])  # flags/static count
    lines = all_lines()
    assert feature_spec_hash() != digest(list(reversed(lines)))
    changed = list(lines)
    changed[0] = changed[0].replace("lexical_symbolic", "dense")
    assert feature_spec_hash() != digest(changed)
    changed = list(lines)
    changed[1] += ",video_emb"
    assert feature_spec_hash() != digest(changed)
    changed = list(lines)
    changed[-1] += "x"  # an ITEM_STATIC_FEATURE_SOURCES entry
    assert feature_spec_hash() != digest(changed)
    changed = list(lines)
    changed[len(FEATURE_SPEC)] += "x"  # a PRESENCE_FLAG_OF entry
    assert feature_spec_hash() != digest(changed)
    assert len(FEATURE_SPEC) == 36
    # Pin: changing FEATURE_SPEC must be a deliberate act (CLAUDE.md 9.2 Feature rule).
    assert feature_spec_hash() == "b06579ef56e5b4354b4edf964ab18942415f9e82872f3e035720de42a0be81aa"


def test_feature_def_roundtrip() -> None:
    fd = FEATURE_SPEC[7]
    assert FeatureDef.model_validate_json(fd.model_dump_json()) == fd
    assert fd.requires_modality == (Modality.video_emb, Modality.query_text)


def test_item_static_features_have_reachable_source_fields() -> None:
    expected = {
        "task_success_flag",
        "physics_stability_score",
        "sensor_snr_db",
        "anomaly_score",
        "torque_sat_ratio",
        "segment_entropy",
    }
    assert set(ITEM_STATIC_FEATURE_SOURCES) == expected
    assert expected <= set(feature_names())
    assert ITEM_STATIC_FEATURE_SOURCES["task_success_flag"] == "params.task_success"
    for dotted in ITEM_STATIC_FEATURE_SOURCES.values():
        group, leaf = dotted.split(".")
        assert group in SegmentDocument.model_fields, dotted
        sub_model: type[BaseModel] = {"params": SegmentParams, "sensor_stats": SensorStats}[group]
        assert sub_model is SegmentDocument.model_fields[group].annotation, dotted
        assert leaf in sub_model.model_fields, dotted


# ----------------------------------------------------------------------------- FrozenFeatures
def test_frozen_features_is_read_only_and_copies() -> None:
    ff = FrozenFeatures({"a": 1.0, "b": 2.0})
    assert dict(ff) == {"a": 1.0, "b": 2.0} and len(ff) == 2 and ff["a"] == 1.0
    with pytest.raises(TypeError):
        ff["a"] = 3.0  # pyright: ignore[reportIndexIssue]  # read-only
    with pytest.raises(AttributeError):
        ff._data = {}  # pyright: ignore[reportPrivateUsage]  # immutability test
    with pytest.raises(AttributeError):
        del ff._data  # pyright: ignore[reportPrivateUsage]  # immutability test
    for clone in (pickle.loads(pickle.dumps(ff)), copy.copy(ff), copy.deepcopy(ff)):
        assert clone == ff and isinstance(clone, FrozenFeatures)
    assert ff == {"a": 1.0, "b": 2.0}
    assert "FrozenFeatures" in repr(ff)


def test_feature_vector_roundtrip_and_immutability() -> None:
    fv = LTRFeatureVector.model_validate(
        {
            "profile": RankingProfile.sim_config_match,
            "query_id": "q-1",
            "candidate_id": "seg-1",
            "features": _features(0.5),
        }
    )
    assert isinstance(fv.features, FrozenFeatures)
    assert LTRFeatureVector.model_validate_json(fv.model_dump_json()) == fv
    assert isinstance(json.loads(fv.model_dump_json())["features"], dict)
    assert isinstance(fv.model_dump()["features"], dict)
    with pytest.raises(TypeError):
        fv.features["bm25_caption"] = 9.0  # pyright: ignore[reportIndexIssue]  # read-only
    source = _features()
    fv2 = LTRFeatureVector(
        profile=RankingProfile.scene_discovery, query_id="q", candidate_id="c", features=source
    )
    source["bm25_caption"] = 123.0  # caller mutating its dict must not leak in
    assert fv2.features["bm25_caption"] == 0.5


def test_feature_vector_survives_pickle_and_deepcopy() -> None:
    fv = _fv(_features())
    for clone in (
        pickle.loads(pickle.dumps(fv)),
        copy.copy(fv),
        copy.deepcopy(fv),
        fv.model_copy(deep=True),
    ):
        assert clone == fv
        assert isinstance(clone.features, FrozenFeatures)


def _fv(features: dict[str, float]) -> LTRFeatureVector:
    return LTRFeatureVector.model_validate(
        {"profile": "scene_discovery", "query_id": "q", "candidate_id": "c", "features": features}
    )


def test_feature_vector_key_and_finiteness_rejections() -> None:
    with pytest.raises(ValidationError, match="unknown feature keys"):
        _fv(_features() | {"not_a_feature": 1.0})
    missing = _features()
    del missing["has_dtw"]
    with pytest.raises(ValidationError, match="missing feature keys"):
        _fv(missing)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError, match="non-finite"):
            _fv(_features() | {"bm25_caption": bad})
    with pytest.raises(ValidationError):
        LTRFeatureVector.model_validate(
            {"profile": "other", "query_id": "q", "candidate_id": "c", "features": _features()}
        )


@pytest.mark.parametrize("bad", ["1.0", True, False, None, [1.0]])
def test_feature_values_must_be_strict_floats(bad: Any) -> None:
    with pytest.raises(ValidationError):
        _fv(_features() | {"bm25_caption": bad})
    with pytest.raises(ValidationError):
        _fv(_features() | {"has_dtw": bad})


def test_integer_feature_values_are_accepted() -> None:
    fv = _fv(_features() | {"channel_hit_count": 3, "has_dtw": 1})
    assert fv.features["channel_hit_count"] == 3.0


@pytest.mark.parametrize(
    "name",
    [
        *sorted(PRESENCE_FLAGS),
        "robot_model_exact",
        "ctrl_mode_exact",
        "task_type_exact",
        "task_success_flag",
    ],
)
@pytest.mark.parametrize("bad", [0.5, -1.0, 2.0, 1.0000001])
def test_binary_features_must_be_zero_or_one(name: str, bad: float) -> None:
    with pytest.raises(ValidationError, match="binary"):
        _fv(_features() | {name: bad})
    _fv(_features() | {name: 1.0})
    if not name.startswith("has_"):
        _fv(_features() | {name: 0.0})


@pytest.mark.parametrize("modality", list(Modality))
def test_presence_flag_zero_requires_zero_dependents(modality: Modality) -> None:
    flag = PRESENCE_FLAG_OF[modality]
    dependents = [f.name for f in FEATURE_SPEC if modality in f.requires_modality]
    assert dependents
    # flag off + dependents at 0.0 is fine (other flags stay on; their dependents untouched)
    ok = _features() | {flag: 0.0} | {n: 0.0 for n in dependents}
    _fv(ok)
    # flag off but one dependent non-zero is rejected, for each dependent
    for name in dependents:
        with pytest.raises(ValidationError, match=flag):
            _fv(ok | {name: 1.0 if _is_binary(name) else 0.25})
    # flag on: dependents may be zero (e.g. single-camera segment) or non-zero
    _fv(_features() | {n: 0.0 for n in dependents})


def test_dependents_per_query_side_flag() -> None:
    def dependents(m: Modality) -> set[str]:
        return {f.name for f in FEATURE_SPEC if m in f.requires_modality}

    assert dependents(Modality.query_text) == {
        "bm25_caption",
        "bm25_entities",
        "cos_text_caption",
        "cos_text_video_wrist",
        "cos_text_video_third",
        "cross_modal_gap_text_video_vs_motion",
    }
    assert dependents(Modality.param_targets) == {
        "delta_mass_abs",
        "delta_friction_abs",
        "robot_model_exact",
        "ctrl_mode_exact",
        "task_type_exact",
    }
    assert dependents(Modality.example_video) == {"cos_video_video_wrist"}


def test_single_camera_segment_is_valid() -> None:
    _fv(_features() | {"cos_text_video_third": 0.0, "has_video_emb": 1.0})


# ----------------------------------------------------------------------------- FeatureLog
def _candidate_inputs(**patch: Any) -> CandidateInputs:
    base: dict[str, Any] = {
        "segment_id": "seg-9",
        "channel_scores": {"bm25f": 2.5, "ann_text:text_to_text_emb": 0.8},
        "channel_ranks": {"bm25f": 1, "ann_text:text_to_text_emb": 4},
        "channel_components": {"bm25f": {"task": 1.0, "caption": 0.5}},
        "rrf_score": 0.031,
        "ts_match": TsMatch(
            distance=0.2,
            match_start_sec=1.0,
            match_end_sec=2.0,
            channel_distances={"total_normal_force_n": 0.1},
            xcorr_peak={"total_normal_force_n": 0.9},
        ),
    }
    return CandidateInputs.model_validate(base | patch)


def _log_features(**patch: float) -> dict[str, float]:
    return _features() | {"channel_hit_count": 2.0, "rrf_rank_score": 0.031, "has_dtw": 1.0} | patch


def _log(**patch: Any) -> FeatureLog:
    base: dict[str, Any] = {
        "query_id": "q-1",
        "ranking_profile": RankingProfile.training_data_mining,
        "candidate_id": "seg-9",
        "features": _log_features(),
        "rank_pre_postprocess": 3,
        "rank_displayed": 2,
        "candidate": _candidate_inputs(),
        "model_version": "lgbm-training_data_mining-v3",
        "timestamp": datetime(2026, 11, 27, 12, 0, tzinfo=UTC),
    }
    return FeatureLog.model_validate(base | patch)


def test_feature_log_roundtrip_and_carries_components() -> None:
    log = _log()
    assert FeatureLog.model_validate_json(log.model_dump_json()) == log
    assert log.candidate.channel_components == {"bm25f": {"task": 1.0, "caption": 0.5}}
    removed = _log(rank_displayed=None, model_version=None)
    assert removed.rank_displayed is None
    assert FeatureLog.model_validate_json(removed.model_dump_json()) == removed
    with pytest.raises(TypeError):
        log.features["bm25_caption"] = 1.0  # pyright: ignore[reportIndexIssue]  # read-only
    for clone in (pickle.loads(pickle.dumps(log)), copy.deepcopy(log), log.model_copy(deep=True)):
        assert clone == log


def test_feature_log_without_dtw_and_distinct_channel_count() -> None:
    no_dtw = _candidate_inputs(ts_match=None)
    _log(
        candidate=no_dtw,
        features=_log_features(
            has_dtw=0.0,
            **{
                n: 0.0
                for n in (
                    "subseq_dtw_canonical",
                    "subseq_dtw_force",
                    "xcorr_peak_force",
                    "duration_ratio",
                )
            },
        ),
    )
    # two legs of the SAME channel count once
    two_legs = _candidate_inputs(
        channel_scores={"ann_text:text_to_text_emb": 0.8, "ann_text:example_text_to_text_emb": 0.7},
        channel_ranks={"ann_text:text_to_text_emb": 1, "ann_text:example_text_to_text_emb": 2},
        channel_components={},
    )
    assert two_legs.channel_hit_count == 1
    _log(candidate=two_legs, features=_log_features(channel_hit_count=1.0))
    with pytest.raises(ValidationError, match="channel_hit_count"):
        _log(candidate=two_legs, features=_log_features(channel_hit_count=2.0))


@pytest.mark.parametrize(
    "patch",
    [
        {"rank_pre_postprocess": 0},
        {"rank_pre_postprocess": 2**31},
        {"rank_displayed": 0},
        {"rank_displayed": 2**31},
        {"timestamp": datetime(2026, 11, 27, 12, 0)},
        {"features": {"bm25_caption": 1.0}},
        {"features": _log_features(has_dtw=0.5)},
        {"candidate_id": "other-seg"},
        {"ranking_profile": "nope"},
        {"rank": 3},  # removed legacy field
        # cross-checks against the candidate
        {"features": _log_features(has_dtw=0.0)},  # ts_match present but flag 0
        {"features": _log_features(channel_hit_count=1.0)},
        {"features": _log_features(channel_hit_count=3.0)},
        {"features": _log_features(rrf_rank_score=0.5)},
        {"candidate": _candidate_inputs(ts_match=None)},  # flag 1 but no ts_match
    ],
)
def test_feature_log_rejections(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _log(**patch)


# ----------------------------------------------------------------------------- QueryLogRecord
def _query_log(**patch: Any) -> QueryLogRecord:
    base: dict[str, Any] = {
        "query_id": "q-1",
        "timestamp": datetime(2026, 11, 27, 12, 0, tzinfo=UTC),
        "ranking_profile": RankingProfile.sim_config_match,
        "plan": ParsedSearchPlan(
            hard_filters=(RangeFilter(field="params.task_success", eq=True),),
            vector_queries=(
                VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text="franka slip"),
            ),
            ranking_profile=RankingProfile.sim_config_match,
        ),
        "vector_keys": (QueryVectorKey.text_to_text_emb, QueryVectorKey.motion_to_canonical),
        "query_vectors_ref": "file:///data/logs/query_vectors/q-1.npz",
        "param_targets": {"object_mass_kg": 0.35, "robot_model": "ur5e", "ctrl_mode": "torque"},
        "example_segment_id": "seg-3",
        "query_text": "Franka  slip",
        "query_hash": query_hash_of("franka slip"),
        "manifest_feature_spec_hash": feature_spec_hash(),
        "model_version": "lgbm-v1",
    }
    return QueryLogRecord.model_validate(base | patch)


def test_query_log_roundtrip() -> None:
    rec = _query_log()
    assert QueryLogRecord.model_validate_json(rec.model_dump_json()) == rec
    minimal = _query_log(
        vector_keys=(),
        query_vectors_ref=None,
        example_segment_id=None,
        model_version=None,
        param_targets={},
        query_text=None,
        query_hash=None,
    )
    assert QueryLogRecord.model_validate_json(minimal.model_dump_json()) == minimal


def test_query_hash_normalisation() -> None:
    assert query_hash_of("Franka  SLIP ") == query_hash_of("franka slip")
    assert query_hash_of("\uff26\uff32\uff21\uff2e\uff2b\uff21 slip") == query_hash_of(
        "franka slip"
    )  # NFKC
    assert query_hash_of("franka slip") != query_hash_of("franka drop")
    assert len(query_hash_of("x")) == 64
    _query_log(query_text=None)  # hash alone is allowed
    _query_log(query_hash=None)  # text alone is allowed


@pytest.mark.parametrize(
    "patch",
    [
        {"timestamp": datetime(2026, 11, 27)},
        {"query_vectors_ref": "/plain/path"},
        {"manifest_feature_spec_hash": "short"},
        {"vector_keys": ("not_a_key",)},
        {"ranking_profile": "nope"},
        {"plan": {"hard_filters": [{"field": "nope", "eq": 1}]}},
        # replay holes
        {"query_vectors_ref": None},  # vector_keys non-empty
        {"ranking_profile": RankingProfile.scene_discovery},  # != plan.ranking_profile
        {"vector_keys": (QueryVectorKey.motion_to_canonical,) * 2},
        {"query_hash": "0" * 64},  # does not match query_text
        {"query_text": ""},
        # param_targets vocabulary and typing
        {"param_targets": {"x": 1.0}},
        {"param_targets": {"mass": 1.0}},
        {"param_targets": {"object_mass_kg": float("nan")}},
        {"param_targets": {"object_mass_kg": float("inf")}},
        {"param_targets": {"object_mass_kg": "heavy"}},
        {"param_targets": {"object_mass_kg": True}},
        {"param_targets": {"robot_model": 3.0}},
        {"param_targets": {"ctrl_mode": "warp"}},
        {"param_targets": {"ctrl_mode": 1.0}},
        {"param_targets": {"task_type": [1.0]}},
    ],
)
def test_query_log_rejections(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _query_log(**patch)


def test_query_log_accepts_all_param_target_kinds() -> None:
    rec = _query_log(
        param_targets={
            "object_mass_kg": 1,
            "surface_friction": 0.5,
            "robot_model": "franka_emika_panda",
            "ctrl_mode": "impedance",
            "task_type": "pick_and_place",
        }
    )
    assert QueryLogRecord.model_validate_json(rec.model_dump_json()) == rec


def test_profiles() -> None:
    assert {p.value for p in RankingProfile} == {
        "scene_discovery",
        "sensor_anomaly_debug",
        "training_data_mining",
        "sim_config_match",
    }
