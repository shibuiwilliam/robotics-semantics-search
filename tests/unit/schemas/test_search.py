from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    ALL_FILTERABLE_FIELDS,
    C_CANON,
    ENTITY_NAME_PATTERN,
    FILTER_ENUM_VALUES,
    FILTERABLE_FIELDS,
    LIST_FILTERABLE_FIELDS,
    USECASE_NAME_PATTERN,
    EventQuery,
    FilterKind,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    SearchHit,
    SearchRequest,
    SearchResult,
    SegmentDocument,
    SoftBoost,
    TimeInterval,
    VectorQuery,
)

from ._examples import EPISODE_ID

pytestmark = pytest.mark.unit

PLAN_FIELDS = {
    "hard_filters",
    "soft_boosts",
    "lexical_query",
    "event_query",
    "vector_queries",
    "ts_query_waveform",
    "ranking_profile",
}


def _wave(rows: int = 3, width: int = C_CANON) -> list[list[float]]:
    return [[0.1 * (r + c) for c in range(width)] for r in range(rows)]


def _plan() -> ParsedSearchPlan:
    return ParsedSearchPlan(
        hard_filters=(
            RangeFilter(field="params.object_mass_kg", gte=0.2, lte=0.5),
            RangeFilter(field="params.robot_model", eq="franka_emika_panda"),
        ),
        soft_boosts=(
            SoftBoost(
                filter=RangeFilter.model_validate({"field": "params.ctrl_mode", "in": ["torque"]})
            ),
        ),
        lexical_query="slip after force spike",
        event_query=EventQuery(
            tokens=(PhysicsEventType.FORCE_SPIKE_Z, PhysicsEventType.TANGENTIAL_SLIP), max_gap=2
        ),
        vector_queries=(
            VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text="slip after force spike"),
            VectorQuery(key=QueryVectorKey.motion_to_canonical, vector=[0.1, 0.2, 0.3]),
        ),
        ts_query_waveform=_wave(),
        ranking_profile=RankingProfile.sensor_anomaly_debug,
    )


def test_plan_has_exactly_the_spec_fields() -> None:
    assert set(ParsedSearchPlan.model_fields) == PLAN_FIELDS


def test_plan_roundtrip_and_default() -> None:
    plan = _plan()
    assert ParsedSearchPlan.model_validate_json(plan.model_dump_json()) == plan
    empty = ParsedSearchPlan()
    assert empty.ranking_profile is RankingProfile.scene_discovery
    assert ParsedSearchPlan.model_validate_json(empty.model_dump_json()) == empty


# ----------------------------------------------------------------------------- filterable fields
def test_filterable_fields_derived_from_segment_document() -> None:
    f = FILTERABLE_FIELDS
    assert f["params.object_mass_kg"] is FilterKind.numeric
    assert f["params.task_success"] is FilterKind.boolean
    assert f["params.failure_mode"] is FilterKind.enum
    assert f["params.ctrl_mode"] is FilterKind.enum
    assert f["params.robot_model"] is FilterKind.string
    assert f["segment_type"] is FilterKind.enum
    assert f["phase_label"] is FilterKind.enum
    assert f["caption_source"] is FilterKind.enum
    assert f["episode_id"] is FilterKind.string
    assert f["start_sec"] is FilterKind.numeric
    assert f["sensor_stats.peak_contact_force_n"] is FilterKind.numeric
    for excluded in ("vectors", "uris", "mjcf_entities", "auto_caption_en", "auto_caption_ja"):
        assert excluded not in f
    assert not any(k.startswith(("vectors.", "uris.")) for k in f)
    assert not any("sax_tokens" in k or k == "event_sequence_tokens" for k in f)
    # every params.* and sensor_stats.* field is present
    sub = SegmentDocument.model_fields
    assert sub["params"].annotation is not None
    for group in ("params", "sensor_stats"):
        annotation: Any = sub[group].annotation
        for name in annotation.model_fields:
            assert f"{group}.{name}" in f


EXPECTED_FILTERABLE = [
    "caption_source",
    "end_sec",
    "episode_id",
    "params.ctrl_mode",
    "params.disturbance_force_n",
    "params.failure_mode",
    "params.gravity_mps2",
    "params.lighting_preset",
    "params.object_mass_kg",
    "params.physics_stability_score",
    "params.robot_model",
    "params.surface_friction",
    "params.task_success",
    "params.task_type",
    "phase_label",
    "segment_id",
    "segment_type",
    "sensor_stats.anomaly_score",
    "sensor_stats.ee_path_length_m",
    "sensor_stats.jerk_rms_mps3",
    "sensor_stats.max_joint_torque_ratio",
    "sensor_stats.mean_contact_force_n",
    "sensor_stats.peak_contact_force_n",
    "sensor_stats.peak_slip_velocity_mps",
    "sensor_stats.power_mean_w",
    "sensor_stats.segment_entropy",
    "sensor_stats.sensor_snr_db",
    "sensor_stats.torque_sat_ratio",
    "start_sec",
]


def test_filterable_fields_exact_set_is_pinned() -> None:
    # Adding a filterable field is a deliberate act (index backends must support it).
    assert sorted(FILTERABLE_FIELDS) == EXPECTED_FILTERABLE


def test_filter_kind_names_and_enum_values() -> None:
    assert [k.value for k in FilterKind] == ["numeric", "boolean", "enum", "string", "string_list"]
    assert FILTER_ENUM_VALUES["params.ctrl_mode"] == {"position", "velocity", "torque", "impedance"}
    assert set(FILTER_ENUM_VALUES) == {
        p for p, k in FILTERABLE_FIELDS.items() if k is FilterKind.enum
    }


def test_filterable_fields_is_read_only() -> None:
    with pytest.raises(TypeError):
        FILTERABLE_FIELDS["x"] = FilterKind.string  # pyright: ignore[reportIndexIssue]  # read-only


def test_range_filter_in_alias_and_default_alias_serialization() -> None:
    f = RangeFilter.model_validate({"field": "params.task_type", "in": ["a", "b"]})
    assert f.in_ == ("a", "b")
    assert '"in":["a","b"]' in f.model_dump_json()  # serialize_by_alias
    assert "in_" not in f.model_dump_json()
    assert f.model_dump()["in"] == ("a", "b")
    assert RangeFilter.model_validate_json(f.model_dump_json()) == f
    assert RangeFilter.model_validate({"field": "params.task_type", "in_": ["a"]}).in_ == ("a",)


def test_range_filter_field_json_schema_lists_filterable_fields() -> None:
    schema = RangeFilter.model_json_schema()
    assert schema["properties"]["field"]["enum"] == sorted(ALL_FILTERABLE_FIELDS)
    assert "mjcf_entities" in schema["properties"]["field"]["enum"]


def test_valid_filters_of_every_kind_roundtrip() -> None:
    good = [
        {"field": "params.object_mass_kg", "gte": 0.1},
        {"field": "params.object_mass_kg", "eq": 1},
        {"field": "params.object_mass_kg", "in": [0.5, 1, 2.5]},
        {"field": "params.task_success", "eq": True},
        {"field": "params.failure_mode", "in": ["slip", "drop"]},
        {"field": "phase_label", "eq": "GRASP_LIFT"},
        {"field": "params.robot_model", "eq": "ur5e"},
    ]
    for payload in good:
        f = RangeFilter.model_validate(payload)
        assert RangeFilter.model_validate_json(f.model_dump_json()) == f


@pytest.mark.parametrize(
    "payload",
    [
        {"field": "params.object_mass_kg"},
        {"field": "params.object_mass_kg", "gte": 2.0, "lte": 1.0},
        {"field": "params.object_mass_kg", "gte": 1.0, "eq": 1.0},
        {"field": "params.task_type", "in": []},
        {"field": "", "eq": 1},
        {"field": "params.object_mass_kg", "gte": float("nan")},
        {"field": "params.object_mass_kg", "eq": float("inf")},
        {"field": "params.object_mass_kg", "in": [1.0, float("nan")]},
        # wrong-typed values
        {"field": "params.object_mass_kg", "eq": "heavy"},
        {"field": "params.object_mass_kg", "eq": True},
        {"field": "params.task_success", "eq": 1},
        {"field": "params.task_success", "in": [True, "yes"]},
        {"field": "params.robot_model", "eq": 3},
        {"field": "params.failure_mode", "eq": "explosion"},
        {"field": "params.failure_mode", "in": ["slip", "explosion"]},
        {"field": "params.ctrl_mode", "eq": 1},
        # ranges on non-numeric fields
        {"field": "params.robot_model", "gte": 1.0},
        {"field": "params.task_success", "lte": 1.0},
        {"field": "phase_label", "gte": 0.0},
    ],
)
def test_range_filter_rejections(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RangeFilter.model_validate(payload)


def test_unknown_filter_field_lists_close_matches() -> None:
    with pytest.raises(ValidationError, match=r"params\.object_mass_kg"):
        RangeFilter(field="params.object_mass", gte=1.0)
    for bad in ("object_mass_kg", "vectors.text_emb", "uris.zarr_uri", "auto_caption_en", "nope"):
        with pytest.raises(ValidationError, match="unknown filter field"):
            RangeFilter(field=bad, eq=1)


def test_soft_boost_validates_filter() -> None:
    with pytest.raises(ValidationError):
        SoftBoost.model_validate({"filter": {"field": "nope", "eq": 1}})
    sb = SoftBoost(filter=RangeFilter(field="params.task_success", eq=True), weight=2.0)
    assert SoftBoost.model_validate_json(sb.model_dump_json()) == sb


# --------------------------------------------------------------------------- list fields (ADR-0021)
def test_list_filterable_fields_are_separate_from_scalar_fields() -> None:
    assert dict(LIST_FILTERABLE_FIELDS) == {"mjcf_entities": FilterKind.string_list}
    assert "mjcf_entities" not in FILTERABLE_FIELDS  # mirrored column layouts unchanged (F4)
    assert len(FILTERABLE_FIELDS) == 29
    assert list(ALL_FILTERABLE_FIELDS) == [*FILTERABLE_FIELDS, *LIST_FILTERABLE_FIELDS]
    assert all(ALL_FILTERABLE_FIELDS[k] is v for k, v in FILTERABLE_FIELDS.items())
    assert set(FILTER_ENUM_VALUES) <= set(FILTERABLE_FIELDS)
    assert ENTITY_NAME_PATTERN == r"^[A-Za-z0-9_]{1,64}$"
    for mapping in (LIST_FILTERABLE_FIELDS, ALL_FILTERABLE_FIELDS):
        with pytest.raises(TypeError):
            mapping["x"] = FilterKind.string  # pyright: ignore[reportIndexIssue]  # read-only


@pytest.mark.parametrize(
    "payload",
    [
        {"field": "mjcf_entities", "eq": "object_box"},
        {"field": "mjcf_entities", "eq": "Object_Box_2"},
        {"field": "mjcf_entities", "in": ["obstacle_1", "obstacle_2"]},
        {"field": "mjcf_entities", "in": ["shelf_board"]},
        {"field": "mjcf_entities", "eq": "a" * 64},
    ],
)
def test_list_filter_accepts_eq_and_in_with_entity_names(payload: dict[str, object]) -> None:
    f = RangeFilter.model_validate(payload)
    assert RangeFilter.model_validate_json(f.model_dump_json()) == f
    assert ParsedSearchPlan(hard_filters=(f,)).hard_filters == (f,)


@pytest.mark.parametrize(
    "payload",
    [
        {"field": "mjcf_entities", "gte": 1.0},
        {"field": "mjcf_entities", "lte": 1.0},
        {"field": "mjcf_entities", "gte": 0.0, "lte": 1.0},
        {"field": "mjcf_entities", "eq": "object_box", "in": ["bin"]},
        {"field": "mjcf_entities", "in": []},
        {"field": "mjcf_entities"},
        {"field": "mjcf_entities", "eq": 1},
        {"field": "mjcf_entities", "eq": True},
        {"field": "mjcf_entities", "eq": 1.5},
        {"field": "mjcf_entities", "in": ["object_box", 2]},
        {"field": "mjcf_entities", "eq": ""},
        {"field": "mjcf_entities", "eq": "object box"},
        {"field": "mjcf_entities", "eq": "object-box"},
        {"field": "mjcf_entities", "eq": "object_box\n"},
        {"field": "mjcf_entities", "eq": "箱"},
        {"field": "mjcf_entities", "eq": "a" * 65},
        {"field": "mjcf_entities", "in": ["bin", "shelf board"]},
        {"field": "mjcf_entities.0", "eq": "object_box"},
        {"field": "mjcf_entity", "eq": "object_box"},
    ],
)
def test_list_filter_rejections(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RangeFilter.model_validate(payload)


def test_list_filter_range_message_names_the_kind() -> None:
    with pytest.raises(ValidationError, match="string_list; only eq/in are allowed"):
        RangeFilter(field="mjcf_entities", gte=1.0)


def test_unknown_field_close_matches_include_list_fields() -> None:
    with pytest.raises(ValidationError, match="mjcf_entities"):
        RangeFilter(field="mjcf_entity", eq="object_box")


def test_several_list_filters_in_one_plan_are_allowed() -> None:
    plan = ParsedSearchPlan(
        hard_filters=(
            RangeFilter(field="mjcf_entities", eq="object_box"),
            RangeFilter.model_validate({"field": "mjcf_entities", "in": ["bin", "shelf_board"]}),
            RangeFilter(field="params.task_type", eq="bin_place"),
        )
    )
    assert ParsedSearchPlan.model_validate_json(plan.model_dump_json()) == plan


def test_soft_boost_refuses_list_fields() -> None:
    with pytest.raises(ValidationError, match="scalar fields only"):
        SoftBoost(filter=RangeFilter(field="mjcf_entities", eq="object_box"))
    with pytest.raises(ValidationError, match="scalar fields only"):
        SoftBoost.model_validate({"filter": {"field": "mjcf_entities", "in": ["bin"]}})
    with pytest.raises(ValidationError, match="scalar fields only"):
        ParsedSearchPlan.model_validate(
            {"soft_boosts": [{"filter": {"field": "mjcf_entities", "eq": "bin"}}]}
        )
    # scalar boosts are unaffected
    SoftBoost(filter=RangeFilter(field="params.robot_model", eq="ur5e_2f85"), weight=0.5)


# ----------------------------------------------------------------------------- other plan parts
def test_event_query_rules() -> None:
    q = EventQuery(tokens=(PhysicsEventType.CONTACT_START,))
    assert q.ordered and q.max_gap == 2
    assert EventQuery.model_validate_json(q.model_dump_json()) == q
    with pytest.raises(ValidationError):
        EventQuery(tokens=())
    with pytest.raises(ValidationError):
        EventQuery(tokens=(PhysicsEventType.CONTACT_START,), max_gap=-1)


def test_embed_text_only_for_text_to_keys() -> None:
    for key in QueryVectorKey:
        if key.value.startswith("text_to_"):
            VectorQuery(key=key, embed_text="franka slip")
        else:
            with pytest.raises(ValidationError, match="text_to_"):
                VectorQuery(key=key, embed_text="franka slip")
            VectorQuery(key=key, vector=[0.1])


def test_vector_query_keys_unique_within_plan() -> None:
    a = VectorQuery(key=QueryVectorKey.motion_to_canonical, vector=[0.1])
    b = VectorQuery(key=QueryVectorKey.motion_to_canonical, vector=[0.2])
    c = VectorQuery(key=QueryVectorKey.motion_to_robot, vector=[0.2])
    with pytest.raises(ValidationError, match="unique"):
        ParsedSearchPlan(vector_queries=(a, b))
    assert len(ParsedSearchPlan(vector_queries=(a, c)).vector_queries) == 2


def test_example_segment_and_example_waveform_are_mutually_exclusive() -> None:
    with pytest.raises(ValidationError, match="mutually exclusive"):
        SearchRequest(example_segment_id="seg-1", example_waveform=_wave(2))
    SearchRequest(example_segment_id="seg-1", text="x")
    SearchRequest(example_waveform=_wave(2), text="x")


def test_vector_query_needs_exactly_one_source_and_a_known_key() -> None:
    k = QueryVectorKey.text_to_text_emb
    with pytest.raises(ValidationError):
        VectorQuery(key=k)
    with pytest.raises(ValidationError):
        VectorQuery(key=k, vector=[1.0], embed_text="x")
    with pytest.raises(ValidationError):
        VectorQuery(key=k, vector=[float("inf")])
    with pytest.raises(ValidationError):
        VectorQuery(key=k, vector=[])
    with pytest.raises(ValidationError):
        VectorQuery.model_validate({"key": "not_a_key", "vector": [1.0]})
    with pytest.raises(ValidationError):
        VectorQuery.model_validate({"channel": "ann_text", "vector": [1.0]})
    vq = VectorQuery(key=QueryVectorKey.motion_to_robot, vector=[0.1])
    assert VectorQuery.model_validate_json(vq.model_dump_json()) == vq


@pytest.mark.parametrize("width", [0, 1, 15, 17, 32])
def test_waveform_width_must_be_c_canon(width: int) -> None:
    bad = _wave(3, width)
    with pytest.raises(ValidationError):
        ParsedSearchPlan(ts_query_waveform=bad)
    with pytest.raises(ValidationError):
        SearchRequest(example_waveform=bad)


def test_waveform_other_validation() -> None:
    ragged = _wave(2)
    ragged[1] = ragged[1][:-1]
    with pytest.raises(ValidationError):
        ParsedSearchPlan(ts_query_waveform=ragged)
    nan = _wave(2)
    nan[0][3] = float("nan")
    with pytest.raises(ValidationError):
        ParsedSearchPlan(ts_query_waveform=nan)
    with pytest.raises(ValidationError):
        ParsedSearchPlan(ts_query_waveform=[])
    assert ParsedSearchPlan(ts_query_waveform=_wave(1)).ts_query_waveform is not None


def test_request_roundtrip_and_validation() -> None:
    req = SearchRequest(
        text="franka slip",
        example_waveform=_wave(2),
        filters=(RangeFilter(field="params.surface_friction", lte=0.5),),
        ranking_profile=RankingProfile.training_data_mining,
        top_k=50,
        debug=True,
    )
    assert SearchRequest.model_validate_json(req.model_dump_json()) == req
    only_filters = SearchRequest(filters=(RangeFilter(field="params.task_success", eq=True),))
    assert only_filters.top_k == 20
    only_example = SearchRequest(example_segment_id="seg-1")
    assert SearchRequest.model_validate_json(only_example.model_dump_json()) == only_example
    with pytest.raises(ValidationError):
        SearchRequest()
    with pytest.raises(ValidationError):
        SearchRequest(text="   ")
    with pytest.raises(ValidationError):
        SearchRequest(text="x", top_k=0)


# --------------------------------------------------------------------------- request shaping fields
def test_request_new_fields_default_to_not_given() -> None:
    req = SearchRequest(text="slip")
    assert req.usecase is None
    assert req.max_per_episode is None
    assert req.exclude_same_episode is None
    assert {"usecase", "max_per_episode", "exclude_same_episode"}.isdisjoint(req.model_fields_set)
    # a legacy JSON body (without the new keys) validates to the same request
    legacy: dict[str, object] = {"text": "slip", "filters": [], "top_k": 20, "debug": False}
    assert SearchRequest.model_validate(legacy) == req


def test_request_new_fields_given_are_in_fields_set() -> None:
    req = SearchRequest.model_validate(
        {
            "text": "slip",
            "usecase": "qa_failure_triage",
            "max_per_episode": 1,
            "exclude_same_episode": False,
        }
    )
    assert req.usecase == "qa_failure_triage"
    assert req.max_per_episode == 1
    assert req.exclude_same_episode is False
    assert {"usecase", "max_per_episode", "exclude_same_episode"} <= req.model_fields_set
    assert SearchRequest.model_validate_json(req.model_dump_json()) == req
    # an explicit null is "given" too (precedence reads model_fields_set)
    explicit_none = SearchRequest.model_validate({"text": "x", "max_per_episode": None})
    assert "max_per_episode" in explicit_none.model_fields_set


@pytest.mark.parametrize(
    "patch",
    [
        {"max_per_episode": 0},
        {"max_per_episode": 1001},
        {"max_per_episode": 1.5},
        {"usecase": ""},
        {"usecase": "QA"},
        {"usecase": "1abc"},
        {"usecase": "qa-failure"},
        {"usecase": "a" * 65},
        {"usecase": "../etc"},
        {"exclude_same_episode": "maybe"},
    ],
)
def test_request_new_field_rejections(patch: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SearchRequest.model_validate({"text": "x"} | patch)


def test_usecase_name_pattern() -> None:
    assert USECASE_NAME_PATTERN == r"^[a-z][a-z0-9_]{0,63}$"
    for good in ("a", "device_recall", "qa_failure_triage", "x" * 64, "a1_2"):
        assert SearchRequest(text="x", usecase=good).usecase == good


def test_request_list_filter_roundtrip() -> None:
    req = SearchRequest(filters=(RangeFilter(field="mjcf_entities", eq="object_sphere"),))
    assert SearchRequest.model_validate_json(req.model_dump_json()) == req


def _hit(**patch: Any) -> SearchHit:
    base: dict[str, Any] = {
        "segment_id": "s",
        "episode_id": EPISODE_ID,
        "start_sec": 1.0,
        "end_sec": 2.0,
        "score": 1.0,
        "rank": 1,
    }
    return SearchHit.model_validate(base | patch)


def test_hit_and_result_roundtrip() -> None:
    hit = _hit(
        channel_ranks={"bm25f": 3, "ann_text:text_to_text_emb": 1},
        matched_interval={"start_sec": 1.2, "end_sec": 1.9},
        explain={"rrf": 0.03, "events": ["FORCE_SPIKE_Z"], "nested": {"ok": True, "n": [1, 2.5]}},
    )
    res = SearchResult(
        query_id="q-1", ranking_profile=RankingProfile.scene_discovery, hits=(hit,), plan=_plan()
    )
    assert SearchHit.model_validate_json(hit.model_dump_json()) == hit
    assert SearchResult.model_validate_json(res.model_dump_json()) == res
    assert TimeInterval(start_sec=0.0, end_sec=1.0).end_sec == 1.0


def test_hit_rejections() -> None:
    _hit()
    for patch in (
        {"end_sec": 1.0},
        {"rank": 0},
        {"score": float("nan")},
        {"episode_id": "nope"},
        {"channel_ranks": {"bm25f": 0}},
        {"channel_ranks": {"nope": 1}},
        {"channel_ranks": {"ann_text": 1}},
        {"explain": {"big": 2**60}},
        {"matched_interval": {"start_sec": 2.0, "end_sec": 1.0}},
        {"explain": {"x": float("nan")}},
        {"explain": {"x": {"y": [1.0, float("inf")]}}},
    ):
        with pytest.raises(ValidationError):
            _hit(**patch)
