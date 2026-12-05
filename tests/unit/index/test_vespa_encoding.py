"""Pure translation layer of the Vespa backend: encoding, document fields and YQL (ADR-0014)."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import pytest

from robosearch.index._local.text import analyze_sax, analyze_text, japanese_field_text
from robosearch.index._vespa import app, yql
from robosearch.index._vespa.encoding import (
    MAX_INDEX_TOKEN_CHARS,
    MAX_SEGMENT_ID_BYTES,
    RejectedDocument,
    boost_label,
    canonical_value,
    decode_document,
    document_fields,
    enc,
    prepare_document,
    server_holds,
)
from robosearch.index._vespa.layout import LEXICAL_FIELD_NAMES, VectorLayout, column_name
from robosearch.schemas import FILTERABLE_FIELDS, RangeFilter, SegmentDocument
from tests.integration.contract_support import base_manifest, dims_of, make_doc

pytestmark = pytest.mark.unit

FULL = VectorLayout(16, 8, 8, 8, 8)
MAX = 1.7976931348623157e308


def rich_doc(**overrides: object) -> SegmentDocument:
    over: dict[str, object] = {
        "segment_type": "event_phase",
        "phase_label": "CONTACT",
        "auto_caption_en": "omega omega Theta ur5e",
        "auto_caption_ja": "力覚スパイクの直後に滑った",
        "mjcf_entities": ["cuboid", "franka"],
        "event_sequence_tokens": "FORCE_SPIKE_Z TANGENTIAL_SLIP FORCE_SPIKE_Z",
        "sax_tokens_force": "aaa aab aaa",
        "sax_tokens_slip": "FLAT_0",
        "params.object_mass_kg": 0.1 + 0.2,
        "params.disturbance_force_n": 0.0,
        "vectors.video_emb_wrist": [0.5] * dims_of()["video_emb_wrist"],
        "vectors.video_emb_third_person": [0.25] * dims_of()["video_emb_third_person"],
        "vectors.motion_sensor_emb_robot": [0.125] * dims_of()["motion_sensor_emb_robot"],
    }
    over.update(overrides)
    return make_doc(1, overrides=over)


def dims() -> dict[str, int]:
    return {v.field: v.dims for v in base_manifest().vector_fields}


def fields_of(doc: SegmentDocument) -> dict[str, Any]:
    return document_fields(prepare_document(doc, dims()), "ab" * 16)


# ------------------------------------------------------------------------------------ strings
def test_enc_is_letters_only_and_reversible() -> None:
    for token in ("a", "FORCE_SPIKE_Z", "ベータ", 'quo"te', "", "x" * 40):
        out = enc(token)
        assert re.fullmatch(r"q[a-p]*", out)
        raw = bytes((ord(out[i]) - 97) * 16 + (ord(out[i + 1]) - 97) for i in range(1, len(out), 2))
        assert raw.decode("utf-8") == token
    assert enc("ab") != enc("aB")


def test_server_holds_follows_the_measured_ranges() -> None:
    held = [9, 10, 13, 32, 126, 127, 0x85, 0x9F, 0x2028, 0xD7FF, 0xE000, 0xFDCF, 0xFDE0, 0xFDEF]
    held += [0xFFFD, 0x10000, 0x1FFFD, 0x10FFFD]
    refused = [0, 1, 8, 11, 12, 14, 31, 0xD800, 0xDFFF, 0xFDD0, 0xFDDF, 0xFFFE, 0xFFFF]
    refused += [0x1FFFE, 0x1FFFF, 0xEFFFE, 0x10FFFF]
    for cp in held:
        assert server_holds(f"a{chr(cp)}b"), hex(cp)
    for cp in refused:
        assert not server_holds(f"a{chr(cp)}b"), hex(cp)
    assert server_holds("")


def test_canonical_values_and_labels() -> None:
    assert canonical_value(-0.0) == canonical_value(0.0) == "0.0"
    assert canonical_value(2.0) == "2.0" and canonical_value(5e-324) == "5e-324"
    assert canonical_value(True) == "true" and canonical_value(False) == "false"
    assert canonical_value("torque") == "torque"
    assert boost_label("c_x", "a=b") == "c_x=" + enc("a=b")


# ---------------------------------------------------------------------------------- documents
def test_document_fields_are_exactly_the_schema_fields() -> None:
    sd = app.render_schema(FULL, ())
    declared = set(re.findall(r"^\s*field (\w+) type ", sd, re.MULTILINE))
    assert set(fields_of(rich_doc())) == declared


def test_absent_values_are_omitted_and_presence_is_explicit() -> None:
    fields = fields_of(make_doc(1))
    assert "vec_video_emb_wrist" not in fields and fields["has_video_emb_wrist"] is False
    assert fields["has_text_emb"] is True
    assert "c_phase_label" not in fields
    assert not any(k.startswith("c_phase_label=") for k in fields["boost_cat"]["cells"])


def test_filter_columns_and_boost_tensors() -> None:
    doc = rich_doc()
    fields = fields_of(doc)
    assert fields["c_params__object_mass_kg"] == 0.1 + 0.2
    assert fields["c_params__ctrl_mode"] == "position"
    assert fields["c_params__task_success"] is True
    assert fields["boost_num"]["cells"][column_name("params.object_mass_kg")] == 0.1 + 0.2
    cat = fields["boost_cat"]["cells"]
    assert cat[boost_label("c_params__object_mass_kg", 0.1 + 0.2)] == 1.0
    assert cat[boost_label("c_params__task_success", True)] == 1.0
    assert cat[boost_label("c_phase_label", "CONTACT")] == 1.0
    assert len(cat) == len(FILTERABLE_FIELDS)
    assert fields["self_key"] == {"cells": {enc(doc.segment_id): 1.0}}


def test_negative_zero_is_normalised_everywhere() -> None:
    fields = fields_of(rich_doc(**{"params.disturbance_force_n": -0.0}))
    for value in (
        fields["c_params__disturbance_force_n"],
        fields["boost_num"]["cells"]["c_params__disturbance_force_n"],
    ):
        assert value == 0.0 and math.copysign(1.0, value) == 1.0
    assert boost_label("c_params__disturbance_force_n", 0.0) in fields["boost_cat"]["cells"]


def test_lexical_fields_use_the_local_analysis() -> None:
    doc = rich_doc()
    fields = fields_of(doc)
    expected = {
        "task": analyze_text(doc.params.task_type),
        "events": analyze_text(doc.event_sequence_tokens),
        "caption_en": analyze_text(doc.auto_caption_en),
        "caption_ja": analyze_text(japanese_field_text(doc.auto_caption_ja)),
        "entities": analyze_text("cuboid franka"),
        "sax_force": analyze_sax(doc.sax_tokens_force),
        "sax_slip": analyze_sax(doc.sax_tokens_slip),
        "sax_torque": [],
        "sax_ee_vel": [],
    }
    assert tuple(expected) == LEXICAL_FIELD_NAMES
    assert expected["caption_ja"], "the Japanese caption must produce terms"
    for name, tokens in expected.items():
        tf = fields[f"tf_{name}"]["cells"]
        assert fields[f"len_{name}"] == float(len(tokens))
        assert tf == {enc(t): float(tokens.count(t)) for t in tokens}
        words = fields[f"lex_{name}"].split()
        assert len(words) == len(set(words)), "membership only: each term once"
        extra = {enc("FORCE_SPIKE_Z"), enc("TANGENTIAL_SLIP")} if name == "events" else set[str]()
        assert set(words) == {enc(t) for t in tokens} | extra, name
    assert fields["events"] == doc.event_sequence_tokens


def test_vectors_are_float16_values_sent_as_floats() -> None:
    doc = rich_doc(**{"vectors.text_emb": [0.1] * 16})
    fields = fields_of(doc)
    assert fields["vec_text_emb"]["values"] == [float(np.float16(0.1))] * 16


def test_stored_document_round_trips() -> None:
    doc = rich_doc(**{"auto_caption_en": 'ctl \x01 ベータ "q" \\', "vectors.text_emb": [0.1] * 16})
    blob = fields_of(doc)["doc"]
    assert blob.isascii() and server_holds(blob)
    back = decode_document(blob)
    assert back.model_dump(exclude={"vectors"}) == doc.model_dump(exclude={"vectors"})
    assert back.vectors.text_emb == [float(np.float16(0.1))] * 16
    assert back.vectors.video_emb_wrist == doc.vectors.video_emb_wrist
    assert back.segment_type is doc.segment_type and back.params.ctrl_mode is doc.params.ctrl_mode
    assert decode_document(fields_of(make_doc(2))["doc"]).vectors.video_emb_wrist is None
    assert json.loads(blob)["vectors"]["text_emb"] != doc.vectors.text_emb, "base64, not a list"


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"vectors.text_emb": [0.5] * 17}, "dims 17"),
        ({"vectors.text_emb": [1e9] * 16}, "float16"),
        ({"params.robot_model": "bad\x00name"}, "params.robot_model"),
        ({"params.task_type": "bad\x1bname"}, "params.task_type"),
        ({"params.lighting_preset": "bad\ufffename"}, "params.lighting_preset"),
        ({"segment_id": "s" * (MAX_SEGMENT_ID_BYTES + 1)}, "segment_id"),
        ({"mjcf_entities": ["object_box", "bad\x00part"]}, "mjcf_entities"),
        ({"mjcf_entities": ["bad\ufffepart"]}, "mjcf_entities"),
    ],
)
def test_documents_the_backend_cannot_hold_are_rejected(
    overrides: dict[str, object], needle: str
) -> None:
    with pytest.raises(RejectedDocument, match=needle):
        prepare_document(make_doc(1, overrides=overrides), dims())


def test_undeclared_vector_field_is_rejected() -> None:
    declared = {k: v for k, v in dims().items() if k != "motion_sensor_emb_robot"}
    with pytest.raises(RejectedDocument, match="not in the index manifest"):
        prepare_document(rich_doc(), declared)


def test_overlong_terms_and_fields_are_rejected_not_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from robosearch.index._vespa import encoding

    # the local analyzers cap terms at 40 bytes, so the server limit is far away ...
    longest = max(analyze_text("a" * 39 + " " + "b" * 400 + " " + "ア" * 13), key=len)
    assert len(enc(longest)) <= 81 < MAX_INDEX_TOKEN_CHARS

    # ... and an analyzer that did not cap them would be refused, never silently unindexed
    def one_long_term(text: str) -> list[str]:
        return ["z" * 600] if text else []

    def very_many_terms(text: str) -> list[str]:
        return [f"w{i:07d}" for i in range(70_000)] if text else []

    monkeypatch.setattr(encoding, "analyze_text", one_long_term)
    with pytest.raises(RejectedDocument, match="term"):
        prepare_document(make_doc(1), dims())
    monkeypatch.setattr(encoding, "analyze_text", very_many_terms)
    with pytest.raises(RejectedDocument, match="characters"):
        prepare_document(make_doc(1), dims())


# ---------------------------------------------------------------------------------------- yql
def clause(**kw: Any) -> str | None:
    data = {("in" if k == "in_" else k): v for k, v in kw.items()}
    return yql.filter_clause(RangeFilter.model_validate(data))


def test_numeric_filters_use_exact_literals() -> None:
    v = 0.1 + 0.2
    f = "params.object_mass_kg"
    c = "c_params__object_mass_kg"
    assert clause(field=f, gte=v) == f"{c} >= {v!r}"
    assert clause(field=f, lte=v) == f"{c} <= {v!r}"
    assert clause(field=f, gte=v, lte=2.0) == f"range({c}, {v!r}, 2.0)"
    assert clause(field=f, eq=3) == f"{c} = 3.0"
    assert clause(field=f, eq=-0.0) == f"{c} = 0.0"
    assert clause(field=f, gte=-0.0) == f"{c} >= 0.0"
    assert clause(field=f, in_=[1.0, 2, 1.0]) == f"({c} = 1.0 or {c} = 2.0)"
    above = math.nextafter(v, math.inf)
    assert above != v and clause(field=f, gte=above) == f"{c} >= {above!r}"


def test_string_enum_and_bool_filters() -> None:
    assert clause(field="params.robot_model", eq='a"b\\c\nd\te\r') == (
        'c_params__robot_model contains "a\\"b\\\\c\\nd\\te\\r"'
    )
    assert clause(field="episode_id", in_=["x", "y", "x"]) == 'c_episode_id in ("x", "y")'
    assert clause(field="params.ctrl_mode", eq="torque") == 'c_params__ctrl_mode contains "torque"'
    assert clause(field="params.task_success", eq=False) == "c_params__task_success = false"
    assert clause(field="params.task_success", in_=[True, False]) == (
        "(c_params__task_success = true or c_params__task_success = false)"
    )


def test_values_no_document_can_hold_match_nothing() -> None:
    f = "params.robot_model"
    assert clause(field=f, eq="") is None
    assert clause(field=f, eq="a\x00b") is None
    assert clause(field=f, in_=["", "a\ud800"]) is None
    assert clause(field=f, in_=["", "ok"]) == 'c_params__robot_model in ("ok")'


def unchecked(data: dict[str, Any]) -> RangeFilter:
    """A filter that bypasses the validator."""
    return RangeFilter.model_construct(None, **data)


def built(field: str, **kw: Any) -> str | None:
    return yql.filter_clause(unchecked({"field": field, **kw}))


def test_unvalidated_filters_are_checked_like_the_local_backend() -> None:
    f = "params.object_mass_kg"
    assert built(f, in_=()) is None
    assert built(f, gte=2.0, lte=1.0) is None
    assert built(f, gte=math.inf) is None and built(f, lte=-math.inf) is None
    assert built(f, gte=math.nan) is None and built(f, eq=math.nan) is None
    assert built(f, gte=-math.inf) == f"c_params__object_mass_kg >= {-MAX!r}"
    both = built(f, gte=1.0, eq=2.0)
    assert both == "c_params__object_mass_kg >= 1.0 and c_params__object_mass_kg = 2.0"
    for bad in (
        {"field": "params.no_such_field", "gte": 1.0},
        {"field": "auto_caption_en", "eq": "x"},
        {"field": f, "eq": "1"},
        {"field": f, "eq": True},
        {"field": "params.task_success", "eq": 1},
        {"field": "params.robot_model", "eq": 1},
        {"field": "params.robot_model", "gte": 1.0},
        {"field": f},
    ):
        with pytest.raises(ValueError):
            yql.filter_clause(unchecked(bad))


def test_where_joins_filters_and_reports_nothing() -> None:
    filters = (
        RangeFilter(field="params.task_success", eq=True),
        RangeFilter(field="start_sec", gte=1.0),
    )
    assert yql.filter_clauses(filters) == (
        "c_params__task_success = true",
        "c_start_sec >= 1.0",
    )
    assert yql.filter_clauses((*filters, RangeFilter(field="params.robot_model", eq=""))) is None
    assert yql.filter_clauses(()) == ()
    # every filter is validated even when an earlier one already matches nothing
    with pytest.raises(ValueError):
        yql.filter_clauses(
            (
                RangeFilter(field="params.robot_model", eq=""),
                RangeFilter.model_construct(field="nope", eq=1),
            )
        )


# ------------------------------------------------------------------------- list field (D-8)
def test_entities_are_fed_as_the_exact_multi_value_attribute() -> None:
    """``entities_set`` holds the raw names (not the analysed text), distinct, in order."""
    doc = rich_doc(mjcf_entities=["object_box_2", "Object_box", "table_top", "object_box_2"])
    fields = fields_of(doc)
    assert fields["entities_set"] == ["object_box_2", "Object_box", "table_top"]
    assert fields_of(rich_doc(mjcf_entities=[]))["entities_set"] == []
    assert decode_document(fields["doc"]).mjcf_entities == doc.mjcf_entities


def test_list_filters_are_contains_on_the_attribute() -> None:
    f = "mjcf_entities"
    assert clause(field=f, eq="object_box") == 'entities_set contains "object_box"'
    assert clause(field=f, in_=["bin", "shelf_board", "bin"]) == (
        '(entities_set contains "bin" or entities_set contains "shelf_board")'
    )
    assert clause(field=f, in_=["Object_box"]) == 'entities_set contains "Object_box"'
    both = built(f, eq="table_top", in_=("bin", "x"))
    assert both == (
        'entities_set contains "table_top" and '
        '(entities_set contains "bin" or entities_set contains "x")'
    )
    assert built(f, in_=()) is None
    assert built(f, eq="") is None and built(f, eq="a\x00b") is None
    assert built(f, in_=("", "ok")) == 'entities_set contains "ok"'
    assert built(f, eq='a"b') == 'entities_set contains "a\\"b"'
    for bad in (
        {"field": f, "gte": 1.0},
        {"field": f, "lte": 1.0, "eq": "bin"},
        {"field": f, "eq": 3},
        {"field": f, "in_": ("bin", False)},
        {"field": f},
    ):
        with pytest.raises(ValueError):
            yql.filter_clause(unchecked(bad))
    assert yql.filter_clauses(
        (RangeFilter(field=f, eq="bin"), RangeFilter(field="params.task_success", eq=True))
    ) == ('entities_set contains "bin"', "c_params__task_success = true")


def test_soft_boost_on_a_list_field_is_refused() -> None:
    with pytest.raises(ValueError, match="list field"):
        yql.boost_inputs(RangeFilter(field="mjcf_entities", eq="bin"))


# ------------------------------------------------------------------------------------ boosts
def test_boost_inputs_of_a_range() -> None:
    column = "c_params__object_mass_kg"
    f = "params.object_mass_kg"
    both = yql.boost_inputs(RangeFilter(field=f, gte=1.0, lte=2.0))
    assert (both.lo, both.hi, both.cat) == ({column: 1.0}, {column: 2.0}, {})
    low = yql.boost_inputs(RangeFilter(field=f, gte=-0.0))
    assert (low.lo, low.hi) == ({column: 0.0}, {column: MAX})
    high = yql.boost_inputs(RangeFilter(field=f, lte=2.0))
    assert (high.lo, high.hi) == ({column: -MAX}, {column: 2.0})
    never = yql.boost_inputs(RangeFilter.model_construct(field=f, gte=math.inf))
    assert (never.lo, never.hi, never.cat) == ({}, {}, {})


def test_boost_inputs_of_values() -> None:
    column = "c_params__object_mass_kg"
    nums = yql.boost_inputs(
        RangeFilter.model_validate({"field": "params.object_mass_kg", "in": [1, -0.0]})
    )
    assert nums.cat == {boost_label(column, 1.0): 1.0, boost_label(column, 0.0): 1.0}
    flag = yql.boost_inputs(RangeFilter(field="params.task_success", eq=True))
    assert flag.cat == {boost_label("c_params__task_success", True): 1.0} and not flag.lo
    text = yql.boost_inputs(
        RangeFilter.model_validate({"field": "params.robot_model", "in": ["a", "", "b\x00"]})
    )
    assert text.cat == {boost_label("c_params__robot_model", "a"): 1.0}


def test_boost_inputs_validate_like_filters() -> None:
    for bad in (
        {"field": "params.no_such_field", "eq": 1},
        {"field": "params.object_mass_kg", "eq": "1"},
        {"field": "params.object_mass_kg", "gte": 1.0, "eq": 2.0},
        {"field": "params.task_success", "eq": "true"},
        {"field": "params.robot_model"},
    ):
        with pytest.raises(ValueError):
            yql.boost_inputs(unchecked(bad))


# ------------------------------------------------------------------ the smallest normal double
DBL_MIN = 2.2250738585072014e-308
LARGEST_SUBNORMAL = "2.225073858507201e-308"


def test_a_lower_bound_at_the_smallest_normal_double_is_rewritten() -> None:
    """The server does not hold that value as a lower bound (measured: ``>=``, ``=``, ``range``
    and ``>`` of the neighbour below all drop in-range documents)."""
    c = "c_params__object_mass_kg"
    f = "params.object_mass_kg"
    at_least = f"{c} >= {LARGEST_SUBNORMAL} and !({c} = {LARGEST_SUBNORMAL})"
    assert math.nextafter(DBL_MIN, 0.0) == float(LARGEST_SUBNORMAL)
    assert clause(field=f, gte=DBL_MIN) == at_least
    assert clause(field=f, eq=DBL_MIN) == f"{at_least} and {c} <= {DBL_MIN!r}"
    assert clause(field=f, gte=DBL_MIN, lte=1.0) == f"{at_least} and {c} <= 1.0"
    assert clause(field=f, gte=DBL_MIN, lte=DBL_MIN) == f"{at_least} and {c} <= {DBL_MIN!r}"
    assert clause(field=f, in_=[DBL_MIN, 2.0]) == (
        f"(({at_least} and {c} <= {DBL_MIN!r}) or {c} = 2.0)"
    )
    # every other bound keeps the plain form
    for value in (-DBL_MIN, float(LARGEST_SUBNORMAL), math.nextafter(DBL_MIN, 1.0)):
        assert clause(field=f, gte=value) == f"{c} >= {value!r}"
        assert clause(field=f, eq=value) == f"{c} = {value!r}"
    assert clause(field=f, lte=DBL_MIN) == f"{c} <= {DBL_MIN!r}"
    assert clause(field=f, gte=-1.0, lte=DBL_MIN) == f"range({c}, -1.0, {DBL_MIN!r})"


def test_a_filter_with_one_impossible_part_matches_nothing() -> None:
    f = "params.object_mass_kg"
    assert built(f, gte=1.0, eq=math.nan) is None
    assert built(f, eq=1.0, in_=()) is None
