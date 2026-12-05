"""Schema rule (CLAUDE.md 9.2): every ``SegmentDocument`` field has a Vespa mapping (ADR-0014).

A field added to the schema without a decision on how the Vespa backend stores it fails here.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from enum import Enum

import pytest
from pydantic import BaseModel

from robosearch.index._vespa import app, layout
from robosearch.index._vespa.layout import VectorLayout
from robosearch.schemas import (
    FILTERABLE_FIELDS,
    LIST_FILTERABLE_FIELDS,
    FilterKind,
    SegmentDocument,
    SegmentVectors,
    feature_names,
    native_model_key,
)

pytestmark = pytest.mark.unit

FULL = VectorLayout(16, 8, 8, 8, 8)
KEY = native_model_key("parity")


def leaf_paths(model: type[BaseModel], prefix: str = "") -> Iterator[str]:
    for name, info in model.model_fields.items():
        annotation = info.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            yield from leaf_paths(annotation, f"{prefix}{name}.")
        else:
            assert not (isinstance(annotation, Enum)), annotation
            yield prefix + name


def declared_fields(schema_text: str) -> dict[str, str]:
    """``field name -> type`` of the document block of a rendered schema."""
    return dict(re.findall(r"^\s*field (\w+) type (\S+) \{", schema_text, re.MULTILINE))


@pytest.fixture(scope="module")
def schema_text() -> str:
    return app.render_schema(FULL, (KEY,))


def test_every_segment_field_has_a_mapping_and_no_mapping_is_stale() -> None:
    assert set(layout.segment_field_mapping()) == set(leaf_paths(SegmentDocument))


def test_every_mapped_vespa_field_is_declared(schema_text: str) -> None:
    declared = set(declared_fields(schema_text))
    used = {name for names in layout.segment_field_mapping().values() for name in names}
    assert used <= declared, sorted(used - declared)
    # every declared field serves a segment field, except the three that are about the index
    assert declared - used == {"index_id", "doc"} - used


def test_filterable_fields_are_exact_fast_search_attributes(schema_text: str) -> None:
    types = {FilterKind.numeric: "double", FilterKind.boolean: "bool"}
    declared = declared_fields(schema_text)
    for path, kind in FILTERABLE_FIELDS.items():
        name = layout.column_name(path)
        assert declared[name] == types.get(kind, "string"), path
        block = re.search(rf"field {name} type \w+ \{{([^}}]*)\}}", schema_text)
        assert block is not None
        assert "attribute: fast-search" in block[1] and "attribute" in block[1], path
        if kind not in types:
            assert "match: cased" in block[1], path
        assert name in layout.segment_field_mapping()[path]


def test_list_filter_fields_are_exact_multi_value_attributes(schema_text: str) -> None:
    """ADR-0021 D-8: each list field is one ``array<string>`` attribute, exact and case-sensitive
    (``match: cased``), ``fast-search``, not indexed and not a soft-boost input."""
    assert set(layout.LIST_FILTER_ATTRIBUTES) == set(LIST_FILTERABLE_FIELDS)
    assert set(layout.LIST_FILTER_ATTRIBUTES).isdisjoint(FILTERABLE_FIELDS)
    declared = declared_fields(schema_text)
    mapping = layout.segment_field_mapping()
    for path, name in layout.LIST_FILTER_ATTRIBUTES.items():
        assert declared[name] == "array<string>", path
        block = re.search(rf"field {name} type array<string> \{{([^}}]*)\}}", schema_text)
        assert block is not None
        assert "indexing: attribute\n" in block[1] and "index" not in block[1].replace(
            "indexing", ""
        ), path
        assert "attribute: fast-search" in block[1] and "match: cased" in block[1], path
        assert name in mapping[path] and "boost_cat" not in mapping[path], path


def test_filterable_numerics_and_categoricals_feed_the_boost_tensors() -> None:
    mapping = layout.segment_field_mapping()
    for path, kind in FILTERABLE_FIELDS.items():
        assert "boost_cat" in mapping[path], path
        assert ("boost_num" in mapping[path]) == (kind is FilterKind.numeric), path


def test_vector_fields_follow_segment_vectors(schema_text: str) -> None:
    assert tuple(SegmentVectors.model_fields) == layout.VECTOR_FIELD_NAMES
    declared = declared_fields(schema_text)
    for name, dims in FULL.dims_by_field.items():
        assert declared[f"vec_{name}"] == f"tensor<float>(x[{dims}])"
        assert declared[f"has_{name}"] == "bool"
        assert layout.segment_field_mapping()[f"vectors.{name}"] == (f"vec_{name}", f"has_{name}")


def test_lexical_sources_are_the_contract_fields() -> None:
    mapping = layout.segment_field_mapping()
    expected = {
        "params.task_type": "task",
        "event_sequence_tokens": "events",
        "auto_caption_en": "caption_en",
        "auto_caption_ja": "caption_ja",
        "mjcf_entities": "entities",
        "sax_tokens_force": "sax_force",
        "sax_tokens_slip": "sax_slip",
        "sax_tokens_torque": "sax_torque",
        "sax_tokens_ee_vel": "sax_ee_vel",
    }
    assert tuple(expected.values()) == layout.LEXICAL_FIELD_NAMES
    for path, name in expected.items():
        assert {f"lex_{name}", f"tf_{name}", f"len_{name}"} <= set(mapping[path]), path


def test_every_ltr_feature_reaches_the_native_profile(schema_text: str) -> None:
    for name in feature_names():
        assert f"query(x_{name}) tensor<double>(d{{}})" in schema_text
        assert f"function ltr_{name}()" in schema_text
