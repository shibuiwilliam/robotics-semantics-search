"""Trusted document rebuild (``_local/hydrate.py``) equals pydantic validation (and fails loudly
on schema changes it does not understand)."""

from __future__ import annotations

import json
from datetime import datetime

import pytest
from pydantic import BaseModel

from robosearch.index._local.hydrate import _builder, build_document  # pyright: ignore[reportPrivateUsage]
from robosearch.schemas import (
    CaptionSource,
    CtrlMode,
    FailureMode,
    SegmentDocument,
    SegmentType,
    SegmentVectors,
)
from tests.integration.contract_support import make_doc, standard_corpus


def rebuilt(doc: SegmentDocument) -> SegmentDocument:
    data = json.loads(doc.model_dump_json(exclude={"vectors"}))
    data["vectors"] = SegmentVectors.model_construct(**doc.vectors.model_dump())
    return build_document(data)


def test_rebuilt_documents_equal_the_validated_originals() -> None:
    for doc in standard_corpus():
        again = rebuilt(doc)
        assert again == doc
        assert again.model_dump() == doc.model_dump()
        assert again.model_dump_json() == doc.model_dump_json()
        assert again.model_dump(mode="json") == doc.model_dump(mode="json")


def test_rebuilt_documents_restore_enums_tuples_and_nested_models() -> None:
    doc = rebuilt(make_doc(3, overrides={"phase_label": None, "mjcf_entities": ["a", "b"]}))
    assert type(doc.segment_type) is SegmentType and type(doc.caption_source) is CaptionSource
    assert type(doc.params.ctrl_mode) is CtrlMode and type(doc.params.failure_mode) is FailureMode
    assert doc.phase_label is None and doc.mjcf_entities == ("a", "b")
    assert isinstance(doc.mjcf_entities, tuple) and isinstance(doc.params.object_mass_kg, float)
    assert type(doc.uris).__name__ == "StorageURIs" and doc.uris.video_wrist_uri is None
    with pytest.raises(Exception, match="frozen"):
        doc.segment_id = "x"  # type: ignore[misc]


def test_unknown_annotation_kinds_fail_at_plan_time_not_silently() -> None:
    class Changed(BaseModel):
        created: datetime

    with pytest.raises(TypeError, match="unsupported annotation"):
        _builder(Changed)
