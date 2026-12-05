"""Sweep over EVERY exported pydantic model: copy/pickle/dump/schema; plus schema pins."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import pickle
from typing import Any

import pytest
from pydantic import BaseModel

import robosearch.schemas as pkg
from robosearch.schemas import (
    SCHEMA_VERSION,
    ManifestMismatchError,
    ParsedSearchPlan,
    SegmentDocument,
    StructuredOutputError,
    UnsupportedPhysicsError,
)

from ._builders import all_model_instances

pytestmark = pytest.mark.unit


def _exported_models() -> list[type[BaseModel]]:
    return [
        obj
        for name in pkg.__all__
        if inspect.isclass(obj := getattr(pkg, name)) and issubclass(obj, BaseModel)
    ]


INSTANCES = all_model_instances()
_SORTED = sorted(INSTANCES, key=lambda m: m.__name__)


def test_every_exported_model_has_a_sweep_instance() -> None:
    missing = [m.__name__ for m in _exported_models() if m not in INSTANCES]
    assert missing == []
    assert set(INSTANCES) <= set(_exported_models())


@pytest.mark.parametrize("model", _SORTED, ids=[m.__name__ for m in _SORTED])
class TestModelSweep:
    def test_pickle_roundtrip(self, model: type[BaseModel]) -> None:
        obj = INSTANCES[model]
        clone = pickle.loads(pickle.dumps(obj))
        assert type(clone) is model and clone == obj

    def test_copy_deepcopy_and_model_copy(self, model: type[BaseModel]) -> None:
        obj = INSTANCES[model]
        assert copy.copy(obj) == obj
        assert copy.deepcopy(obj) == obj
        assert obj.model_copy() == obj
        assert obj.model_copy(deep=True) == obj

    def test_dump_python_and_json_then_revalidate(self, model: type[BaseModel]) -> None:
        obj = INSTANCES[model]
        assert model.model_validate(obj.model_dump()) == obj
        assert model.model_validate(obj.model_dump(mode="json")) == obj
        assert model.model_validate_json(obj.model_dump_json()) == obj
        json.loads(obj.model_dump_json())  # strictly valid JSON (no NaN/Infinity)

    def test_json_schema_builds(self, model: type[BaseModel]) -> None:
        assert model.model_json_schema()["type"] == "object"
        assert model.model_json_schema(mode="serialization")["type"] == "object"


@pytest.mark.parametrize(
    "error",
    [
        StructuredOutputError("x", attempts=2, last_raw_output="raw", validation_errors=("e",)),
        ManifestMismatchError(["a", "b"]),
        UnsupportedPhysicsError("refused", ("collision: cylinder-mesh",)),
    ],
)
def test_exception_classes_pickle(error: Exception) -> None:
    clone = pickle.loads(pickle.dumps(error))
    assert type(clone) is type(error) and str(clone) == str(error) and clone.args == error.args


def _schema_hash(model: type[BaseModel]) -> str:
    schema: Any = model.model_json_schema()
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


# Pinned next to SCHEMA_VERSION. If these fail you changed a persisted/indexed contract:
# CLAUDE.md 9.2 REQUIRES the schema-coupling updates in the same commit (index backends,
# pipeline/indexer.py, tests/unit/test_schema_index_parity.py, Vespa schema if present) AND a
# SCHEMA_VERSION bump in schemas/index.py. Only then update the pins below.
PINNED_SCHEMA_VERSION = 1
PINNED_SEGMENT_DOCUMENT_SCHEMA_SHA256 = (
    "dc170dff2c53271371613ecd7f2f5ee0dd354da714428fbf6bc2374c2300e202"
)
# ParsedSearchPlan is NOT an indexed contract (ADR-0021 D-8): its pin guards the router's
# structured-output schema and the logged plan format. Changing it needs an ADR, not a
# SCHEMA_VERSION bump (last changed by ADR-0021: mjcf_entities list filter).
PINNED_PARSED_SEARCH_PLAN_SCHEMA_SHA256 = (
    "453e4d30a3a934025134c09f18e4ec78782d476df96f43e77826a179f01a1ca1"
)
_MSG = (
    "{name} JSON schema changed. CLAUDE.md 9.2 requires the schema-coupling updates (index "
    "backends, indexer, parity test, manifest) and a SCHEMA_VERSION bump before updating this pin."
)
_PLAN_MSG = (
    "ParsedSearchPlan JSON schema changed. The plan is not an indexed contract (ADR-0021 D-8): "
    "no SCHEMA_VERSION bump, but the change needs an ADR (router prompt, logged plans, plan "
    "fixtures) before updating this pin."
)


def test_schema_version_and_json_schema_pins() -> None:
    assert SCHEMA_VERSION == PINNED_SCHEMA_VERSION, "bump the pins together with SCHEMA_VERSION"
    assert _schema_hash(SegmentDocument) == PINNED_SEGMENT_DOCUMENT_SCHEMA_SHA256, _MSG.format(
        name="SegmentDocument"
    )
    assert _schema_hash(ParsedSearchPlan) == PINNED_PARSED_SEARCH_PLAN_SCHEMA_SHA256, _PLAN_MSG
