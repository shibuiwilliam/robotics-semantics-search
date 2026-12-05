"""Every public class/function/constant of each schema module is exported from the package."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re

import pytest

import robosearch.schemas as pkg

pytestmark = pytest.mark.unit

_CONST = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _public_names(module_name: str) -> set[str]:
    mod = importlib.import_module(f"{pkg.__name__}.{module_name}")
    names: set[str] = set()
    for name, obj in vars(mod).items():
        if name.startswith("_"):
            continue
        defined_here = getattr(obj, "__module__", None) == mod.__name__
        is_def = (inspect.isclass(obj) or inspect.isfunction(obj)) and defined_here
        is_const = bool(_CONST.match(name)) and not inspect.ismodule(obj)
        if is_def or is_const:
            names.add(name)
    return names


def _modules() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(pkg.__path__) if not m.name.startswith("_"))


def test_all_is_sorted_unique_and_resolvable() -> None:
    names = pkg.__all__
    assert names == sorted(names, key=_ruff_order)
    assert len(names) == len(set(names))
    for name in names:
        assert hasattr(pkg, name), name


def _ruff_order(name: str) -> tuple[int, str]:
    # isort-style: CONSTANTS, then Classes, then functions/variables
    if _CONST.match(name):
        return (0, name)
    return (1, name) if name[0].isupper() else (2, name)


def test_every_public_name_is_exported() -> None:
    exported = set(pkg.__all__)
    missing: list[str] = []
    for module_name in _modules():
        for name in sorted(_public_names(module_name)):
            if name not in exported:
                missing.append(f"{module_name}.{name}")
    assert missing == []


def test_new_names_present() -> None:
    for name in (
        "ProviderError",
        "ProviderUnavailableError",
        "ApiNotAllowedError",
        "BudgetExceededError",
        "StructuredOutputError",
        "ManifestMismatchError",
        "C_CANON",
        "CANONICAL_CHANNELS",
        "CONTACT_SUMMARY_COLUMNS",
        "ZARR_ARRAY_NAMES",
        "TIMESTEP_SEC_DEFAULT",
        "CANONICAL_DOWNSAMPLE_FACTOR",
        "SaxField",
        "SAX_SOURCE_CHANNEL",
        "RecallChannel",
        "QueryVectorKey",
        "VECTOR_KEY_TARGET_FIELD",
        "CHANNEL_VECTOR_KEYS",
        "RecallRequest",
        "ScoredId",
        "TsMatch",
        "CandidatePayload",
        "CandidateInputs",
        "FeedReport",
        "QueryLogRecord",
        "FeatureLog",
        "VECTOR_FIELD_TO_TASK",
        "FILTERABLE_FIELDS",
        "validate_feature_dict",
        "SCHEMA_VERSION",
        "UlidStr",
        "Sha256Hex",
        "BM25F_COMPONENTS",
        "SAX_COMPONENT_KEY",
        "LegId",
        "parse_leg_id",
        "validate_leg_id",
        "FrozenFeatures",
        "FeatureMap",
        "PARAM_TARGET_FEATURES",
        "PRESENCE_FLAG_OF",
        "FILTER_ENUM_VALUES",
        "normalize_query_text",
        "query_hash_of",
        "platform_token",
        "uri_from_local_path",
        "local_path_from_uri",
        "FeedbackSubmission",
        "FeedbackEvent",
        "FeedbackOutcome",
        "ImpressionItem",
        "ImpressionRecord",
        "AssignmentRecord",
        "FeedbackSink",
        "FeedbackWriteError",
        "assignment_bucket",
        "experiment_id_of",
        "SEGMENT_ID_PATTERN",
        # ADR-0021 (Phase 6): list-field filter, use-case presets, variation search
        "ALL_FILTERABLE_FIELDS",
        "LIST_FILTERABLE_FIELDS",
        "ENTITY_NAME_PATTERN",
        "USECASE_NAME_PATTERN",
        "UseCaseName",
        "FRICTION_BIN_EDGES",
        "MASS_BIN_EDGES_KG",
        "OBJECT_ENTITY_PREFIX",
        "VariationAxis",
        "OutcomeRelation",
        "VariationRequest",
        "ResultShaping",
        "UseCaseExample",
        "UseCasePreset",
        "value_bin",
        "object_entity",
    ):
        assert name in pkg.__all__, name
