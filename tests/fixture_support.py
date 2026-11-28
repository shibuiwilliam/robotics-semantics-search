"""Loaders and helpers for the committed contract fixtures (``tests/fixtures``).

Importable as ``tests.fixture_support``. Everything here is read-only with respect to
``tests/fixtures``; use :func:`materialize_fixture_lake` to obtain a private, writable copy whose
``file://`` pointers resolve to real files.

URIs in the committed fixtures use the placeholder root :data:`PLACEHOLDER_ROOT` because a
``file://`` URI must be absolute and the checkout location differs per machine.
:func:`rebase_uris` rewrites them using ``uri_from_local_path`` / ``local_path_from_uri``.
Some pointers can never resolve (see :data:`DANGLING_POINTER_KINDS`).
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import pytest
from pydantic import JsonValue

from robosearch.schemas import (
    CandidatePayload,
    EpisodeRecord,
    FeatureLog,
    IndexManifest,
    ParsedSearchPlan,
    QueryLogRecord,
    SegmentDocument,
    local_path_from_uri,
    uri_from_local_path,
)
from robosearch.schemas.uri import is_local, parse_storage_uri

FIXTURE_ROOT: Final[Path] = Path(__file__).resolve().parent / "fixtures"

PLACEHOLDER_ROOT: Final[str] = "file:///fixture-lake"
"""Storage root baked into every persisted URI of the committed fixtures (must equal the
generator's ``PLACEHOLDER_ROOT``; a unit test checks that)."""

DANGLING_POINTER_KINDS: Final[dict[str, str]] = {
    "mjcf_uri": "MJCF files are not shipped; EpisodeRecord.mjcf_uri never resolves.",
    "video_wrist_uri": "MP4 files are not shipped; wrist video pointers never resolve.",
    "video_third_person_uri": "MP4 files are not shipped; third-person video pointers dangle.",
    "zarr_uri": "Only the first episode (the one with ground_truth.json) has a telemetry.zarr; "
    "the zarr_uri of the other two episodes' segments never resolves.",
}
"""Pointer kinds that do not resolve after :func:`materialize_fixture_lake` (field name ->
reason). :func:`dangling_pointers` lists the concrete URIs."""

URI_BEARING_FILES: Final[tuple[str, ...]] = (
    "catalog/episodes.json",
    "catalog/segments.json",
    "payloads.json",
    "logs/query_log.json",
)
"""Fixture JSON files that contain ``file://`` pointers (rewritten on materialization)."""

# Environment variables stripped for every test by the autouse fixture in ``tests/conftest.py``.
QUERY_VECTORS_REL: Final[str] = "logs/query_vectors.json"
"""Lake-relative location of the file ``QueryLogRecord.query_vectors_ref`` resolves to."""

STRIPPED_EXACT_ENV: Final[tuple[str, ...]] = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "HF_TOKEN",
)
STRIPPED_ENV_PREFIX: Final[str] = "ROBOSEARCH_"


# ---------------------------------------------------------------------------------- loaders


def _read_json(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def load_episodes(root: Path = FIXTURE_ROOT) -> list[EpisodeRecord]:
    return [EpisodeRecord.model_validate(d) for d in _read_json(root, "catalog/episodes.json")]


def load_segments(root: Path = FIXTURE_ROOT) -> list[SegmentDocument]:
    return [SegmentDocument.model_validate(d) for d in _read_json(root, "catalog/segments.json")]


def load_plans(root: Path = FIXTURE_ROOT) -> dict[str, ParsedSearchPlan]:
    """File stem -> plan, e.g. ``"waveform_motif"``."""
    return {
        p.stem: ParsedSearchPlan.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted((root / "plans").glob("*.json"))
    }


def load_plan_queries(root: Path = FIXTURE_ROOT) -> dict[str, str | None]:
    """File stem -> natural-language query that motivates the plan (None for by-example)."""
    data: dict[str, str | None] = _read_json(root, "plan_queries.json")
    return data


def load_index_manifest(root: Path = FIXTURE_ROOT) -> IndexManifest:
    return IndexManifest.model_validate(_read_json(root, "index_manifest.json"))


def load_query_log(root: Path = FIXTURE_ROOT) -> QueryLogRecord:
    """The single logged query (hybrid JA text + waveform); ``query_vectors_ref`` is a URI."""
    return QueryLogRecord.model_validate(_read_json(root, "logs/query_log.json"))


def load_feature_logs(root: Path = FIXTURE_ROOT) -> list[FeatureLog]:
    """Three ``FeatureLog`` rows of the logged query's candidates."""
    return [FeatureLog.model_validate(d) for d in _read_json(root, "logs/feature_logs.json")]


def load_payloads(root: Path = FIXTURE_ROOT) -> list[CandidatePayload]:
    """Three hydrated ``CandidatePayload`` (same candidates as the feature logs, same order)."""
    return [CandidatePayload.model_validate(d) for d in _read_json(root, "payloads.json")]


def load_query_vectors(root: Path = FIXTURE_ROOT) -> dict[str, list[float]]:
    """``QueryVectorKey`` value -> query vector, the file ``query_vectors_ref`` points at."""
    data: dict[str, Any] = _read_json(root, QUERY_VECTORS_REL)
    vectors: dict[str, list[float]] = data["vectors"]
    return vectors


def real_zarr_path(root: Path = FIXTURE_ROOT) -> Path:
    """The single shipped ``telemetry.zarr`` (episode A)."""
    found = sorted(root.glob("episodes/*/telemetry.zarr"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected exactly one telemetry.zarr under {root}: {found}")
    return found[0]


def load_ground_truth(root: Path = FIXTURE_ROOT) -> dict[str, Any]:
    """Planted-behaviour sidecar of the shipped Zarr episode."""
    path = real_zarr_path(root).parent / "ground_truth.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


# ---------------------------------------------------------------------------------- URIs


def _root_uri(root: Path | str) -> str:
    """Placeholder replacement root as a validated URI without a trailing slash.

    A trailing slash on a string root is normalised away (``s3://b/lake/`` -> ``s3://b/lake``)
    before validation; a root that has no path left (``s3://b/``, ``file:///``) raises
    ``ValueError``.
    """
    if isinstance(root, Path):
        return uri_from_local_path(root.resolve())
    normalised = root.rstrip("/") if "://" in root else root
    try:
        return parse_storage_uri(normalised)
    except ValueError as exc:
        raise ValueError(
            f"invalid fixture root {root!r}: it needs a scheme and a non-empty path ({exc})"
        ) from exc


def rebase_uris(value: JsonValue, root: Path | str) -> JsonValue:
    """Replace the placeholder root in every string of a JSON-like value.

    ``root`` is a local directory (``Path``, converted with ``uri_from_local_path``) or a
    storage URI such as ``s3://bucket/lake``. Strings outside the placeholder root (including
    other URIs) are untouched; every rewritten string is re-validated as a ``StorageURI``.
    """
    new_root = _root_uri(root)
    return _rebase(value, new_root)


def _rebase(value: JsonValue, new_root: str) -> JsonValue:
    if isinstance(value, str):
        if value == PLACEHOLDER_ROOT or value.startswith(PLACEHOLDER_ROOT + "/"):
            return parse_storage_uri(new_root + value[len(PLACEHOLDER_ROOT) :])
        return value
    if isinstance(value, list):
        return [_rebase(v, new_root) for v in value]
    if isinstance(value, dict):
        return {k: _rebase(v, new_root) for k, v in value.items()}
    return value


def _iter_strings(value: JsonValue) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for v in value:
            yield from _iter_strings(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_strings(v)


def materialize_fixture_lake(dest: Path) -> Path:
    """Copy the fixture tree to ``dest`` and rewrite URIs so ``file://`` pointers resolve there.

    Returns the resolved lake root. ``zarr_uri`` of the shipped episode now points at a real
    ``telemetry.zarr``; the pointer kinds in :data:`DANGLING_POINTER_KINDS` still do not
    resolve (:func:`dangling_pointers` lists them).
    """
    dest = dest.resolve()
    shutil.copytree(FIXTURE_ROOT, dest, dirs_exist_ok=True)
    for rel in URI_BEARING_FILES:
        path = dest / rel
        doc: JsonValue = json.loads(path.read_text(encoding="utf-8"))
        rebased = rebase_uris(doc, dest)
        path.write_text(
            json.dumps(rebased, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return dest


def dangling_pointers(lake: Path) -> list[str]:
    """Sorted, de-duplicated ``file://`` URIs in the lake's catalog that do not exist on disk."""
    out: set[str] = set()
    for rel in URI_BEARING_FILES:
        doc: JsonValue = json.loads((lake / rel).read_text(encoding="utf-8"))
        for text in _iter_strings(doc):
            if (
                text.startswith("file://")
                and is_local(text)
                and not local_path_from_uri(text).exists()
            ):
                out.add(text)
    return sorted(out)


# ---------------------------------------------------------------------------------- environment


def isolate_environment(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    """Hermetic environment: no credentials, offline model hubs, data dir under ``data_dir``.

    Strips every ``ROBOSEARCH_*`` variable and the API keys in :data:`STRIPPED_EXACT_ENV`,
    FORCES ``HF_HUB_OFFLINE=1`` / ``TRANSFORMERS_OFFLINE=1``, sets ``ROBOSEARCH_DATA_DIR`` and
    sets ``ROBOSEARCH_ENV_FILE=""`` (set-but-empty means "no env file") so a repo ``.env`` can
    never leak into a test. The empty value is set AFTER the strip.
    Used by the autouse fixture in ``tests/conftest.py`` (which also clears the settings cache).
    """
    for key in list(os.environ):
        if key.startswith(STRIPPED_ENV_PREFIX) or key in STRIPPED_EXACT_ENV:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("ROBOSEARCH_ENV_FILE", "")
    # The heavy-job lock is machine-wide (not under data_dir): keep tests off the real one.
    monkeypatch.setenv("ROBOSEARCH_HEAVY_LOCK", str(data_dir.parent / "heavy-lock" / "heavy.lock"))
