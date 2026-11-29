"""Embedding-space integrity (invariant 12): provider infos and vectors against the manifest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from robosearch.providers.base import ProviderInfo
from robosearch.schemas.errors import ManifestMismatchError
from robosearch.schemas.index import (
    VECTOR_FIELD_TO_TASK,
    IndexManifest,
    VectorDType,
    VectorFieldManifest,
)
from robosearch.schemas.segment import SegmentVectors
from robosearch.settings import ProvidersConfig

if TYPE_CHECKING:
    from robosearch.pipeline.embedders import EmbeddingBundle

__all__ = [
    "EMBEDDING_OPTION_KEYS",
    "check_dims",
    "embedding_options_digest",
    "vector_specs_from_providers",
]

_FIELD_ORDER = tuple(SegmentVectors.model_fields)


def vector_specs_from_providers(
    infos: Mapping[str, ProviderInfo], dtype: VectorDType = VectorDType.float16
) -> tuple[VectorFieldManifest, ...]:
    """Manifest vector specs (what ``pipeline/indexer.py`` writes) from ``field -> ProviderInfo``.

    ``field`` is a ``SegmentVectors`` field. Each provider must carry a pinned ``revision`` and
    ``dims`` (invariant 12) and, when ``info.task`` is set, serve the task that
    ``VECTOR_FIELD_TO_TASK`` assigns to the field. Output order is the ``SegmentVectors`` field
    order, so the manifest is deterministic.
    """
    unknown = sorted(set(infos) - set(_FIELD_ORDER))
    if unknown:
        raise ValueError(f"unknown vector fields: {unknown}")
    specs: list[VectorFieldManifest] = []
    for field in _FIELD_ORDER:
        info = infos.get(field)
        if info is None:
            continue
        expected_task = VECTOR_FIELD_TO_TASK[field]
        if info.task is not None and info.task != expected_task:
            raise ValueError(
                f"{field}: provider serves task {info.task!r}, expected {expected_task!r}"
            )
        if info.dims is None:
            raise ValueError(f"{field}: provider reports no dims")
        if not info.revision:
            raise ValueError(f"{field}: provider reports no pinned revision (invariant 12)")
        specs.append(
            VectorFieldManifest(
                field=field,
                provider=info.provider,
                model=info.model,
                revision=info.revision,
                dims=info.dims,
                dtype=dtype,
            )
        )
    return tuple(specs)


def check_dims(
    subject: EmbeddingBundle | Mapping[str, ProviderInfo], manifest: IndexManifest
) -> None:
    """Raise :class:`ManifestMismatchError` unless ``subject`` matches ``manifest``.

    * ``Mapping[field, ProviderInfo]`` (the providers about to embed): per field the provider,
      model, revision and dims must equal the manifest entry, and the set of fields must be
      identical in both directions (a manifest field without provider, or a provider without
      manifest field, is a mismatch).
    * :class:`EmbeddingBundle` (one embedded segment): every present vector must have the
      manifest dims and dtype ``float16`` per the field's manifest dtype; a vector whose field
      the manifest does not list is a mismatch, and so is a manifest field that the bundle
      cannot hold but must (``text_emb`` / ``motion_sensor_emb_canonical`` are always present).
    """
    by_field = {v.field: v for v in manifest.vector_fields}
    diffs: list[str] = []
    if isinstance(subject, Mapping):
        for field in sorted(set(by_field) | set(subject)):
            spec, info = by_field.get(field), subject.get(field)
            if spec is None:
                diffs.append(f"{field}: provider configured but the manifest has no such field")
                continue
            if info is None:
                diffs.append(f"{field}: manifest field has no provider")
                continue
            if info.provider != spec.provider:
                diffs.append(f"{field}: provider {info.provider!r} != manifest {spec.provider!r}")
            if info.model != spec.model:
                diffs.append(f"{field}: model {info.model!r} != manifest {spec.model!r}")
            if info.revision != spec.revision:
                diffs.append(f"{field}: revision {info.revision!r} != manifest {spec.revision!r}")
            if info.dims != spec.dims:
                diffs.append(f"{field}: dims {info.dims} != manifest {spec.dims}")
    else:
        present = subject.vectors()
        for field, vec in present.items():
            spec = by_field.get(field)
            if spec is None:
                diffs.append(f"{field}: vector present but the manifest has no such field")
                continue
            if vec.shape != (spec.dims,):
                diffs.append(f"{field}: shape {tuple(vec.shape)} != manifest dims ({spec.dims},)")
            if vec.dtype.name != spec.dtype.value:
                diffs.append(f"{field}: dtype {vec.dtype.name} != manifest {spec.dtype.value}")
        for field in ("text_emb", "motion_sensor_emb_canonical"):
            if field not in by_field:
                diffs.append(f"{field}: required field missing from the manifest")
    if diffs:
        raise ManifestMismatchError(diffs)


EMBEDDING_OPTION_KEYS: Final[Mapping[str, tuple[str, ...]]] = {
    "text_embed": ("backend", "pooling", "query_prefix", "document_prefix", "max_seq_length"),
    "video_embed": ("query_prefix", "document_prefix", "text_max_length", "text_padding"),
    "ts_embed": ("window_len", "sample_rate_hz", "channels"),
}
"""Whitelist of the provider ``extra`` options that change the VALUES of an embedding.

Everything else (``batch_size``, ``allow_download``, ``dtype``, ``artifact`` paths, ...) only
changes how fast or where the vectors are computed, never what they are, and is deliberately
excluded: tuning a batch size must not force a re-embed. A new embedding-affecting option in a
provider must be added here (the provider rule of CLAUDE.md 9.2)."""


def embedding_options_digest(
    options: ProvidersConfig | Mapping[str, Mapping[str, object]],
) -> str:
    """Stable SHA-256 hex of the whitelisted embedding-affecting provider ``extra`` options.

    ``options`` is either the :class:`~robosearch.settings.ProvidersConfig` or a plain
    ``task -> extra mapping`` (tasks ``text_embed``, ``video_embed``, ``ts_embed``; other tasks and
    missing tasks are ignored). Only the keys of :data:`EMBEDDING_OPTION_KEYS` count; the digest is
    independent of key order and of non-whitelisted options. The index writer stores it beside
    ``index_manifest.json`` and in its ledger identity, and the query side recomputes it from its
    own providers config, so prefixes/pooling/max length of the query embedder and of the indexed
    documents cannot silently diverge (invariant 12). Pure: no I/O.

    Raises:
        TypeError: a whitelisted option holds a value that is not JSON-serialisable.
    """
    if isinstance(options, ProvidersConfig):
        extras: Mapping[str, Mapping[str, object]] = {
            task: options.get(task).extra for task in EMBEDDING_OPTION_KEYS
        }
    else:
        extras = options
    selected: dict[str, dict[str, object]] = {}
    for task, keys in EMBEDDING_OPTION_KEYS.items():
        extra = extras.get(task)
        if extra is None:
            continue
        picked = {k: extra[k] for k in keys if k in extra}
        if picked:
            selected[task] = picked
    payload = json.dumps(selected, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
