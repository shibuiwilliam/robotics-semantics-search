"""Index stage: annotation records -> embeddings -> ``IndexBackend`` (CLAUDE.md 3.2 step 6, 4.5).

L3 (``pipeline``): reads the per-episode annotation records of the lake (``annotator.py``), embeds
every segment through the providers (:class:`~robosearch.pipeline.embedders.EmbeddingStage`),
assembles ``SegmentDocument`` s and feeds them to an ``IndexBackend`` opened through an
``IndexBackendFactory`` (index writes only through the backend). The data lake is the source of
truth (invariant 1): any index is rebuilt by running :func:`index_run` on an empty index
(``rebuild=True`` or a new ``index_name``); there is no other path.

Embedding-space integrity (invariant 12)
    The :class:`~robosearch.schemas.index.IndexManifest` is derived from the pinned providers
    (``vector_specs_from_providers``: ``model@revision``, dims, float16), the schema version and the
    ``FEATURE_SPEC`` hash, checked against the providers with ``check_dims`` and handed to the
    backend factory, which writes ``index_manifest.json`` when it creates the index and refuses to
    open an existing one that differs (:class:`ManifestMismatchError`, nothing is modified). The
    manifest has no field for build options, so those live in the **ledger identity** (below).

Ledger and resume
    Resume state is the stage manifest ``index-<index_name>`` under the runs directory. Its
    identity (:func:`~robosearch.pipeline._index.config.index_identity`) hashes the vector specs,
    ``embedders.yaml`` (pooling mode, text template, window rules), the annotation configuration
    of the records (which includes the VLM on/off switch), the digest of the embedding-affecting
    provider options (``embedding_options_digest``: query/passage prefixes, pooling, max length;
    batch size and device are excluded) and the fed segment types. The same digest is written to
    ``index_build.json`` beside ``index_manifest.json`` (the manifest schema has no field for
    it) so the query side can compare it. Opening an
    index with a different identity raises :class:`IndexBuildMismatchError` ("rebuild"); embedding
    spaces and build options are never mixed. The ledger is also bound to the data lake of the
    stage's settings (ADR-0015): another lake raises the same error, naming the lake. The ledger
    shard of an episode is
    ``<episode_id>@<annotation digest>``, so an episode is skipped exactly when that annotation
    content was fed, and a re-annotated episode is replaced (``delete_episode`` + ``feed``). Per
    episode the ledger advances after the batch holding it was fed (``feed`` is durable and visible
    on return, ADR-0010), so a killed run re-embeds at most the batch in flight; ``feed`` is an
    upsert and the episode is deleted first, so re-feeding is idempotent. A ledger without its
    index (or with fewer documents than it claims) is stale and refused or dropped, never trusted.

Determinism: with deterministic providers the documents are bit-identical across runs (annotation
bytes are canonical, embeddings are pure functions of their input, batch size only regroups rows),
so rebuilding an index yields an identical document set.
"""

from __future__ import annotations

import os
import resource
import sys
import time as _time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from robosearch.index.base import IndexBackend, IndexBackendFactory
from robosearch.index.local_backend import IndexLockedError, LocalIndexBackendFactory
from robosearch.pipeline._index.config import (
    DEFAULT_INDEXER_CONFIG_PATH,
    IndexerConfig,
    index_identity,
    load_indexer_config,
)
from robosearch.pipeline._index.sidecar import (
    SIDECAR_FILE_NAME,
    read_embedding_options_digest,
    write_sidecar,
)
from robosearch.pipeline._index.wipe import drop_orphan_ledger, wipe_index
from robosearch.pipeline._stage import check_name, open_stage_manifest, resolve_source_run
from robosearch.pipeline.embedders import (
    EmbeddersConfig,
    EmbeddingBundle,
    EmbeddingStage,
    SegmentInput,
    check_dims,
    embedding_options_digest,
    load_embedders_config,
)
from robosearch.providers.base import ImageTextEmbedder, Provider, TextEmbedder, TSEmbedder
from robosearch.providers.factory import build_provider
from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.index import SCHEMA_VERSION, IndexManifest
from robosearch.schemas.ltr import feature_spec_hash
from robosearch.schemas.segment import SegmentDocument, SegmentVectors
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import ProvidersConfig, Settings, get_settings
from robosearch.storage.annotation_store import (
    ANNOTATION_LAYOUT_VERSION,
    AnnotationError,
    AnnotationHeader,
    AnnotationRecord,
    AnnotationStore,
    SegmentAnnotation,
)
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.run_manifest import (
    ConfigMismatchError,
    RunManifest,
    default_worker_id,
    lake_identity,
    read_run_summary,
)

__all__ = [
    "DEFAULT_INDEXER_CONFIG_PATH",
    "SIDECAR_FILE_NAME",
    "IndexBuildError",
    "IndexBuildMismatchError",
    "IndexInUseError",
    "IndexLedgerError",
    "IndexReport",
    "IndexerConfig",
    "build_index_manifest",
    "index_run",
    "load_indexer_config",
]

_MANIFEST_FILE: Final[str] = "index_manifest.json"
_EMBED_TASKS: Final[tuple[str, ...]] = ("text_embed", "video_embed", "ts_embed")


class IndexBuildError(RuntimeError):
    """The index cannot be built from the lake as asked (no annotations, mixed annotations)."""


class IndexBuildMismatchError(IndexBuildError):
    """The existing index/ledger was built with another configuration; rebuild instead."""


class IndexInUseError(IndexBuildError):
    """The index is held open by a live writer (this or another process); nothing was changed."""


class IndexLedgerError(IndexBuildError):
    """The resume ledger disagrees with the index it describes; rebuild instead."""


# --------------------------------------------------------------------------------- report
@dataclass
class IndexReport:
    """Outcome of :func:`index_run` (``to_dict`` is JSON-safe)."""

    index_name: str
    run_id: str
    annotation_config_sha256: str
    vector_fields: dict[str, str] = field(default_factory=lambda: {})
    episodes_total: int = 0
    episodes_annotated: int = 0
    not_annotated: int = 0
    indexed: int = 0
    skipped_done: int = 0
    failed: dict[str, str] = field(default_factory=lambda: {})
    busy: list[str] = field(default_factory=lambda: [])
    segments_fed: int = 0
    rejected: int = 0
    errors: list[str] = field(default_factory=lambda: [])
    docs_in_index: int = 0
    vectors_by_field: dict[str, int] = field(default_factory=lambda: {})
    segments_by_type: dict[str, int] = field(default_factory=lambda: {})
    rendered_episodes: int = 0
    unrendered_episodes: int = 0
    embed_reasons: dict[str, int] = field(default_factory=lambda: {})
    embed_sec: float = 0.0
    feed_sec: float = 0.0
    wall_sec: float = 0.0
    index_bytes: int = 0
    peak_rss_mb: float = 0.0
    rebuilt: bool = False

    @property
    def ok(self) -> bool:
        """No episode failed, none is held by another worker and no document was rejected."""
        return not self.failed and not self.busy and self.rejected == 0

    @property
    def segments_per_sec(self) -> float | None:
        return self.segments_fed / self.wall_sec if self.segments_fed and self.wall_sec else None

    def to_dict(self) -> dict[str, object]:
        rate = self.segments_per_sec
        return {
            "index_name": self.index_name,
            "run_id": self.run_id,
            "annotation_config_sha256": self.annotation_config_sha256,
            "vector_fields": dict(self.vector_fields),
            "episodes_total": self.episodes_total,
            "episodes_annotated": self.episodes_annotated,
            "not_annotated": self.not_annotated,
            "indexed": self.indexed,
            "skipped_done": self.skipped_done,
            "failed": dict(sorted(self.failed.items())),
            "busy": sorted(self.busy),
            "segments_fed": self.segments_fed,
            "rejected": self.rejected,
            "errors": list(self.errors),
            "docs_in_index": self.docs_in_index,
            "vectors_by_field": dict(sorted(self.vectors_by_field.items())),
            "segments_by_type": dict(sorted(self.segments_by_type.items())),
            "rendered_episodes": self.rendered_episodes,
            "unrendered_episodes": self.unrendered_episodes,
            "embed_reasons": dict(sorted(self.embed_reasons.items())),
            "embed_sec": round(self.embed_sec, 3),
            "feed_sec": round(self.feed_sec, 3),
            "wall_sec": round(self.wall_sec, 3),
            "segments_per_sec": None if rate is None else round(rate, 2),
            "index_bytes": self.index_bytes,
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "rebuilt": self.rebuilt,
        }


# ---------------------------------------------------------------------------------- helpers
def build_index_manifest(
    stage: EmbeddingStage, *, corpus_name: str, created_at: datetime | None = None
) -> IndexManifest:
    """The manifest of the spaces ``stage`` produces (``model@revision``, dims, float16), the
    schema version and the ``FEATURE_SPEC`` hash; checked against the providers (invariant 12)."""
    manifest = IndexManifest(
        schema_version=SCHEMA_VERSION,
        feature_spec_hash=feature_spec_hash(),
        vector_fields=stage.vector_specs(),
        created_at=created_at if created_at is not None else datetime.now(UTC),
        corpus_name=corpus_name,
    )
    check_dims(stage.provider_infos(), manifest)
    return manifest


def _input_of(a: SegmentAnnotation) -> SegmentInput:
    return SegmentInput(
        segment_id=a.segment_id,
        episode_id=a.episode_id,
        start_sec=a.start_sec,
        end_sec=a.end_sec,
        robot_model=a.params.robot_model,
        task_type=a.params.task_type,
        auto_caption_en=a.auto_caption_en,
        phase_label=None if a.phase_label is None else a.phase_label.value,
        segment_type=a.segment_type.value,
    )


def _stale_reason(header: AnnotationHeader, ep: EpisodeRecord) -> str | None:
    """Why the stored annotation of ``ep`` must not be indexed (``None`` = usable)."""
    if header.episode_id != ep.episode_id:
        return "stale annotation: the record names another episode; re-run annotate"
    if (
        header.layout_version != ANNOTATION_LAYOUT_VERSION
        or header.segment_schema_version != SCHEMA_VERSION
    ):
        return "stale annotation: layout or schema version changed"
    if header.rendered != ep.rendered:
        return "stale annotation: the rendered flag changed; re-run annotate"
    if header.run_id != ep.run_id:
        return "stale annotation: the record belongs to another run; re-run annotate"
    return None


def _dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


def _peak_rss_mb() -> float:
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak / (1024.0 * 1024.0) if sys.platform == "darwin" else peak / 1024.0


def _shard_id(episode_id: str, digest: str) -> str:
    return f"{episode_id}@{digest[:16]}"


def _typed[T](provider: Provider, protocol: type[T], task: str) -> T:
    if not isinstance(provider, protocol):
        raise TypeError(f"the {task} provider does not implement {protocol.__name__}")
    return provider


@dataclass
class _Pending:
    episode_id: str
    shard_id: str
    header: AnnotationHeader
    rendered: bool


# ------------------------------------------------------------------------------------ stage
def index_run(
    run_id: str,
    *,
    index_name: str,
    settings: Settings | None = None,
    config: IndexerConfig | None = None,
    backend_factory: IndexBackendFactory | None = None,
    providers: Mapping[str, Provider] | None = None,
    providers_config: ProvidersConfig | None = None,
    embedders_config: EmbeddersConfig | None = None,
    rebuild: bool = False,
    episode_ids: Sequence[str] | None = None,
    progress: Callable[[str, str], None] | None = None,
) -> IndexReport:
    """Embed and feed the annotated episodes of ``run_id`` into ``data/index/<index_name>/``.

    Args:
        run_id: the Pass 1 run whose annotated catalog episodes are indexed (``"latest"`` = the
            newest Pass 1 run).
        index_name: name of the index directory under ``settings.index_dir`` (several runs may be
            fed into one index as long as their annotation configuration is the same).
        settings: data directories and device (default ``get_settings()``).
        config: stage options (default ``configs/pipeline/indexer.yaml``).
        backend_factory: opens/creates the index (default: ``LocalIndexBackendFactory()``;
            injectable for tests and the Vespa backend, ``VespaIndexBackendFactory()``). Both need
            a ``file://`` URI. A rebuild wipes through the factory's ``reset`` when it has one.
            Use different index names per backend: the ledger is keyed by the name.
        providers: ``task -> provider`` for ``text_embed``, ``ts_embed`` and (when video embedding
            is enabled) ``video_embed``. Injected providers are the caller's to close; when a task
            is missing it is built from the providers config (and closed here).
        providers_config: the providers configuration (default ``settings.load_providers()``);
            builds the missing providers and supplies the embedding-affecting ``extra`` options
            (prefixes, pooling, max length) whose digest is part of the index identity.
        embedders_config: how segments are embedded (default ``configs/pipeline/embedders.yaml``;
            ``video.enabled: false`` skips the image embedder entirely).
        rebuild: reset the index and delete its ledger first and build from scratch (use after
            changing a model, a revision or an embedding option).
        episode_ids: restrict the episodes considered (resume / tests).
        progress: ``progress(episode_id, status)`` after each episode, ``status`` one of
            ``indexed`` / ``skipped_done`` / ``failed`` / ``busy`` / ``not_annotated``.

    Returns:
        An :class:`IndexReport` (``ok`` is False if any episode failed or any document was
        rejected by the backend).

    Raises:
        ValueError: invalid ``run_id`` / ``index_name``, no episodes of the run in the catalog, or
            the index directory belongs to another backend (nothing is removed).
        IndexUnavailableError: a server-backed index (Vespa) cannot be reached or reset.
        IndexBuildError: the run has no annotation records (run annotate first) or they come from
            several annotation configurations.
        ManifestMismatchError: the existing index has other embedding spaces (invariant 12).
        IndexBuildMismatchError: the existing ledger was built with another configuration or
            for another data lake.
        IndexLedgerError: the ledger claims more documents than the index holds.
        IndexInUseError: ``rebuild=True`` but a live writer holds the index (nothing is wiped).
    """
    t0 = _time.perf_counter()
    cfg_settings = get_settings() if settings is None else settings
    cfg = load_indexer_config() if config is None else config
    check_name(index_name, "index name")
    resolved = resolve_source_run(cfg_settings.runs_dir, run_id)
    lake = LakePaths.from_settings(cfg_settings)
    store = AnnotationStore(lake)

    episodes = Catalog(lake).query_episodes(run_id=resolved)
    if episode_ids is not None:
        wanted = set(episode_ids)
        episodes = [e for e in episodes if e.episode_id in wanted]
    elif not episodes:
        raise ValueError(f"no episodes of run {resolved!r} in the catalog")

    # -- which episodes have an annotation, and from which annotation configuration
    headers: dict[str, AnnotationHeader] = {}
    stale: dict[str, str] = {}
    for ep in episodes:
        header = store.peek(ep.episode_id)
        if header is None:
            continue
        reason = _stale_reason(header, ep)
        if reason is not None:
            stale[ep.episode_id] = reason
        else:
            headers[ep.episode_id] = header
    if not headers:
        raise IndexBuildError(
            f"run {resolved!r} has no usable annotation records ({len(stale)} stale): "
            "run the annotate stage first"
        )
    shas = {h.annotation_config_sha256 for h in headers.values()}
    if len(shas) != 1:
        raise IndexBuildError(
            f"the annotation records of run {resolved!r} come from {len(shas)} different "
            "annotation configurations; re-run the annotate stage so they agree"
        )
    annotation_sha = next(iter(shas))

    report = IndexReport(
        index_name=index_name,
        run_id=resolved,
        annotation_config_sha256=annotation_sha,
        episodes_total=len(episodes),
        episodes_annotated=len(headers) + len(stale),
        not_annotated=len(episodes) - len(headers) - len(stale),
        failed=dict(stale),
        rebuilt=rebuild,
    )

    emb_cfg = load_embedders_config() if embedders_config is None else embedders_config
    owned: list[Provider] = []
    try:
        provided = dict(providers or {})
        providers_cfg = providers_config
        for task in _EMBED_TASKS:
            if task in provided or (task == "video_embed" and not emb_cfg.video.enabled):
                continue
            if providers_cfg is None:
                providers_cfg = cfg_settings.load_providers()
            built = build_provider(task, providers_cfg.get(task), device=cfg_settings.device)
            owned.append(built)
            provided[task] = built
        if providers_cfg is None:
            providers_cfg = cfg_settings.load_providers()
        text = _typed(provided["text_embed"], TextEmbedder, "text_embed")
        ts = _typed(provided["ts_embed"], TSEmbedder, "ts_embed")
        image = (
            _typed(provided["video_embed"], ImageTextEmbedder, "video_embed")
            if emb_cfg.video.enabled
            else None
        )
        with EmbeddingStage.from_providers(
            text_embedder=text, ts_embedder=ts, image_embedder=image, lake=lake, config=emb_cfg
        ) as stage:
            _run(
                report,
                stage=stage,
                lake=lake,
                store=store,
                episodes_rendered={e.episode_id: e.rendered for e in episodes},
                headers=headers,
                settings=cfg_settings,
                cfg=cfg,
                emb_cfg=emb_cfg,
                options_sha256=embedding_options_digest(providers_cfg),
                backend_factory=backend_factory,
                progress=progress,
            )
    finally:
        for provider in owned:
            provider.close()
    report.wall_sec = _time.perf_counter() - t0
    report.peak_rss_mb = _peak_rss_mb()
    return report


def _run(
    report: IndexReport,
    *,
    stage: EmbeddingStage,
    lake: LakePaths,
    store: AnnotationStore,
    episodes_rendered: Mapping[str, bool],
    headers: Mapping[str, AnnotationHeader],
    settings: Settings,
    cfg: IndexerConfig,
    emb_cfg: EmbeddersConfig,
    options_sha256: str,
    backend_factory: IndexBackendFactory | None,
    progress: Callable[[str, str], None] | None,
) -> None:
    index_path = settings.index_dir / report.index_name
    ledger_id = f"index-{report.index_name}"
    ledger_dir = settings.runs_dir / ledger_id
    manifest = build_index_manifest(stage, corpus_name=report.run_id)  # may raise: nothing deleted
    report.vector_fields = {
        v.field: f"{v.provider}:{v.model}@{v.revision} ({v.dims}d {v.dtype.value})"
        for v in manifest.vector_fields
    }
    identity = index_identity(
        index_name=report.index_name,
        schema_version=manifest.schema_version,
        feature_spec_hash=manifest.feature_spec_hash,
        vector_fields=manifest.vector_fields,
        embedders=emb_cfg,
        annotation_config_sha256=report.annotation_config_sha256,
        config=cfg,
        embedding_options_sha256=options_sha256,
    )
    factory = LocalIndexBackendFactory() if backend_factory is None else backend_factory
    orphan_ledger = False
    if report.rebuilt:
        try:
            wipe_index(index_path, ledger_dir, factory)  # refuses another backend's index
        except IndexLockedError as exc:
            raise IndexInUseError(
                f"index {report.index_name!r} is open in another writer (a running build or "
                "server); nothing was wiped: stop it and retry the rebuild"
            ) from exc
    elif not (index_path / _MANIFEST_FILE).exists():
        orphan_ledger = True  # dropped below, once the factory has accepted the location
    else:
        recorded = read_embedding_options_digest(index_path)
        if recorded is not None and recorded != options_sha256:
            raise IndexBuildMismatchError(
                f"index {report.index_name!r} was embedded with other embedding options "
                "(query/document prefixes, pooling or max length changed); pass rebuild=True to "
                "re-embed and rebuild it from the data lake"
            )
    backend = factory(uri_from_local_path(index_path), manifest, create=True)  # may raise
    try:
        if orphan_ledger:
            drop_orphan_ledger(ledger_dir)  # a ledger is meaningless without its index
        try:
            ledger = open_stage_manifest(
                settings.runs_dir,
                "index",
                ledger_id,
                identity,
                max_attempts=cfg.max_attempts,
                settings=settings,
            )
        except ConfigMismatchError as exc:
            if read_run_summary(ledger_dir).meta.lake_sha256 != lake_identity(settings):
                raise IndexBuildMismatchError(
                    f"index {report.index_name!r} was built from another data lake "
                    "(ROBOSEARCH_LAKE_URI differs from the one it was built with); use another "
                    "index name, or pass rebuild=True to rebuild it from the current lake"
                ) from exc
            raise IndexBuildMismatchError(
                f"index {report.index_name!r} was built with another configuration (embedding "
                "options, annotation configuration or fed segment types changed); pass "
                "rebuild=True to rebuild it from the data lake"
            ) from exc
        write_sidecar(index_path, options_sha256)
        try:
            feeder = _Feeder(
                report=report,
                backend=backend,
                ledger=ledger,
                stage=stage,
                manifest=manifest,
                lake=lake,
                store=store,
                cfg=cfg,
                progress=progress,
            )
            feeder.run(headers, episodes_rendered)
        finally:
            ledger.close()
        report.docs_in_index = backend.count()
    finally:
        backend.close()
    report.index_bytes = _dir_bytes(index_path)


@dataclass
class _Feeder:
    """Embeds and feeds the pending episodes batch by batch, advancing the ledger per episode."""

    report: IndexReport
    backend: IndexBackend
    ledger: RunManifest
    stage: EmbeddingStage
    manifest: IndexManifest
    lake: LakePaths
    store: AnnotationStore
    cfg: IndexerConfig
    progress: Callable[[str, str], None] | None
    worker: str = field(default_factory=default_worker_id)
    reasons: Counter[str] = field(default_factory=lambda: Counter[str]())
    vectors: Counter[str] = field(default_factory=lambda: Counter[str]())
    by_type: Counter[str] = field(default_factory=lambda: Counter[str]())

    def emit(self, episode_id: str, status: str) -> None:
        if self.progress is not None:
            self.progress(episode_id, status)

    def run(self, headers: Mapping[str, AnnotationHeader], rendered: Mapping[str, bool]) -> None:
        report, ledger = self.report, self.ledger
        order = sorted(headers)
        shards = {eid: _shard_id(eid, headers[eid].digest) for eid in order}
        pending_ids = set(ledger.pending(shards.values()))
        outputs = ledger.outputs()
        claimed = 0
        for sid in shards.values():
            if sid in pending_ids:
                continue
            n = outputs.get(sid, {}).get("segments")
            if isinstance(n, int):
                claimed += n
        if self.backend.count() < claimed:
            raise IndexLedgerError(
                f"the ledger of index {report.index_name!r} records {claimed} fed segments but "
                f"the index holds {self.backend.count()}; pass rebuild=True to rebuild it"
            )
        todo: list[_Pending] = []
        for eid in order:
            if shards[eid] in pending_ids:
                todo.append(_Pending(eid, shards[eid], headers[eid], rendered.get(eid, False)))
            elif ledger.is_done(shards[eid]):
                report.skipped_done += 1
                self.emit(eid, "skipped_done")
            else:  # exhausted, or claimed by a live worker
                report.busy.append(eid)
                self.emit(eid, "busy")
        for eid in rendered:
            if eid not in headers:
                self.emit(eid, "not_annotated")

        size = self.cfg.episodes_per_batch
        for a in range(0, len(todo), size):
            window = todo[a : a + size]
            batch: list[_Pending] = []
            for p in window:
                if ledger.claim(p.shard_id, ttl_sec=self.cfg.claim_ttl_sec, worker=self.worker):
                    batch.append(p)
                else:
                    report.busy.append(p.episode_id)
                    self.emit(p.episode_id, "busy")
            if not batch:
                continue
            try:
                self._feed_batch(batch)
            except Exception as exc:
                text = f"{type(exc).__name__}: {exc}"
                for p in batch:
                    if not ledger.is_done(p.shard_id):
                        ledger.mark_failed(p.shard_id, text, worker=self.worker)
                        report.failed[p.episode_id] = text[:300]
                        self.emit(p.episode_id, "failed")
            except BaseException:
                for p in batch:
                    if not ledger.is_done(p.shard_id):
                        ledger.release(p.shard_id, worker=self.worker)
                raise
        report.embed_reasons = dict(self.reasons)
        report.vectors_by_field = dict(self.vectors)
        report.segments_by_type = dict(self.by_type)

    def _load(self, batch: list[_Pending]) -> list[tuple[_Pending, AnnotationRecord]]:
        """Read and filter the records of the batch; unreadable ones are failed individually."""
        types = set(self.cfg.segment_types)
        out: list[tuple[_Pending, AnnotationRecord]] = []
        for p in batch:
            try:
                got = self.store.read_with_digest(p.episode_id)
                if got is None:
                    raise AnnotationError("annotation record vanished")
                record, digest = got
                if digest != p.header.digest:
                    raise AnnotationError("annotation record changed while indexing")
            except AnnotationError as exc:
                self.ledger.mark_failed(p.shard_id, f"AnnotationError: {exc}", worker=self.worker)
                self.report.failed[p.episode_id] = str(exc)[:300]
                self.emit(p.episode_id, "failed")
                continue
            kept = tuple(s for s in record.segments if s.segment_type in types)
            if not kept:  # nothing of this episode is fed under this configuration
                self.ledger.mark_done(
                    p.shard_id,
                    {"segments": 0, "annotation_sha256": p.header.digest},
                    worker=self.worker,
                )
                self.report.indexed += 1
                self.emit(p.episode_id, "indexed")
                continue
            out.append((p, record.model_copy(update={"segments": kept})))
        return out

    def _feed_batch(self, batch: list[_Pending]) -> None:
        report = self.report
        records = self._load(batch)
        if not records:
            return
        inputs = [_input_of(s) for _, rec in records for s in rec.segments]
        t_embed = _time.perf_counter()
        bundles = self.stage.embed(inputs)
        report.embed_sec += _time.perf_counter() - t_embed
        by_id: dict[str, EmbeddingBundle] = {b.segment_id: b for b in bundles}

        docs: list[SegmentDocument] = []
        for _, rec in records:
            vecs: dict[str, SegmentVectors] = {}
            for s in rec.segments:
                bundle = by_id[s.segment_id]
                check_dims(bundle, self.manifest)
                vecs[s.segment_id] = bundle.to_segment_vectors()
                self.vectors.update(bundle.vectors().keys())
                self.reasons.update(f"{r.field}:{r.code}" for r in bundle.reasons)
            docs.extend(rec.to_documents(self.lake, vecs))

        t_feed = _time.perf_counter()
        for p, _ in records:
            self.backend.delete_episode(p.episode_id)  # replace, never merge changed segment sets
        feed = self.backend.feed(docs)
        report.feed_sec += _time.perf_counter() - t_feed
        report.segments_fed += feed.n_docs
        report.rejected += feed.n_failed
        room = max(0, self.cfg.max_reported_errors - len(report.errors))
        report.errors.extend(feed.errors[:room])
        if feed.n_failed:
            text = f"backend rejected {feed.n_failed} document(s)"
            for p, _ in records:
                self.ledger.mark_failed(p.shard_id, text, worker=self.worker)
                report.failed[p.episode_id] = text
                self.emit(p.episode_id, "failed")
            return
        for p, rec in records:
            self.ledger.mark_done(
                p.shard_id,
                {"segments": len(rec.segments), "annotation_sha256": p.header.digest},
                worker=self.worker,
            )
            report.indexed += 1
            if p.rendered:
                report.rendered_episodes += 1
            else:
                report.unrendered_episodes += 1
            self.by_type.update(s.segment_type.value for s in rec.segments)
            self.emit(p.episode_id, "indexed")
