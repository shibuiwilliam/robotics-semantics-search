"""The real search stack of a collection run (what ``api/state.build_default_services`` wires).

``ltr`` never imports ``api`` (L6), so the wiring of ``build_default_services`` is repeated here
with
the two differences of a collection run: the DTW hook is attached (with a prewarmed episode cache)
and
the reranker is the L5 :class:`LTRReranker` in LOG-ONLY mode over a :class:`FeatureLogger` rooted at
the run's own log root. Everything else is production: the same index (opened with the exclusive
writer lock and the same manifest / embedding-options checks), the same three query-side embedders,
the same router, ``configs/search/profiles.yaml`` and ``configs/search/dtw.yaml``.

Closing order matters: :meth:`Stack.close_logging` closes the reranker (flushes pending rows) and
then
the logger; the index and the embedders stay open for the verification step; :meth:`Stack.close`
releases everything.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, cast

from robosearch.index.base import IndexBackend
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr._collect.calls import RouterLike, SearchLike, WaveformMaker
from robosearch.ltr._collect.config import CollectConfig
from robosearch.ltr._labels.queries import read_waveform_source
from robosearch.ltr.feature_logger import FeatureLogger
from robosearch.ltr.ranker import LTRReranker, RankerConfig
from robosearch.pipeline._embed.integrity import embedding_options_digest
from robosearch.pipeline._index.sidecar import read_embedding_options_digest
from robosearch.providers.base import ImageTextEmbedder, Provider, TextEmbedder, TSEmbedder
from robosearch.providers.factory import build_provider
from robosearch.schemas import (
    SCHEMA_VERSION,
    IndexManifest,
    ManifestMismatchError,
    SegmentDocument,
    feature_spec_hash,
    uri_from_local_path,
)
from robosearch.search._orchestrator.config import SimilarConfig
from robosearch.search.dtw_reranker import DtwReranker, make_dtw_attach
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.query_by_example import ExampleLimits
from robosearch.search.query_router import default_router
from robosearch.settings import Settings, load_providers_config
from robosearch.storage.lake_paths import LakePaths

__all__ = ["Stack", "StackLike", "open_stack"]

_log = logging.getLogger(__name__)
INDEX_MANIFEST_FILE = "index_manifest.json"


class StackLike(Protocol):
    """What :func:`collect_frames` needs from a stack (the real :class:`Stack` or a test fake)."""

    @property
    def orchestrator(self) -> SearchLike: ...
    @property
    def reranker(self) -> LTRReranker: ...
    @property
    def logger(self) -> FeatureLogger: ...
    @property
    def router(self) -> RouterLike: ...
    @property
    def similar(self) -> SimilarConfig: ...
    @property
    def waveform_maker(self) -> WaveformMaker | None: ...
    @property
    def log_root(self) -> Path: ...

    def fetch(self, segment_ids: Sequence[str]) -> Sequence[SegmentDocument]: ...
    def recall_settings(self) -> dict[str, dict[str, int]]: ...
    def close_logging(self) -> None: ...
    def close(self) -> None: ...


@dataclass(eq=False)
class Stack:
    """The opened collection stack (see the module docstring)."""

    backend: IndexBackend
    orchestrator_: SearchOrchestrator
    reranker_: LTRReranker
    logger_: FeatureLogger
    dtw: DtwReranker
    router_: RouterLike
    waveform_maker_: WaveformMaker
    root: Path
    closers: list[Callable[[], None]] = field(default_factory=lambda: [])
    _logging_closed: bool = False

    @property
    def orchestrator(self) -> SearchLike:
        return self.orchestrator_

    @property
    def reranker(self) -> LTRReranker:
        return self.reranker_

    @property
    def logger(self) -> FeatureLogger:
        return self.logger_

    @property
    def router(self) -> RouterLike:
        return self.router_

    @property
    def similar(self) -> SimilarConfig:
        return self.orchestrator_.profiles.similar

    @property
    def waveform_maker(self) -> WaveformMaker | None:
        return self.waveform_maker_

    @property
    def log_root(self) -> Path:
        return self.root

    def fetch(self, segment_ids: Sequence[str]) -> Sequence[SegmentDocument]:
        return self.backend.fetch(list(segment_ids))

    def recall_settings(self) -> dict[str, dict[str, int]]:
        """``{profile: {recall_k, fuse_top_n, dtw_top_n}}`` of the orchestrator's profiles
        config."""
        from robosearch.schemas import RankingProfile

        out: dict[str, dict[str, int]] = {}
        for profile in RankingProfile:
            s = self.orchestrator_.profiles.get(profile)
            out[profile.value] = {
                "recall_k": s.recall_k,
                "fuse_top_n": s.fuse_top_n,
                "dtw_top_n": s.dtw_top_n,
            }
        return out

    def close_logging(self) -> None:
        """Close the reranker (flush pending rows) and then the logger. Idempotent."""
        if self._logging_closed:
            return
        self._logging_closed = True
        self.reranker_.close()
        self.logger_.close()

    def close(self) -> None:
        steps: list[Callable[[], None]] = [
            self.orchestrator_.close,
            self.close_logging,
            *reversed(self.closers),
        ]
        for step in steps:
            try:
                step()
            except Exception:
                _log.warning("error while closing the collection stack", exc_info=True)


def _expected_manifest(stored: IndexManifest) -> IndexManifest:
    return stored.model_copy(
        update={"schema_version": SCHEMA_VERSION, "feature_spec_hash": feature_spec_hash()}
    )


def open_stack(
    settings: Settings,
    cfg: CollectConfig,
    log_root: Path,
    *,
    episode_ids: Sequence[str] = (),
) -> Stack:
    """Open ``data/index/<cfg.index_name>`` and wire the collection stack (local, no network).

    ``episode_ids`` are prewarmed into the DTW episode cache when ``cfg.dtw_prewarm``. Raises
    ``FileNotFoundError`` for a missing index and ``ManifestMismatchError`` when the index was
    written by other code or other embedding options (the checks of ``build_default_services``).
    """
    index_path = settings.index_dir / cfg.index_name
    manifest_file = index_path / INDEX_MANIFEST_FILE
    if not manifest_file.is_file():
        raise FileNotFoundError(f"no index named {cfg.index_name!r}")
    stored = IndexManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    providers = load_providers_config(settings.providers_config_path)
    recorded = read_embedding_options_digest(index_path)
    if recorded is not None and recorded != embedding_options_digest(providers):
        raise ManifestMismatchError(
            ["the embedding-affecting provider options differ from those the index was built with"]
        )
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(index_path), _expected_manifest(stored)
    )
    closers: list[Callable[[], None]] = [backend.close]
    logger: FeatureLogger | None = None
    reranker: LTRReranker | None = None
    orchestrator: SearchOrchestrator | None = None
    try:
        text = cast(
            TextEmbedder,
            build_provider("text_embed", providers.get("text_embed"), device=settings.device),
        )
        closers.append(cast(Provider, text).close)
        image = cast(
            ImageTextEmbedder,
            build_provider("video_embed", providers.get("video_embed"), device=settings.device),
        )
        closers.append(cast(Provider, image).close)
        ts = cast(
            TSEmbedder,
            build_provider("ts_embed", providers.get("ts_embed"), device=settings.device),
        )
        closers.append(cast(Provider, ts).close)
        dtw = make_dtw_attach(workers=settings.workers)
        logger = FeatureLogger(log_root)
        reranker = LTRReranker(models=None, logger=logger, config=RankerConfig(log_only=True))
        router = default_router()
        orchestrator = SearchOrchestrator(
            backend,
            router=router,
            text_embedder=text,
            image_embedder=image,
            ts_embedder=ts,
            reranker=reranker,
            dtw=dtw,
        )
    except BaseException:
        for closer in (
            *([orchestrator.close] if orchestrator is not None else []),
            *([reranker.close] if reranker is not None else []),
            *([logger.close] if logger is not None else []),
            *reversed(closers),
        ):
            try:
                closer()
            except Exception:
                _log.warning("error while releasing a half-built stack", exc_info=True)
        raise
    lake = LakePaths.from_settings(settings)
    if cfg.dtw_prewarm and episode_ids:
        dtw.prewarm(str(lake.telemetry_zarr(e)) for e in episode_ids)
    maker = WaveformMaker(
        lambda spec: read_waveform_source(lake, spec),
        ExampleLimits.from_configs(orchestrator.profiles.example, dtw.config),
    )
    return Stack(
        backend=backend,
        orchestrator_=orchestrator,
        reranker_=reranker,
        logger_=logger,
        dtw=dtw,
        router_=router,
        waveform_maker_=maker,
        root=log_root,
        closers=closers,
    )
