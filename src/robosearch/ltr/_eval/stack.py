"""The real search stack of an evaluation run (what ``api/state.build_default_services`` wires).

Like ``ltr/_collect/stack.open_stack`` (``ltr`` never imports ``api``) but with the three
differences the harness needs, none of which ``open_stack`` can express (it takes no embedder or
reranker hook and always attaches a feature logger):

* the three query-side embedders are built on ``device`` (``cpu`` for the quality runs) and wrapped
  by the replaying cache of ``vectors.py`` (``replay=True``) or left raw (the latency runs time the
  REAL embedding);
* the orchestrator's reranker is :class:`~robosearch.ltr._eval.runner.PoolCapture` (quality runs)
  or whatever the caller injects (latency runs), and no ``FeatureLogger`` is attached to the quality
  runs, so nothing is logged and nothing outside the report directory is written;
* the index backend, the embedders and the DTW attach are built ONCE and shared by every
  orchestrator made with :meth:`EvalStack.make_orchestrator` (the index takes an exclusive writer
  lock and the embedders are heavy).

Router, similar settings, waveform maker, DTW and the index manifest checks are the production ones.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

from robosearch.index.base import IndexBackend
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr._collect.calls import RouterLike, WaveformMaker
from robosearch.ltr._collect.config import CollectConfig
from robosearch.ltr._eval.runner import PoolCapture, SearchLike
from robosearch.ltr._eval.vectors import ReplayImageText, ReplayText, ReplayTS, VectorCache
from robosearch.ltr._labels.queries import read_waveform_source
from robosearch.pipeline._embed.integrity import embedding_options_digest
from robosearch.pipeline._index.sidecar import read_embedding_options_digest
from robosearch.providers.base import ImageTextEmbedder, Provider, TextEmbedder, TSEmbedder
from robosearch.providers.factory import build_provider
from robosearch.schemas import (
    SCHEMA_VERSION,
    IndexManifest,
    ManifestMismatchError,
    feature_spec_hash,
    uri_from_local_path,
)
from robosearch.search._orchestrator.config import ProfilesConfig, SimilarConfig
from robosearch.search.dtw_reranker import DtwReranker, make_dtw_attach
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.query_by_example import ExampleLimits
from robosearch.search.query_router import default_router
from robosearch.search.ranker import Reranker
from robosearch.settings import DeviceChoice, Settings, load_providers_config
from robosearch.storage.lake_paths import LakePaths

__all__ = ["EvalStack", "open_eval_stack"]

_log = logging.getLogger(__name__)
INDEX_MANIFEST_FILE = "index_manifest.json"


@dataclass(eq=False)
class EvalStack:
    """The opened evaluation stack (see the module docstring)."""

    backend: IndexBackend
    text: TextEmbedder
    image: ImageTextEmbedder
    ts: TSEmbedder
    dtw: DtwReranker
    router_: RouterLike
    waveform_maker_: WaveformMaker
    capture_: PoolCapture
    cache: VectorCache
    index_manifest_sha256: str
    closers: list[Callable[[], None]] = field(default_factory=lambda: [])
    profiles_cfg: ProfilesConfig | None = None  # None: the repository's profiles.yaml
    _orchestrators: list[SearchOrchestrator] = field(default_factory=lambda: [])
    main: SearchOrchestrator | None = None

    # ---- StackLike
    @property
    def orchestrator(self) -> SearchLike:
        assert self.main is not None
        return self.main

    @property
    def capture(self) -> PoolCapture:
        return self.capture_

    @property
    def router(self) -> RouterLike:
        return self.router_

    @property
    def similar(self) -> SimilarConfig:
        assert self.main is not None
        return self.main.profiles.similar

    @property
    def waveform_maker(self) -> WaveformMaker | None:
        return self.waveform_maker_

    def make_orchestrator(
        self, reranker: Reranker, *, replay: bool, dtw: DtwReranker | None = None
    ) -> SearchOrchestrator:
        """A new orchestrator over the shared parts (``replay``: the cached query vectors)."""
        text: TextEmbedder = ReplayText(self.text, self.cache) if replay else self.text
        image: ImageTextEmbedder = (
            cast(ImageTextEmbedder, ReplayImageText(self.image, self.cache))
            if replay
            else self.image
        )
        ts: TSEmbedder = cast(TSEmbedder, ReplayTS(self.ts, self.cache)) if replay else self.ts
        orch = SearchOrchestrator(
            self.backend,
            router=default_router(),
            text_embedder=text,
            image_embedder=image,
            ts_embedder=ts,
            reranker=reranker,
            dtw=dtw if dtw is not None else self.dtw,
            profiles=self.profiles_cfg,
        )
        self._orchestrators.append(orch)
        return orch

    def close(self) -> None:
        steps: list[Callable[[], None]] = [o.close for o in self._orchestrators]
        steps += list(reversed(self.closers))
        for step in steps:
            try:
                step()
            except Exception:
                _log.warning("error while closing the evaluation stack", exc_info=True)


def _expected_manifest(stored: IndexManifest) -> IndexManifest:
    return stored.model_copy(
        update={"schema_version": SCHEMA_VERSION, "feature_spec_hash": feature_spec_hash()}
    )


def open_eval_stack(
    settings: Settings,
    cfg: CollectConfig,
    *,
    device: DeviceChoice,
    cache: VectorCache,
    replay: bool,
    episode_ids: Sequence[str] = (),
    profiles: ProfilesConfig | None = None,
) -> EvalStack:
    """Open ``data/index/<cfg.index_name>`` and wire the stack (local, no network).

    Raises ``FileNotFoundError`` for a missing index and ``ManifestMismatchError`` for an index
    built by other code or other embedding options (the checks of ``build_default_services``).
    ``episode_ids`` are prewarmed into the DTW episode cache when ``cfg.dtw_prewarm``. ``profiles``
    replaces the repository's ``profiles.yaml`` for every orchestrator of the stack (a scratch copy
    of a sweep, ``--profiles-config``); ``None`` is the production file.
    """
    index_path = settings.index_dir / cfg.index_name
    manifest_file = index_path / INDEX_MANIFEST_FILE
    if not manifest_file.is_file():
        raise FileNotFoundError(f"no index named {cfg.index_name!r}")
    blob = manifest_file.read_bytes()
    stored = IndexManifest.model_validate_json(blob.decode("utf-8"))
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
    try:
        text = cast(
            TextEmbedder, build_provider("text_embed", providers.get("text_embed"), device=device)
        )
        closers.append(cast(Provider, text).close)
        image = cast(
            ImageTextEmbedder,
            build_provider("video_embed", providers.get("video_embed"), device=device),
        )
        closers.append(cast(Provider, image).close)
        ts = cast(TSEmbedder, build_provider("ts_embed", providers.get("ts_embed"), device=device))
        closers.append(cast(Provider, ts).close)
        dtw = make_dtw_attach(workers=settings.workers)
    except BaseException:
        for closer in reversed(closers):
            try:
                closer()
            except Exception:
                _log.warning("error while releasing a half-built stack", exc_info=True)
        raise
    lake = LakePaths.from_settings(settings)
    if cfg.dtw_prewarm and episode_ids:
        dtw.prewarm(str(lake.telemetry_zarr(e)) for e in episode_ids)
    capture = PoolCapture()
    stack = EvalStack(
        backend=backend,
        text=text,
        image=image,
        ts=ts,
        dtw=dtw,
        router_=default_router(),
        waveform_maker_=WaveformMaker(
            lambda spec: read_waveform_source(lake, spec), _limits(dtw, profiles)
        ),
        capture_=capture,
        cache=cache,
        index_manifest_sha256=hashlib.sha256(blob).hexdigest(),
        closers=closers,
        profiles_cfg=profiles,
    )
    stack.main = stack.make_orchestrator(capture, replay=replay)
    return stack


def _limits(dtw: DtwReranker, profiles: ProfilesConfig | None) -> ExampleLimits:
    from robosearch.search._orchestrator.config import load_profiles_config

    cfg = profiles if profiles is not None else load_profiles_config()
    return ExampleLimits.from_configs(cfg.example, dtw.config)
