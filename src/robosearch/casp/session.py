"""The corpus session of a CaSP run (ADR-0024 D-3, D-4, D-5, D-13): one open corpus.

:func:`open_session` wires the data plane every system of the evaluation shares (the same
orchestrator configuration for B1, B4, P and O, D-13):

* the **local index** (opened by ``cli_casp`` through the injected ``open_index``: ``casp`` never
  imports an index implementation, contract C15) with its manifest. The local backend has a single
  writer (``writer.lock``); a held index is :class:`IndexBusyError` (exit code 7 of the CLI);
* the **query-side embedders** built through ``providers.factory`` and pinned to the CPU device
  (replay and result digests need a fixed device, D-5), or none (``with_embedders=False``: the
  vector legs are skipped and the registry says so);
* the **orchestrator** with the injected reranker, which ``cli_casp`` builds from the serving
  wiring with ``logger=None`` (D-3: a CaSP search appends nothing to the feature log); when the
  promoted LTR pointers are absent the identity reranker is used and the fact is part of the
  options hash of the manifest pins;
* the **read-only catalog** (:class:`ReadOnlyCatalog`: three read methods, no ``Catalog`` object is
  reachable from a policy), the run-scoped episode snapshot (pinned by count and sha256), the
  :class:`~robosearch.casp.structure.IndexStructureReader` and the :class:`~.host.SearchHost`;
* the **pins** of the corpus (index manifest file sha256, catalog run id, corpus fingerprint read
  from the stored build report, else ``"not computed"``).

``new_env(meter)`` gives one :class:`~robosearch.casp.sdk.SdkEnv` per task; ``close`` releases the
orchestrator, the embedders, the reranker and the index (idempotent). Imports: ``schemas``,
``settings``, ``storage``, ``providers.base`` / ``providers.factory``, ``search`` and the rest of
``casp``; never ``ltr``, ``api`` or an index implementation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Final, Literal, Protocol, Self, cast, runtime_checkable

from robosearch.casp.host import OrchestratorLike, SearchHost
from robosearch.casp.registry import GeneratorConfig
from robosearch.casp.runtime_dir import (
    EnvFactory,
    ExecutionConfig,
    ReplayEnv,
    RunDirectory,
    build_pins,
)
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.sdk import SdkEnv
from robosearch.casp.sdk.retrieval import make_nms_hook
from robosearch.casp.structure import IndexStructureReader
from robosearch.schemas import (
    DEFAULT_OBSERVATION_TOKEN_CAP,
    Budget,
    CapabilityRegistry,
    EpisodeRecord,
    EvidencePins,
    IndexManifest,
    ManifestPins,
    RangeFilter,
    TaskRecord,
    canonical_json_bytes,
)
from robosearch.settings import DeviceChoice, ProvidersConfig, Settings, load_providers_config

if TYPE_CHECKING:
    from robosearch.index.base import IndexBackend
    from robosearch.providers.base import (
        ImageTextEmbedder,
        PolicyGenerator,
        StructuredLLM,
        TextEmbedder,
        TSEmbedder,
    )
    from robosearch.search.orchestrator import SearchOrchestrator
    from robosearch.search.ranker import Reranker

__all__ = [
    "CORPUS_FINGERPRINT_NOT_COMPUTED",
    "CaspSession",
    "DriverContext",
    "DriverReport",
    "GeneratorPins",
    "IndexBusyError",
    "OpenedIndex",
    "PrepareRequest",
    "ReadOnlyCatalog",
    "RerankerChoice",
    "SessionError",
    "SystemNotImplementedError",
    "open_session",
    "options_digest",
    "read_corpus_fingerprint",
]

CORPUS_FINGERPRINT_NOT_COMPUTED: Final[str] = "not computed"
"""The pin when no stored build report carries a fingerprint (a weaker pin, and it says so)."""
INDEX_BUSY_MESSAGE: Final[str] = "index busy: stop the API server or the agent run"
_EMBEDDER_TASKS: Final[tuple[str, str, str]] = ("text_embed", "video_embed", "ts_embed")


class SessionError(RuntimeError):
    """The session could not be opened (a manifest or configuration problem, scrubbed text)."""


class IndexBusyError(SessionError):
    """The local index is held by another process (the single writer lock). ``cli_casp`` exits 7."""

    def __init__(self, message: str = INDEX_BUSY_MESSAGE) -> None:
        super().__init__(message)


@runtime_checkable
class _Closable(Protocol):
    def close(self) -> None: ...


@dataclass(frozen=True)
class OpenedIndex:
    """What the injected ``open_index`` returns: the open backend, its manifest and the sha256 of
    the manifest FILE (the ``index_manifest_hash`` pin; the gold manifest pins the same value)."""

    backend: IndexBackend
    manifest: IndexManifest
    manifest_sha256: str
    closers: tuple[Callable[[], None], ...] = ()


@dataclass(frozen=True)
class RerankerChoice:
    """The reranker of the orchestrator and how it was chosen.

    ``reranker=None`` is the identity reranker (the orchestrator default). ``reranker_id`` is the
    canonical text that goes into the options hash (served model versions per profile, or
    ``identity``); ``fallback`` says the promoted LTR pointers were absent or unusable and the
    identity reranker was used instead; ``note`` is a scrubbed one-line reason.
    """

    reranker: Reranker | None
    reranker_id: str
    fallback: bool = False
    note: str | None = None


IndexOpener = Callable[[], OpenedIndex]
RerankerBuilder = Callable[["IndexBackend"], RerankerChoice]


class ReadOnlyCatalog:
    """The read side of a catalog: ``get_episode``, ``query_episodes``, ``count_episodes``.

    A policy host holds this facade, never the write-capable ``Catalog`` (ADR-0024 D-3): there is
    no append, delete or segment-table method to reach.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _CatalogRead) -> None:
        self._inner = inner

    def get_episode(self, episode_id: str) -> EpisodeRecord | None:
        return self._inner.get_episode(episode_id)

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> Sequence[EpisodeRecord]:
        return self._inner.query_episodes(filters, run_id=run_id, rendered=rendered, limit=limit)

    def count_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
    ) -> int:
        return self._inner.count_episodes(filters, run_id=run_id, rendered=rendered)


class _CatalogRead(Protocol):
    def get_episode(self, episode_id: str) -> EpisodeRecord | None: ...

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> Sequence[EpisodeRecord]: ...

    def count_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
    ) -> int: ...


def read_corpus_fingerprint(settings: Settings, corpus_run_id: str) -> str:
    """The stored build fingerprint of the corpus (``<data_dir>/corpora/<run_id>.json``,
    ``report.fingerprint``), else :data:`CORPUS_FINGERPRINT_NOT_COMPUTED`. Nothing is computed."""
    path = settings.data_dir / "corpora" / f"{corpus_run_id}.json"
    try:
        raw = cast("object", json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return CORPUS_FINGERPRINT_NOT_COMPUTED
    if not isinstance(raw, dict):
        return CORPUS_FINGERPRINT_NOT_COMPUTED
    report = cast("dict[str, object]", raw).get("report")
    if not isinstance(report, dict):
        return CORPUS_FINGERPRINT_NOT_COMPUTED
    fingerprint = cast("dict[str, object]", report).get("fingerprint")
    if isinstance(fingerprint, str) and fingerprint:
        return fingerprint
    return CORPUS_FINGERPRINT_NOT_COMPUTED


# ------------------------------------------------------------------------------- the session
@dataclass
class CaspSession:
    """One open corpus for a CaSP run (build it with :func:`open_session`)."""

    index_name: str
    corpus_run_id: str
    seed: int
    device: str
    budget: Budget
    manifest: IndexManifest
    orchestrator: SearchOrchestrator
    host: SearchHost
    catalog: ReadOnlyCatalog
    structure: IndexStructureReader
    evidence_pins: EvidencePins
    reranker: RerankerChoice
    embedders: bool
    snapshot_count: int
    snapshot_sha256: str
    observation_token_cap: int = DEFAULT_OBSERVATION_TOKEN_CAP
    _closers: list[Callable[[], None]] = field(default_factory=lambda: [], repr=False)
    _closed: bool = field(default=False, repr=False)

    # ------------------------------------------------------------------ environments
    def new_env(
        self,
        meter: BudgetMeter | None = None,
        *,
        trace_id: str = "casp-trace",
        seed: int | None = None,
    ) -> SdkEnv:
        """A fresh run-scoped :class:`SdkEnv` (own snapshot read, own structure cache).

        ``meter`` defaults to a :class:`BudgetMeter` of the session budget. The env carries the
        host (``search`` and ``similar``), the corpus pins and the Temporal IoU NMS hook.
        """
        if self._closed:
            raise SessionError("the session is closed")
        used = meter if meter is not None else BudgetMeter(self.budget)
        return SdkEnv.open(
            self.catalog,
            self.structure,
            run_id=self.corpus_run_id,
            host=self.host,
            meter=used,
            seed=self.seed if seed is None else seed,
            pins=self.evidence_pins,
            trace_id=trace_id,
            nms=make_nms_hook(),
            observation_token_cap=self.observation_token_cap,
        )

    def manifest_pins(
        self,
        *,
        registry_sha256: str,
        prompt_version: str,
        model_id: str,
        options_sha256: str,
        partition_id: str,
        model_revision: str | None = None,
    ) -> ManifestPins:
        """The pins of a run manifest: the corpus side from this session, the rest as given."""
        env = self.new_env()
        return build_pins(
            env,
            registry_sha256=registry_sha256,
            prompt_version=prompt_version,
            model_id=model_id,
            options_sha256=options_sha256,
            partition_id=partition_id,
            embedder_device=self.device,
            model_revision=model_revision,
            seed=self.seed,
        )

    def replay_factory(self, overrides: Mapping[str, object] | None = None) -> EnvFactory:
        """An ``EnvFactory`` for ``replay_run``: the env of the stored seed over THIS corpus and the
        pins it actually has.

        The corpus side (index hash, catalog run id, corpus fingerprint, snapshot count and sha256,
        interpreter, device) always comes from the session; the generator side (prompt, model,
        partition) is copied from the stored pins; ``overrides`` replaces named pins with the
        actual current values (the registry sha256 and the options hash the caller recomputed), so
        a differing one is refused by name.
        """
        extra = dict(overrides or {})

        def factory(stored: ManifestPins, meter: BudgetMeter) -> ReplayEnv:
            env = self.new_env(meter, seed=stored.seed)
            actual = build_pins(
                env,
                registry_sha256=stored.registry_sha256,
                prompt_version=stored.prompt_version,
                model_id=stored.model_id,
                options_sha256=stored.options_sha256,
                partition_id=stored.partition_id,
                embedder_device=self.device,
                model_revision=stored.model_revision,
                seed=stored.seed,
            )
            if extra:
                actual = actual.model_copy(update=extra)
            return ReplayEnv(env=env, pins=actual)

        return factory

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        """Close the orchestrator, the embedders, the reranker and the index (idempotent)."""
        if self._closed:
            return
        self._closed = True
        closers, self._closers = self._closers, []
        for closer in reversed(closers):
            try:
                closer()
            except Exception:  # one failing closer must not leak the others (the lock!)
                continue

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _build_embedders(
    providers: ProvidersConfig, device: DeviceChoice
) -> tuple[TextEmbedder, ImageTextEmbedder, TSEmbedder, list[Callable[[], None]]]:
    from robosearch.providers.factory import build_provider

    built: list[object] = []
    closers: list[Callable[[], None]] = []
    try:
        for task in _EMBEDDER_TASKS:
            provider = build_provider(task, providers.get(task), device=device)
            built.append(provider)
            closers.append(provider.close)
    except BaseException:
        for closer in reversed(closers):
            try:
                closer()
            except Exception:
                continue
        raise
    return (
        cast("TextEmbedder", built[0]),
        cast("ImageTextEmbedder", built[1]),
        cast("TSEmbedder", built[2]),
        closers,
    )


def open_session(
    settings: Settings,
    *,
    index_name: str,
    run_id: str,
    budget: Budget,
    seed: int,
    open_index: IndexOpener,
    build_reranker: RerankerBuilder,
    device: str = "cpu",
    with_embedders: bool = True,
    providers: ProvidersConfig | None = None,
    catalog: _CatalogRead | None = None,
    observation_token_cap: int = DEFAULT_OBSERVATION_TOKEN_CAP,
    corpus_fingerprint: str | None = None,
) -> CaspSession:
    """Open the corpus ``index_name`` for the catalog run ``run_id`` and wire the data plane.

    ``open_index`` and ``build_reranker`` are injected by ``cli_casp`` (the index implementation and
    the serving reranker live above ``casp``); ``open_index`` raises :class:`IndexBusyError` when
    the index is held by another process and the manifest errors of the backend factory
    (``ManifestMismatchError``, a hard error) pass through. ``providers`` defaults to
    ``settings.providers_config_path``; ``catalog`` defaults to the lake's catalog (read through
    :class:`ReadOnlyCatalog` either way). Nothing is left open when this raises.
    """
    if device != "cpu":
        raise SessionError("CaSP runs pin the embedders to the CPU device (ADR-0024 D-5)")
    opened = open_index()
    closers: list[Callable[[], None]] = [*reversed(opened.closers), opened.backend.close]
    try:
        embedders = None
        if with_embedders:
            config = providers or load_providers_config(settings.providers_config_path)
            text, image, ts, embed_closers = _build_embedders(config, DeviceChoice.CPU)
            closers.extend(embed_closers)
            embedders = (text, image, ts)
        choice = build_reranker(opened.backend)
        if isinstance(choice.reranker, _Closable):
            closers.append(choice.reranker.close)

        from robosearch.search.orchestrator import SearchOrchestrator

        orchestrator = SearchOrchestrator(
            opened.backend,
            text_embedder=None if embedders is None else embedders[0],
            image_embedder=None if embedders is None else embedders[1],
            ts_embedder=None if embedders is None else embedders[2],
            reranker=choice.reranker,
        )
        closers.append(orchestrator.close)

        if catalog is None:
            from robosearch.storage.catalog import Catalog
            from robosearch.storage.lake_paths import LakePaths

            catalog = Catalog(LakePaths(root=settings.lake_root_uri))
        read_only = ReadOnlyCatalog(catalog)
        fingerprint = (
            corpus_fingerprint
            if corpus_fingerprint is not None
            else read_corpus_fingerprint(settings, run_id)
        )
        pins = EvidencePins(
            index_manifest_hash=opened.manifest_sha256,
            catalog_run_id=run_id,
            corpus_fingerprint=fingerprint,
        )
        structure = IndexStructureReader(opened.backend)
        host = SearchHost(
            cast("OrchestratorLike", orchestrator),
            index_name=index_name,
            pins=pins,
            embedders_available=embedders is not None,
        )
        session = CaspSession(
            index_name=index_name,
            corpus_run_id=run_id,
            seed=seed,
            device=device,
            budget=budget,
            manifest=opened.manifest,
            orchestrator=orchestrator,
            host=host,
            catalog=read_only,
            structure=structure,
            evidence_pins=pins,
            reranker=choice,
            embedders=embedders is not None,
            snapshot_count=0,
            snapshot_sha256="",
            observation_token_cap=observation_token_cap,
            _closers=closers,
        )
        probe = session.new_env()  # the ONE snapshot read that pins count and sha256
        session.snapshot_count = probe.snapshot.count
        session.snapshot_sha256 = probe.snapshot.sha256
        return session
    except BaseException:
        for closer in reversed(closers):
            try:
                closer()
            except Exception:
                continue
        raise


def options_digest(options: Mapping[str, object]) -> str:
    """sha256 of the canonical JSON of generation and wiring options (a pin of the partition)."""
    return hashlib.sha256(canonical_json_bytes(dict(options))).hexdigest()


# ------------------------------------------------------------------------ system drivers
# The interface of the evaluation systems (ADR-0024 D-9, D-13): B1, B4, P and O. ``cli_casp`` owns
# the two registries ``SYSTEM_PREPARE`` and ``SYSTEM_DRIVERS``; the later tasks (P8-G1a for P,
# P8-B3a for B1 and B4) implement these two callables in ``casp/`` and plug them in there.
@dataclass(frozen=True)
class GeneratorPins:
    """The generator-side identity of a system, known BEFORE the corpus is opened.

    ``model_slug`` and ``prompt_version`` are the first two parts of the partition id (lower-case
    ``[a-z0-9.-]``; ``oracle`` and ``oracle-hand-written`` for system O, the slug of the model id
    and ``casp-gen-v1`` for P); ``options`` are the generation options (decoding, repair rounds,
    ``max_new_tokens``, mode ...) that go into the options hash together with the session wiring
    (reranker, embedders, device) and the budget profile.
    """

    model_slug: str
    model_id: str
    prompt_version: str
    options: Mapping[str, object]
    model_revision: str | None = None


@dataclass(frozen=True)
class PrepareRequest:
    """What ``SYSTEM_PREPARE[system]`` gets: it validates its own inputs (a missing policy file,
    an unavailable model) and returns :class:`GeneratorPins`; it opens nothing heavy."""

    system: str
    tasks: tuple[TaskRecord, ...]
    config_dir: Path
    generator: GeneratorConfig
    mock: bool
    policies_dir: Path | None = None
    policy_generator: PolicyGenerator | None = None
    """The generator of the systems P and B4 (built by ``cli_casp`` from the ``casp_gen`` row, or
    the mock tier); ``None`` for B1 and O. Prepare reads only its ``info``, never calls it."""
    ablations: tuple[str, ...] = ()
    """Ablation switches of system P (``A1`` workspace off, ``A8`` repair off); part of the
    generation options, so a changed set is a new partition (the CaSP rule)."""
    index_name: str | None = None
    """The index the run opens (the SDK reference, hence the B4 prompt, is rendered for it);
    ``None``: ``generator.index_name``."""
    task_params: bool = False
    """System B4 only: show the structured ``params`` of the task (the supplementary variant,
    D-099); part of the generation options, so a new partition."""


@dataclass(frozen=True)
class DriverContext:
    """What ``SYSTEM_DRIVERS[system]`` gets: the open corpus, the run directory and the tasks.

    The driver runs every task of ``tasks`` that has no stored result yet (``run_dir.read_result``;
    a re-run of the same ``run_id`` resumes), for each one: build the meter and the env
    (``session.new_env(meter, trace_id=...)``), emit the ``objective`` trace event, store the cell
    (``run_dir.write_cell``), call ``execute_policy`` with ``execution`` limits, store the result
    and the cost (``write_result``, ``append_cost``) and close the trace sink. It checks
    ``run_dir.stop_requested()`` between tasks and reports ``stopped=True`` when it halted early.
    ``raw_budgets`` holds the frozen per-task request of the task file (``llm_calls_max`` ...).
    """

    system: str
    session: CaspSession
    run_dir: RunDirectory
    tasks: tuple[TaskRecord, ...]
    execution: ExecutionConfig
    registry: CapabilityRegistry
    generator: GeneratorConfig
    config_dir: Path
    language: Literal["en", "ja"]
    mock: bool
    progress: Callable[[str], None]
    policies_dir: Path | None = None
    raw_budgets: Mapping[str, Mapping[str, float]] = field(default_factory=lambda: {})
    policy_generator: PolicyGenerator | None = None
    structured_llm: StructuredLLM | None = None
    """System B4 talks JSON through this; when ``None`` the driver wraps ``policy_generator``
    (the same weights as P: equal tuning effort, D-9 rule 5)."""
    ablations: tuple[str, ...] = ()
    abandoned_wait_sec: float = 10.0
    task_params: bool = False
    """System B4 only (the supplementary variant, see ``PrepareRequest.task_params``)."""


@dataclass(frozen=True)
class DriverReport:
    """What a driver returns: counts for the run summary (no result content)."""

    executed: int
    skipped_resumed: int
    stopped: bool = False
    notes: tuple[str, ...] = ()
    abandoned_threads: int = 0
    """Worker threads of a primitive abandoned at its deadline that still run when the driver
    stopped (0: none). A driver stops, never starts another search, while this would be above 0:
    the orchestrator and the index are not thread-safe."""


class SystemNotImplementedError(RuntimeError):
    """The system is registered but its driver is built by a later task (``cli_casp`` exits 2)."""
