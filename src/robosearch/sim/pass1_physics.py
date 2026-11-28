"""Pass 1: headless 500 Hz physics-only episode generation (CLAUDE.md 3.2, 4.2).

L2 (``sim``). ``run_pass1(config, run_id=...)`` turns a :class:`Pass1Config` into a corpus in the
data lake: for each episode ``i`` the Sobol point ``i`` of ``config.run_seed`` is built into an
MJCF (:func:`~robosearch.sim.mjcf_builder.build_scene`), rolled out with the scripted controller
(:mod:`robosearch.sim._pass1.episode`: ``.copy()`` buffers, divergence abort, canonical
channels) and stored as ``model.xml`` + ``telemetry.zarr`` + ``ground_truth.json``; the
:class:`~robosearch.schemas.episode.EpisodeRecord` rows are appended to the Parquet catalog.

Process model (CLAUDE.md 2.3, ADR-0007). The parent plans shards (``shard_size`` consecutive
episodes each) and submits :func:`run_shard` to a ``ProcessPoolExecutor`` with the ``spawn``
context (no ``max_tasks_per_child``: it deadlocks on Python 3.12; Pass 1 creates no renderer).
``workers=0`` runs the same function inline. The parent is the only process that touches the
catalog (batched appends) and the only one that marks shards done.

Resume semantics (CLAUDE.md 2.1). The run manifest (``<data_dir>/runs/<run_id>``) is the shard
ledger. A worker *claims* its shard, simulates (or recovers) every episode, then *releases* it
and returns the rows; the parent appends them to the catalog and only then marks the shard
``done`` with the worker's id. So:

* a finished shard is never redone (``manifest.pending`` skips ``done``);
* if the process dies after a worker wrote episode files but before the rows reached the
  catalog, the shard is not ``done``; on resume each episode whose ``ground_truth.json`` commit
  marker is intact (:func:`~robosearch.sim._pass1.episode.load_committed`) is read back instead
  of re-simulated, and the rows are appended then; an episode with partial or foreign files is
  simulated again and its files are replaced atomically;
* a worker killed mid-shard leaves a stale claim (dead pid / TTL), which counts as an attempt
  (``max_attempts``); an exception in a shard is recorded with ``mark_failed`` and the other
  shards continue (the failed ids are listed in the summary and are retried by the next call);
* on any exception or ``KeyboardInterrupt`` in the parent, rows already received are flushed
  to the catalog and their shards marked done before the exception propagates.

Stored layout (``PASS1_LAYOUT_VERSION``): row 0 of every array is the initial state at
``time == 0.0`` and ``T = n_steps + 1``, so Pass 2 can render frame 0. The version is part of the
run identity and of each ``ground_truth.json`` marker; an episode committed under another layout
is simulated again, never mixed in.

Rerunning a finished run does no work and changes no bytes. ``run_id="latest"`` resumes the
newest run (``<runs_dir>/LATEST``). Resuming with a changed config raises
:class:`~robosearch.storage.run_manifest.ConfigMismatchError`.
"""

from __future__ import annotations

import multiprocessing
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.uri import StorageURI
from robosearch.settings import Settings, get_settings
from robosearch.sim._pass1.config import DEFAULT_DR_SPEC, Pass1Config, load_pass1_config
from robosearch.sim._pass1.episode import (
    ControllerFactory,
    EpisodeJob,
    EpisodeResult,
    StepBuffers,
    load_committed,
    run_episode,
)
from robosearch.sim.episode_ids import check_run_id, episode_id_for
from robosearch.sim.sampler import sample
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.run_manifest import (
    RunManifest,
    create_run,
    default_worker_id,
    new_run_id,
    open_run,
    resolve_run_id,
)

__all__ = [
    "DEFAULT_DR_SPEC",
    "ControllerFactory",
    "EpisodeJob",
    "EpisodeResult",
    "Pass1Config",
    "Pass1Error",
    "Pass1Progress",
    "Pass1Summary",
    "ShardResult",
    "ShardSpec",
    "StepBuffers",
    "episode_jobs",
    "load_pass1_config",
    "plan_shards",
    "run_episode",
    "run_pass1",
    "run_shard",
]

_SPAWN: Final = "spawn"


class Pass1Error(RuntimeError):
    """The worker pool broke (a worker process died); re-run to resume."""


# ----------------------------------------------------------------------------- shard model
@dataclass(frozen=True)
class ShardSpec:
    """Everything a (possibly spawned) worker needs: no parent state, all picklable.

    ``run_dir`` is the local run-manifest directory (an operational file, exempt from the
    StorageURI rule); ``lake_root`` is a URI.
    """

    run_id: str
    run_dir: str
    lake_root: StorageURI
    shard_id: str
    config: Pass1Config
    jobs: tuple[EpisodeJob, ...]


@dataclass(frozen=True)
class ShardResult:
    """A worker's answer. ``records`` are in job order; the parent appends them to the catalog."""

    shard_id: str
    status: Literal["ok", "failed", "skipped"]
    worker: str
    records: tuple[EpisodeRecord, ...] = ()
    recovered: int = 0
    telemetry_bytes: int = 0
    sim_wall_sec: float = 0.0
    error: str | None = None


@dataclass(frozen=True)
class Pass1Progress:
    """Passed to the ``progress`` callback in the parent after each shard result."""

    shards_total: int  # shards planned for this call (pending at the start)
    shards_done: int  # results received OK in this call (flushed to the catalog in batches)
    shards_failed: int
    episodes_done: int
    last_shard_id: str


class Pass1Summary(BaseModel):
    """Outcome of a :func:`run_pass1` call; counts cover the whole run, timing this call only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    n_episodes: int
    shards_total: int
    shards_done: int
    failed_shards: list[str]
    skipped_shards: list[str]
    episodes_done: int
    episodes_run: int  # simulated in this call
    episodes_recovered: int  # read back from committed files in this call
    failures_by_mode: dict[str, int]
    bytes_written: int  # telemetry.zarr bytes of all done episodes
    wall_sec: float
    sec_per_episode: float | None
    episodes_per_hour: float | None
    workers: int


# --------------------------------------------------------------------------------- planning
def episode_jobs(config: Pass1Config) -> list[EpisodeJob]:
    """All episodes of the corpus in index order (pure function of the config)."""
    sampled = sample(config.sampler_spec(), config.n_episodes, config.run_seed, "sobol")
    return [
        EpisodeJob(
            index=s.index,
            episode_id=episode_id_for(config.run_seed, s.index, config.episode_epoch_ms),
            seed=s.episode_seed,
            params=dict(s.params),
        )
        for s in sampled
    ]


def plan_shards(config: Pass1Config, run_id: str, settings: Settings) -> list[ShardSpec]:
    """Consecutive ``config.shard_size`` episodes per shard; ids ``shard-000000`` ..."""
    check_run_id(run_id)
    jobs = episode_jobs(config)
    lake_root = LakePaths.from_settings(settings).root
    run_dir = str(settings.runs_dir / run_id)
    size = config.shard_size
    return [
        ShardSpec(
            run_id=run_id,
            run_dir=run_dir,
            lake_root=lake_root,
            shard_id=f"shard-{start // size:06d}",
            config=config,
            jobs=tuple(jobs[start : start + size]),
        )
        for start in range(0, len(jobs), size)
    ]


# ----------------------------------------------------------------------------------- worker
def run_shard(spec: ShardSpec, controller_factory: ControllerFactory | None = None) -> ShardResult:
    """Claim ``spec.shard_id``, run or recover its episodes, release it, return the rows.

    Top-level and picklable (the worker entry point). Never marks the shard done: the parent does
    that after the catalog append. An ``Exception`` is recorded with ``mark_failed`` and returned
    as ``status="failed"``; any other ``BaseException`` releases the claim (no attempt counted)
    and propagates.
    """
    manifest = open_run(Path(spec.run_dir), max_attempts=spec.config.max_attempts)
    try:
        worker = default_worker_id()
        if not manifest.claim(spec.shard_id, ttl_sec=spec.config.claim_ttl_sec, worker=worker):
            return ShardResult(spec.shard_id, "skipped", worker)
        paths = LakePaths(root=spec.lake_root)
        t0 = time.perf_counter()
        try:
            results: list[EpisodeResult] = []
            for job in spec.jobs:
                done = load_committed(job, paths, run_id=spec.run_id)
                if done is None:
                    done = run_episode(
                        job,
                        spec.config,
                        paths,
                        run_id=spec.run_id,
                        controller_factory=controller_factory,
                    )
                results.append(done)
                manifest.heartbeat(spec.shard_id, worker=worker)
            manifest.release(spec.shard_id, worker=worker)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            manifest.mark_failed(spec.shard_id, error, worker=worker)
            return ShardResult(spec.shard_id, "failed", worker, error=error)
        except BaseException:
            manifest.release(spec.shard_id, worker=worker)
            raise
        return ShardResult(
            shard_id=spec.shard_id,
            status="ok",
            worker=worker,
            records=tuple(r.record for r in results),
            recovered=sum(1 for r in results if r.recovered),
            telemetry_bytes=sum(r.telemetry_bytes for r in results),
            sim_wall_sec=time.perf_counter() - t0,
        )
    finally:
        manifest.close()


# ------------------------------------------------------------------------------ the parent
def _open_manifest(config: Pass1Config, runs_dir: Path, run_id: str | None) -> RunManifest:
    if run_id == "latest":
        run_id = resolve_run_id(runs_dir, "latest")
    elif run_id is not None:
        check_run_id(run_id)  # first: before any path is built from it (RV-1 A-2)
    identity = config.identity()
    if run_id is None:
        run_id = new_run_id()
    run_dir = runs_dir / run_id
    if run_dir.exists():
        return open_run(run_dir, identity, max_attempts=config.max_attempts)
    return create_run(runs_dir, "pass1", identity, run_id=run_id)


@dataclass
class _Parent:
    """Mutable parent-side state: buffered results awaiting a durable catalog append."""

    manifest: RunManifest
    catalog: Catalog
    batch_size: int
    buffered: list[ShardResult] = field(default_factory=lambda: [])
    shards_ok: int = 0
    episodes_run: int = 0
    episodes_recovered: int = 0
    episodes_received: int = 0
    failed: list[str] = field(default_factory=lambda: [])
    skipped: list[str] = field(default_factory=lambda: [])

    def receive(self, result: ShardResult) -> None:
        if result.status == "ok":
            self.shards_ok += 1
            self.episodes_received += len(result.records)
            self.episodes_run += len(result.records) - result.recovered
            self.episodes_recovered += result.recovered
            self.buffered.append(result)
        elif result.status == "failed":
            self.failed.append(result.shard_id)
        else:
            self.skipped.append(result.shard_id)

    def should_flush(self) -> bool:
        return sum(len(r.records) for r in self.buffered) >= self.batch_size

    def flush(self) -> None:
        """Append buffered rows to the catalog (durable), then mark their shards done."""
        if not self.buffered:
            return
        batch, self.buffered = self.buffered, []
        self.catalog.append_episodes([rec for r in batch for rec in r.records])
        for r in batch:
            modes = Counter(rec.failure_mode.value for rec in r.records)
            outputs: dict[str, JsonValue] = {
                "episodes": [rec.episode_id for rec in r.records],
                "failure_modes": dict(modes),
                "telemetry_bytes": r.telemetry_bytes,
                "recovered": r.recovered,
            }
            self.manifest.mark_done(r.shard_id, outputs, worker=r.worker)


def _resolve_workers(config: Pass1Config, settings: Settings) -> int:
    return settings.workers if config.workers is None else config.workers


def _drive(
    todo: list[ShardSpec],
    workers: int,
    parent: _Parent,
    progress: Callable[[Pass1Progress], None] | None,
    controller_factory: ControllerFactory | None,
) -> None:
    total = len(todo)

    def handle(result: ShardResult) -> None:
        parent.receive(result)
        if parent.should_flush():
            parent.flush()
        if progress is not None:
            progress(
                Pass1Progress(
                    shards_total=total,
                    shards_done=parent.shards_ok,
                    shards_failed=len(parent.failed),
                    episodes_done=parent.episodes_received,
                    last_shard_id=result.shard_id,
                )
            )

    if workers == 0:
        for spec in todo:
            handle(run_shard(spec, controller_factory))
        return

    executor = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context(_SPAWN)
    )
    try:
        queue = iter(todo)
        inflight: set[Future[ShardResult]] = set()
        window = max(1, 2 * workers)
        exhausted = False
        while inflight or not exhausted:
            while not exhausted and len(inflight) < window:
                spec = next(queue, None)
                if spec is None:
                    exhausted = True
                    break
                inflight.add(executor.submit(run_shard, spec, controller_factory))
            if not inflight:
                break
            finished, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for future in finished:
                handle(future.result())
    except BrokenProcessPool as exc:
        raise Pass1Error(
            "a Pass 1 worker process died; completed shards are saved, re-run to resume"
        ) from exc
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def run_pass1(
    config: Pass1Config,
    *,
    run_id: str | None = None,
    settings: Settings | None = None,
    progress: Callable[[Pass1Progress], None] | None = None,
    controller_factory: ControllerFactory | None = None,
) -> Pass1Summary:
    """Generate (or resume) the corpus described by ``config`` and return its summary.

    Args:
        config: what to generate (see :class:`Pass1Config`).
        run_id: manifest id; ``None`` creates a new run, ``"latest"`` resumes the newest, an
            existing id resumes it (the config must match), a new id creates it.
        settings: data directories and the default worker count (default ``get_settings()``).
        progress: called in the parent after each shard result; an exception it raises aborts
            the call after flushing the rows already received (the run stays resumable).
        controller_factory: test seam replacing ``make_controller``; with ``workers >= 1`` it must
            be picklable (a module-level callable).

    Raises:
        Pass1Error: a worker process died.
        ConfigMismatchError: ``run_id`` exists with a different config.
    """
    cfg_settings = get_settings() if settings is None else settings
    t0 = time.perf_counter()
    manifest = _open_manifest(config, cfg_settings.runs_dir, run_id)
    try:
        resolved_id = manifest.run_id
        shards = plan_shards(config, resolved_id, cfg_settings)
        ids = [s.shard_id for s in shards]
        pending = set(manifest.pending(ids))
        todo = [s for s in shards if s.shard_id in pending]
        paths = LakePaths.from_settings(cfg_settings)
        parent = _Parent(manifest, Catalog(paths), config.catalog_batch_size)
        workers = _resolve_workers(config, cfg_settings)
        try:
            _drive(todo, workers, parent, progress, controller_factory)
        finally:
            parent.flush()
        outputs = manifest.outputs()
        modes: Counter[str] = Counter()
        done_episodes = 0
        bytes_written = 0
        for out in outputs.values():
            episodes = out.get("episodes")
            if isinstance(episodes, list):
                done_episodes += len(episodes)
            fm = out.get("failure_modes")
            if isinstance(fm, dict):
                for mode, count in fm.items():
                    if isinstance(count, int):
                        modes[mode] += count
            nbytes = out.get("telemetry_bytes")
            if isinstance(nbytes, int):
                bytes_written += nbytes
        wall = time.perf_counter() - t0
        skipped = sorted(parent.skipped)
        failed = [i for i in ids if not manifest.is_done(i) and i not in skipped]
        run = parent.episodes_run
        return Pass1Summary(
            run_id=resolved_id,
            n_episodes=config.n_episodes,
            shards_total=len(ids),
            shards_done=len(outputs),
            failed_shards=failed,
            skipped_shards=skipped,
            episodes_done=done_episodes,
            episodes_run=run,
            episodes_recovered=parent.episodes_recovered,
            failures_by_mode=dict(sorted(modes.items())),
            bytes_written=bytes_written,
            wall_sec=wall,
            sec_per_episode=(wall / run) if run else None,
            episodes_per_hour=(run / wall * 3600.0) if run else None,
            workers=workers,
        )
    finally:
        manifest.close()
