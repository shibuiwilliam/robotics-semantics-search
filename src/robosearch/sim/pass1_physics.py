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

ER-planned corpora (ADR-0023 A-22, ``Pass1Config.er_plan``). A slot whose accepted plan record is
absent produces no episode and is listed under ``no_plan`` in its shard's outputs; a shard is
marked done all the same, so the plan stage must have finished before an ER-planned Pass 1 starts
(a plan that arrives later is executed by a run with a new run id).

Rerunning a finished run does no work and changes no bytes. ``run_id="latest"`` resumes the
newest run (``<runs_dir>/LATEST``). Resuming with a changed config raises
:class:`~robosearch.storage.run_manifest.ConfigMismatchError`.

Physics backends (ADR-0018). ``config.physics_backend`` selects the engine
(:mod:`robosearch.sim._engine`); the reference is CPU MuJoCo and its stored bytes do not depend
on the seam. For any other backend the parent runs a preflight BEFORE it writes anything: every
distinct ``(robot_model, target_object)`` scene of the corpus is compiled and offered to
``engine.unsupported``, and every episode id is checked for a commit marker of another backend.
A refused scene raises :class:`~robosearch.schemas.errors.UnsupportedPhysicsError`, a foreign
marker :class:`PhysicsBackendConflictError`; episodes are never skipped. Each process holds one
engine per shard; MJX defaults to ``workers=0`` because every spawned worker would recompile.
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
from robosearch.schemas.errors import UnsupportedPhysicsError
from robosearch.schemas.physics import PhysicsBackend
from robosearch.schemas.uri import StorageURI
from robosearch.settings import Settings, get_settings
from robosearch.sim import _engine
from robosearch.sim._pass1.config import DEFAULT_DR_SPEC, Pass1Config, load_pass1_config
from robosearch.sim._pass1.episode import (
    ControllerFactory,
    EpisodeJob,
    EpisodeResult,
    PhysicsBackendConflictError,
    StepBuffers,
    committed_backend,
    compile_job_scene,
    load_committed,
    run_episode,
)
from robosearch.sim._pass1.er_plan import resolve_job_plan
from robosearch.sim.base import PhysicsEngine
from robosearch.sim.episode_ids import check_run_id, episode_id_for
from robosearch.sim.sampler import sample
from robosearch.sim.scenario import plan_scenario_episodes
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
    "PhysicsBackendConflictError",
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
    StorageURI rule); ``lake_root`` is a URI. ``jax_cache_dir`` is the local XLA compilation
    cache of the MJX backend (``None`` for the reference).
    """

    run_id: str
    run_dir: str
    lake_root: StorageURI
    shard_id: str
    config: Pass1Config
    jobs: tuple[EpisodeJob, ...]
    jax_cache_dir: str | None = None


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
    no_plan: tuple[str, ...] = ()  # ER-planned corpus: slots without an accepted plan (no episode)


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
    """All episodes of the corpus in index order (pure function of the config).

    A scenario corpus (``scenario_mix`` set) is planned by
    :func:`~robosearch.sim.scenario.plan_scenario_episodes` (ADR-0021 D-6); a legacy corpus
    samples the DR spec exactly as before.
    """
    if config.scenario_mix is not None:
        return [
            EpisodeJob(index=p.index, episode_id=p.episode_id, seed=p.seed, params=dict(p.params))
            for p in plan_scenario_episodes(config)
        ]
    sampled = sample(config.sampler_spec(), config.n_episodes, config.run_seed, "sobol")
    return [
        EpisodeJob(
            index=s.index,
            episode_id=episode_id_for(config.run_seed, s.index, config.effective_episode_epoch_ms),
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
    jax_cache_dir = (
        None if config.physics_backend is PhysicsBackend.mujoco else str(settings.jax_cache_dir)
    )
    return [
        ShardSpec(
            run_id=run_id,
            run_dir=run_dir,
            lake_root=lake_root,
            shard_id=f"shard-{start // size:06d}",
            config=config,
            jobs=tuple(jobs[start : start + size]),
            jax_cache_dir=jax_cache_dir,
        )
        for start in range(0, len(jobs), size)
    ]


# ---------------------------------------------------------------------- engine, preflight
def _open_engine(config: Pass1Config, jax_cache_dir: Path | None) -> PhysicsEngine:
    return _engine.create_engine(config.physics_backend, jax_cache_dir=jax_cache_dir)


def _preflight(config: Pass1Config, engine: PhysicsEngine, paths: LakePaths) -> None:
    """Refuse a corpus the engine cannot generate, before anything is written (ADR-0018).

    Compiles one scene per distinct ``(robot_model, target_object)`` among all sampled jobs and
    collects ``engine.unsupported``; then looks for episodes of the corpus already committed by
    another backend. Nothing is simulated and nothing is written.

    Raises:
        UnsupportedPhysicsError: one ``"<robot>/<object>: <code>: <detail>"`` line per reason.
        PhysicsBackendConflictError: the lake holds another backend's episode under one of the
            corpus's ids.
    """
    jobs = episode_jobs(config)
    kinds: dict[tuple[str, str], list[str]] = {}
    for job in jobs:
        scene_key = (str(job.params["robot_model"]), str(job.params.get("target_object")))
        if scene_key in kinds:
            continue
        scene = compile_job_scene(job, config)
        key = (scene_key[0], scene.controller_params.target_object)
        kinds[scene_key] = [
            f"{key[0]}/{key[1]}: {reason}" for reason in engine.unsupported(scene.model)
        ]
    reasons = [line for key in sorted(kinds) for line in kinds[key]]
    if reasons:
        refused = sum(1 for lines in kinds.values() if lines)
        raise UnsupportedPhysicsError(
            f"the {engine.backend.value} backend cannot simulate this corpus ({refused} of "
            f"{len(kinds)} scene kinds refused); nothing was simulated or written",
            reasons,
        )
    for job in jobs:
        found = committed_backend(paths, job.episode_id)
        if found is not None and found != engine.backend.value:
            raise PhysicsBackendConflictError(
                f"episode {job.episode_id} in this lake was committed by the {found!r} physics "
                f"backend; the {engine.backend.value!r} backend never overwrites it; nothing "
                "was simulated or written"
            )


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
            engine = _open_engine(
                spec.config,
                None if spec.jax_cache_dir is None else Path(spec.jax_cache_dir),
            )
            provenance = engine.provenance()
            results: list[EpisodeResult] = []
            no_plan: list[str] = []
            for job in spec.jobs:
                # ER-planned corpus (ADR-0023 A-22): the digest is recomputed here, before any
                # step, and a slot without an accepted plan produces no episode
                plan = resolve_job_plan(job, spec.config, paths)
                if plan is None and spec.config.er_plan is not None:
                    no_plan.append(job.episode_id)
                    manifest.heartbeat(spec.shard_id, worker=worker)
                    continue
                done = load_committed(
                    job,
                    paths,
                    run_id=spec.run_id,
                    provenance=provenance,
                    er_plan_sha256=None if plan is None else plan.er_plan_sha256,
                )
                if done is None:
                    done = run_episode(
                        job,
                        spec.config,
                        paths,
                        run_id=spec.run_id,
                        controller_factory=controller_factory,
                        engine=engine,
                        plan=plan,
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
            no_plan=tuple(no_plan),
        )
    finally:
        manifest.close()


# ------------------------------------------------------------------------------ the parent
def _open_manifest(config: Pass1Config, settings: Settings, run_id: str | None) -> RunManifest:
    """Create or resume the run, bound to the data lake of ``settings`` (ADR-0015)."""
    runs_dir = settings.runs_dir
    if run_id == "latest":
        run_id = resolve_run_id(runs_dir, "latest")
    elif run_id is not None:
        check_run_id(run_id)  # first: before any path is built from it (RV-1 A-2)
    identity = config.identity()
    if run_id is None:
        run_id = new_run_id()
    run_dir = runs_dir / run_id
    if run_dir.exists():
        return open_run(run_dir, identity, max_attempts=config.max_attempts, settings=settings)
    return create_run(runs_dir, "pass1", identity, run_id=run_id, settings=settings)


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
            if r.no_plan:  # only an ER-planned corpus; legacy outputs stay byte-identical
                outputs["no_plan"] = list(r.no_plan)
            self.manifest.mark_done(r.shard_id, outputs, worker=r.worker)


def _resolve_workers(config: Pass1Config, settings: Settings) -> int:
    if config.workers is not None:
        return config.workers
    # MJX compiles per process: unset means inline, not one compilation per spawned worker
    return settings.workers if config.physics_backend is PhysicsBackend.mujoco else 0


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
        ConfigMismatchError: ``run_id`` exists with a different config or for another data
            lake.
        UnsupportedPhysicsError: the configured backend cannot simulate a scene of the corpus
            (raised before any file is written).
        PhysicsBackendConflictError: a non-reference corpus would overwrite another backend's
            episode (raised before any file is written).
        ImportError: ``physics_backend: mjx`` without the ``mjx`` extra.
    """
    cfg_settings = get_settings() if settings is None else settings
    t0 = time.perf_counter()
    if config.physics_backend is not PhysicsBackend.mujoco:
        engine = _open_engine(config, cfg_settings.jax_cache_dir)
        _preflight(config, engine, LakePaths.from_settings(cfg_settings))
    manifest = _open_manifest(config, cfg_settings, run_id)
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
