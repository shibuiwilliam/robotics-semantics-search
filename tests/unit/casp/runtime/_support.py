"""Fixtures of the runtime tests: a synthetic corpus, a real SDK env with a ``BudgetMeter``, fake
retrieval primitives and a fake clock. Nothing here touches a lake, an index or the network."""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robosearch.casp.lang import RunLimits, ValidatorLimits
from robosearch.casp.runtime import execute_policy
from robosearch.casp.runtime_dir import (
    EnvFactory,
    ExecutionConfig,
    ReplayEnv,
    RunDirectory,
    build_pins,
)
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.runtime_trace import MemoryTraceSink
from robosearch.casp.sdk import Provenance, SdkEnv, SegmentSet
from robosearch.casp.structure import IndexStructureReader
from robosearch.schemas import (
    Budget,
    CallLimits,
    CandidatePayload,
    EpisodeRecord,
    ManifestPins,
    SearchObjective,
    SegmentDocument,
    TaskRecord,
)
from robosearch.search.postprocess import nms_per_episode
from tests.unit.casp.sdk._fakes import (
    RUN_ID,
    FakeBackend,
    FakeCatalog,
    build_family_corpus,
    build_structure,
    eid,
    make_episode,
    make_payload,
)

__all__ = [
    "DETERMINISM_POLICY",
    "RUN_ID",
    "FakeClock",
    "FakeRetrieval",
    "World",
    "default_budget",
    "demo_pins",
    "eid",
    "make_world",
    "new_run_dir",
    "objective",
    "replay_factory",
    "run_policy",
    "run_task",
    "standard_digest",
    "task_record",
]

REPO_ROOT = Path(__file__).resolve().parents[4]


class FakeClock:
    """A monotonic clock the tests advance by hand."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def default_budget(**overrides: Any) -> Budget:
    base: dict[str, Any] = {
        "wall_sec": 30.0,
        "steps": 500_000,
        "calls": CallLimits(free=10_000, cheap=2_000, moderate=500, expensive=50),
        "rows": 200_000,
        "output_rows": 200,
        "output_bytes": 200_000,
        "generation_attempts": 3,
        "generated_tokens": 4096,
    }
    base.update(overrides)
    return Budget(**base)


def objective(question: str = "which cell is worst?") -> SearchObjective:
    return SearchObjective(question=question, intent="aggregate")


def nms_hook(segments: SegmentSet) -> SegmentSet:
    kept = nms_per_episode(segments.candidates)
    return SegmentSet.build(kept, nms_clean=True, provenance=segments.provenance.then("nms"))


@functools.cache
def _cached_corpus() -> tuple[list[EpisodeRecord], list[EpisodeRecord], list[SegmentDocument]]:
    """The immutable fake corpus, built once per process (building it validates ~350 models)."""
    base = build_family_corpus()
    others = [make_episode(1000 + k, run_id="other-run") for k in range(5)]
    return base, others, build_structure([*base, *others])


@dataclass
class World:
    records: list[EpisodeRecord]
    catalog: FakeCatalog
    backend: FakeBackend
    meter: BudgetMeter
    env: SdkEnv
    budget: Budget
    clock: FakeClock | None
    stop: threading.Event = field(default_factory=threading.Event)


def make_world(
    *,
    budget: Budget | None = None,
    clock: Callable[[], float] | None = None,
    records: Sequence[EpisodeRecord] | None = None,
    with_nms: bool = True,
    seed: int = 7,
    token_cap: int | None = None,
    meter: BudgetMeter | None = None,
) -> World:
    """72 family-structured episodes in ``RUN_ID`` plus five of another run (must not leak)."""
    if records is None:
        base, others, docs = _cached_corpus()
    else:
        base = list(records)
        others = [make_episode(1000 + k, run_id="other-run") for k in range(5)]
        docs = build_structure([*base, *others])
    catalog = FakeCatalog([*base, *others])
    backend = FakeBackend(list(docs))
    stop = threading.Event()
    if meter is None:
        used = budget or default_budget()
        meter = BudgetMeter(used, clock=clock or time.monotonic, stop_requested=stop.is_set)
    else:
        used = meter.budget
    kwargs: dict[str, Any] = {}
    if token_cap is not None:
        kwargs["observation_token_cap"] = token_cap
    env = SdkEnv.open(
        catalog,
        IndexStructureReader(backend),
        run_id=RUN_ID,
        meter=meter,
        seed=seed,
        nms=nms_hook if with_nms else None,
        **kwargs,
    )
    fake_clock = clock if isinstance(clock, FakeClock) else None
    return World(base, catalog, backend, meter, env, used, fake_clock, stop)


class FakeRetrieval:
    """``search`` and ``similar`` over fixed segment lists (the S2 primitives are not used).

    ``results`` maps a query text to the payloads it returns (best first); the returned set is
    NMS-clean, as the orchestrator's output is. ``on_call`` runs inside the call (a test hook to
    advance a fake clock or block on an event).
    """

    def __init__(
        self,
        world: World,
        results: dict[str, Sequence[CandidatePayload]],
        on_call: Callable[[str], object] | None = None,
    ) -> None:
        self.world = world
        self.results = results
        self.on_call = on_call
        self.calls: list[str] = []

    def search(self, text: object = None, top_k: object = 20, **_: object) -> SegmentSet:
        env = self.world.env
        env.meter.check_deadline()
        env.meter.charge_call("expensive")
        key = text if isinstance(text, str) else ""
        self.calls.append(key)
        if self.on_call is not None:
            self.on_call(key)
        env.provenance.note_call("search", exhaustive=False)
        cands = list(self.results.get(key, ()))
        env.meter.charge_rows(len(cands))
        return SegmentSet.build(
            nms_per_episode(cands),
            nms_clean=True,
            provenance=Provenance(("search",), exhaustive=False, capped_at=200),
        )

    def similar(self, segment_id: object = None, top_k: object = 20, **_: object) -> SegmentSet:
        return self.search(text=str(segment_id), top_k=top_k)

    def extras(self) -> dict[str, Callable[..., object]]:
        return {"search": self.search, "similar": self.similar}


def overlapping_payloads(episode_index: int) -> tuple[CandidatePayload, CandidatePayload]:
    """The event_phase segment [0, 3) and the sliding window [1, 3) of one episode (IoU 2/3)."""
    from tests.unit.casp.sdk._fakes import default_structure

    docs = default_structure(eid(episode_index), ["CONTACT_START", "GRASP_ACQUIRED", ""])
    phase = next(d for d in docs if d.segment_type.value == "event_phase")
    window = next(d for d in docs if d.segment_type.value == "sliding_2s")
    return make_payload(phase), make_payload(window)


def run_policy(world: World, source: str, **kwargs: Any) -> Any:
    """``execute_policy`` with the world's env, budget and an in-memory trace unless given."""
    kwargs.setdefault("trace", MemoryTraceSink())
    kwargs.setdefault("poll_sec", 0.005)
    kwargs.setdefault("join_timeout_sec", 0.05)
    return execute_policy(source, objective(), env=world.env, budget=world.budget, **kwargs)


# ---------------------------------------------------------------------- tasks and run dirs
DETERMINISM_POLICY = """
def policy(ctx, objective):
    fails = ctx.episodes(task_type="pick_and_place", outcome="failure")
    pairs = []
    for ep in ctx.take(fails, 20):
        for tw in ctx.twins(ep, vary="surface_friction", outcome="opposite"):
            was = ctx.check(ep, "outcome_is", "failure")
            now = ctx.check(tw, "outcome_is", "success")
            checks = [was, now]
            pairs.append(ctx.evidence(ep, "failed while a twin succeeded", checks=checks))
    sel = ctx.quota_select(ctx.episodes(outcome="success"), by=["shape"], per_group=2, seed=3)
    t = ctx.table(ctx.group_by(sel, keys=["shape", "robot_model"]), n=ctx.count())
    return ctx.result(items=pairs, table=t, unresolved=["checked 20 failures"])
"""


def standard_digest() -> str:
    """The digest of the determinism policy on a fresh fake world (used across processes)."""
    world = make_world()
    run = run_policy(world, DETERMINISM_POLICY)
    assert run.error_class is None, run.errors
    return run.result.result_digest()


def task_record(task_id: str, *, budget: Budget | None = None) -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        template_id="T.demo",
        task_class="T2",
        text_en="which cell is worst?",
        text_ja="最も悪いセルはどれですか。",
        params={"min_n": 5},
        gold_ref="0" * 64,
        scorer="exact_value",
        budget=budget or default_budget(),
        difficulty="easy",
    )


def demo_pins(env: SdkEnv, **overrides: Any) -> ManifestPins:
    pins = build_pins(
        env,
        registry_sha256="b" * 64,
        prompt_version="casp-gen-v1",
        model_id="mock-policy",
        options_sha256="c" * 64,
        partition_id="mock-policy__casp-gen-v1__aaaaaaaa__bbbbbbbb",
    )
    return pins.model_copy(update=overrides) if overrides else pins


def new_run_dir(tmp_path: Path, run_id: str = "t1") -> RunDirectory:
    env = make_world().env
    execution = ExecutionConfig.of(ValidatorLimits(), RunLimits(), default_budget())
    return RunDirectory.create(tmp_path, run_id, pins=demo_pins(env), execution=execution)


def run_task(directory: RunDirectory, task: TaskRecord, source: str, *, cell: int = 0) -> Any:
    """What a driver does for one task: store the cell, run it with a durable trace, store the
    result and the cost."""
    world = make_world(budget=task.budget)
    world.meter = BudgetMeter(task.budget, stop_requested=directory.stop_requested)
    world = make_world(meter=world.meter)
    recorder = directory.recorder(task.task_id, trace_id=f"{task.task_id}-trace")
    from robosearch.casp.runtime_dir import objective_event_data, objective_from_task

    recorder.emit("objective", objective_event_data(objective_from_task(task)))
    directory.write_cell(task.task_id, cell, source)
    run = execute_policy(
        source,
        objective_from_task(task),
        env=world.env,
        budget=task.budget,
        trace=recorder,
        cell=cell,
        poll_sec=0.005,
        join_timeout_sec=0.05,
    )
    directory.write_result(task.task_id, run.result)
    directory.append_cost(task.task_id, world.meter.usage())
    return run


def replay_factory(*, mutate: Callable[[ManifestPins], ManifestPins] | None = None) -> EnvFactory:
    """An ``EnvFactory`` over a fresh fake world (optionally reporting altered pins)."""

    def factory(stored: ManifestPins, meter: BudgetMeter) -> ReplayEnv:
        world = make_world(meter=meter)
        pins = demo_pins(world.env)
        pins = stored.model_copy(
            update={
                "episode_snapshot_count": pins.episode_snapshot_count,
                "episode_snapshot_sha256": pins.episode_snapshot_sha256,
                "interpreter_version": pins.interpreter_version,
                "index_manifest_hash": pins.index_manifest_hash,
                "catalog_run_id": pins.catalog_run_id,
                "corpus_fingerprint": pins.corpus_fingerprint,
                "seed": pins.seed,
            }
        )
        return ReplayEnv(world.env, mutate(pins) if mutate else pins)

    return factory
