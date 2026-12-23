"""Fixtures of the generator-loop tests: scripted mock generators, a fake ``TaskSession`` over the
synthetic SDK world, task records and policy sources. No lake, no index, no model, no network."""

from __future__ import annotations

import dataclasses
import functools
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import JsonValue

from robosearch.casp.generate import LoopOptions, TaskOutcome, solve_task
from robosearch.casp.registry import (
    GeneratorConfig,
    RenderedPrompt,
    load_generator_config,
    load_prompt,
)
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.runtime_trace import MemoryTraceSink, TraceRecorder
from robosearch.casp.sdk import SdkEnv
from robosearch.casp.workspace import Workspace
from robosearch.providers.base import GenerationResult, PolicyRequest
from robosearch.providers.mock_policy import MockPolicyGenerator, fenced
from robosearch.schemas import Budget, TaskRecord, TraceEvent
from tests.unit.casp.runtime._support import RUN_ID, default_budget, make_world

__all__ = [
    "CONFIG_DIR",
    "EMPTY",
    "GOOD",
    "NO_MATCH",
    "FailingSink",
    "FakeSession",
    "RecordingGenerator",
    "TickClock",
    "config",
    "default_budget",
    "make_task",
    "prompt",
    "run_task",
]

CONFIG_DIR = Path(__file__).resolve().parents[4] / "configs" / "casp"

GOOD = """def policy(ctx, objective):
    eps = ctx.episodes(task_type="pick_and_place")
    t = ctx.table(ctx.group_by(eps, keys=["robot_model"]), n=ctx.count())
    return ctx.result(table=t)"""

EMPTY = """def policy(ctx, objective):
    return ctx.result(items=[])"""

NO_MATCH = """def policy(ctx, objective):
    return ctx.result(items=[], unresolved=["nothing can match"], stop="no_results")"""


@functools.cache
def prompt() -> RenderedPrompt:
    return load_prompt(CONFIG_DIR)


@functools.cache
def config() -> GeneratorConfig:
    return load_generator_config(CONFIG_DIR / "generator.yaml")


def make_task(
    task_id: str = "casp-t-01",
    *,
    params: dict[str, JsonValue] | None = None,
    budget: Budget | None = None,
    text_en: str = "Which robot has the most pick-and-place episodes?",
    text_ja: str = "ピックアンドプレースのエピソードが最も多いロボットはどれですか。",
) -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        template_id="T.demo",
        task_class="T2",
        text_en=text_en,
        text_ja=text_ja,
        params={"min_n": 5, "filters": {"robot": "franka_panda"}} if params is None else params,
        gold_ref="e" * 64,
        scorer="exact_value",
        budget=budget or default_budget(),
        difficulty="medium",
    )


class TickClock:
    """A monotonic clock that advances by ``step`` at every reading."""

    def __init__(self, step: float = 0.01, now: float = 100.0) -> None:
        self.step = step
        self.now = now

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class FailingSink(MemoryTraceSink):
    """A trace sink whose journal fails after ``ok_events`` events."""

    def __init__(self, ok_events: int) -> None:
        super().__init__()
        self.ok_events = ok_events

    def emit(self, event: TraceEvent) -> None:
        if len(self.events) >= self.ok_events:
            raise OSError("disk full")
        super().emit(event)


class FakeSession:
    """The ``TaskSession`` of the tests: one meter, one recorder, one workspace per task."""

    def __init__(
        self,
        task: TaskRecord,
        *,
        clock: Callable[[], float] | None = None,
        sink: MemoryTraceSink | None = None,
        workspace: Workspace | None = None,
        on_store: Callable[[int, str], None] | None = None,
    ) -> None:
        self.task = task
        self.budget = task.budget
        self.stop = threading.Event()
        self.meter = BudgetMeter(
            task.budget, clock=clock or time.monotonic, stop_requested=self.stop.is_set
        )
        self.sink = sink if sink is not None else MemoryTraceSink()
        self.trace = TraceRecorder(
            self.sink, trace_id=f"{task.task_id}-trace", clock=self.meter.clock
        )
        self.workspace: Workspace | None = workspace if workspace is not None else Workspace(RUN_ID)
        self.stored: dict[int, str] = {}
        self.env_count = 0
        self._on_store = on_store

    def new_env(self, meter: BudgetMeter) -> SdkEnv:
        self.env_count += 1
        env = make_world(meter=meter).env
        return dataclasses.replace(env, trace_id=f"{self.task.task_id}-trace")

    def store_cell(self, cell: int, source: str) -> None:
        self.stored[cell] = source
        if self._on_store is not None:
            self._on_store(cell, source)

    @property
    def events(self) -> list[TraceEvent]:
        return self.sink.events

    def kinds(self) -> list[str]:
        return [e.event for e in self.sink.events]


class RecordingGenerator(MockPolicyGenerator):
    """The scripted mock that also remembers every request and timeout it saw."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list[PolicyRequest] = []
        self.timeouts: list[float | None] = []

    def generate(
        self, request: PolicyRequest, *, timeout_sec: float | None = None
    ) -> GenerationResult:
        self.requests.append(request)
        self.timeouts.append(timeout_sec)
        return super().generate(request, timeout_sec=timeout_sec)


def run_task(
    task: TaskRecord,
    replies: list[str],
    *,
    cfg: GeneratorConfig | None = None,
    session: FakeSession | None = None,
    generator: RecordingGenerator | None = None,
    options: LoopOptions | None = None,
    language: Any = "en",
    system: str = "P",
) -> tuple[TaskOutcome, FakeSession, RecordingGenerator]:
    """Script ``replies`` for ``task`` (raw texts; use ``fenced`` for code) and solve it."""
    used_session = session if session is not None else FakeSession(task)
    used_gen = (
        generator if generator is not None else RecordingGenerator({task.task_id: list(replies)})
    )
    outcome = solve_task(
        task,
        generator=used_gen,
        prompt=prompt(),
        session=used_session,
        config=cfg if cfg is not None else config(),
        system=system,
        language=language,
        options=options or LoopOptions(poll_sec=0.005, join_timeout_sec=0.05),
    )
    return outcome, used_session, used_gen


def code(source: str) -> str:
    return fenced(source)
