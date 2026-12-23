# ruff: noqa: E501  (policy sources are data: long one-line literals are the readable form)
"""``solve_task`` after a primitive abandoned at the deadline: it waits a bounded time for the
worker thread and stops with an explicit end reason while the thread still runs (the
orchestrator and the index are not thread-safe)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from robosearch.casp import generate
from robosearch.casp.generate import LoopOptions
from robosearch.providers.mock_policy import fenced

from ._support import default_budget, make_task, run_task

pytestmark = pytest.mark.unit

SLOW_SEARCH = "def policy(ctx, objective):\n    hits = ctx.search('grasp')\n    return ctx.result(items=hits)\n"


def _blocking_execute(monkeypatch: pytest.MonkeyPatch, release: threading.Event) -> None:
    real = generate.execute_policy

    def blocked(text: object = None, top_k: object = 20, **_: object) -> object:
        release.wait(5.0)
        return None

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        kwargs["primitives_extra"] = {"search": blocked}
        return real(*args, **kwargs)

    monkeypatch.setattr(generate, "execute_policy", wrapper)


def test_a_thread_that_outlives_the_wait_ends_the_task_with_an_explicit_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    _blocking_execute(monkeypatch, release)
    task = make_task(budget=default_budget(wall_sec=0.1))
    try:
        started = time.monotonic()
        outcome, _, gen = run_task(
            task,
            [fenced(SLOW_SEARCH)],
            options=LoopOptions(poll_sec=0.005, join_timeout_sec=0.05, abandoned_wait_sec=0.1),
        )
        assert time.monotonic() - started < 2.0
        assert outcome.end_reason == "abandoned_threads"
        assert outcome.fell_back and not outcome.ok
        assert outcome.final_run is not None and outcome.final_run.abandoned_threads_alive == 1
        assert len(gen.requests) == 1  # no repair round follows
    finally:
        release.set()


def test_a_thread_that_ends_inside_the_wait_lets_the_loop_finish_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    _blocking_execute(monkeypatch, release)
    timer = threading.Timer(0.3, release.set)
    timer.start()
    task = make_task(budget=default_budget(wall_sec=0.1))
    try:
        outcome, _, _ = run_task(
            task,
            [fenced(SLOW_SEARCH)],
            options=LoopOptions(poll_sec=0.005, join_timeout_sec=0.05, abandoned_wait_sec=5.0),
        )
    finally:
        release.set()
        timer.join()
    assert outcome.end_reason == "budget_exhausted" and outcome.budget_kind == "wall_sec"
