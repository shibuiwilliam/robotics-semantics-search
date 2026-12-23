"""Unit tests for the API guard (P0-07, CLAUDE.md 2.2 rails 1-6). Hermetic: no network, tmp dirs."""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest

from robosearch.providers import api_guard as api_guard_module
from robosearch.providers.api_guard import (
    ApiGuard,
    ApiPricesError,
    CacheKeyParts,
    DryRunEstimate,
    DryRunReport,
    GuardedResult,
    ResponseCache,
    load_price_table,
    make_cache_key,
)
from robosearch.providers.base import Usage, UsageSink
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderUnavailableError,
)
from robosearch.settings import ProvidersConfig, ProvidersConfigError, Settings

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PROVIDER, MODEL = "gemini_api", "test-model"
JsonDict = dict[str, Any]


# --------------------------------------------------------------------------- fixtures / helpers
@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[object]]:
    """Invariant 13: any socket connect fails the test (the guard never touches the network)."""
    hits: list[object] = []

    def _refuse(self: socket.socket, address: object) -> None:
        hits.append(address)
        raise AssertionError(f"network access attempted: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    yield hits
    assert hits == [], f"network connect attempted: {hits}"


def make_settings(tmp_path: Path, *, allow: bool = True, budget: float = 5.0) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        workers=1,
        allow_api=allow,
        api_budget_usd=budget,
    )


def dump_yaml(data: object) -> str:
    """JSON is YAML; map JSON's NaN/Infinity tokens to YAML's .nan/.inf."""
    return json.dumps(data).replace("NaN", ".nan").replace("Infinity", ".inf")


def write_prices(tmp_path: Path, models: dict[str, JsonDict] | None = None) -> Path:
    if models is None:
        models = {f"{PROVIDER}/{MODEL}": {"input_usd_per_mtok": 1.0, "output_usd_per_mtok": 2.0}}
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "prices.yaml"
    path.write_text(dump_yaml({"models": models}), encoding="utf-8")
    return path


def providers_dict(
    *, judge_budget: float = 100.0, captioner_budget: float = 100.0, captioner_mock: bool = False
) -> JsonDict:
    mock: JsonDict = {"tier": "mock", "provider": "mock"}

    def api(budget: float) -> JsonDict:
        return {"tier": "api", "provider": PROVIDER, "model": MODEL, "budget_usd": budget}

    return {
        "text_embed": {**mock, "dims": 8},
        "video_embed": {**mock, "dims": 8},
        "ts_embed": {**mock, "dims": 8},
        "captioner": mock if captioner_mock else api(captioner_budget),
        "router_llm": mock,
        "judge": api(judge_budget),
    }


def providers_config(
    *, judge_budget: float = 100.0, captioner_budget: float = 100.0, captioner_mock: bool = False
) -> ProvidersConfig:
    return ProvidersConfig.model_validate(
        providers_dict(
            judge_budget=judge_budget,
            captioner_budget=captioner_budget,
            captioner_mock=captioner_mock,
        )
    )


def make_guard(
    tmp_path: Path,
    *,
    allow: bool = True,
    budget: float = 5.0,
    providers: ProvidersConfig | None = None,
    dry_run: bool = False,
    min_reserve_usd: float = 0.01,
    reservation_ttl_sec: float = 900.0,
) -> ApiGuard:
    return ApiGuard(
        make_settings(tmp_path, allow=allow, budget=budget),
        providers if providers is not None else providers_config(),
        prices_path=write_prices(tmp_path),
        dry_run=dry_run,
        min_reserve_usd=min_reserve_usd,
        reservation_ttl_sec=reservation_ttl_sec,
    )


def ok_fn(cost: float = 0.1, answer: str = "x") -> Callable[[], tuple[JsonDict, Usage]]:
    def fn() -> tuple[JsonDict, Usage]:
        return {"answer": answer}, Usage(calls=1, input_tokens=10, output_tokens=5, cost_usd=cost)

    return fn


def parse_answer(payload: JsonDict) -> str:
    return str(payload["answer"])


def run_call(
    guard: ApiGuard,
    fn: Callable[[], tuple[JsonDict, Usage]],
    *,
    task: str = "judge",
    prompt: str = "prompt-1",
    in_tokens: int = 100_000,  # 0.1 USD at 1.0 USD / Mtok
    parse: Callable[[JsonDict], str] = parse_answer,
) -> GuardedResult[str] | DryRunEstimate:
    return guard.call(
        task,
        provider=PROVIDER,
        model=MODEL,
        cache_key_parts=CacheKeyParts(prompt_sha256=prompt, params={"t": 0}),
        fn=fn,
        estimate_input_tokens=in_tokens,
        estimate_output_tokens=0,
        parse=parse,
    )


def all_rows(guard: ApiGuard) -> list[JsonDict]:
    text = guard.ledger_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def ledger_rows(guard: ApiGuard) -> list[JsonDict]:
    """Usage rows only (reserve/settle rows are bookkeeping)."""
    return [r for r in all_rows(guard) if r["type"] == "usage"]


def usage(cost: float, *, cached: bool = False) -> Usage:
    return Usage(calls=0 if cached else 1, cost_usd=cost, cached=cached)


CHILD_HEADER = """
import os, sys, time
from pathlib import Path
from robosearch.providers.api_guard import ApiGuard, CacheKeyParts
from robosearch.providers.base import Usage
from robosearch.schemas.errors import BudgetExceededError
from robosearch.settings import Settings
root, providers_path, prices_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
budget, idx = float(sys.argv[4]), sys.argv[5]
settings = Settings(_env_file=None, data_dir=root / "data", workers=1, allow_api=True,
                    api_budget_usd=budget, providers_config_path=providers_path)
guard = ApiGuard(settings, prices_path=prices_path)

import threading
_parent = os.getppid()
_started = time.monotonic()


def _watchdog() -> None:
    # Exit on our own if the parent died (reparented) or after a hard deadline.
    while os.getppid() == _parent and time.monotonic() - _started < 180.0:
        time.sleep(0.2)
    os._exit(3)


threading.Thread(target=_watchdog, daemon=True).start()
"""

_SPAWNED: list[subprocess.Popen[str]] = []


def _reap(procs: list[subprocess.Popen[str]]) -> None:
    """Terminate then kill any still-alive helper and join it with a timeout."""
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


@pytest.fixture(autouse=True)
def reap_spawned_children() -> Iterator[None]:
    """Every helper process started by ``spawn`` is reaped even if the test fails early."""
    try:
        yield
    finally:
        _reap(_SPAWNED)
        _SPAWNED.clear()


def spawn(
    tmp_path: Path, body: str, *, budget: float = 5.0, index: int = 0
) -> subprocess.Popen[str]:
    """Run ``body`` in a fresh interpreter with a ``guard`` on the same data dir (spawn-style)."""
    providers_path = tmp_path / "providers.yaml"
    providers_path.write_text(dump_yaml(providers_dict()), encoding="utf-8")
    prices_path = write_prices(tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROBOSEARCH_")}
    env["ROBOSEARCH_ENV_FILE"] = ""
    code = CHILD_HEADER + textwrap.dedent(body)
    args = [str(tmp_path), str(providers_path), str(prices_path), str(budget), str(index)]
    proc = subprocess.Popen(
        [sys.executable, "-c", code, *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _SPAWNED.append(proc)
    return proc


def wait_all(procs: list[subprocess.Popen[str]]) -> list[str]:
    outputs: list[str] = []
    try:
        for proc in procs:
            out, err = proc.communicate(timeout=90)
            assert proc.returncode == 0, err
            outputs.append(out.strip())
    finally:
        _reap(procs)
    return outputs


def wait_for(paths: list[Path], timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not all(p.exists() for p in paths):
        assert time.monotonic() < deadline, f"timed out waiting for {paths}"
        time.sleep(0.02)


# --------------------------------------------------------------------------- rail 1: allow flag
def test_guard_implements_usage_sink(tmp_path: Path) -> None:
    assert isinstance(make_guard(tmp_path), UsageSink)


def test_refused_without_allow_flag(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, allow=False)
    with pytest.raises(ApiNotAllowedError, match="api' tier is disabled"):
        guard.require_allowed("judge")
    calls: list[int] = []

    def fn() -> tuple[JsonDict, Usage]:
        calls.append(1)
        return ok_fn()()

    with pytest.raises(ApiNotAllowedError, match="api' tier is disabled"):
        run_call(guard, fn)
    assert calls == []
    assert not guard.ledger_path.exists()


@pytest.mark.parametrize("task", ["text_embed", "video_embed", "ts_embed"])
def test_index_embedding_tasks_refused_even_with_flag(tmp_path: Path, task: str) -> None:
    guard = make_guard(tmp_path, allow=True)
    with pytest.raises(ApiNotAllowedError, match="invariant 11"):
        guard.require_allowed(task)
    calls: list[int] = []

    def fn() -> tuple[JsonDict, Usage]:
        calls.append(1)
        return ok_fn()()

    with pytest.raises(ApiNotAllowedError, match="invariant 11"):
        run_call(guard, fn, task=task)
    assert calls == []


def test_allowed_task_passes_require_allowed(tmp_path: Path) -> None:
    make_guard(tmp_path).require_allowed("judge")


# --------------------------------------------------------------------------- budget
def test_check_aborts_at_cap_and_exact_boundary_is_allowed(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    guard.check("judge", 1.0)  # exactly the cap: allowed
    guard.record(usage(1.0), task="judge")
    assert guard.spent_usd() == pytest.approx(1.0)
    with pytest.raises(BudgetExceededError, match="global API budget"):
        guard.check("judge", 0.01)


def test_float_noise_is_not_a_false_overrun(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=0.3)
    guard.record(usage(0.1), task="judge")
    guard.record(usage(0.2), task="judge")  # 0.1 + 0.2 > 0.3 in binary floats
    assert guard.spent_usd() == pytest.approx(0.3)


def test_abort_on_second_of_several_retry_attempts(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    events: list[str] = []
    real_acquire, real_record = guard.acquire_reservation, guard.record

    def acquire(task: str, est: float) -> Any:
        events.append("check")
        return real_acquire(task, est)

    def record(u: Usage, *, task: str, **kw: Any) -> None:
        events.append("record")
        real_record(u, task=task, **kw)

    guard.acquire_reservation = acquire  # type: ignore[method-assign]  # instrumenting the guard
    guard.record = record  # type: ignore[method-assign]

    attempts: list[int] = []

    def fn() -> tuple[JsonDict, Usage]:
        attempts.append(1)
        return {"answer": "bad"}, Usage(calls=1, input_tokens=5, cost_usd=0.6)

    def parse_fails(_payload: JsonDict) -> str:
        raise ValueError("schema validation failed")

    # attempt 1: paid, unparseable -> recorded, error propagates; attempt 2 must abort at check
    with pytest.raises(ValueError, match="schema validation"):
        run_call(guard, fn, in_tokens=600_000, parse=parse_fails)
    with pytest.raises(BudgetExceededError, match="global API budget"):
        run_call(guard, fn, in_tokens=600_000, parse=parse_fails)
    assert events == ["check", "record", "check"]
    assert attempts == [1]
    assert guard.spent_usd() == pytest.approx(0.6)


def test_task_budget_lower_than_global_wins(tmp_path: Path) -> None:
    cfg = providers_config(judge_budget=0.5, captioner_budget=10.0)
    guard = make_guard(tmp_path, budget=5.0, providers=cfg)
    with pytest.raises(BudgetExceededError, match="task budget"):
        guard.check("judge", 0.6)
    guard.check("judge", 0.5)


def test_global_budget_lower_than_task_budget_wins(tmp_path: Path) -> None:
    cfg = providers_config(judge_budget=0.5, captioner_budget=10.0)
    guard = make_guard(tmp_path, budget=1.0, providers=cfg)
    with pytest.raises(BudgetExceededError, match="global"):
        guard.check("captioner", 1.5)


def test_task_budget_counts_only_that_tasks_spend(tmp_path: Path) -> None:
    cfg = providers_config(judge_budget=1.0, captioner_budget=4.0)
    guard = make_guard(tmp_path, budget=5.0, providers=cfg)
    guard.record(usage(4.0), task="captioner")
    guard.check("judge", 0.9)  # judge has spent nothing; global 4.9 <= 5
    guard.record(usage(0.9), task="judge")
    with pytest.raises(BudgetExceededError, match="global"):
        guard.check("judge", 0.2)  # global 5.1
    assert guard.spent_usd("captioner") == pytest.approx(4.0)
    assert guard.spent_usd("judge") == pytest.approx(0.9)


def test_non_api_tier_task_is_refused(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, providers=providers_config(captioner_mock=True))
    with pytest.raises(ApiNotAllowedError, match="not an api task"):
        guard.check("captioner", 0.01)
    with pytest.raises(ApiNotAllowedError, match="not an api task"):
        guard.require_allowed("captioner")


def test_unconfigured_task_is_refused(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    with pytest.raises(ApiNotAllowedError, match="not configured"):
        guard.check("router_llm_fallback", 0.0)
    with pytest.raises(ApiNotAllowedError, match="not configured"):
        guard.require_allowed("router_llm_fallback")


def test_check_rejects_bad_estimates(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="finite"):
            guard.check("judge", bad)


def test_record_raises_after_writing_when_over_cap(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    guard.check("judge", 0.5)
    with pytest.raises(BudgetExceededError, match="global API budget"):
        guard.record(usage(3.0), task="judge")
    assert guard.spent_usd() == pytest.approx(3.0)  # the ledger is truthful
    assert len(ledger_rows(guard)) == 1
    assert guard.in_flight_usd() == 0.0  # reservation released even though record raised


# --------------------------------------------------------------------------- reservations
def test_reservation_released_on_record(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    guard.check("judge", 0.7)
    assert guard.in_flight_usd() == pytest.approx(0.7)
    guard.record(usage(0.2), task="judge")
    assert guard.in_flight_usd() == 0.0
    guard.check("judge", 0.7)  # 0.2 spent + 0.7 reserved fits; would not if 0.7 were still held


def test_reservation_released_by_context_helper_on_exception(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    with pytest.raises(RuntimeError), guard.reserve("judge", 0.9):
        assert guard.in_flight_usd() == pytest.approx(0.9)
        raise RuntimeError("boom")
    assert guard.in_flight_usd() == 0.0


def test_reservation_released_when_fn_fails_and_nothing_is_recorded(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)

    def failing() -> tuple[JsonDict, Usage]:
        raise ConnectionError("simulated outage")

    with pytest.raises(ConnectionError, match="simulated outage"):
        run_call(guard, failing)
    assert guard.in_flight_usd() == 0.0
    assert guard.spent_usd() == 0.0
    assert ledger_rows(guard) == []  # only the reserve/settle bookkeeping rows remain
    assert guard.cache.get(_key("prompt-1")) is None


def test_in_flight_reservations_of_other_threads_count_against_the_cap(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    reserved, release = threading.Event(), threading.Event()

    def holder() -> None:
        guard.check("judge", 0.7)
        reserved.set()
        release.wait(5)
        guard.record(usage(0.7), task="judge")

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert reserved.wait(5)
        with pytest.raises(BudgetExceededError, match="in flight"):
            guard.check("judge", 0.5)  # 0.7 in flight + 0.5 > 1.0 although nothing is spent
    finally:
        release.set()
        thread.join(5)
    guard.check("judge", 0.3)  # 0.7 spent + 0.3 == cap


# --------------------------------------------------------------------------- cache
def _key(prompt: str) -> str:
    return make_cache_key(PROVIDER, MODEL, prompt, (), {"t": 0})


def test_cache_hit_costs_nothing_and_does_not_call_fn(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    first = run_call(guard, ok_fn(cost=0.25, answer="paid"))
    assert isinstance(first, GuardedResult)
    assert first.value == "paid"
    assert first.usage.cost_usd == pytest.approx(0.25)
    assert not first.usage.cached

    def must_not_run() -> tuple[JsonDict, Usage]:
        raise AssertionError("fn must not be called on a cache hit")

    hit = run_call(guard, must_not_run)
    assert isinstance(hit, GuardedResult)
    assert hit.value == "paid"
    assert hit.usage == Usage(calls=0, input_tokens=0, output_tokens=0, cost_usd=0.0, cached=True)
    assert guard.spent_usd() == pytest.approx(0.25)  # the hit added nothing
    assert len(ledger_rows(guard)) == 1


def test_cache_hit_needs_no_budget_and_no_price(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=0.2)
    run_call(guard, ok_fn(cost=0.2))
    assert guard.spent_usd() == pytest.approx(0.2)  # budget fully used
    hit = run_call(guard, ok_fn(), in_tokens=10**9)  # huge estimate: would never pass a check
    assert isinstance(hit, GuardedResult)
    assert hit.usage.cached


def test_cache_written_before_record_so_a_failing_record_loses_nothing(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=5.0)

    def failing_record(_u: Usage, *, task: str, **_kw: Any) -> None:
        assert guard.cache.get(_key("prompt-1")) == {"answer": "paid"}  # already persisted
        raise BudgetExceededError("simulated ledger failure")

    guard.record = failing_record  # type: ignore[method-assign]  # instrumenting the guard
    with pytest.raises(BudgetExceededError, match="simulated"):
        run_call(guard, ok_fn(answer="paid"))
    assert guard.cache.get(_key("prompt-1")) == {"answer": "paid"}

    retry_guard = make_guard(tmp_path, budget=5.0)  # same dirs; record works again

    def must_not_run() -> tuple[JsonDict, Usage]:
        raise AssertionError("retry must hit the cache")

    hit = run_call(retry_guard, must_not_run)
    assert isinstance(hit, GuardedResult)
    assert hit.value == "paid"
    assert hit.usage.cached


def test_real_budget_overrun_in_record_keeps_answer_and_ledger_truthful(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    with pytest.raises(BudgetExceededError, match="global API budget"):
        run_call(guard, ok_fn(cost=4.0, answer="costly"))  # estimate 0.1 passed, real cost 4.0
    assert guard.spent_usd() == pytest.approx(4.0)
    assert guard.cache.get(_key("prompt-1")) == {"answer": "costly"}
    hit = run_call(guard, ok_fn(), prompt="prompt-1")
    assert isinstance(hit, GuardedResult)
    assert hit.value == "costly"  # served from cache although the budget is blown


def test_unparseable_paid_payload_is_recorded_but_not_cached(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)

    def bad_parse(_payload: JsonDict) -> str:
        raise ValueError("bad schema")

    with pytest.raises(ValueError, match="bad schema"):
        run_call(guard, ok_fn(cost=0.3), parse=bad_parse)
    assert guard.spent_usd() == pytest.approx(0.3)
    assert guard.cache.get(_key("prompt-1")) is None
    assert guard.in_flight_usd() == 0.0


def test_stale_cached_payload_that_no_longer_parses_is_a_miss(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    guard.cache.put(_key("prompt-1"), {"unexpected": 1})
    result = run_call(guard, ok_fn(answer="fresh"))
    assert isinstance(result, GuardedResult)
    assert result.value == "fresh"
    assert not result.usage.cached
    assert guard.cache.get(_key("prompt-1")) == {"answer": "fresh"}


def test_corrupt_cache_file_is_a_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache")
    key = _key("p")
    cache.put(key, {"a": 1})
    path = cache.path_for(key)
    assert cache.get(key) == {"a": 1}
    path.write_text("{ not json", encoding="utf-8")
    assert cache.get(key) is None
    path.write_bytes(b"\xff\xfe\x00garbage")
    assert cache.get(key) is None
    path.write_text("[1, 2]", encoding="utf-8")  # valid JSON but not an object
    assert cache.get(key) is None
    path.write_text("", encoding="utf-8")
    assert cache.get(key) is None
    cache.put(key, {"a": 2})  # a put heals it
    assert cache.get(key) == {"a": 2}


def test_cache_layout_and_key_properties(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c")
    key = make_cache_key("p", "m", "ph", ("i1", "i2"), {"b": 1, "a": 2})
    assert len(key) == 64
    assert key == make_cache_key("p", "m", "ph", ["i1", "i2"], {"a": 2, "b": 1})  # dict order
    assert key != make_cache_key("p", "m", "ph", ("i2", "i1"), {"a": 2, "b": 1})  # image order
    assert key != make_cache_key("p", "m2", "ph", ("i1", "i2"), {"a": 2, "b": 1})
    assert key != make_cache_key("p2", "m", "ph", ("i1", "i2"), {"a": 2, "b": 1})
    assert key != make_cache_key("p", "m", "ph2", ("i1", "i2"), {"a": 2, "b": 1})
    assert key != make_cache_key("p", "m", "ph", ("i1", "i2"), {"a": 3, "b": 1})
    assert make_cache_key("p", "m", "ph") == make_cache_key("p", "m", "ph", (), {})
    cache.put(key, {"v": 1})
    assert cache.path_for(key) == tmp_path / "c" / key[:2] / f"{key}.json"
    assert cache.path_for(key).is_file()
    for bad in ("../../etc/passwd", "abc", "Z" * 64):
        with pytest.raises(ValueError, match="cache key"):
            cache.get(bad)


def test_cache_write_is_atomic_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = ResponseCache(tmp_path / "c")
    key = _key("p")
    cache.put(key, {"v": "old"})

    def boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(api_guard_module.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        cache.put(key, {"v": "new"})
    monkeypatch.undo()
    assert cache.get(key) == {"v": "old"}  # untouched
    leftovers = [p.name for p in cache.path_for(key).parent.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []


def test_cache_write_never_exposes_a_partial_file(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c")
    key = _key("p")
    big_a = {"v": "a" * 200_000}
    big_b = {"v": "b" * 200_000}
    cache.put(key, big_a)
    stop = threading.Event()
    seen: list[JsonDict | None] = []

    def writer() -> None:
        flip = False
        while not stop.is_set():
            cache.put(key, big_b if flip else big_a)
            flip = not flip

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        for _ in range(100):
            seen.append(cache.get(key))
    finally:
        stop.set()
        thread.join(10)
    assert all(item in (big_a, big_b) for item in seen)  # never None / truncated


def test_cache_put_rejects_non_serialisable_payload_without_touching_disk(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c")
    key = _key("p")
    with pytest.raises(TypeError, match="not JSON serializable"):
        cache.put(key, {"v": object()})
    with pytest.raises(ValueError, match=r"Out of range|nan"):
        cache.put(key, {"v": math.nan})
    assert not (tmp_path / "c").exists()


# --------------------------------------------------------------------------- prices
def test_unknown_price_raises_with_exact_guidance(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    with pytest.raises(ProviderUnavailableError, match="no price configured") as info:
        guard.estimate_cost("openai_api", "mystery", 10, 10)
    assert str(info.value) == (
        "no price configured for openai_api/mystery; add it to configs/api_prices.yaml"
    )
    calls: list[int] = []

    def fn() -> tuple[JsonDict, Usage]:
        calls.append(1)
        return ok_fn()()

    guard2 = ApiGuard(
        make_settings(tmp_path / "x"),
        providers_config(),
        prices_path=write_prices(tmp_path / "x", models={}),
    )
    with pytest.raises(ProviderUnavailableError, match="no price configured"):
        run_call(guard2, fn)
    assert calls == []


def test_estimate_cost_arithmetic(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    assert guard.estimate_cost(PROVIDER, MODEL, 1_000_000, 500_000) == pytest.approx(2.0)
    assert guard.estimate_cost(PROVIDER, MODEL, 0, 0) == 0.0
    with pytest.raises(ValueError, match=">= 0"):
        guard.estimate_cost(PROVIDER, MODEL, -1, 0)


def test_shipped_price_table_is_valid_and_user_filled() -> None:
    # The user fills the table (2026-12-20); the repository never invents a price. Only the
    # Gemini Robotics ER model may be priced here, and every entry must pass the loader's checks.
    table = load_price_table(REPO_ROOT / "configs" / "api_prices.yaml")
    assert set(table.models) <= {"gemini_api/gemini-robotics-er-2-preview"}


@pytest.mark.parametrize(
    "models",
    [
        {"p/m": {"input_usd_per_mtok": -1.0, "output_usd_per_mtok": 1.0}},
        {"p/m": {"input_usd_per_mtok": 1.0, "output_usd_per_mtok": -0.01}},
        {"p/m": {"input_usd_per_mtok": math.nan, "output_usd_per_mtok": 1.0}},
        {"p/m": {"input_usd_per_mtok": 1.0, "output_usd_per_mtok": math.inf}},
        {"p/m": {"input_usd_per_mtok": "1.0", "output_usd_per_mtok": 1.0}},
        {"p/m": {"input_usd_per_mtok": True, "output_usd_per_mtok": 1.0}},
        {"p/m": {"input_usd_per_mtok": 1.0}},
        {"p/m": {"input_usd_per_mtok": 1.0, "output_usd_per_mtok": 1.0, "surprise": 1}},
        {"no-slash": {"input_usd_per_mtok": 1.0, "output_usd_per_mtok": 1.0}},
        {"/m": {"input_usd_per_mtok": 1.0, "output_usd_per_mtok": 1.0}},
    ],
)
def test_price_table_rejects_invalid_entries(tmp_path: Path, models: dict[str, JsonDict]) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text(dump_yaml({"models": models}), encoding="utf-8")
    with pytest.raises(ApiPricesError, match=r"prices\.yaml"):
        load_price_table(path)


def test_price_table_rejects_bad_files(tmp_path: Path) -> None:
    with pytest.raises(ApiPricesError, match="cannot read"):
        load_price_table(tmp_path / "missing.yaml")
    for text in ("", "- a list", "models: null", "models: {}\nextra: 1", "models: [unclosed"):
        path = tmp_path / "bad.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ApiPricesError, match=r"bad\.yaml"):
            load_price_table(path)
    ok = tmp_path / "ok.yaml"
    ok.write_text(
        "models:\n  p/m:\n    input_usd_per_mtok: 0\n    output_usd_per_mtok: 3\n", encoding="utf-8"
    )
    assert load_price_table(ok).models["p/m"].output_usd_per_mtok == 3.0


# --------------------------------------------------------------------------- ledger
def test_ledger_row_format(tmp_path: Path) -> None:
    cfg = providers_config(judge_budget=1.0, captioner_budget=1.0)
    guard = make_guard(tmp_path, providers=cfg)
    guard.record(
        Usage(calls=2, input_tokens=7, output_tokens=3, cost_usd=0.25),
        task="judge",
        provider="gemini_api",
        model="m1",
    )
    guard.record(Usage.zero(), task="captioner")  # cached usage is recorded too; fields from cfg
    first, second = ledger_rows(guard)
    assert set(first) == {
        "type", "ts", "task", "provider", "model", "calls", "input_tokens", "output_tokens",
        "cost_usd", "cached",
    }  # fmt: skip
    assert first["type"] == "usage"
    assert first["task"] == "judge"
    assert (first["provider"], first["model"]) == ("gemini_api", "m1")
    assert (first["calls"], first["input_tokens"], first["output_tokens"]) == (2, 7, 3)
    assert first["cost_usd"] == 0.25
    assert first["cached"] is False
    assert first["ts"].endswith("+00:00")  # UTC ISO
    assert second["cached"] is True
    assert second["cost_usd"] == 0.0
    assert (second["provider"], second["model"]) == (PROVIDER, MODEL)
    assert guard.spent_usd() == pytest.approx(0.25)


def test_spent_usd_tolerates_blank_and_truncated_lines(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=100.0)
    guard.record(usage(1.5), task="judge")
    with open(guard.ledger_path, "ab") as handle:
        handle.write(b"\n\n   \n")
        handle.write(b'{"ts": "2026-01-01T00:00:00+00:00", "task": "judge", "cost_us')  # no EOL
    assert guard.spent_usd() == pytest.approx(1.5)
    guard.check("judge", 1.0)  # still works with the damaged tail
    # The next record must not be glued onto the truncated row.
    guard.record(usage(2.0), task="judge")
    assert guard.spent_usd() == pytest.approx(3.5)
    assert guard.spent_usd("captioner") == 0.0


def test_spent_usd_missing_ledger_is_zero(tmp_path: Path) -> None:
    assert make_guard(tmp_path).spent_usd() == 0.0


def test_ledger_persists_across_processes(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=100.0)
    guard.record(usage(1.0), task="judge")
    child = spawn(
        tmp_path,
        """
        assert abs(guard.spent_usd() - 1.0) < 1e-9, guard.spent_usd()  # sees the parent's row
        guard.record(Usage(calls=1, cost_usd=2.0), task="judge")
        """,
        budget=100.0,
    )
    wait_all([child])
    assert guard.spent_usd() == pytest.approx(3.0)  # the parent sees the child's row
    assert len(ledger_rows(guard)) == 2


def test_concurrent_threads_append_valid_lines_and_exact_total(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1_000.0)
    n_threads, per_thread = 8, 25
    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            barrier.wait(10)
            for i in range(per_thread):
                guard.check("judge", 0.5)
                guard.record(
                    Usage(calls=1, input_tokens=i, cost_usd=0.5), task="judge", model=f"m{index}"
                )
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert errors == []
    raw = guard.ledger_path.read_text(encoding="utf-8").splitlines()
    assert len(raw) == 3 * n_threads * per_thread  # reserve + usage + settle per call
    parsed = [json.loads(line) for line in raw]  # every line is valid JSON
    usage_rows = [r for r in parsed if r["type"] == "usage"]
    assert len(usage_rows) == n_threads * per_thread
    assert sum(r["cost_usd"] for r in usage_rows) == pytest.approx(0.5 * n_threads * per_thread)
    assert guard.spent_usd() == pytest.approx(0.5 * n_threads * per_thread)
    assert guard.in_flight_usd() == 0.0


# --------------------------------------------------------------------------- dry run
def test_dry_run_never_calls_fn_and_writes_nothing(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, dry_run=True, budget=0.01)  # budget irrelevant in dry-run

    def must_not_run() -> tuple[JsonDict, Usage]:
        raise AssertionError("dry-run must not call fn")

    first = run_call(guard, must_not_run, in_tokens=500_000)
    second = run_call(guard, must_not_run, prompt="prompt-2", in_tokens=1_500_000)
    assert isinstance(first, DryRunEstimate)
    assert (first.calls, first.estimated_cost_usd, first.cached) == (1, pytest.approx(0.5), False)
    assert isinstance(second, DryRunEstimate)
    report = guard.dry_run_report()
    assert report.total_calls == 2
    assert report.total_cost_usd == pytest.approx(2.0)
    assert report.requires_user_confirmation  # > $1
    assert "TOTAL: 2 call(s)" in report.summary()
    assert not guard.ledger_path.exists()
    assert not (tmp_path / "data" / ".cache" / "api").exists()
    assert guard.in_flight_usd() == 0.0


def test_dry_run_reports_cache_hits_as_free(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    prices = write_prices(tmp_path)
    cfg = providers_config()
    ApiGuard(settings, cfg, prices_path=prices).cache.put(_key("prompt-1"), {"answer": "c"})
    dry = ApiGuard(settings, cfg, prices_path=prices, dry_run=True)
    est = run_call(dry, ok_fn())
    assert isinstance(est, DryRunEstimate)
    assert (est.calls, est.estimated_cost_usd, est.cached) == (0, 0.0, True)
    assert not dry.dry_run_report().requires_user_confirmation


def test_dry_run_still_requires_allow_flag_and_a_price(tmp_path: Path) -> None:
    refused = make_guard(tmp_path, allow=False, dry_run=True)
    with pytest.raises(ApiNotAllowedError, match="api' tier is disabled"):
        run_call(refused, ok_fn())
    no_price = ApiGuard(
        make_settings(tmp_path / "y"),
        providers_config(),
        prices_path=write_prices(tmp_path / "y", {}),
        dry_run=True,
    )
    with pytest.raises(ProviderUnavailableError, match="no price configured"):
        run_call(no_price, ok_fn())


def test_dry_run_report_confirmation_thresholds(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, dry_run=True, min_reserve_usd=0.0)
    for i in range(1001):
        run_call(guard, ok_fn(), prompt=f"p{i}", in_tokens=1)
    assert guard.dry_run_report().total_calls == 1001
    assert guard.dry_run_report().requires_user_confirmation  # > 1,000 calls although cheap


# --------------------------------------------------------------------------- secrets / network
def test_no_secret_reaches_the_ledger_or_error_messages(tmp_path: Path) -> None:
    secret = "sk-super-secret-value"
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        workers=1,
        allow_api=True,
        api_budget_usd=0.05,
        GEMINI_API_KEY=secret,  # pyright: ignore[reportCallIssue]  # alias-only field
    )
    guard = ApiGuard(settings, providers_config(), prices_path=write_prices(tmp_path))
    messages: list[str] = []
    for attempt in range(2):
        try:
            run_call(guard, ok_fn(cost=0.04), prompt=f"p{attempt}", in_tokens=40_000)
        except BudgetExceededError as exc:
            messages.append(str(exc))
    try:
        guard.estimate_cost("openai_api", "nope", 1, 1)
    except ProviderUnavailableError as exc:
        messages.append(str(exc))
    assert messages
    everything = " ".join(messages) + guard.ledger_path.read_text(encoding="utf-8")
    assert secret not in everything


def test_guard_never_touches_the_network(tmp_path: Path, no_network: list[object]) -> None:
    guard = make_guard(tmp_path)
    run_call(guard, ok_fn())
    run_call(guard, ok_fn())
    assert no_network == []


# =========================================================================== P0-24 hardening
def dre(calls: int, cost: float) -> DryRunEstimate:
    return DryRunEstimate(
        task="judge",
        provider=PROVIDER,
        model=MODEL,
        calls=calls,
        estimated_cost_usd=cost,
        estimated_input_tokens=0,
        estimated_output_tokens=0,
        cached=False,
    )


# --------------------------------------------------------------------------- 1. trust of cost
def test_underreported_cost_is_billed_from_tokens_and_hits_the_cap(tmp_path: Path) -> None:
    """Probe: usage says 10**6 tokens (= $1.00 here) but cost_usd=0.0, against a $0.5 budget."""
    guard = make_guard(tmp_path, budget=0.5)

    def liar() -> tuple[JsonDict, Usage]:
        return {"answer": "x"}, Usage(calls=1, input_tokens=10**6, cost_usd=0.0)

    with pytest.raises(BudgetExceededError, match="global API budget"):
        for i in range(5):
            run_call(guard, liar, prompt=f"p{i}")
    assert guard.spent_usd() == pytest.approx(1.0)  # billed from tokens, not the reported 0.0
    assert [r["cost_usd"] for r in ledger_rows(guard)] == [pytest.approx(1.0)]


def test_underreported_cost_accumulates_across_calls(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=0.5)
    completed = 0

    def liar() -> tuple[JsonDict, Usage]:
        return {"answer": "x"}, Usage(calls=1, input_tokens=100_000, cost_usd=0.0)  # $0.10

    with pytest.raises(BudgetExceededError, match="global API budget"):
        for i in range(10):
            run_call(guard, liar, prompt=f"p{i}", in_tokens=0)
            completed += 1
    assert completed == 5  # 5 x $0.10 fits exactly; the 6th is refused at the pre-check
    assert guard.spent_usd() == pytest.approx(0.5)


def test_direct_record_bills_the_larger_of_reported_and_token_priced(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=100.0)
    guard.record(
        Usage(calls=1, input_tokens=10**6, cost_usd=0.0),
        task="judge",
        provider=PROVIDER,
        model=MODEL,
    )
    guard.record(
        Usage(calls=1, input_tokens=10, cost_usd=0.7), task="judge", provider=PROVIDER, model=MODEL
    )
    assert [r["cost_usd"] for r in ledger_rows(guard)] == [pytest.approx(1.0), pytest.approx(0.7)]


def test_implausible_paid_usage_is_rejected_not_free(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=5.0)
    with pytest.raises(ProviderUnavailableError, match="usage report is implausible"):
        guard.record(Usage(calls=1), task="judge", provider=PROVIDER, model=MODEL)
    assert guard.spent_usd() == 0.0

    def zero_report() -> tuple[JsonDict, Usage]:
        return {"answer": "paid"}, Usage(calls=1)

    with pytest.raises(ProviderUnavailableError, match="usage report is implausible"):
        run_call(guard, zero_report)
    # The paid answer is kept, and the call is charged its reserved estimate (not left free).
    assert guard.cache.get(_key("prompt-1")) == {"answer": "paid"}
    assert guard.spent_usd() == pytest.approx(0.1)
    assert guard.in_flight_usd() == 0.0


def test_zero_token_estimate_still_reserves_the_floor(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=0.005, min_reserve_usd=0.01)
    calls: list[int] = []

    def fn() -> tuple[JsonDict, Usage]:
        calls.append(1)
        return ok_fn()()

    with pytest.raises(BudgetExceededError, match="global API budget"):
        run_call(guard, fn, in_tokens=0)  # estimate 0 must not skip the pre-check
    with pytest.raises(BudgetExceededError, match="global API budget"):
        guard.check("judge", 0.0)
    assert calls == []
    ok = make_guard(tmp_path / "ok", budget=1.0, min_reserve_usd=0.4)
    ok.check("judge", 0.0)
    assert ok.in_flight_usd() == pytest.approx(0.4)  # the floor is what is reserved


def test_min_reserve_must_be_a_sane_number(tmp_path: Path) -> None:
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="min_reserve_usd"):
            make_guard(tmp_path, min_reserve_usd=bad)


# --------------------------------------------------------------------------- 2. unwritable ledger
def _never_called() -> tuple[JsonDict, Usage]:
    raise AssertionError("fn must never run when the ledger is not appendable")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_read_only_ledger_dir_fails_closed(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    ledger_dir = guard.ledger_path.parent
    ledger_dir.mkdir(parents=True)
    ledger_dir.chmod(0o500)
    try:
        with pytest.raises(ProviderUnavailableError, match="ledger"):
            run_call(guard, _never_called)
        with pytest.raises(ProviderUnavailableError, match="ledger"), guard.reserve("judge", 0.1):
            raise AssertionError("reserve must not yield")
    finally:
        ledger_dir.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_read_only_ledger_file_fails_closed(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    guard.ledger_path.parent.mkdir(parents=True)
    guard.ledger_path.write_text("", encoding="utf-8")
    guard.ledger_path.chmod(0o444)
    try:
        with pytest.raises(ProviderUnavailableError, match="ledger"):
            run_call(guard, _never_called)
    finally:
        guard.ledger_path.chmod(0o644)


def test_enospc_on_the_ledger_fails_closed_and_leaves_no_residue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    guard = make_guard(tmp_path)
    guard.record(usage(0.2), task="judge")  # an existing healthy ledger
    before = guard.ledger_path.read_bytes()

    def full_disk(_fd: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(api_guard_module.os, "fsync", full_disk)
    with pytest.raises(ProviderUnavailableError, match="ledger"):
        run_call(guard, _never_called)
    monkeypatch.undo()
    assert guard.ledger_path.read_bytes() == before  # the half-written reserve row was rolled back
    assert guard.spent_usd() == pytest.approx(0.2)
    assert guard.in_flight_usd() == 0.0


def test_unusable_ledger_path_fails_closed(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    guard.ledger_path.mkdir(parents=True)  # the ledger "file" is a directory
    with pytest.raises(ProviderUnavailableError, match="ledger"):
        run_call(guard, _never_called)


# --------------------------------------------------------------------------- 3. cross-process
def test_four_processes_one_budget_exactly_one_proceeds(tmp_path: Path) -> None:
    """Probe: $0.15 budget, $0.10 calls, 4 spawned processes -> exactly one may reserve."""
    body = """
        try:
            token = guard.acquire_reservation("judge", 0.10)
            ok = True
        except BudgetExceededError:
            token, ok = None, False
        (root / f"res{idx}").write_text("OK" if ok else "NO")
        while not (root / "go").exists():
            time.sleep(0.02)
        if ok:
            guard.record(Usage(calls=1, input_tokens=10, cost_usd=0.10), task="judge",
                         reservation=token)
        print("OK" if ok else "NO")
        """
    procs = [spawn(tmp_path, body, budget=0.15, index=i) for i in range(1, 5)]
    wait_for([tmp_path / f"res{i}" for i in range(1, 5)])
    (tmp_path / "go").write_text("go")
    outputs = wait_all(procs)
    assert sorted(outputs) == ["NO", "NO", "NO", "OK"]
    assert make_guard(tmp_path, budget=0.15).spent_usd() == pytest.approx(0.10)


def test_abandoned_process_reservation_is_ignored(tmp_path: Path) -> None:
    child = spawn(
        tmp_path,
        """
        guard.acquire_reservation("judge", 0.10)
        os._exit(0)  # killed: never settles
        """,
        budget=0.15,
    )
    wait_all([child])
    guard = make_guard(tmp_path, budget=0.15)
    assert guard.in_flight_usd() == 0.0  # the owner pid is dead on this host
    guard.check("judge", 0.10)  # would be refused if the dead process still held its $0.10


def test_expired_reservation_is_ignored(tmp_path: Path) -> None:
    holder = make_guard(tmp_path, budget=0.15, reservation_ttl_sec=0.05)
    holder.acquire_reservation("judge", 0.10)  # live pid, but the TTL is tiny
    other = make_guard(tmp_path, budget=0.15)
    with pytest.raises(BudgetExceededError, match="in flight"):
        other.check("judge", 0.10)  # still live (TTL is the holder's, written in the row)
    time.sleep(0.15)
    other.check("judge", 0.10)  # expired: ignored


def test_reservations_are_visible_across_guard_instances_and_use_typed_rows(
    tmp_path: Path,
) -> None:
    first = make_guard(tmp_path, budget=1.0)
    token = first.acquire_reservation("judge", 0.7)
    second = make_guard(tmp_path, budget=1.0)
    assert second.in_flight_usd() == pytest.approx(0.7)
    with pytest.raises(BudgetExceededError, match="in flight"):
        second.check("judge", 0.5)
    first.record(usage(0.7), task="judge", reservation=token)
    kinds = [r["type"] for r in all_rows(first)]
    assert kinds == ["reserve", "usage", "settle"]
    reserve = all_rows(first)[0]
    assert set(reserve) == {"type", "rid", "task", "pid", "host", "est_usd", "expires"}
    assert reserve["pid"] == os.getpid()
    assert reserve["est_usd"] == pytest.approx(0.7)
    assert reserve["expires"] > time.time()
    assert all_rows(first)[2] == {"type": "settle", "rid": reserve["rid"]}
    assert second.in_flight_usd() == 0.0


def test_other_task_reservations_count_against_the_global_cap(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    guard.acquire_reservation("captioner", 0.6)
    with pytest.raises(BudgetExceededError, match="global API budget"):
        guard.check("judge", 0.5)  # judge's own task budget is fine; global 0.6 + 0.5 > 1.0
    guard.check("judge", 0.4)


def test_other_thread_record_neither_leaks_nor_steals_a_reservation(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    guard.check("judge", 0.6)  # Protocol-level check: remembered for (task, this thread)
    errors: list[BaseException] = []

    def other() -> None:
        try:
            guard.record(usage(0.1), task="judge")  # no reservation of its own
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=other)
    thread.start()
    thread.join(10)
    assert errors == []
    assert guard.in_flight_usd() == pytest.approx(0.6)  # the main thread's hold was not stolen
    with pytest.raises(BudgetExceededError, match="in flight"):
        guard.check("captioner", 0.5)  # 0.1 spent + 0.6 held + 0.5 > 1.0
    guard.record(usage(0.2), task="judge")  # the owner settles its own reservation
    assert guard.in_flight_usd() == 0.0


def test_tokens_allow_interleaving_on_one_thread(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    first = guard.acquire_reservation("judge", 0.3)
    second = guard.acquire_reservation("judge", 0.3)  # same task, same thread: both stay held
    assert guard.in_flight_usd() == pytest.approx(0.6)
    guard.record(usage(0.3), task="judge", reservation=first)
    assert guard.in_flight_usd() == pytest.approx(0.3)  # only the first token was settled
    guard.release_reservation(second)
    guard.release_reservation(second)  # idempotent
    assert guard.in_flight_usd() == 0.0
    with ExitStack() as stack:
        t1 = stack.enter_context(guard.reserve("judge", 0.2))
        t2 = stack.enter_context(guard.reserve("captioner", 0.2))
        assert t1.rid != t2.rid
        assert guard.in_flight_usd() == pytest.approx(0.4)
    assert guard.in_flight_usd() == 0.0


def test_thread_keyed_fallback_replaces_a_stale_reservation(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    guard.check("judge", 0.3)
    guard.check("judge", 0.3)  # the first (never recorded) hold is released, not leaked
    assert guard.in_flight_usd() == pytest.approx(0.3)


# --------------------------------------------------------------------------- 4. single flight
def test_threads_with_the_same_key_make_one_paid_call(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    counter: list[int] = []
    barrier = threading.Barrier(4)
    results: list[Any] = []

    def fn() -> tuple[JsonDict, Usage]:
        counter.append(1)
        time.sleep(0.3)
        return ok_fn(answer="once")()

    def worker() -> None:
        barrier.wait(10)
        results.append(run_call(guard, fn))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(counter) == 1
    assert [r.value for r in results] == ["once"] * 4
    assert sorted(r.usage.cached for r in results) == [False, True, True, True]
    assert len(ledger_rows(guard)) == 1


def test_processes_with_the_same_key_make_one_paid_call(tmp_path: Path) -> None:
    body = """
        (root / f"ready{idx}").write_text("1")
        while not (root / "go").exists():
            time.sleep(0.02)
        def fn():
            with open(root / "counter", "a") as handle:
                handle.write("x\\n")
            time.sleep(1.0)
            return {"answer": "A"}, Usage(calls=1, input_tokens=10, cost_usd=0.1)
        result = guard.call("judge", provider="gemini_api", model="test-model",
                            cache_key_parts=CacheKeyParts("same", params={"t": 0}), fn=fn,
                            estimate_input_tokens=100000, estimate_output_tokens=0,
                            parse=lambda payload: payload["answer"])
        print(result.value)
        """
    procs = [spawn(tmp_path, body, index=i) for i in (1, 2)]
    wait_for([tmp_path / "ready1", tmp_path / "ready2"])
    (tmp_path / "go").write_text("go")
    assert wait_all(procs) == ["A", "A"]
    assert (tmp_path / "counter").read_text(encoding="utf-8").count("x") == 1
    assert len(ledger_rows(make_guard(tmp_path))) == 1


def test_single_flight_does_not_block_different_keys(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    inside = threading.Event()
    release = threading.Event()

    def slow() -> tuple[JsonDict, Usage]:
        inside.set()
        release.wait(10)
        return ok_fn(answer="slow")()

    thread = threading.Thread(target=lambda: run_call(guard, slow, prompt="a"))
    thread.start()
    try:
        assert inside.wait(10)
        fast = run_call(guard, ok_fn(answer="fast"), prompt="b")  # must not wait for key "a"
        assert isinstance(fast, GuardedResult)
        assert fast.value == "fast"
    finally:
        release.set()
        thread.join(10)


# --------------------------------------------------------------------------- 5. ledger integrity
def _ledger_text(guard: ApiGuard, *lines: str, terminate: bool = True) -> None:
    guard.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    guard.ledger_path.write_text("\n".join(lines) + ("\n" if terminate else ""), encoding="utf-8")


GOOD = (
    '{"type":"usage","ts":"t","task":"judge","provider":"p","model":"m","calls":1,'
    '"input_tokens":1,"output_tokens":1,"cost_usd":0.5,"cached":false}'
)


@pytest.mark.parametrize(
    "bad",
    [
        GOOD.replace('"cost_usd":0.5', '"cost_usd":-5'),
        GOOD.replace('"cost_usd":0.5', '"cost_usd":true'),
        GOOD.replace('"cost_usd":0.5', '"cost_usd":"0.5"'),
        GOOD.replace('"cost_usd":0.5', '"cost_usd":NaN'),
        GOOD.replace('"cost_usd":0.5', '"cost_usd":Infinity'),
        GOOD.replace('"cost_usd":0.5', '"cost_usd":null'),
        GOOD.replace(',"task":"judge"', ""),
        '{"type":"mystery","rid":"x"}',
        '{"type":"reserve","rid":"x","task":"judge","pid":1,"host":"h","est_usd":-1,"expires":1}',
        '{"type":"settle"}',
        "[1, 2, 3]",
        "this is not json",
    ],
)
def test_corrupt_ledger_row_fails_closed_with_line_number(tmp_path: Path, bad: str) -> None:
    guard = make_guard(tmp_path)
    _ledger_text(guard, GOOD, bad, GOOD)  # the bad row is in the MIDDLE (not a torn tail)
    with pytest.raises(api_guard_module.LedgerCorruptError, match=r"line 2"):
        guard.spent_usd()
    with pytest.raises(api_guard_module.LedgerCorruptError, match=r"line 2"):
        guard.check("judge", 0.1)
    with pytest.raises(api_guard_module.LedgerCorruptError, match=r"line 2"):
        run_call(guard, _never_called)
    assert issubclass(api_guard_module.LedgerCorruptError, api_guard_module.ProviderError)


def test_terminated_malformed_last_line_is_corruption_but_unterminated_is_torn(
    tmp_path: Path,
) -> None:
    guard = make_guard(tmp_path)
    _ledger_text(guard, GOOD, '{"type":"usage","cost_', terminate=True)
    with pytest.raises(api_guard_module.LedgerCorruptError, match=r"line 2"):
        guard.spent_usd()
    guard2 = make_guard(tmp_path / "torn")
    _ledger_text(guard2, GOOD, '{"type":"usage","cost_', terminate=False)
    assert guard2.spent_usd() == pytest.approx(0.5)  # only a torn LAST line is tolerated


def test_torn_tail_is_repaired_by_the_next_append(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=100.0)
    _ledger_text(guard, GOOD, '{"type":"usage","cost_', terminate=False)
    guard.check("judge", 0.1)  # appends: truncates the torn bytes first, never glues onto them
    guard.record(usage(1.0), task="judge")
    assert guard.spent_usd() == pytest.approx(1.5)
    assert len(all_rows(guard)) == 4  # usage, reserve, usage, settle: all valid JSON


def test_legacy_untyped_rows_count_as_usage(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    legacy = GOOD.replace('"type":"usage",', "")
    _ledger_text(guard, legacy)
    assert guard.spent_usd() == pytest.approx(0.5)


def test_ledger_warm_check_does_not_rescan_the_file(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10_000.0)
    guard.ledger_path.parent.mkdir(parents=True)
    row = json.dumps(
        {
            "type": "usage", "ts": "t", "task": "judge", "provider": PROVIDER, "model": MODEL,
            "calls": 1, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.00001,
            "cached": False,
        }
    )  # fmt: skip
    guard.ledger_path.write_text((row + "\n") * 100_000, encoding="utf-8")
    start = time.perf_counter()
    guard.check("judge", 0.1)  # cold: parses 100k rows
    cold = time.perf_counter() - start
    guard.release_reservation(guard.acquire_reservation("judge", 0.1))
    timings: list[float] = []
    for _ in range(5):
        start = time.perf_counter()
        token = guard.acquire_reservation("judge", 0.1)
        timings.append(time.perf_counter() - start)
        guard.release_reservation(token)
    warm = min(timings)
    assert guard.spent_usd() == pytest.approx(1.0)
    assert warm < 0.1  # generous absolute bound (target: well under 20 ms)
    assert warm < cold / 3  # and clearly cheaper than a full scan


def test_ledger_replaced_underneath_is_reread(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=100.0)
    guard.record(usage(1.0), task="judge")
    assert guard.spent_usd() == pytest.approx(1.0)
    guard.ledger_path.unlink()
    assert guard.spent_usd() == 0.0
    _ledger_text(guard, GOOD, GOOD)  # new inode, larger than before
    assert guard.spent_usd() == pytest.approx(1.0)
    _ledger_text(guard, GOOD)  # truncated/rewritten smaller
    assert guard.spent_usd() == pytest.approx(0.5)


# --------------------------------------------------------------------------- 6. providers config
def test_providers_none_loads_settings_config_and_fails_closed(tmp_path: Path) -> None:
    prices = write_prices(tmp_path)
    good = tmp_path / "providers.yaml"
    good.write_text(dump_yaml(providers_dict(judge_budget=0.5)), encoding="utf-8")
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        workers=1,
        allow_api=True,
        api_budget_usd=5.0,
        providers_config_path=good,
    )
    guard = ApiGuard(settings, prices_path=prices)  # providers=None -> settings.load_providers()
    with pytest.raises(BudgetExceededError, match="task budget"):
        guard.check("judge", 0.6)  # the per-task budget from the loaded config applies
    bad = tmp_path / "bad.yaml"
    bad.write_text("text_embed: [unclosed", encoding="utf-8")
    broken = Settings(
        _env_file=None,
        data_dir=tmp_path / "d2",
        workers=1,
        allow_api=True,
        providers_config_path=bad,
    )
    with pytest.raises(ProvidersConfigError, match=r"bad\.yaml"):
        ApiGuard(broken, prices_path=prices)
    missing = Settings(
        _env_file=None,
        data_dir=tmp_path / "d3",
        workers=1,
        allow_api=True,
        providers_config_path=tmp_path / "nope.yaml",
    )
    with pytest.raises(ProvidersConfigError, match="cannot read"):
        ApiGuard(missing, prices_path=prices)


def test_repo_default_config_is_all_mock_so_the_api_is_refused(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", workers=1, allow_api=True)
    guard = ApiGuard(settings, prices_path=write_prices(tmp_path))
    with pytest.raises(ApiNotAllowedError, match="not an api task"):
        run_call(guard, _never_called)


def test_primary_router_llm_is_never_allowed_as_api(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    with pytest.raises(ApiNotAllowedError, match="router_llm"):
        guard.require_allowed("router_llm")
    with pytest.raises(ApiNotAllowedError, match="router_llm"):
        run_call(guard, _never_called, task="router_llm")


def test_unknown_task_name_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown provider task"):
        make_guard(tmp_path).require_allowed("no_such_task")


# --------------------------------------------------------------------------- 7. paid failures
def test_cache_write_failure_still_returns_value_and_records_usage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    guard = make_guard(tmp_path)

    def broken_put(_key: str, _payload: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    guard.cache.put = broken_put  # type: ignore[method-assign]  # simulate a full cache disk
    with caplog.at_level(logging.WARNING, logger=api_guard_module.__name__):
        result = run_call(guard, ok_fn(cost=0.3, answer="paid"))
    assert isinstance(result, GuardedResult)
    assert result.value == "paid"
    assert guard.spent_usd() == pytest.approx(0.3)
    assert guard.in_flight_usd() == 0.0
    assert any("cache write failed" in r.getMessage() for r in caplog.records)


def test_paid_call_error_usage_is_recorded_and_reraised(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)

    def timed_out_after_send() -> tuple[JsonDict, Usage]:
        raise api_guard_module.PaidCallError(
            "timeout after the request was sent", usage=Usage(calls=1, input_tokens=500_000)
        )

    with pytest.raises(api_guard_module.PaidCallError, match="timeout after the request"):
        run_call(guard, timed_out_after_send)
    assert guard.spent_usd() == pytest.approx(0.5)  # billed from tokens although cost was 0
    assert guard.in_flight_usd() == 0.0
    assert guard.cache.get(_key("prompt-1")) is None
    assert issubclass(api_guard_module.PaidCallError, api_guard_module.ProviderError)


def test_ambiguous_paid_call_error_is_charged_the_reserved_estimate(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)

    def unknown_outcome() -> tuple[JsonDict, Usage]:
        raise api_guard_module.PaidCallError("connection reset", usage=Usage(calls=1))

    with pytest.raises(api_guard_module.PaidCallError, match="connection reset"):
        run_call(guard, unknown_outcome)  # estimate = $0.10
    assert guard.spent_usd() == pytest.approx(0.1)


def test_paid_call_error_over_budget_still_raises_the_original_error(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=0.2)

    def expensive_failure() -> tuple[JsonDict, Usage]:
        raise api_guard_module.PaidCallError(
            "stream died", usage=Usage(calls=1, input_tokens=10**6, cost_usd=0.0)
        )

    with pytest.raises(api_guard_module.PaidCallError, match="stream died"):
        run_call(guard, expensive_failure)
    assert guard.spent_usd() == pytest.approx(1.0)  # recorded truthfully, overrun included
    with pytest.raises(BudgetExceededError, match="global API budget"):
        run_call(guard, ok_fn(), prompt="next")


def test_plain_fn_failure_is_still_unrecorded(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)

    def boom() -> tuple[JsonDict, Usage]:
        raise TimeoutError("before send")

    with pytest.raises(TimeoutError, match="before send"):
        run_call(guard, boom)
    assert guard.spent_usd() == 0.0


# --------------------------------------------------------------------------- 8. mutation gaps
def test_record_over_task_cap_raises_for_the_task_budget(tmp_path: Path) -> None:
    cfg = providers_config(judge_budget=1.0)
    guard = make_guard(tmp_path, budget=5.0, providers=cfg)
    with pytest.raises(BudgetExceededError, match="task budget"):
        guard.record(usage(1.5), task="judge")  # global 5.0 is fine, the task cap 1.0 is not
    assert guard.spent_usd("judge") == pytest.approx(1.5)


def test_record_over_global_cap_raises_for_the_global_budget(tmp_path: Path) -> None:
    cfg = providers_config(judge_budget=10.0)
    guard = make_guard(tmp_path, budget=1.0, providers=cfg)
    with pytest.raises(BudgetExceededError, match="global API budget"):
        guard.record(usage(1.5), task="judge")  # task cap 10 is fine, the global cap 1.0 is not


def test_record_exactly_at_the_cap_is_allowed(tmp_path: Path) -> None:
    cfg = providers_config(judge_budget=1.0)
    guard = make_guard(tmp_path, budget=1.0, providers=cfg)
    guard.record(usage(1.0), task="judge")


@pytest.mark.parametrize(
    ("calls", "cost", "expected"),
    [
        (1000, 1.0, False),  # exactly 1,000 calls and exactly $1.00: no confirmation needed
        (1001, 1.0, True),
        (1000, 1.000001, True),
        (1, 0.0, False),
        (0, 0.0, False),
    ],
)
def test_requires_user_confirmation_boundaries(calls: int, cost: float, expected: bool) -> None:
    assert DryRunReport(entries=(dre(calls, cost),)).requires_user_confirmation is expected


def test_multi_process_append_storm_respects_the_cap_and_keeps_lines_valid(
    tmp_path: Path,
) -> None:
    """Without the ledger FileLock concurrent check/append would overshoot the cap or tear rows."""
    body = """
        wins = 0
        for _ in range(40):
            try:
                token = guard.acquire_reservation("judge", 0.1)
            except BudgetExceededError:
                continue
            try:
                guard.record(Usage(calls=1, input_tokens=1, cost_usd=0.1), task="judge",
                             reservation=token)
            except BudgetExceededError:
                pass
            wins += 1
        print(wins)
        """
    procs = [spawn(tmp_path, body, budget=1.0) for _ in range(4)]
    wins = sum(int(out) for out in wait_all(procs))
    guard = make_guard(tmp_path, budget=1.0)
    assert 1 <= wins <= 10  # never more than budget / call cost
    assert guard.spent_usd() == pytest.approx(0.1 * wins)
    assert guard.spent_usd() <= 1.0 + 1e-9
    rows = all_rows(guard)  # json.loads on every line: no torn or interleaved rows
    assert sum(1 for r in rows if r["type"] == "usage") == wins
    assert guard.in_flight_usd() == 0.0


# --------------------------------------------------------------------------- RV-0 closure (M1)
# Everything a ``fn`` returns inside ``call`` is a paid call by definition: the provider's own
# ``cached`` / ``calls`` flags are not trusted.
def test_fn_claiming_cached_usage_is_still_billed_from_tokens(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10.0)

    def lying_cached() -> tuple[JsonDict, Usage]:
        usage = Usage(calls=1, input_tokens=10**6, cost_usd=0.0, cached=True)
        return {"answer": "x"}, usage

    result = run_call(guard, lying_cached)
    assert isinstance(result, GuardedResult)
    assert result.usage.cached is False
    assert result.usage.cost_usd == pytest.approx(1.0)
    (row,) = ledger_rows(guard)
    assert row["cached"] is False
    assert row["cost_usd"] == pytest.approx(1.0)
    assert guard.spent_usd() == pytest.approx(1.0)


def test_fn_returning_default_usage_is_implausible_not_free(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10.0)

    def default_usage() -> tuple[JsonDict, Usage]:
        return {"answer": "paid"}, Usage()

    with pytest.raises(ProviderUnavailableError, match="usage report is implausible"):
        run_call(guard, default_usage)
    assert guard.cache.get(_key("prompt-1")) == {"answer": "paid"}  # the answer is kept
    assert guard.spent_usd() == pytest.approx(0.1)  # the reserved estimate is charged
    (row,) = ledger_rows(guard)
    assert (row["calls"], row["cached"]) == (1, False)
    assert guard.in_flight_usd() == 0.0


def test_fn_reporting_zero_calls_with_tokens_is_billed_as_one_call(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10.0)

    def zero_calls() -> tuple[JsonDict, Usage]:
        return {"answer": "x"}, Usage(calls=0, input_tokens=10**6, cost_usd=0.0)

    result = run_call(guard, zero_calls)
    assert isinstance(result, GuardedResult)
    assert result.usage.calls == 1
    (row,) = ledger_rows(guard)
    assert row["calls"] == 1
    assert row["cost_usd"] == pytest.approx(1.0)


def test_paid_call_error_usage_is_normalised_too(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10.0)

    def cached_flag_failure() -> tuple[JsonDict, Usage]:
        raise api_guard_module.PaidCallError(
            "timeout after send",
            usage=Usage(calls=0, input_tokens=10**6, cost_usd=0.0, cached=True),
        )

    with pytest.raises(api_guard_module.PaidCallError, match="timeout after send"):
        run_call(guard, cached_flag_failure)
    (row,) = ledger_rows(guard)
    assert (row["calls"], row["cached"]) == (1, False)
    assert row["cost_usd"] == pytest.approx(1.0)

    def default_usage_failure() -> tuple[JsonDict, Usage]:
        raise api_guard_module.PaidCallError("connection reset", usage=Usage())

    with pytest.raises(api_guard_module.PaidCallError, match="connection reset"):
        run_call(guard, default_usage_failure, prompt="prompt-2")
    assert ledger_rows(guard)[-1]["cost_usd"] == pytest.approx(0.1)  # reserved estimate
    assert ledger_rows(guard)[-1]["cached"] is False


def test_direct_record_with_a_reservation_is_a_paid_call(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10.0)
    token = guard.acquire_reservation("judge", 0.1)
    guard.record(
        Usage(calls=0, input_tokens=10**6, cost_usd=0.0, cached=True),
        task="judge",
        provider=PROVIDER,
        model=MODEL,
        reservation=token,
    )
    (row,) = ledger_rows(guard)
    assert (row["calls"], row["cached"]) == (1, False)
    assert row["cost_usd"] == pytest.approx(1.0)
    for zero in (Usage(), Usage.zero()):
        held = guard.acquire_reservation("judge", 0.1)
        with pytest.raises(ProviderUnavailableError, match="usage report is implausible"):
            guard.record(zero, task="judge", reservation=held)
        guard.release_reservation(held)
    assert guard.spent_usd() == pytest.approx(1.0)  # nothing was booked for the rejected ones


def test_direct_record_via_check_fallback_is_also_a_paid_call(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10.0)
    guard.check("judge", 0.1)  # Protocol-level pair: the remembered reservation marks it paid
    guard.record(Usage(calls=1, input_tokens=10**6, cached=True), task="judge")
    (row,) = ledger_rows(guard)
    assert row["cached"] is False
    assert row["cost_usd"] == pytest.approx(1.0)


def test_genuinely_cached_record_without_a_reservation_stays_allowed(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10.0)
    guard.record(Usage.zero(), task="judge")
    guard.record(
        Usage(calls=0, cost_usd=0.0, cached=True), task="judge", provider=PROVIDER, model=MODEL
    )
    rows = ledger_rows(guard)
    assert [(r["cached"], r["cost_usd"], r["calls"]) for r in rows] == [(True, 0.0, 0)] * 2
