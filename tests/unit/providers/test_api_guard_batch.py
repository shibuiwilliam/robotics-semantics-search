"""Unit tests of the batch extensions of the API guard (ADR-0023 D-6, P7-F3).

Safety-critical: a closure review (P7-RV1) follows. Hermetic: tmp dirs, an injected clock (so the
72 h rules need no sleeping), no network (any socket connect fails the test). The existing guard
tests live in ``test_api_guard.py`` and are untouched; this file only covers what D-6 adds:
batch reservations (TTL 72 h, exempt from the owner-pid rule, one active per task), the ``bind``
row, the idempotent usage import, ``batch_factor`` and the ``PaidCallError`` pickle fix.

The last section holds hand-written MUTATION checks: each one breaks one safety line of the guard
at runtime and shows that the scenario test of the same name fails.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pickle
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from robosearch.providers import api_guard as ag
from robosearch.providers.api_guard import (
    ApiGuard,
    ApiPricesError,
    BatchChargeResult,
    BatchReservationError,
    BatchUsageEntry,
    LedgerCorruptError,
    PaidCallError,
    PriceTable,
    Reservation,
    load_price_table,
)
from robosearch.providers.base import Usage
from robosearch.providers.gemini_robotics import GeminiIncompleteError
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderUnavailableError,
)
from robosearch.settings import ProvidersConfig, Settings

pytestmark = pytest.mark.unit

PROVIDER, MODEL = "gemini_api", "test-model"
JsonDict = dict[str, Any]
H72 = 72 * 3600.0
PRICE_IN, PRICE_OUT = 1.0, 2.0  # USD per Mtok (test numbers only)


# --------------------------------------------------------------------------- plumbing
@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    hits: list[object] = []

    def _refuse(self: socket.socket, address: object) -> None:
        hits.append(address)
        raise AssertionError(f"network access attempted: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    yield
    assert hits == []


class Clock:
    """A settable wall clock shared by every guard of one test (``ApiGuard(clock=...)``)."""

    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_settings(tmp_path: Path, *, allow: bool = True, budget: float = 5.0) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        workers=1,
        allow_api=allow,
        api_budget_usd=budget,
    )


def write_prices(tmp_path: Path, *, factor: object | None = None) -> Path:
    entry: JsonDict = {"input_usd_per_mtok": PRICE_IN, "output_usd_per_mtok": PRICE_OUT}
    if factor is not None:
        entry["batch_factor"] = factor
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "prices.yaml"
    path.write_text(json.dumps({"models": {f"{PROVIDER}/{MODEL}": entry}}), encoding="utf-8")
    return path


def providers_config(*, judge_budget: float = 100.0, captioner_budget: float = 100.0) -> Any:
    mock: JsonDict = {"tier": "mock", "provider": "mock"}

    def api(budget: float) -> JsonDict:
        return {"tier": "api", "provider": PROVIDER, "model": MODEL, "budget_usd": budget}

    return ProvidersConfig.model_validate(
        {
            "text_embed": {**mock, "dims": 8},
            "video_embed": {**mock, "dims": 8},
            "ts_embed": {**mock, "dims": 8},
            "captioner": api(captioner_budget),
            "router_llm": mock,
            "judge": api(judge_budget),
        }
    )


def make_guard(
    tmp_path: Path,
    clock: Clock | None = None,
    *,
    allow: bool = True,
    budget: float = 5.0,
    factor: object | None = None,
    judge_budget: float = 100.0,
    dry_run: bool = False,
    batch_ttl: float | None = None,
) -> ApiGuard:
    kwargs: JsonDict = {}
    if batch_ttl is not None:
        kwargs["batch_reservation_ttl_sec"] = batch_ttl
    return ApiGuard(
        make_settings(tmp_path, allow=allow, budget=budget),
        providers_config(judge_budget=judge_budget),
        prices_path=write_prices(tmp_path, factor=factor),
        dry_run=dry_run,
        clock=clock if clock is not None else time.time,
        **kwargs,
    )


def rows(guard: ApiGuard) -> list[JsonDict]:
    if not guard.ledger_path.is_file():
        return []
    text = guard.ledger_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def rows_of(guard: ApiGuard, kind: str) -> list[JsonDict]:
    return [r for r in rows(guard) if r.get("type", "usage") == kind]


def entry(key: str, tokens_in: int = 1_000_000, tokens_out: int = 500_000) -> BatchUsageEntry:
    return BatchUsageEntry(key=key, input_tokens=tokens_in, output_tokens=tokens_out)


def dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def write_rows(guard: ApiGuard, *lines: JsonDict) -> None:
    guard.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(guard.ledger_path, "a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")


# =========================================================================== batch reservation
def test_batch_reservation_row_carries_kind_ttl_and_no_job_yet(tmp_path: Path) -> None:
    clock = Clock()
    guard = make_guard(tmp_path, clock)
    token = guard.acquire_batch_reservation("judge", 0.75)
    (row,) = rows_of(guard, "reserve")
    assert row["kind"] == "batch"
    assert "job" not in row
    assert row["rid"] == token.rid and row["task"] == "judge"
    assert row["est_usd"] == pytest.approx(0.75)
    assert row["expires"] == pytest.approx(clock.now + H72)
    assert row["pid"] == os.getpid()
    assert token.kind == "batch" and token.job is None and not token.settled
    assert guard.in_flight_usd() == pytest.approx(0.75)


def test_interactive_reservation_rows_are_unchanged_by_the_extension(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_reservation("judge", 0.5)
    (row,) = rows_of(guard, "reserve")
    assert set(row) == {"type", "rid", "task", "pid", "host", "est_usd", "expires"}
    assert token.kind == "interactive"


def test_batch_reservation_refused_without_the_allow_flag(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, allow=False)
    with pytest.raises(ApiNotAllowedError):
        guard.acquire_batch_reservation("judge", 0.5)
    assert rows(guard) == []


def test_batch_reservation_refused_for_non_api_and_embedding_tasks(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    for task in ("text_embed", "video_embed", "ts_embed", "router_llm"):
        with pytest.raises(ApiNotAllowedError):
            guard.acquire_batch_reservation(task, 0.5)
    with pytest.raises(ValueError, match="unknown provider task"):
        guard.acquire_batch_reservation("nope", 0.5)
    assert rows(guard) == []


def test_batch_reservation_refused_in_dry_run_mode(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, dry_run=True)
    with pytest.raises(BatchReservationError, match="dry run"):
        guard.acquire_batch_reservation("judge", 0.5)
    assert rows(guard) == []


def test_batch_reservation_rejects_bad_estimates(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="estimated_cost_usd"):
            guard.acquire_batch_reservation("judge", bad)


def test_batch_reservation_ttl_is_configurable_and_validated(
    tmp_path: Path,
) -> None:
    clock = Clock()
    guard = make_guard(tmp_path, clock, batch_ttl=2 * H72)
    guard.acquire_batch_reservation("judge", 0.5)
    assert rows_of(guard, "reserve")[0]["expires"] == pytest.approx(clock.now + 2 * H72)
    for bad in (0.0, -5.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="batch_reservation_ttl_sec"):
            make_guard(tmp_path / "x", batch_ttl=bad)


def scenario_batch_reservation_survives_the_interactive_ttl(tmp_path: Path) -> None:
    clock = Clock()
    holder = make_guard(tmp_path, clock, budget=1.0)
    holder.acquire_batch_reservation("judge", 0.6)
    clock.advance(901)  # past the 900 s interactive TTL
    other = make_guard(tmp_path, clock, budget=1.0)
    assert other.in_flight_usd() == pytest.approx(0.6)
    with pytest.raises(BudgetExceededError, match="in flight"):
        other.acquire_reservation("captioner", 0.5)


def test_batch_reservation_survives_the_900s_ttl(tmp_path: Path) -> None:
    scenario_batch_reservation_survives_the_interactive_ttl(tmp_path)


def test_interactive_reservation_still_expires_after_900s(tmp_path: Path) -> None:
    clock = Clock()
    guard = make_guard(tmp_path, clock, budget=1.0)
    guard.acquire_reservation("judge", 0.6)
    clock.advance(901)
    assert guard.in_flight_usd() == 0.0


def scenario_batch_reservation_counts_with_a_dead_owner(tmp_path: Path) -> None:
    """A batch row of a dead process on this host still counts; an interactive row does not."""
    clock = Clock()
    guard = make_guard(tmp_path, clock, budget=2.0)
    host = socket.gethostname()
    pid = dead_pid()
    expires = clock.now + H72
    write_rows(
        guard,
        {"type": "reserve", "rid": "b" * 32, "task": "judge", "pid": pid, "host": host,
         "est_usd": 0.6, "expires": expires, "kind": "batch", "job": "batches/dead-owner"},
        {"type": "reserve", "rid": "i" * 32, "task": "captioner", "pid": pid, "host": host,
         "est_usd": 0.7, "expires": expires},
    )  # fmt: skip
    # The interactive row is ignored (owner pid dead), the batch row is counted (F1).
    assert guard.in_flight_usd() == pytest.approx(0.6)
    assert guard.in_flight_usd("captioner") == 0.0
    assert guard.in_flight_usd("judge") == pytest.approx(0.6)


def test_batch_reservation_counts_after_its_owner_pid_is_gone(tmp_path: Path) -> None:
    scenario_batch_reservation_counts_with_a_dead_owner(tmp_path)


def test_batch_reservation_of_a_finished_child_process_keeps_blocking_the_budget(
    tmp_path: Path,
) -> None:
    """The real shape of F1: the submitting process exits, the job runs on."""
    guard = make_guard(tmp_path, budget=1.0)
    providers_path = tmp_path / "providers.yaml"
    mock: JsonDict = {"tier": "mock", "provider": "mock"}
    judge: JsonDict = {"tier": "api", "provider": PROVIDER, "model": MODEL, "budget_usd": 100.0}
    providers_path.write_text(
        json.dumps(
            {
                "text_embed": {**mock, "dims": 8},
                "video_embed": {**mock, "dims": 8},
                "ts_embed": {**mock, "dims": 8},
                "captioner": mock,
                "router_llm": mock,
                "judge": judge,
            }
        ),
        encoding="utf-8",
    )
    script = tmp_path / "submit_and_exit.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from robosearch.providers.api_guard import ApiGuard\n"
        "from robosearch.settings import Settings\n"
        "root, providers, prices = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])\n"
        "settings = Settings(_env_file=None, data_dir=root / 'data', workers=1, allow_api=True,\n"
        "                    api_budget_usd=1.0, providers_config_path=providers)\n"
        "ApiGuard(settings, prices_path=prices).acquire_batch_reservation('judge', 0.7)\n",
        encoding="utf-8",
    )
    prices = write_prices(tmp_path)
    subprocess.run(
        [sys.executable, str(script), str(tmp_path), str(providers_path), str(prices)], check=True
    )
    assert guard.in_flight_usd() == pytest.approx(0.7)  # owner exited; reservation still counts
    with pytest.raises(BudgetExceededError, match="in flight"):
        guard.acquire_reservation("judge", 0.5)


def test_batch_reservation_counts_until_72h_and_is_reported_after_not_freed_before(
    tmp_path: Path,
) -> None:
    clock = Clock()
    guard = make_guard(tmp_path, clock, budget=1.0)
    token = guard.acquire_batch_reservation("judge", 0.6)
    clock.advance(H72 - 60)
    assert guard.in_flight_usd() == pytest.approx(0.6)  # not silently freed earlier
    (info,) = guard.list_batch_reservations()
    assert info.state == "active" and info.flag is None and not info.expired_unsettled
    clock.advance(120)  # 72 h passed without a settle
    assert guard.in_flight_usd() == 0.0  # the row has expired (D-6 (7)) ...
    (info,) = guard.list_batch_reservations()  # ... but it is reported, loudly
    assert info.rid == token.rid
    assert info.state == "expired_unsettled" and info.expired_unsettled
    assert info.flag == ag.RESERVATION_EXPIRED_UNSETTLED == "reservation_expired_unsettled"
    assert guard.expired_unsettled_batches() == [info]


def test_expired_unsettled_batch_blocks_a_new_batch_of_the_same_task_until_resolved(
    tmp_path: Path,
) -> None:
    clock = Clock()
    guard = make_guard(tmp_path, clock)
    old = guard.acquire_batch_reservation("judge", 0.2)
    clock.advance(H72 + 1)
    with pytest.raises(BatchReservationError, match="reservation_expired_unsettled"):
        guard.acquire_batch_reservation("judge", 0.2)
    guard.acquire_batch_reservation("captioner", 0.2)  # another task is not blocked
    guard.settle_batch(old, force=True)  # the orchestrator resolved it with the user
    guard.acquire_batch_reservation("judge", 0.2)


def test_batch_budget_test_uses_the_estimate_against_the_global_cap(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    with pytest.raises(BudgetExceededError, match="global"):
        guard.acquire_batch_reservation("judge", 1.01)
    assert rows(guard) == []  # nothing written on refusal
    guard.acquire_batch_reservation("judge", 1.0)  # the exact boundary is allowed


def test_batch_budget_test_uses_the_task_cap(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=10.0, judge_budget=0.5)
    with pytest.raises(BudgetExceededError, match="task budget"):
        guard.acquire_batch_reservation("judge", 0.6)
    guard.acquire_batch_reservation("judge", 0.5)


def test_batch_budget_test_counts_spent_and_other_reservations(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=1.0)
    guard.acquire_reservation("captioner", 0.5)  # interactive, live
    with pytest.raises(BudgetExceededError, match="in flight"):
        guard.acquire_batch_reservation("judge", 0.6)
    guard.acquire_batch_reservation("judge", 0.5)
    # and a batch reservation counts against later interactive reservations
    with pytest.raises(BudgetExceededError):
        guard.acquire_reservation("captioner", 0.1)


def test_at_most_one_active_batch_reservation_per_task(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    first = guard.acquire_batch_reservation("judge", 0.1)
    with pytest.raises(BatchReservationError, match="already has an active batch reservation"):
        guard.acquire_batch_reservation("judge", 0.1)
    other_process_view = make_guard(tmp_path)
    with pytest.raises(BatchReservationError):
        other_process_view.acquire_batch_reservation("judge", 0.1)
    guard.acquire_batch_reservation("captioner", 0.1)  # one per TASK, not global
    guard.settle_batch(first, force=True)
    guard.acquire_batch_reservation("judge", 0.1)  # free again after the settle
    assert len(rows_of(guard, "reserve")) == 3


def test_batch_reservation_is_not_taken_when_the_ledger_is_unwritable(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    guard.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    guard.ledger_path.mkdir()  # the ledger path is a directory: not appendable
    with pytest.raises(ProviderUnavailableError, match="no ledger, no paid call"):
        guard.acquire_batch_reservation("judge", 0.1)


def test_batch_reservation_fails_closed_on_a_read_only_ledger_file(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    guard.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    guard.ledger_path.write_text("", encoding="utf-8")
    guard.ledger_path.chmod(0o444)
    try:
        if os.access(guard.ledger_path, os.W_OK):
            pytest.skip("running as a user that ignores file modes")
        with pytest.raises(ProviderUnavailableError):
            guard.acquire_batch_reservation("judge", 0.1)
    finally:
        guard.ledger_path.chmod(0o644)


# =========================================================================== bind row
def test_bind_row_binds_the_job_and_is_visible_to_other_processes(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 0.4)
    guard.bind_batch(token, "batches/abc")
    assert token.job == "batches/abc"
    assert rows_of(guard, "bind") == [{"type": "bind", "rid": token.rid, "job": "batches/abc"}]
    fresh = make_guard(tmp_path)
    (info,) = fresh.list_batch_reservations()
    assert info.job == "batches/abc" and info.rid == token.rid and info.task == "judge"
    found = fresh.find_batch_reservation(job="batches/abc")
    assert found is not None and found.rid == token.rid and found.job == "batches/abc"
    by_rid = fresh.find_batch_reservation(rid=token.rid)
    assert by_rid is not None and by_rid.job == "batches/abc"
    assert fresh.find_batch_reservation(job="batches/other") is None


def test_bind_is_idempotent_for_the_same_job_and_refuses_another(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 0.4)
    guard.bind_batch(token, "batches/abc")
    guard.bind_batch(token, "batches/abc")
    assert len(rows_of(guard, "bind")) == 1
    with pytest.raises(BatchReservationError, match="already bound"):
        guard.bind_batch(token, "batches/xyz")
    other = guard.acquire_batch_reservation("captioner", 0.1)
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="job"):
            guard.bind_batch(other, bad)


def test_unbound_reservation_is_recovered_by_rid_and_then_bound(tmp_path: Path) -> None:
    """A crash between job creation and the bind row (D-6 lifecycle step 3)."""
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 0.4)
    del token  # the process died: only the ledger knows the reservation
    fresh = make_guard(tmp_path)
    (info,) = fresh.list_batch_reservations()
    assert info.job is None and info.state == "active"  # `er batch status` shows it unbound
    recovered = fresh.find_batch_reservation(rid=info.rid)
    assert recovered is not None
    fresh.bind_batch(recovered, "batches/from-manifest")
    again = make_guard(tmp_path).find_batch_reservation(job="batches/from-manifest")
    assert again is not None and again.rid == info.rid


def test_bind_refuses_a_settled_or_interactive_reservation(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    interactive = guard.acquire_reservation("judge", 0.1)
    with pytest.raises(BatchReservationError, match="not a batch reservation"):
        guard.bind_batch(interactive, "batches/abc")
    batch = guard.acquire_batch_reservation("captioner", 0.1)
    guard.settle_batch(batch, force=True)
    with pytest.raises(BatchReservationError, match="not held"):
        guard.bind_batch(batch, "batches/abc")


# =========================================================================== charging and settling
def test_import_charges_per_key_then_settles_and_frees_the_reservation(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    result = guard.charge_batch_usage(
        token,
        job="batches/j1",
        entries=[entry("k1"), entry("k2", 200_000, 100_000)],
        provider=PROVIDER,
        model=MODEL,
    )
    assert isinstance(result, BatchChargeResult)
    assert result.charged == ("k1", "k2") and result.skipped == ()
    assert result.charged_usd == pytest.approx(2.0 + 0.4)
    assert result.over_budget is None
    assert guard.in_flight_usd() == pytest.approx(4.0)  # settle comes AFTER the usage rows
    guard.settle_batch(token, job_terminal=True)
    assert token.settled
    assert guard.in_flight_usd() == 0.0
    usage_rows = rows_of(guard, "usage")
    assert [r["key"] for r in usage_rows] == ["k1", "k2"]
    for r in usage_rows:
        assert r["batch"] is True and r["job"] == "batches/j1"
        assert r["task"] == "judge" and r["provider"] == PROVIDER and r["model"] == MODEL
        assert r["calls"] == 1 and r["cached"] is False
    assert guard.spent_usd() == pytest.approx(2.4)
    assert guard.spent_usd("judge") == pytest.approx(2.4)
    assert [r["type"] for r in rows(guard)] == ["reserve", "bind", "usage", "usage", "settle"]


def test_charge_requires_a_held_bound_matching_reservation(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 4.0)
    with pytest.raises(BatchReservationError, match="not bound"):
        guard.charge_batch_usage(
            token, job="batches/j1", entries=[entry("k")], provider=PROVIDER, model=MODEL
        )
    guard.bind_batch(token, "batches/j1")
    with pytest.raises(BatchReservationError, match="bound to"):
        guard.charge_batch_usage(
            token, job="batches/other", entries=[entry("k")], provider=PROVIDER, model=MODEL
        )
    guard.settle_batch(token, job_terminal=True)
    with pytest.raises(BatchReservationError, match="not held"):
        guard.charge_batch_usage(
            token, job="batches/j1", entries=[entry("k")], provider=PROVIDER, model=MODEL
        )
    assert rows_of(guard, "usage") == []


def test_charge_after_72h_still_records_the_real_cost(tmp_path: Path) -> None:
    """A late import must not lose the bill just because the reservation row expired."""
    clock = Clock()
    guard = make_guard(tmp_path, clock)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    clock.advance(H72 + 10)
    assert guard.in_flight_usd() == 0.0
    result = guard.charge_batch_usage(
        token, job="batches/j1", entries=[entry("k1")], provider=PROVIDER, model=MODEL
    )
    assert result.charged == ("k1",)
    guard.settle_batch(token, job_terminal=True)
    assert guard.expired_unsettled_batches() == []
    assert guard.spent_usd() == pytest.approx(2.0)


def test_charge_rejects_bad_entries_before_writing_anything(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    before = rows(guard)
    with pytest.raises(ValueError, match="duplicate"):
        guard.charge_batch_usage(
            token,
            job="batches/j1",
            entries=[entry("k1"), entry("k1")],
            provider=PROVIDER,
            model=MODEL,
        )
    with pytest.raises(ValueError, match="key"):
        guard.charge_batch_usage(
            token, job="batches/j1", entries=[entry("")], provider=PROVIDER, model=MODEL
        )
    for bad in (-1, True):
        with pytest.raises(ValueError, match="tokens"):
            guard.charge_batch_usage(
                token,
                job="batches/j1",
                entries=[BatchUsageEntry(key="k", input_tokens=bad, output_tokens=0)],
                provider=PROVIDER,
                model=MODEL,
            )
    with pytest.raises(ValueError, match="reported_cost_usd"):
        guard.charge_batch_usage(
            token,
            job="batches/j1",
            entries=[BatchUsageEntry(key="k", input_tokens=1, output_tokens=1,
                                     reported_cost_usd=math.nan)],
            provider=PROVIDER,
            model=MODEL,
        )  # fmt: skip
    assert rows(guard) == before


def test_charge_without_a_price_fails_closed_and_writes_nothing(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    before = rows(guard)
    with pytest.raises(ProviderUnavailableError, match="no price configured"):
        guard.charge_batch_usage(
            token, job="batches/j1", entries=[entry("k")], provider=PROVIDER, model="other"
        )
    assert rows(guard) == before


def test_all_zero_usage_is_not_free(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    result = guard.charge_batch_usage(
        token,
        job="batches/j1",
        entries=[BatchUsageEntry(key="k", input_tokens=0, output_tokens=0)],
        provider=PROVIDER,
        model=MODEL,
        implausible_cost_usd=0.25,
    )
    assert result.charged_usd == pytest.approx(0.25)
    # without a per-key share the whole reservation is charged (never free)
    token2 = guard.acquire_batch_reservation("captioner", 0.5)
    guard.bind_batch(token2, "batches/j2")
    result2 = guard.charge_batch_usage(
        token2,
        job="batches/j2",
        entries=[BatchUsageEntry(key="k", input_tokens=0, output_tokens=0)],
        provider=PROVIDER,
        model=MODEL,
    )
    assert result2.charged_usd == pytest.approx(0.5)


def test_over_budget_charge_is_written_then_reported_not_raised(tmp_path: Path) -> None:
    """The ledger stays truthful and the caller can still cache the paid answers and settle."""
    guard = make_guard(tmp_path, budget=1.0)
    token = guard.acquire_batch_reservation("judge", 0.5)
    guard.bind_batch(token, "batches/j1")
    result = guard.charge_batch_usage(
        token, job="batches/j1", entries=[entry("k1")], provider=PROVIDER, model=MODEL
    )  # costs 2.0 > the cap of 1.0
    assert isinstance(result.over_budget, BudgetExceededError)
    assert guard.spent_usd() == pytest.approx(2.0)
    guard.settle_batch(token, job_terminal=True)


def test_settle_batch_is_idempotent_and_fail_closed(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 0.4)
    guard.settle_batch(token, force=True)
    guard.settle_batch(token, force=True)
    assert len(rows_of(guard, "settle")) == 1
    token2 = guard.acquire_batch_reservation("judge", 0.4)
    guard.ledger_path.chmod(0o444)
    try:
        if os.access(guard.ledger_path, os.W_OK):
            pytest.skip("running as a user that ignores file modes")
        with pytest.raises(ProviderUnavailableError):
            guard.settle_batch(token2, force=True)
        assert not token2.settled  # still held: nothing was freed silently
    finally:
        guard.ledger_path.chmod(0o644)


@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED", "EXPIRED"])
def test_terminal_failure_releases_the_reservation_with_no_usage(
    tmp_path: Path, terminal: str
) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 3.0)
    guard.bind_batch(token, f"batches/{terminal.lower()}")
    guard.settle_batch(token, job_terminal=True)  # what the runner does on JOB_STATE_{terminal}
    assert guard.in_flight_usd() == 0.0
    assert guard.spent_usd() == 0.0
    assert guard.list_batch_reservations() == []
    guard.acquire_batch_reservation("judge", 3.0)  # a re-queued batch can be reserved


# =========================================================================== idempotent import
def scenario_import_is_idempotent_across_processes(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    first = guard.charge_batch_usage(
        token,
        job="batches/j1",
        entries=[entry("k1"), entry("k2")],
        provider=PROVIDER,
        model=MODEL,
    )
    assert first.charged == ("k1", "k2")
    # the importer crashed before the settle row: a NEW process re-runs the whole import
    fresh = make_guard(tmp_path)
    token_again = fresh.find_batch_reservation(job="batches/j1")
    assert token_again is not None
    second = fresh.charge_batch_usage(
        token_again,
        job="batches/j1",
        entries=[entry("k1"), entry("k2"), entry("k3", 100_000, 0)],
        provider=PROVIDER,
        model=MODEL,
    )
    assert second.charged == ("k3",) and second.skipped == ("k1", "k2")
    third = fresh.charge_batch_usage(
        token_again,
        job="batches/j1",
        entries=[entry("k1"), entry("k2"), entry("k3", 100_000, 0)],
        provider=PROVIDER,
        model=MODEL,
    )
    assert third.charged == () and third.skipped == ("k1", "k2", "k3")
    assert third.charged_usd == 0.0
    assert [r["key"] for r in rows_of(fresh, "usage")] == ["k1", "k2", "k3"]  # no second row
    assert fresh.spent_usd() == pytest.approx(2.0 + 2.0 + 0.1)


def test_import_is_idempotent_a_crash_and_rerun_never_double_charges(tmp_path: Path) -> None:
    scenario_import_is_idempotent_across_processes(tmp_path)


def test_idempotency_is_per_job_and_key_not_per_key(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=50.0)
    first = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(first, "batches/j1")
    guard.charge_batch_usage(
        first, job="batches/j1", entries=[entry("k")], provider=PROVIDER, model=MODEL
    )
    guard.settle_batch(first, job_terminal=True)
    second = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(second, "batches/j2")  # a re-queued request in a NEW job is a new charge
    result = guard.charge_batch_usage(
        second, job="batches/j2", entries=[entry("k")], provider=PROVIDER, model=MODEL
    )
    assert result.charged == ("k",)
    assert guard.spent_usd() == pytest.approx(4.0)


def test_a_torn_usage_append_is_repaired_and_the_rerun_charges_only_what_is_missing(
    tmp_path: Path,
) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    guard.charge_batch_usage(
        token, job="batches/j1", entries=[entry("k1")], provider=PROVIDER, model=MODEL
    )
    with open(guard.ledger_path, "ab") as handle:  # a crash in the middle of the next append
        handle.write(b'{"type":"usage","task":"judge","provider":"gemini_api","mod')
    fresh = make_guard(tmp_path)
    again = fresh.find_batch_reservation(job="batches/j1")
    assert again is not None
    result = fresh.charge_batch_usage(
        again,
        job="batches/j1",
        entries=[entry("k1"), entry("k2")],
        provider=PROVIDER,
        model=MODEL,
    )
    assert result.charged == ("k2",)
    assert [r["key"] for r in rows_of(fresh, "usage")] == ["k1", "k2"]


# =========================================================================== batch_factor
def scenario_batch_factor_applies_to_batch_rows_only(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, budget=50.0, factor=0.5)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    result = guard.charge_batch_usage(
        token,
        job="batches/j1",
        entries=[entry("k1"), BatchUsageEntry("k2", 100_000, 0, reported_cost_usd=3.0)],
        provider=PROVIDER,
        model=MODEL,
    )
    # P7-RV1f (rail 2): the charge is max(reported, tokens x price x factor); the factor scales the
    # token price only, never the provider-reported cost.
    # k1: max(0, (1.0 + 1.0) * 0.5) = 1.0 ; k2: max(3.0, 0.1 * 0.5) = 3.0 (reported wins whole)
    assert [r["cost_usd"] for r in rows_of(guard, "usage")] == [
        pytest.approx(1.0),
        pytest.approx(3.0),
    ]
    assert result.charged_usd == pytest.approx(4.0)
    # an INTERACTIVE call of the same model keeps the full price
    interactive = guard.acquire_reservation("judge", 2.0)
    guard.record(
        Usage(calls=1, input_tokens=1_000_000, output_tokens=500_000, cost_usd=0.0),
        task="judge",
        reservation=interactive,
    )
    assert rows_of(guard, "usage")[-1]["cost_usd"] == pytest.approx(2.0)
    assert "batch" not in rows_of(guard, "usage")[-1]


def test_batch_factor_applies_to_batch_rows_and_never_to_interactive_ones(
    tmp_path: Path,
) -> None:
    scenario_batch_factor_applies_to_batch_rows_only(tmp_path)


def test_batch_estimate_is_the_sum_of_request_estimates_times_the_factor(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, factor=0.5)
    pairs = [(1_000_000, 500_000), (500_000, 0)]
    assert guard.batch_factor(PROVIDER, MODEL) == 0.5
    assert guard.estimate_batch_cost(PROVIDER, MODEL, pairs) == pytest.approx((2.0 + 0.5) * 0.5)
    default = make_guard(tmp_path / "d")
    assert default.batch_factor(PROVIDER, MODEL) == 1.0  # no factor: standard price (safe)
    assert default.estimate_batch_cost(PROVIDER, MODEL, pairs) == pytest.approx(2.5)
    with pytest.raises(ProviderUnavailableError, match="no price configured"):
        default.batch_factor(PROVIDER, "unknown-model")
    with pytest.raises(ValueError, match="token"):
        default.estimate_batch_cost(PROVIDER, MODEL, [(-1, 0)])


@pytest.mark.parametrize("factor", [0.0, -0.5, 1.5, math.nan, math.inf, "0.5", True, None])
def test_price_table_rejects_bad_batch_factors(tmp_path: Path, factor: object) -> None:
    path = tmp_path / "p.yaml"
    entry_yaml = {"input_usd_per_mtok": 1.0, "output_usd_per_mtok": 2.0, "batch_factor": factor}
    text = json.dumps({"models": {"gemini_api/m": entry_yaml}})
    path.write_text(text.replace("NaN", ".nan").replace("Infinity", ".inf"), encoding="utf-8")
    with pytest.raises(ApiPricesError, match="batch_factor"):
        load_price_table(path)


def test_price_table_accepts_the_documented_factors_and_still_rejects_unknown_fields(
    tmp_path: Path,
) -> None:
    for factor in (0.5, 1.0, 0.0001):
        table = load_price_table(write_prices(tmp_path, factor=factor))
        assert table.models[f"{PROVIDER}/{MODEL}"].batch_factor == factor
    assert (
        load_price_table(write_prices(tmp_path)).models[f"{PROVIDER}/{MODEL}"].batch_factor == 1.0
    )
    path = tmp_path / "p.yaml"
    path.write_text(
        json.dumps(
            {
                "models": {
                    "gemini_api/m": {
                        "input_usd_per_mtok": 1.0,
                        "output_usd_per_mtok": 2.0,
                        "batch_discount": 0.5,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ApiPricesError, match="batch_discount"):
        load_price_table(path)
    assert PriceTable.model_validate({"models": {}}).models == {}


def test_price_digest_is_the_first_8_hex_of_the_file_sha256(tmp_path: Path) -> None:
    import hashlib

    guard = make_guard(tmp_path)
    path = tmp_path / "prices.yaml"
    assert guard.price_digest8() == hashlib.sha256(path.read_bytes()).hexdigest()[:8]


# =========================================================================== old ledgers
OLD_USAGE = (
    '{"type":"usage","ts":"t","task":"judge","provider":"p","model":"m","calls":1,'
    '"input_tokens":1,"output_tokens":1,"cost_usd":0.5,"cached":false}'
)
LEGACY_UNTYPED = (
    '{"ts":"t","task":"judge","provider":"p","model":"m","calls":1,'
    '"input_tokens":1,"output_tokens":1,"cost_usd":0.25,"cached":false}'
)


def test_old_ledgers_parse_and_totals_are_unchanged(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    guard.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    guard.ledger_path.write_text(
        "\n".join(
            [
                LEGACY_UNTYPED,
                OLD_USAGE,
                '{"type":"reserve","rid":"r1","task":"judge","pid":1,"host":"h",'
                '"est_usd":0.1,"expires":1}',
                '{"type":"settle","rid":"r1"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert guard.spent_usd() == pytest.approx(0.75)
    assert guard.spent_usd("judge") == pytest.approx(0.75)
    assert guard.in_flight_usd() == 0.0
    assert guard.list_batch_reservations() == []
    token = guard.acquire_batch_reservation("judge", 0.1)  # new rows append after old ones
    guard.settle_batch(token, job_terminal=True)
    assert guard.spent_usd() == pytest.approx(0.75)


def test_extra_keys_on_known_rows_do_not_change_totals(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    guard.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    extra = OLD_USAGE.replace('"cached":false', '"cached":false,"note":"x","batch":false')
    guard.ledger_path.write_text(OLD_USAGE + "\n" + extra + "\n", encoding="utf-8")
    assert guard.spent_usd() == pytest.approx(1.0)


def test_batch_usage_rows_keep_every_legacy_key_so_old_readers_total_them(
    tmp_path: Path,
) -> None:
    """An old reader sums ``cost_usd`` of ``usage`` rows and ignores unknown keys: it must get
    the same total as the new reader for a ledger written by the batch path."""
    guard = make_guard(tmp_path, factor=0.5)
    token = guard.acquire_batch_reservation("judge", 4.0)
    guard.bind_batch(token, "batches/j1")
    guard.charge_batch_usage(
        token, job="batches/j1", entries=[entry("k1"), entry("k2")], provider=PROVIDER, model=MODEL
    )
    guard.settle_batch(token, job_terminal=True)
    legacy_keys = {"type", "ts", "task", "provider", "model", "calls", "input_tokens"}
    legacy_keys |= {"output_tokens", "cost_usd", "cached"}
    old_total = 0.0
    for row in rows(guard):
        if row["type"] == "usage":
            assert legacy_keys <= set(row)
            old_total += row["cost_usd"]
    assert old_total == pytest.approx(guard.spent_usd()) == pytest.approx(2.0)
    # the only NEW row type is ``bind`` (an old reader fails closed on it; it never mis-totals)
    assert {r["type"] for r in rows(guard)} == {"reserve", "bind", "usage", "settle"}


@pytest.mark.parametrize(
    "bad",
    [
        '{"type":"bind","rid":"r1"}',
        '{"type":"bind","job":"j"}',
        '{"type":"bind","rid":"","job":"j"}',
        '{"type":"bind","rid":"r1","job":""}',
        '{"type":"bind","rid":"r1","job":7}',
        '{"type":"bind","rid":"r1","job":"j","keys_sha256":7}',
        '{"type":"bind","rid":"r1","job":"j","keys_sha256":""}',
        '{"type":"reserve","rid":"r9","task":"judge","pid":1,"host":"h","est_usd":0.1,'
        '"expires":1,"kind":"future"}',
        '{"type":"reserve","rid":"r9","task":"judge","pid":1,"host":"h","est_usd":0.1,'
        '"expires":1,"kind":"batch","job":3}',
        OLD_USAGE.replace('"cached":false', '"cached":false,"batch":"yes"'),
        OLD_USAGE.replace('"cached":false', '"cached":false,"batch":true'),
        OLD_USAGE.replace('"cached":false', '"cached":false,"batch":true,"job":"j"'),
        OLD_USAGE.replace('"cached":false', '"cached":false,"batch":true,"job":"j","key":""'),
        '{"type":"mystery","rid":"x"}',
    ],
)
def test_malformed_new_rows_fail_closed_with_the_line_number(tmp_path: Path, bad: str) -> None:
    guard = make_guard(tmp_path)
    guard.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    guard.ledger_path.write_text(OLD_USAGE + "\n" + bad + "\n" + OLD_USAGE + "\n", "utf-8")
    with pytest.raises(LedgerCorruptError, match=r"line 2"):
        guard.spent_usd()
    with pytest.raises(LedgerCorruptError, match=r"line 2"):
        guard.acquire_batch_reservation("judge", 0.1)


def test_conflicting_bind_rows_are_corruption(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 0.1)
    write_rows(
        guard,
        {"type": "bind", "rid": token.rid, "job": "batches/a"},
        {"type": "bind", "rid": token.rid, "job": "batches/b"},
    )
    with pytest.raises(LedgerCorruptError, match="two different jobs"):
        make_guard(tmp_path).spent_usd()


def test_bind_row_of_an_unknown_reservation_is_ignored(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    write_rows(guard, {"type": "bind", "rid": "never-reserved", "job": "batches/a"})
    assert guard.spent_usd() == 0.0
    assert guard.list_batch_reservations() == []


# =========================================================================== P7-RV1f fixes
def test_settle_of_a_job_bound_reservation_needs_a_terminal_job_or_force(tmp_path: Path) -> None:
    """Finding 5: settling frees the budget, but a running job is still billable."""
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 1.0)
    guard.bind_batch(token, "batches/live")
    with pytest.raises(BatchReservationError, match="job_terminal"):
        guard.settle_batch(token)
    assert not token.settled and rows_of(guard, "settle") == []
    assert guard.in_flight_usd() == pytest.approx(1.0)
    fresh = make_guard(tmp_path)  # the refusal reads the LEDGER, not the caller's token
    stale = Reservation(rid=token.rid, task="judge", estimated_usd=1.0, kind="batch")
    with pytest.raises(BatchReservationError, match="job_terminal"):
        fresh.settle_batch(stale)
    guard.settle_batch(token, job_terminal=True)
    assert token.settled and len(rows_of(guard, "settle")) == 1
    forced = guard.acquire_batch_reservation("judge", 1.0)
    guard.bind_batch(forced, "batches/unknown")
    guard.settle_batch(forced, force=True)
    assert forced.settled and guard.in_flight_usd() == 0.0
    unbound = guard.acquire_batch_reservation("judge", 1.0)
    guard.settle_batch(unbound, force=True)  # the user verified that no job was ever created
    assert unbound.settled


def test_settle_of_an_unbound_reservation_needs_force_or_a_terminal_job(tmp_path: Path) -> None:
    """RV1f2 finding 2: an ambiguous create timeout leaves an unbound reservation whose job may
    exist; the settle judges the LEDGER, so a bind that appeared after the token was made counts."""
    guard = make_guard(tmp_path)
    token = guard.acquire_batch_reservation("judge", 1.0)
    with pytest.raises(BatchReservationError, match="not bound to a job"):
        guard.settle_batch(token)
    assert not token.settled and rows_of(guard, "settle") == []
    assert guard.in_flight_usd() == pytest.approx(1.0)
    # a bind appears between the caller's find (unbound token) and its settle
    racer = make_guard(tmp_path)
    racer.bind_batch(racer.find_batch_reservation(rid=token.rid) or token, "batches/late")
    assert token.job is None  # the caller's token is stale
    with pytest.raises(BatchReservationError, match="bound to job 'batches/late'"):
        guard.settle_batch(token)
    assert rows_of(guard, "settle") == []
    guard.settle_batch(token, force=True)
    assert token.settled and guard.in_flight_usd() == 0.0


def test_the_bind_row_stores_the_keys_digest_and_find_returns_it(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    digest = "ab" * 32
    token = guard.acquire_batch_reservation("judge", 1.0)
    guard.bind_batch(token, "batches/j1", keys_sha256=digest)
    assert token.keys_sha256 == digest
    assert rows_of(guard, "bind")[0]["keys_sha256"] == digest
    again = make_guard(tmp_path).find_batch_reservation(job="batches/j1")
    assert again is not None and again.keys_sha256 == digest
    guard.bind_batch(token, "batches/j1", keys_sha256="cd" * 32)  # idempotent: nothing appended
    assert len(rows_of(guard, "bind")) == 1
    assert token.keys_sha256 == digest  # RV1f2: the token never disagrees with the ledger
    stale = Reservation(rid=token.rid, task="judge", estimated_usd=1.0, kind="batch")
    guard.bind_batch(stale, "batches/j1", keys_sha256="cd" * 32)
    assert stale.keys_sha256 == digest and stale.job == "batches/j1"
    plain = guard.acquire_batch_reservation("captioner", 1.0)
    guard.bind_batch(plain, "batches/j2")  # the digest stays optional (older callers)
    assert "keys_sha256" not in rows_of(guard, "bind")[1]
    found = guard.find_batch_reservation(job="batches/j2")
    assert found is not None and found.keys_sha256 is None


def test_a_batch_row_is_charged_the_larger_of_reported_and_estimated_cost(tmp_path: Path) -> None:
    """Finding 8 (rail 2): ``max(reported, tokens x price x factor)``; the factor never scales a
    reported cost. (Changed behaviour: it used to be ``max(reported, tokens x price) x factor``.)"""
    guard = make_guard(tmp_path, budget=50.0, factor=0.5)
    token = guard.acquire_batch_reservation("judge", 8.0)
    guard.bind_batch(token, "batches/j1")
    guard.charge_batch_usage(
        token,
        job="batches/j1",
        entries=[
            BatchUsageEntry("reported-wins", 100_000, 0, reported_cost_usd=3.0),
            BatchUsageEntry("estimate-wins", 2_000_000, 0, reported_cost_usd=0.5),
        ],
        provider=PROVIDER,
        model=MODEL,
    )
    costs = {r["key"]: r["cost_usd"] for r in rows_of(guard, "usage")}
    assert costs["reported-wins"] == pytest.approx(3.0)  # not 1.5
    assert costs["estimate-wins"] == pytest.approx(1.0)  # 2.0 x 0.5


def test_the_price_digest_belongs_to_the_table_that_was_loaded(tmp_path: Path) -> None:
    """Finding 9: the digest is computed with the table, not by a second read at call time."""
    guard = make_guard(tmp_path)
    path = write_prices(tmp_path)
    original = path.read_bytes()
    price = guard.price_of(PROVIDER, MODEL)
    path.write_text(path.read_text(encoding="utf-8") + "\n# edited after the load\n", "utf-8")
    assert guard.price_of(PROVIDER, MODEL) == price
    assert guard.price_digest8() == hashlib.sha256(original).hexdigest()[:8]
    assert guard.price_digest8() != hashlib.sha256(path.read_bytes()).hexdigest()[:8]
    missing = ApiGuard(
        make_settings(tmp_path / "x"),
        providers_config(),
        prices_path=tmp_path / "absent.yaml",
    )
    with pytest.raises(ApiPricesError):
        missing.price_digest8()


# =========================================================================== PaidCallError
class LocalPaidError(PaidCallError):
    """Module level so that pickle can find it; carries an extra attribute."""

    def __init__(self, message: str, *, usage: Usage) -> None:
        super().__init__(message, usage=usage)
        self.detail = "extra"


def test_paid_call_error_pickle_round_trip_keeps_message_usage_and_type() -> None:
    usage = Usage(calls=1, input_tokens=7, output_tokens=3, cost_usd=0.5)
    for original in (
        PaidCallError("billed", usage=usage),
        LocalPaidError("local", usage=usage),
        GeminiIncompleteError("cap reached", usage=usage),
    ):
        clone = pickle.loads(pickle.dumps(original))
        assert type(clone) is type(original)
        assert str(clone) == str(original) and clone.message == original.message
        assert clone.usage == usage
        assert isinstance(clone, PaidCallError)
    assert pickle.loads(pickle.dumps(LocalPaidError("x", usage=usage))).detail == "extra"
    for copier in (copy.copy, copy.deepcopy):
        clone = copier(GeminiIncompleteError("cap", usage=usage))
        assert type(clone) is GeminiIncompleteError and clone.usage == usage


# =========================================================================== mutation checks
def _must_fail(scenario: Callable[[Path], None], tmp_path: Path) -> None:
    """The scenario must pass on the real guard (tested above) and FAIL under the mutant."""
    with pytest.raises(AssertionError):
        scenario(tmp_path)


def test_mutation_flipping_the_pid_exemption_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutant: batch rows obey the owner-pid rule like interactive ones (the F1 bug)."""

    def mutant(self: ApiGuard, held: Any, now: float) -> bool:
        if held.expires <= now:
            return False
        return bool(held.host != self._host or ag._pid_alive(held.pid))  # type: ignore[attr-defined]  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(ApiGuard, "_is_live", mutant)
    _must_fail(scenario_batch_reservation_counts_with_a_dead_owner, tmp_path)


def test_mutation_dropping_the_idempotency_check_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutant: every entry is charged again on a re-run (a crash-and-rerun double charge)."""

    def mutant(state: Any, job: str, entries: Any) -> tuple[list[Any], list[str]]:
        return list(entries), []

    monkeypatch.setattr(ag, "_split_uncharged", mutant)
    _must_fail(scenario_import_is_idempotent_across_processes, tmp_path)


def test_mutation_ignoring_batch_factor_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ApiGuard, "batch_factor", lambda self, provider, model: 1.0)  # type: ignore[misc]
    _must_fail(scenario_batch_factor_applies_to_batch_rows_only, tmp_path)


def test_mutation_applying_batch_factor_to_interactive_rows_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ApiGuard._bill  # pyright: ignore[reportPrivateUsage]

    def mutant(self: ApiGuard, usage: Usage, provider: str | None, model: str | None) -> Usage:
        billed = original(self, usage, provider, model)
        return billed.model_copy(update={"cost_usd": billed.cost_usd * 0.5})

    monkeypatch.setattr(ApiGuard, "_bill", mutant)
    _must_fail(scenario_batch_factor_applies_to_batch_rows_only, tmp_path)


def test_mutation_batch_ttl_of_900s_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ag, "DEFAULT_BATCH_RESERVATION_TTL_SEC", 900.0)
    _must_fail(scenario_batch_reservation_survives_the_interactive_ttl, tmp_path)


def test_reservation_type_is_exported() -> None:
    assert Reservation.__name__ == "Reservation"
