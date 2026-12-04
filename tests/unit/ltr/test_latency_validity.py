"""Latency validity rules (ADR-0020, option B; validity rule ``adr-0020-v1``).

The producer (``latency.wait_for_preconditions`` / ``measure_profile``) and the gate
(``latency_gate.validity_problems`` via ``gate.check_latency``) are exercised on a fake host: an
injected tick source, clock, sleep, process check and lock check. Nothing real is sampled, slept
or spawned here.
"""

from __future__ import annotations

import copy
import os
import socket
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval import gate
from robosearch.ltr._eval.config import EvalConfig
from robosearch.ltr._eval.hostcpu import CpuTicks, TickSource
from robosearch.ltr._eval.latency import (
    Preconditions,
    ProcessRow,
    TimedQuery,
    heavy_lock_held_by_parent,
    matching_processes,
    measure_profile,
    parse_process_table,
    precondition_fields,
    process_seen,
    stamp_validity,
    wait_for_preconditions,
)
from robosearch.ltr._eval.latency_gate import (
    GATED_LATENCY_PROFILES,
    VALIDITY_LEGACY,
    VALIDITY_V1,
    host_cpu_settings,
    validity_problems,
)
from robosearch.storage.heavy_lock import HolderInfo

from .test_eval_facade import _response  # pyright: ignore[reportPrivateUsage]
from .test_eval_rev1_report import _rev1_report  # pyright: ignore[reportPrivateUsage]
from .test_latency_support import CFG, good_block, with_good_latency

pytestmark = pytest.mark.unit

SCENE = "scene_discovery"
HC = CFG.latency.host_cpu


def v1_fields(
    *,
    mean: object = 0.10,
    n_samples: object = 60,
    settled: object = True,
    lock_ok: object = True,
    pytest_seen: object = False,
    source: object = "mach_host_statistics",
) -> dict[str, Any]:
    """The stored fields of an ``adr-0020-v1`` block (ADR-0020 item 5)."""
    return {
        "validity_rule": VALIDITY_V1,
        "heavy_lock_holder_ok": lock_ok,
        "pytest_seen": pytest_seen,
        "host_cpu": {
            "pre_window": {
                "mean": mean,
                "max": mean,
                "n_samples": n_samples,
                "wall_sec": 60.0,
                "wait_sec": 60.0,
                "settled": settled,
            },
            "n_cpu": 18,
            "source": source,
            **host_cpu_settings(HC),
        },
    }


def v1_block(**over: Any) -> dict[str, Any]:
    """A valid v1 block at a busy LOAD AVERAGE (recorded only under adr-0020-v1)."""
    return {"latency_valid": True, "load_avg_start": 9.0, "load_avg_end": 8.0, **v1_fields(**over)}


def _cfg_accepting(*rules: str) -> EvalConfig:
    lat = CFG.latency.model_copy(
        update={"accepted_validity_rules": rules, "validity_rule": rules[0]}
    )
    return CFG.model_copy(update={"latency": lat})


@pytest.fixture(scope="module")
def rev1() -> dict[str, Any]:
    return with_good_latency(_rev1_report())


def _with_v1(report: dict[str, Any], profile: str = SCENE, **over: Any) -> dict[str, Any]:
    """``report`` whose block of ``profile`` is an evidential v1 block (``over``: v1 fields)."""
    out = copy.deepcopy(report)
    base = good_block(out, profile)
    base.pop("load_avg_start")
    out["latency"][profile] = {**base, **v1_block(**over)}
    return out


# ------------------------------------------------------------------------------ boundaries
def test_a_mean_of_exactly_the_limit_passes_and_just_above_fails() -> None:
    assert HC.max_host_busy_mean == 0.40  # D-061
    assert validity_problems(v1_block(mean=0.40), CFG) == []
    problems = validity_problems(v1_block(mean=0.4001), CFG)
    assert len(problems) == 1 and "host_cpu.pre_window.mean is 0.4001" in problems[0]


def test_54_samples_pass_and_53_fail() -> None:
    assert (HC.min_samples(), HC.expected_samples()) == (54, 60)
    assert validity_problems(v1_block(n_samples=54), CFG) == []
    problems = validity_problems(v1_block(n_samples=53), CFG)
    assert len(problems) == 1 and "n_samples is 53, 54 to 61 of 60" in problems[0]


@pytest.mark.parametrize(
    "over",
    [
        {"mean": None},
        {"mean": float("nan")},
        {"mean": -0.1},
        {"mean": "0.1"},
        {"mean": True},
        {"n_samples": None},
        {"n_samples": 60.0},
        {"n_samples": True},
        {"settled": None},
        {"settled": "true"},
        {"lock_ok": None},
        {"pytest_seen": None},  # not checked is not "not seen"
        {"source": None},
        {"source": ""},
    ],
)
def test_malformed_or_missing_fields_are_invalid(over: dict[str, Any]) -> None:
    assert validity_problems(v1_block(**over), CFG)


def test_the_gate_applies_the_same_boundaries(rev1: dict[str, Any]) -> None:
    assert gate.check_latency(_with_v1(rev1, mean=0.40, n_samples=54), SCENE, {}) is None
    cases: list[dict[str, Any]] = [{"mean": 0.4001}, {"n_samples": 53}]
    for over in cases:
        message = gate.check_latency(_with_v1(rev1, **over), SCENE, {})
        assert message is not None and "quiet machine" in message, over


def test_the_wait_settles_at_exactly_the_limit_and_not_above() -> None:
    assert _wait(FakeHost(busy=0.40)).settled is True
    late = _wait(FakeHost(busy=0.4001), bound=120.0)
    assert late.settled is False and late.wait_sec == 120.0
    assert late.stats is not None and late.stats.mean == pytest.approx(0.4001, abs=1e-6)


def test_the_wait_needs_54_of_60_samples() -> None:
    """Missing reads remove samples: 54 in the window settle, 53 do not (single evaluation)."""
    # a failed read at an interior index removes the two intervals around it, the last read one
    six_missing = FakeHost(busy=0.05, fail_reads={10, 20, 30})
    pre = _wait(six_missing, bound=60.0)
    assert pre.stats is not None and pre.stats.n_samples == 54 and pre.settled is True
    seven_missing = FakeHost(busy=0.05, fail_reads={10, 20, 30, 60})
    pre = _wait(seven_missing, bound=60.0)
    assert pre.stats is not None and pre.stats.n_samples == 53 and pre.settled is False


# ----------------------------------------------------------------------------- fake host wait
@dataclass
class FakeHost:
    """Tick counters grow with the fake clock at the whole-host share ``busy``."""

    busy: float = 0.05
    now: float = 100.0
    pytest: bool = False
    lock_ok: bool = True
    fail_reads: set[int] = field(default_factory=lambda: set[int]())
    reads: int = 0
    sleeps: list[float] = field(default_factory=lambda: [])
    process_checks: int = 0

    def read(self) -> CpuTicks | None:
        index = self.reads
        self.reads += 1
        if index in self.fail_reads:
            return None
        scale = 1_000_000  # fine ticks so a busy share of 0.4001 is representable
        busy = round(self.now * scale * self.busy)
        return CpuTicks(user=busy, system=0, nice=0, idle=round(self.now * scale) - busy)

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.now += sec

    def seen(self) -> bool:
        self.process_checks += 1
        return self.pytest


def _wait(host: FakeHost, bound: float | None = None) -> Preconditions:
    lat = CFG.latency
    if bound is not None:
        lat = lat.model_copy(update={"settle_max_wait_sec": bound})
    return wait_for_preconditions(
        lat,
        sampler=TickSource("fake", host.read),
        clock=lambda: host.now,
        sleep=host.sleep,
        process_check=host.seen,
        lock_check=lambda: host.lock_ok,
    )


def test_a_quiet_host_settles_after_one_full_pre_window() -> None:
    host = FakeHost(busy=0.10)
    pre = _wait(host)
    assert pre.settled and pre.wait_sec == HC.pre_window_sec
    assert pre.heavy_lock_holder_ok and pre.pytest_seen is False
    assert pre.stats is not None and pre.stats.n_samples == 60
    assert pre.stats.mean == pytest.approx(0.10) and pre.stats.wall_sec == pytest.approx(60.0)
    assert host.sleeps == [HC.sample_interval_sec] * 60
    block = {
        "latency_valid": True,
        **precondition_fields(pre, lock_ok_at_start=True, n_cpu=18, host_cpu=HC),
    }
    assert validity_problems(block, CFG) == []


def test_a_host_that_quiets_down_settles_once_the_window_is_quiet() -> None:
    host = FakeHost(busy=0.8)
    calls = {"n": 0}
    original = host.read

    def read() -> CpuTicks | None:
        calls["n"] += 1
        if calls["n"] == 31:  # the busy job ends after 30 s
            host.busy = 0.05
        return original()

    lat = CFG.latency
    pre = wait_for_preconditions(
        lat,
        sampler=TickSource("fake", read),
        clock=lambda: host.now,
        sleep=host.sleep,
        process_check=host.seen,
        lock_check=lambda: True,
    )
    assert pre.settled
    # the mean over the last 60 s falls to <= max_host_busy_mean only once few busy samples
    # remain; the check runs every settle_poll_sec after the first full window
    assert HC.pre_window_sec < pre.wait_sec <= lat.settle_max_wait_sec
    assert (pre.wait_sec - HC.pre_window_sec) % lat.settle_poll_sec == 0
    assert pre.stats is not None and pre.stats.mean is not None
    assert pre.stats.mean <= HC.max_host_busy_mean


def test_the_lock_holder_is_not_the_parent() -> None:
    host = FakeHost(lock_ok=False)
    pre = _wait(host)
    assert pre.settled is False and pre.heavy_lock_holder_ok is False
    assert host.reads == 0 and host.sleeps == []  # waiting cannot make the run the holder
    block = {
        "latency_valid": True,
        **precondition_fields(pre, lock_ok_at_start=False, n_cpu=1, host_cpu=HC),
    }
    assert any("heavy_lock_holder_ok" in p for p in validity_problems(block, CFG))
    # a lock lost during the wait ends it at the next check
    state = {"ok": True}
    flaky = FakeHost()

    def lock() -> bool:
        ok = state["ok"]
        state["ok"] = False  # held at the start, gone at the first evaluation
        return ok

    pre = wait_for_preconditions(
        CFG.latency,
        sampler=TickSource("fake", flaky.read),
        clock=lambda: flaky.now,
        sleep=flaky.sleep,
        process_check=flaky.seen,
        lock_check=lock,
    )
    assert pre.settled is False and pre.heavy_lock_holder_ok is False
    assert pre.wait_sec == HC.pre_window_sec
    # the start-of-run check is part of the stamped field
    ok_now = Preconditions(60.0, True, True, False, None, "fake")
    assert precondition_fields(ok_now, lock_ok_at_start=False, n_cpu=1, host_cpu=HC)[
        "heavy_lock_holder_ok"
    ] is (False)


@pytest.mark.parametrize(
    ("holder", "expected"),
    [
        (None, False),
        ("parent", True),
        ("other-pid", False),
        ("other-host", False),
    ],
)
def test_the_real_lock_check_names_the_parent(
    monkeypatch: pytest.MonkeyPatch, holder: str | None, expected: bool
) -> None:
    started = datetime(2026, 12, 4, tzinfo=UTC)
    info: HolderInfo | None = None
    if holder is not None:
        pid = os.getppid() + (1 if holder == "other-pid" else 0)
        host = socket.gethostname() + ("-x" if holder == "other-host" else "")
        info = HolderInfo(pid=pid, hostname=host, command="x", started_at=started)

    def describe(path: Path | None = None) -> HolderInfo | None:
        return info

    monkeypatch.setattr("robosearch.storage.heavy_lock.describe_holder", describe)
    assert heavy_lock_held_by_parent() is expected


def test_pytest_is_seen() -> None:
    host = FakeHost(pytest=True)
    pre = _wait(host, bound=90.0)
    assert pre.settled is False and pre.pytest_seen is True and pre.wait_sec == 90.0
    assert host.process_checks >= 2  # checked every settle_poll_sec after the first window
    block = {
        "latency_valid": True,
        **precondition_fields(pre, lock_ok_at_start=True, n_cpu=1, host_cpu=HC),
    }
    problems = validity_problems(block, CFG)
    assert any("pytest_seen is True" in p for p in problems)


# a process table: 1 launchd <- 10 zsh "... pytest ..." (the launcher) <- 20 heavy_lock.py <- 30 the
# run; 40 is a sibling test run of another project, 50 an unrelated editor
TABLE = [
    ProcessRow(1, 0, "/sbin/launchd"),
    ProcessRow(10, 1, "zsh -c echo pytest; bash wait_latency_v3.sh evidence"),
    ProcessRow(20, 10, "python scripts/heavy_lock.py -- python -m robosearch.ltr.evaluation"),
    ProcessRow(30, 20, "python -m robosearch.ltr.evaluation latency --run-id x"),
    ProcessRow(40, 1, "/other/.venv/bin/python /other/.venv/bin/pytest tests"),
    ProcessRow(50, 1, "/Applications/Editor.app/Contents/MacOS/Editor"),
]


def test_the_run_and_its_ancestors_never_match() -> None:
    assert matching_processes(TABLE, ("pytest",), self_pid=30) == [TABLE[4]]
    alone = [row for row in TABLE if row.pid != 40]
    assert matching_processes(alone, ("pytest",), self_pid=30) == []  # the launcher is skipped
    assert process_seen(("pytest",), table=lambda: alone, self_pid=30) is False
    assert process_seen(("pytest",), table=lambda: TABLE, self_pid=30) is True
    # a descendant or an unrelated process of the launcher's name is NOT an ancestor
    child = [*alone, ProcessRow(60, 30, "pytest-like child")]
    assert process_seen(("pytest",), table=lambda: child, self_pid=30) is True
    assert process_seen(("zzz", "Editor"), table=lambda: alone, self_pid=30) is True


def test_a_cyclic_or_orphan_parent_chain_terminates() -> None:
    cyclic = [ProcessRow(5, 6, "a"), ProcessRow(6, 5, "b pytest")]
    assert matching_processes(cyclic, ("pytest",), self_pid=5) == []  # 6 is an ancestor
    orphan = [ProcessRow(7, 999, "c pytest")]
    assert matching_processes(orphan, ("pytest",), self_pid=8) == orphan


def test_an_unreadable_process_table_fails_closed() -> None:
    assert process_seen(("pytest",), table=lambda: None, self_pid=1) is True


def test_the_ps_output_is_parsed() -> None:
    text = "    1     0 /sbin/launchd\n   30    20 python -m x --flag  two\n   31    30\n\n"
    assert parse_process_table(text) == [
        ProcessRow(1, 0, "/sbin/launchd"),
        ProcessRow(30, 20, "python -m x --flag  two"),
        ProcessRow(31, 30, ""),
    ]
    assert parse_process_table("x y z\n") is None


@pytest.mark.parametrize("returncode", [1, 2])
def test_a_failing_ps_fails_closed(monkeypatch: pytest.MonkeyPatch, returncode: int) -> None:
    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert argv[0] == "ps"
        return subprocess.CompletedProcess(argv, returncode, b"", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert process_seen(("pytest",)) is True

    def broken(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise OSError("no ps")

    monkeypatch.setattr(subprocess, "run", broken)
    assert process_seen(("pytest",)) is True


# --------------------------------------------- the window settings are pinned (review finding 1)
def _shrunk_lat(**hc_over: Any) -> Any:
    hc = HC.model_copy(update=hc_over)
    return CFG.latency.model_copy(update={"host_cpu": hc})


def test_a_block_measured_with_a_shrunk_window_is_invalid() -> None:
    """pre_window 10 s at 0.1 s: a perfectly quiet, complete window, still not evidence."""
    lat = _shrunk_lat(pre_window_sec=10.0, sample_interval_sec=0.1)
    host = FakeHost(busy=0.01)
    pre = wait_for_preconditions(
        lat,
        sampler=TickSource("fake", host.read),
        clock=lambda: host.now,
        sleep=host.sleep,
        process_check=host.seen,
        lock_check=lambda: True,
    )
    assert pre.settled and 10.0 <= pre.wait_sec < 11.0
    fields = precondition_fields(pre, lock_ok_at_start=True, n_cpu=1, host_cpu=lat.host_cpu)
    block: dict[str, Any] = {"latency_valid": True, **fields}
    assert fields["host_cpu"]["pre_window_sec"] == 10.0
    problems = validity_problems(block, CFG)
    assert any(
        "host_cpu.pre_window_sec is 10.0, the committed value is 60.0" in p for p in problems
    )
    assert any("host_cpu.sample_interval_sec is 0.1" in p for p in problems)
    assert any("wall_sec" in p for p in problems)  # 10 s cover less than 54 s


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("excluded_process_patterns", ["zzz"]),
        ("excluded_process_patterns", []),
        ("excluded_process_patterns", "pytest"),
        ("max_host_busy_mean", 0.9),
        ("min_sample_coverage", 0.1),
        ("pre_window_sec", None),
        ("sample_interval_sec", True),
    ],
)
def test_every_window_setting_must_equal_the_committed_one(key: str, value: object) -> None:
    block = v1_block()
    block["host_cpu"][key] = value
    problems = validity_problems(block, CFG)
    assert len(problems) == 1 and f"host_cpu.{key} is" in problems[0], problems
    del block["host_cpu"][key]
    assert validity_problems(block, CFG)


def test_a_short_wall_time_is_invalid() -> None:
    edge = v1_block()
    edge["host_cpu"]["pre_window"]["wall_sec"] = 54.0  # coverage 0.90 x 60 s
    assert validity_problems(edge, CFG) == []
    for wall in (53.9, None, -1.0, "60"):
        short = v1_block()
        short["host_cpu"]["pre_window"]["wall_sec"] = wall
        problems = validity_problems(short, CFG)
        assert len(problems) == 1 and "wall_sec" in problems[0], wall


def test_too_many_samples_are_invalid() -> None:
    assert validity_problems(v1_block(n_samples=61), CFG) == []  # expected + 1
    problems = validity_problems(v1_block(n_samples=62), CFG)
    assert len(problems) == 1 and "n_samples is 62" in problems[0]
    assert validity_problems(v1_block(n_samples=600), CFG)


def test_the_wait_runs_out() -> None:
    host = FakeHost(busy=0.5)
    pre = _wait(host)
    assert pre.settled is False and pre.wait_sec == CFG.latency.settle_max_wait_sec == 1800.0
    assert sum(host.sleeps) == pytest.approx(1800.0)
    block = {
        "latency_valid": True,
        **precondition_fields(pre, lock_ok_at_start=True, n_cpu=1, host_cpu=HC),
    }
    problems = validity_problems(block, CFG)
    assert any("settled is not true" in p for p in problems)
    assert any("mean is 0.5" in p for p in problems)


def test_a_bound_below_one_window_never_settles() -> None:
    pre = _wait(FakeHost(busy=0.0), bound=30.0)
    assert pre.settled is False and pre.wait_sec == 30.0
    assert _wait(FakeHost(), bound=0.0).settled is False


# ------------------------------------------------------------------ rule identification (7)
def test_a_legacy_block_without_validity_rule_is_judged_as_today() -> None:
    legacy = {"latency_valid": True, "load_avg_start": 2.0}
    assert validity_problems(legacy, CFG) == []
    assert validity_problems({**legacy, "load_avg_start": 2.0001}, CFG) == [
        "load_avg_start is 2.0001, the committed limit is 2.0"
    ]
    assert validity_problems({**legacy, "latency_valid": False}, CFG) == [
        "latency_valid is not true"
    ]
    # host CPU fields do not matter under the legacy rule
    noisy = {**legacy, "pytest_seen": True, "heavy_lock_holder_ok": False}
    assert validity_problems(noisy, CFG) == []
    # an explicit legacy stamp is the same rule
    assert validity_problems({**legacy, "validity_rule": VALIDITY_LEGACY}, CFG) == []


@pytest.mark.parametrize("rule", ["adr-0020-v2", "", None, 1, "ADR-0020-V1"])
def test_an_unknown_rule_is_invalid(rule: object) -> None:
    problems = validity_problems({**v1_block(), "validity_rule": rule}, CFG)
    assert len(problems) == 1 and "is not an accepted rule" in problems[0]


def test_an_unaccepted_rule_is_invalid() -> None:
    only_v1 = _cfg_accepting(VALIDITY_V1)
    legacy = {"latency_valid": True, "load_avg_start": 1.0}
    assert validity_problems(legacy, CFG) == []
    assert "is not an accepted rule" in validity_problems(legacy, only_v1)[0]
    only_legacy = _cfg_accepting(VALIDITY_LEGACY)
    assert "is not an accepted rule" in validity_problems(v1_block(), only_legacy)[0]
    assert validity_problems(v1_block(), only_legacy, force_rule=VALIDITY_V1)


def test_the_env_override_forces_the_legacy_rule(rev1: dict[str, Any]) -> None:
    report = _with_v1(rev1)  # valid under adr-0020-v1 at a load average of 9.0
    assert gate.check_latency(report, SCENE, {}) is None
    forced = {gate.LATENCY_VALIDITY_ENV: VALIDITY_LEGACY}
    message = gate.check_latency(report, SCENE, forced)
    assert message is not None and "load_avg_start is 9.0" in message
    # forcing the legacy rule on a legacy block changes nothing
    assert gate.check_latency(rev1, SCENE, forced) is None
    # forcing v1 on a legacy block: it recorded no preconditions
    message = gate.check_latency(rev1, SCENE, {gate.LATENCY_VALIDITY_ENV: VALIDITY_V1})
    assert message is not None and "heavy_lock_holder_ok" in message


@pytest.mark.parametrize("value", ["adr-9999", "legacy", "adr-0020-v2"])
def test_an_unaccepted_env_override_accepts_nothing(rev1: dict[str, Any], value: str) -> None:
    for report in (rev1, _with_v1(rev1)):
        message = gate.check_latency(report, SCENE, {gate.LATENCY_VALIDITY_ENV: value})
        assert message is not None and gate.LATENCY_VALIDITY_ENV in message
    with pytest.raises(gate.GateRuleError):
        gate.latency_validity_override({gate.LATENCY_VALIDITY_ENV: value}, CFG)
    assert gate.latency_validity_override({gate.LATENCY_VALIDITY_ENV: " "}, CFG) is None


def test_the_dtw_item_follows_the_same_validity(rev1: dict[str, Any]) -> None:
    anomaly = "sensor_anomaly_debug"
    assert gate.check_dtw(_with_v1(rev1, anomaly), {}) is None
    message = gate.check_dtw(_with_v1(rev1, anomaly, pytest_seen=True), {})
    assert message is not None and "pytest_seen" in message


# --------------------------------------------------------------- p95 never changes validity
def _fixed_queries(total_ms: float) -> list[TimedQuery]:
    return [TimedQuery(f"q{i}", lambda t=total_ms: _response(t)) for i in range(10)]


@pytest.mark.parametrize("fields", [None, "quiet", "busy"])
def test_changed_p95_values_never_change_validity(fields: str | None) -> None:
    pre: dict[str, Any] | None = None
    if fields is not None:
        pre = v1_fields(mean=0.1 if fields == "quiet" else 0.9)
    verdicts: set[bool] = set()
    for total in (1.0, 50.0, 299.0, 301.0, 5000.0):
        block = measure_profile(
            _fixed_queries(total),
            CFG,
            dtw_profile=False,
            target_ms=300.0,
            load_avg_start=1.0,
            load_avg_end=lambda: 1.0,
            preconditions=pre,
        )
        verdicts.add(block["latency_valid"])
        assert block["validity_rule"] == (VALIDITY_LEGACY if pre is None else VALIDITY_V1)
        assert (validity_problems(block, CFG) == []) is block["latency_valid"]
    assert verdicts == {fields != "busy"}
    for p95 in (None, 1.0, 1e9):
        block = {**v1_block(), "p95": p95, "status": "met"}
        assert validity_problems(block, CFG) == []
        assert stamp_validity(block, CFG) == (True, [])


def test_a_v1_block_ignores_the_load_average() -> None:
    block = measure_profile(
        _fixed_queries(10.0),
        CFG,
        dtw_profile=False,
        target_ms=300.0,
        load_avg_start=40.0,
        load_avg_end=lambda: 41.0,
        preconditions=v1_fields(),
    )
    assert block["latency_valid"] is True and block["status"] == "met"
    assert (block["load_avg_start"], block["load_avg_end"]) == (40.0, 41.0)


def test_no_sampling_happens_after_the_warm_up_starts() -> None:
    host = FakeHost()
    pre = _wait(host)
    reads_before = host.reads
    phase: list[str] = []

    def run() -> Any:
        phase.append("query")
        return _response(10.0)

    block = measure_profile(
        [TimedQuery("q", run)],
        CFG,
        dtw_profile=False,
        target_ms=300.0,
        load_avg_start=1.0,
        load_avg_end=lambda: 1.0,
        preconditions=precondition_fields(pre, lock_ok_at_start=True, n_cpu=1, host_cpu=HC),
    )
    assert phase and host.reads == reads_before and block["latency_valid"] is True


# ----------------------------------------------------- the stored 2026-11-29 blocks (gate)
# validity-relevant fields of data/reports/p3-eval/p3-eval-cf330fdf543c/latency.json (busy host)
STORED_2026_11_29: dict[str, dict[str, Any]] = {
    "scene_discovery": {"latency_valid": False, "load_avg_start": 14.65771484375},
    "sensor_anomaly_debug": {"latency_valid": False, "load_avg_start": 9.85205078125},
    "sim_config_match": {"latency_valid": False, "load_avg_start": 14.43017578125},
    "training_data_mining": {"latency_valid": False, "load_avg_start": 8.57080078125},
}


@pytest.mark.parametrize("profile", sorted(STORED_2026_11_29))
@pytest.mark.parametrize("force", [None, VALIDITY_LEGACY, VALIDITY_V1])
def test_the_stored_2026_11_29_blocks_stay_invalid(profile: str, force: str | None) -> None:
    block = {**STORED_2026_11_29[profile], "p95": 50.0, "status": "not_evaluable"}
    assert validity_problems(block, CFG, force_rule=force)
    # even a block that claimed validity would fail on its load (legacy) or missing fields (v1)
    claimed = {**block, "latency_valid": True}
    assert validity_problems(claimed, CFG, force_rule=force)


@pytest.mark.parametrize("env_rule", [None, VALIDITY_LEGACY, VALIDITY_V1])
def test_the_gate_rejects_the_stored_blocks_under_every_rule(
    rev1: dict[str, Any], env_rule: str | None
) -> None:
    env = {} if env_rule is None else {gate.LATENCY_VALIDITY_ENV: env_rule}
    report = copy.deepcopy(rev1)
    for profile, fields in STORED_2026_11_29.items():
        report["latency"][profile] = {**good_block(report, profile), **fields}
    for profile in GATED_LATENCY_PROFILES:
        message = gate.check_latency(report, profile, env)
        assert message is not None and "quiet machine" in message, profile
    message = gate.check_dtw(report, env)
    assert message is not None and "quiet machine" in message
