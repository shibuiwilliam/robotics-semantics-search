"""``eval latency``: the bounded waits (m7, ADR-0020), what may be attached to a report (M1) and
how an attached block is replaced (ADR-0020 item 6).

The protocol runs here over a FAKE stack (no embedder, no index, no lake, no real report): a fake
host (load, CPU ticks, clock, sleep, process and lock checks) drives the waits, and the blocks it
produces must be accepted by the gate (producer and consumer share ``ltr/_eval/latency_gate``).
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from robosearch.ltr._eval import gate, latency_run
from robosearch.ltr._eval.config import default_eval_config_path
from robosearch.ltr._eval.fsio import canonical_json
from robosearch.ltr._eval.hostcpu import CpuTicks, TickSource
from robosearch.ltr._eval.latency import Settle, wait_for_settle
from robosearch.ltr._eval.latency_gate import (
    FALLBACK_RERANKER_LABEL,
    GATED_LATENCY_PROFILES,
    MODEL_RERANKER_LABEL,
    VALIDITY_LEGACY,
    VALIDITY_V1,
    attach_problems,
    expected_query_count,
)
from robosearch.ltr._eval.report import validate_report
from robosearch.ltr._eval.verdict import RULE_ADR_0009, RULE_REV1
from robosearch.ltr.ship import ship_config_sha256
from robosearch.schemas import RankingProfile

from .test_eval_facade import _response  # pyright: ignore[reportPrivateUsage]
from .test_eval_rev1_report import _legacy_report, _rev1_report  # pyright: ignore[reportPrivateUsage]
from .test_latency_support import (
    ALL_PROFILES,
    CFG,
    SHIP,
    good_block,
    model_sha,
    with_good_latency,
    with_model_shas,
)

pytestmark = pytest.mark.unit

ANOMALY = "sensor_anomaly_debug"


# -------------------------------------------------------------------------------- settle wait
@dataclass
class Host:
    """A fake host: ``load`` follows ``loads`` (the last value repeats); sleep advances time.

    The CPU tick counters grow with the clock at the share ``busy`` (whole host); ``pytest`` and
    ``lock_ok`` answer the process and lock checks. ``events`` records every tick read and every
    search, in order.
    """

    loads: list[float]
    now: float = 1000.0
    sleeps: list[float] = field(default_factory=lambda: [])
    reads: int = 0
    busy: float = 0.05
    pytest: bool = False
    lock_ok: bool = True
    events: list[str] = field(default_factory=lambda: [])

    def load(self) -> float:
        value = self.loads[min(self.reads, len(self.loads) - 1)]
        self.reads += 1
        return value

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def ticks(self) -> CpuTicks:
        self.events.append("sample")
        scale = 18 * 100  # 18 CPUs at 100 ticks/s
        busy = round(self.now * scale * self.busy)
        return CpuTicks(user=busy, system=0, nice=0, idle=round(self.now * scale) - busy)

    def source(self) -> TickSource:
        return TickSource("fake", self.ticks)


def _wait(host: Host, max_wait: float = 300.0, poll: float = 5.0) -> Settle:
    return wait_for_settle(2.0, max_wait, poll, load=host.load, clock=host.clock, sleep=host.sleep)


def test_a_quiet_host_is_not_waited_for() -> None:
    host = Host([2.0])  # exactly at the limit is settled
    assert _wait(host) == Settle(0.0, True)
    assert host.sleeps == [] and host.reads == 1


def test_the_wait_polls_until_the_load_is_within_the_limit() -> None:
    host = Host([9.0, 4.0, 2.0001, 1.5])
    assert _wait(host) == Settle(15.0, True)
    assert host.sleeps == [5.0, 5.0, 5.0]


def test_the_wait_is_bounded_when_the_load_never_settles() -> None:
    host = Host([7.0])
    assert _wait(host, max_wait=12.0) == Settle(12.0, False)
    assert host.sleeps == [5.0, 5.0, 2.0]  # the last sleep is cut to the bound


def test_a_zero_bound_never_sleeps_and_a_nan_load_never_settles() -> None:
    host = Host([7.0])
    assert _wait(host, max_wait=0.0) == Settle(0.0, False) and host.sleeps == []
    nan = Host([float("nan")])
    assert _wait(nan, max_wait=10.0).settled is False
    with pytest.raises(ValueError, match="poll_sec"):
        _wait(Host([1.0]), poll=0.0)


# ------------------------------------------------------------------------------- the protocol
class _Orchestrator:
    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events

    def search(self, text: str | None = None, **kw: Any) -> Any:
        if self.events is not None:
            self.events.append("search")
        return _response(20.0, dtw=11.0, n_fused=300, wave=True)


class _Stack:
    router = similar = waveform_maker = None
    events: list[str] | None = None

    def make_orchestrator(self, reranker: object, **kw: Any) -> _Orchestrator:
        return _Orchestrator(self.events)

    def close(self) -> None:
        return None


class _Closeable:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


def _fake_harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    report: dict[str, Any],
    *,
    shas: dict[str, str] | None = None,
    events: list[str] | None = None,
) -> None:
    """Replace everything ``run_latency`` opens; the query sets have the report's counts."""
    tier1: list[Any] = []
    tier2: list[Any] = []
    for profile in RankingProfile:
        n = report["quality"][profile.value]["n"]
        tier1 += [
            SimpleNamespace(query_id=f"t1-{profile.value}-{i}", split="test", profile=profile)
            for i in range(n["tier1_test"])
        ]
        tier2 += [
            SimpleNamespace(query_id=f"t2-{profile.value}-{i}", profile=profile.value, text="q")
            for i in range(n["tier2"])
        ]
    models = {
        p: SimpleNamespace(
            model=object(), info={"sha256": (shas or {}).get(p.value, model_sha(p.value))}
        )
        for p in RankingProfile
    }
    settings = SimpleNamespace(data_dir=tmp_path, models_dir=tmp_path, device="cpu", workers=1)
    collect = SimpleNamespace(labels_root="labels/tier1", corpus="c", index_name="i")
    qrels = SimpleNamespace(queries=tier1)

    def planned(q: Any, **kw: Any) -> Any:
        return SimpleNamespace(
            text="q", plan=None, profile=q.profile, waveform=None, query_id=q.query_id
        )

    def returns(value: object) -> Callable[..., object]:
        def fake(*args: object, **kwargs: object) -> object:
            return value

        return fake

    def plannable(stack: object, queries: list[Any]) -> tuple[list[Any], list[Any]]:
        return list(queries), []

    stack = _Stack()
    stack.events = events
    here = "robosearch.ltr._eval.latency_run."
    replacements: dict[str, object] = {
        here + "resolve_settings": returns(settings),
        here + "load_tier1_dir": returns(SimpleNamespace(qrels=qrels)),
        here + "load_tier2": returns(SimpleNamespace(queries=tier2)),
        here + "resolve_models": returns(models),
        here + "split_plannable": plannable,
        here + "make_dtw_attach": returns(object()),
        "robosearch.ltr.evaluation.omp_guard": returns(None),
        "robosearch.ltr._collect.config.load_collect_config": returns(collect),
        "robosearch.ltr._collect.calls.plan_call": planned,
        "robosearch.ltr._collect.calls.plan_text_query": returns(None),
        "robosearch.ltr._labels.tier1_table.load_corpus_table": returns(
            SimpleNamespace(episodes=())
        ),
        "robosearch.storage.lake_paths.LakePaths.from_settings": returns(object()),
        "robosearch.ltr._eval.stack.open_eval_stack": returns(stack),
        "robosearch.ltr.feature_logger.FeatureLogger": _Closeable,
        "robosearch.ltr.ranker.LTRReranker": _Closeable,
    }
    for target, value in replacements.items():
        monkeypatch.setattr(target, value)


def _args(
    out_dir: Path,
    limit: int | None = None,
    *,
    config: Path | None = None,
    supersede_reason: str | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        config=None if config is None else str(config),
        data_dir=None,
        tier1_version=None,
        model_root=None,
        out_dir=str(out_dir),
        run_id=None,
        limit_per_profile=limit,
        supersede_reason=supersede_reason,
    )


def _legacy_config(tmp_path: Path) -> Path:
    """A copy of the committed eval.yaml whose NEW runs use the adr-0009-load rule."""
    raw = yaml.safe_load(default_eval_config_path().read_text(encoding="utf-8"))
    raw["latency"]["validity_rule"] = VALIDITY_LEGACY
    raw["latency"]["settle_max_wait_sec"] = 300.0
    path = tmp_path / "legacy-eval" / "eval.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return path


def _commit_legacy_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Make the adr-0009-load copy THE committed config (a --config override is refused)."""
    path = _legacy_config(tmp_path)
    monkeypatch.setattr("robosearch.ltr._eval.config.default_eval_config_path", lambda: path)


def _store(out_dir: Path, report: dict[str, Any]) -> bytes:
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = (canonical_json(report, indent=1) + "\n").encode()
    (out_dir / "report.json").write_bytes(blob)
    return blob


def _run(
    out_dir: Path,
    host: Host,
    limit: int | None = None,
    *,
    config: Path | None = None,
    supersede_reason: str | None = None,
) -> int:
    """``run_latency`` on the fake host: nothing real is sampled, checked or slept."""
    return latency_run.run_latency(
        _args(out_dir, limit, config=config, supersede_reason=supersede_reason),
        load=host.load,
        clock=host.clock,
        sleep=host.sleep,
        tick_source=host.source,
        process_check=lambda: host.pytest,
        lock_check=lambda: host.lock_ok,
    )


@pytest.fixture(scope="module")
def stored() -> dict[str, Any]:
    return with_model_shas(_rev1_report())


def _names(out_dir: Path) -> set[str]:
    return {p.name for p in out_dir.iterdir()}


def _assert_evidence(report: dict[str, Any]) -> None:
    for name, block in report["latency"].items():
        assert block["latency_valid"] is True and block["limit_per_profile"] is None
        assert block["ship_config_sha256"] == ship_config_sha256(SHIP)
        expected = expected_query_count(report, name)
        assert expected is not None and block["n_queries"] == expected[0]
        fallback = SHIP.is_fallback(name)
        assert block["served_model_sha256"] == (None if fallback else model_sha(name))
        assert block["reranker"] == (FALLBACK_RERANKER_LABEL if fallback else MODEL_RERANKER_LABEL)
    for name in GATED_LATENCY_PROFILES:
        assert gate.check_latency(report, name, {}) is None, name
    assert gate.check_dtw(report, {}) is None
    assert gate.check_latency_provenance(report, "training_data_mining", {}) is None


def test_a_fit_run_is_attached_and_the_gate_accepts_its_blocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: dict[str, Any]
) -> None:
    """adr-0020-v1 (the committed rule): a quiet host settles after one full pre-window."""
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "run"
    _store(out, stored)
    host = Host([6.0])  # a high load average is recorded only
    assert _run(out, host) == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    assert report["quality_digest"] == stored["quality_digest"]  # latency is outside it
    assert report["quality"] == stored["quality"]
    assert {"report.json", "report.md", "latency.json"} <= _names(out)
    hc = CFG.latency.host_cpu
    for block in report["latency"].values():
        assert block["validity_rule"] == VALIDITY_V1
        assert block["heavy_lock_holder_ok"] is True and block["pytest_seen"] is False
        assert block["load_avg_start"] == 6.0 and block["load_avg_end"] == 6.0
        window = block["host_cpu"]["pre_window"]
        assert window["settled"] is True and window["wait_sec"] == hc.pre_window_sec
        assert window["n_samples"] == hc.expected_samples()
        assert window["mean"] == pytest.approx(0.05) and window["max"] == pytest.approx(0.05)
        assert window["wall_sec"] == pytest.approx(hc.pre_window_sec)
        assert block["host_cpu"]["source"] == "fake" and block["host_cpu"]["n_cpu"] >= 1
        assert (block["settle_wait_sec"], block["settled"]) == (hc.pre_window_sec, True)
    _assert_evidence(report)


def test_a_fit_legacy_run_is_attached_and_the_gate_accepts_its_blocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: dict[str, Any]
) -> None:
    """adr-0009-load stays implemented: the load settle wait, then the load decides."""
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "run"
    _store(out, stored)
    # profile 1 waits two polls for the load; the others start settled
    host = Host([6.0, 3.0, 1.2], busy=0.9)  # the CPU is not read under this rule
    _commit_legacy_config(monkeypatch, tmp_path)
    assert _run(out, host) == latency_run.EXIT_ATTACHED
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    first, *others = [report["latency"][p] for p in ALL_PROFILES]
    assert (first["settle_wait_sec"], first["settled"], first["load_avg_start"]) == (
        10.0,
        True,
        1.2,
    )
    assert all(b["settle_wait_sec"] == 0.0 and b["settled"] for b in others)
    assert host.sleeps == [5.0, 5.0]
    assert "sample" not in host.events
    assert all(b["validity_rule"] == VALIDITY_LEGACY for b in report["latency"].values())
    _assert_evidence(report)


def test_a_busy_host_never_settles_and_is_invalid_and_not_attached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "run"
    # an earlier measurement of this directory must survive a refused run
    before = _store(out, with_good_latency(stored))
    (out / "latency.json").write_text("{}", encoding="utf-8")
    host = Host([0.5], busy=0.50)  # a quiet load average does not help under adr-0020-v1
    assert _run(out, host, supersede_reason="test: a defect") == latency_run.EXIT_INVALID
    assert (out / "report.json").read_bytes() == before
    assert (out / "latency.json").read_text(encoding="utf-8") == "{}"
    assert "report.md" not in _names(out)
    assert not [n for n in _names(out) if n.startswith(("latency.superseded", "latency.replaced"))]
    blocks = json.loads((out / "latency.unfit.json").read_text(encoding="utf-8"))
    bound = CFG.latency.settle_max_wait_sec
    for block in blocks.values():
        window = block["host_cpu"]["pre_window"]
        assert window["wait_sec"] == bound == 1800.0
        assert window["settled"] is False and block["latency_valid"] is False
        assert window["mean"] == pytest.approx(0.50)
    assert sum(host.sleeps) == pytest.approx(bound * len(ALL_PROFILES))
    text = capsys.readouterr().out
    assert "NOT attached" in text and "host_cpu.pre_window.mean is 0.5" in text


def test_a_load_that_never_settles_is_invalid_and_not_attached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The adr-0009-load path, unchanged."""
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "run"
    before = _store(out, stored)
    host = Host([8.0])
    _commit_legacy_config(monkeypatch, tmp_path)
    assert _run(out, host) == latency_run.EXIT_INVALID
    assert (out / "report.json").read_bytes() == before
    blocks = json.loads((out / "latency.unfit.json").read_text(encoding="utf-8"))
    for block in blocks.values():
        assert block["settle_wait_sec"] == 300.0
        assert block["settled"] is False and block["latency_valid"] is False
    assert sum(host.sleeps) == 300.0 * len(ALL_PROFILES)
    text = capsys.readouterr().out
    assert "NOT attached" in text and "load_avg_start is 8.0" in text


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"pytest": True}, "pytest_seen is True"),
        ({"lock_ok": False}, "heavy_lock_holder_ok is not true"),
    ],
)
def test_a_failed_process_or_lock_precondition_is_not_attached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    over: dict[str, Any],
    needle: str,
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "run"
    before = _store(out, stored)
    host = Host([0.5])
    for key, value in over.items():
        setattr(host, key, value)
    assert _run(out, host) == latency_run.EXIT_INVALID
    assert (out / "report.json").read_bytes() == before
    blocks = json.loads((out / "latency.unfit.json").read_text(encoding="utf-8"))
    assert all(b["latency_valid"] is False for b in blocks.values())
    assert needle in capsys.readouterr().out


def test_no_sample_is_taken_once_a_profile_starts_its_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: dict[str, Any]
) -> None:
    """The sampler runs only in the pre-window: per profile, every tick read precedes every search
    (warm-up, timed, identity and cold-DTW passes)."""
    host = Host([0.5])
    _fake_harness(monkeypatch, tmp_path, stored, events=host.events)
    out = tmp_path / "run"
    _store(out, stored)
    assert _run(out, host) == 0
    runs: list[tuple[str, int]] = []
    for event in host.events:
        if runs and runs[-1][0] == event:
            runs[-1] = (event, runs[-1][1] + 1)
        else:
            runs.append((event, 1))
    # one (samples, searches) pair per profile, in order: nothing sampled during the passes
    assert [kind for kind, _ in runs] == ["sample", "search"] * len(ALL_PROFILES)
    # +1: the first read of a source happens before the first interval
    assert all(n == CFG.latency.host_cpu.expected_samples() + 1 for k, n in runs if k == "sample")


def test_a_limited_run_is_never_attached_but_writes_its_own_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "run"
    before = _store(out, stored)
    assert _run(out, Host([0.5]), limit=1) == 0
    assert (out / "report.json").read_bytes() == before
    assert {"latency.json", "report.md"} & _names(out) == set()
    blocks = json.loads((out / "latency.limited.json").read_text(encoding="utf-8"))
    assert blocks[ANOMALY]["limit_per_profile"] == 1 and blocks[ANOMALY]["n_queries"] == 2
    assert "--limit-per-profile 1" in capsys.readouterr().out


def test_a_limited_run_without_a_report_does_not_write_latency_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: dict[str, Any]
) -> None:
    """``eval run`` attaches ``latency.json`` of its directory: a smoke run must not leave one."""
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "smoke"
    assert _run(out, Host([0.5]), limit=1) == 0
    assert "latency.limited.json" in _names(out) and "latency.json" not in _names(out)


def test_a_fit_run_without_a_report_writes_latency_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: dict[str, Any]
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "fresh"
    assert _run(out, Host([0.5])) == 0
    assert "latency.json" in _names(out) and "report.json" not in _names(out)


def test_a_run_that_timed_another_model_is_not_attached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored, shas={ANOMALY: "f" * 64})
    out = tmp_path / "run"
    before = _store(out, stored)
    assert _run(out, Host([0.5])) == latency_run.EXIT_UNFIT
    assert (out / "report.json").read_bytes() == before
    assert "latency.unfit.json" in _names(out)
    assert f"{ANOMALY}: served_model_sha256" in capsys.readouterr().out


def test_a_run_over_another_query_set_is_not_attached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    other = copy.deepcopy(stored)
    other["quality"][ANOMALY]["n"]["tier1_test"] -= 1  # the fake corpus holds one query less
    _fake_harness(monkeypatch, tmp_path, other)
    out = tmp_path / "run"
    before = _store(out, stored)
    assert _run(out, Host([0.5])) == latency_run.EXIT_UNFIT
    assert (out / "report.json").read_bytes() == before
    assert f"{ANOMALY}: n_queries" in capsys.readouterr().out


# ------------------------------------------------------------------------------ attach rules
def _blocks(report: dict[str, Any], rule: str = RULE_REV1) -> dict[str, Any]:
    return {name: good_block(report, name, rule=rule) for name in ALL_PROFILES}


def _problems(
    report: dict[str, Any] | None,
    result: dict[str, Any],
    limit: int | None = None,
    rule: str = RULE_REV1,
) -> list[str]:
    return attach_problems(report, result, limit=limit, rule=rule, ship=SHIP, cfg=CFG)


def test_a_valid_miss_is_attached_so_it_cannot_be_hidden(stored: dict[str, Any]) -> None:
    result = _blocks(stored)
    result["scene_discovery"].update(p95=900.0, status="not_met")
    result[ANOMALY].update(dtw_p95_ms=900.0, dtw_status="not_met")
    assert _problems(stored, result) == []


@pytest.mark.parametrize(
    ("profile", "over", "needle"),
    [
        ("scene_discovery", {"latency_valid": False}, "latency_valid"),
        ("sim_config_match", {"load_avg_start": 3.0}, "load_avg_start"),
        (ANOMALY, {"n_dtw_samples": 0}, "n_dtw_samples"),
        (ANOMALY, {"dtw_status": "not_evaluable", "dtw_p95_ms": None}, "dtw_p95_ms"),
        ("scene_discovery", {"target_ms": 1000.0}, "target_ms"),
        ("training_data_mining", {"reranker": "ltr (rrf mode: no model)"}, "reranker"),
    ],
)
def test_unfit_blocks_are_named(
    stored: dict[str, Any], profile: str, over: dict[str, Any], needle: str
) -> None:
    result = _blocks(stored)
    result[profile].update(over)
    found = _problems(stored, result)
    assert found and all(p.startswith(f"{profile}: ") for p in found)
    assert any(needle in p for p in found), found


def test_a_busy_host_during_the_untargeted_profile_does_not_block_attaching(
    stored: dict[str, Any],
) -> None:
    result = _blocks(stored)
    result["training_data_mining"].update(
        latency_valid=False, load_avg_start=9.0, status="not_evaluable"
    )
    assert _problems(stored, result) == []


def test_limit_missing_block_invalid_report_and_val_report_are_refused(
    stored: dict[str, Any],
) -> None:
    result = _blocks(stored)
    assert any("limit-per-profile" in p for p in _problems(stored, result, limit=3))
    partial = {k: v for k, v in result.items() if k != "sim_config_match"}
    assert any("produced no block" in p for p in _problems(stored, partial))
    tampered = copy.deepcopy(stored)
    tampered["quality"]["scene_discovery"]["n"]["tier2"] += 1  # the digest no longer matches
    assert any("invalid" in p for p in _problems(tampered, result))
    val = copy.deepcopy(stored)
    val["split"] = "val"
    assert _problems(val, result)


def test_a_legacy_report_takes_the_blocks_of_the_committed_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The stored final run is an adr-0009 report: its latency run follows the committed rev1."""
    legacy = with_model_shas(_legacy_report())
    out = tmp_path / "legacy"
    before = _store(out, legacy)
    old_rule = _blocks(legacy, RULE_ADR_0009)  # every profile timed with its model
    assert latency_run.write_latency_outputs(out, old_rule, limit=None) == latency_run.EXIT_UNFIT
    assert (out / "report.json").read_bytes() == before
    assert latency_run.write_latency_outputs(out, _blocks(legacy), limit=None) == 0
    attached = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert "g3_rule" not in attached and set(attached["latency"]) == set(ALL_PROFILES)


def test_an_unreadable_report_is_left_alone(tmp_path: Path, stored: dict[str, Any]) -> None:
    (tmp_path / "report.json").write_text("{not json", encoding="utf-8")
    code = latency_run.write_latency_outputs(tmp_path, _blocks(stored), limit=None)
    assert code == latency_run.EXIT_UNFIT
    assert (tmp_path / "report.json").read_text(encoding="utf-8") == "{not json"
    assert not (tmp_path / "latency.json").exists()


# ------------------------------------------------------- replacing an attached block (item 6)
def _attached(out: Path) -> dict[str, Any]:
    return json.loads((out / "report.json").read_text(encoding="utf-8"))["latency"]


def test_replacing_a_valid_block_is_refused_without_a_reason(
    tmp_path: Path, stored: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    before = _store(out, with_good_latency(stored))
    assert latency_run.write_latency_outputs(out, _blocks(stored), limit=None) == 2
    assert (out / "report.json").read_bytes() == before
    assert _names(out) == {"report.json"}  # nothing written, nothing archived
    assert "--supersede-reason" in capsys.readouterr().out


def test_the_supersede_path_keeps_the_old_block(tmp_path: Path, stored: dict[str, Any]) -> None:
    out = tmp_path / "run"
    old = with_good_latency(stored)
    _store(out, old)
    new = _blocks(stored)
    new["scene_discovery"].update(p95=120.0)
    code = latency_run.write_latency_outputs(
        out, new, limit=None, supersede_reason="defect: wrong reranker"
    )
    assert code == 0
    kept = json.loads((out / "latency.superseded.1.json").read_text(encoding="utf-8"))
    assert kept == old["latency"]
    attached = _attached(out)
    assert attached["scene_discovery"]["p95"] == 120.0
    for block in attached.values():
        assert block["supersedes"] == "latency.superseded.1.json"
        assert block["supersede_reason"] == "defect: wrong reranker"
    assert json.loads((out / "latency.json").read_text(encoding="utf-8")) == attached
    validate_report(json.loads((out / "report.json").read_text(encoding="utf-8")))
    # a second supersede keeps the first archive and numbers the next one
    again = latency_run.write_latency_outputs(
        out, _blocks(stored), limit=None, supersede_reason="y"
    )
    assert again == 0
    assert {"latency.superseded.1.json", "latency.superseded.2.json"} <= _names(out)
    assert _attached(out)["scene_discovery"]["supersedes"] == "latency.superseded.2.json"


def test_an_invalid_attached_block_is_replaced_without_a_reason_and_kept(
    tmp_path: Path, stored: dict[str, Any]
) -> None:
    """The 2026-11-29 blocks (busy host, no validity_rule) are kept as latency.replaced.<UTC>."""
    out = tmp_path / "run"
    busy = with_good_latency(stored)
    for block in busy["latency"].values():
        block.update(latency_valid=False, load_avg_start=14.7, status="not_evaluable")
    _store(out, busy)
    when = datetime(2026, 12, 5, 1, 2, 3, tzinfo=UTC)
    code = latency_run.write_latency_outputs(out, _blocks(stored), limit=None, now=lambda: when)
    assert code == 0
    kept = json.loads((out / "latency.replaced.20261205T010203Z.json").read_text(encoding="utf-8"))
    assert kept == busy["latency"]
    assert all("supersedes" not in b for b in _attached(out).values())


def test_a_run_is_refused_before_the_stack_opens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: dict[str, Any]
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored)

    def never(*args: object, **kwargs: object) -> object:
        raise AssertionError("the stack must not open for a refused run")

    monkeypatch.setattr("robosearch.ltr._eval.stack.open_eval_stack", never)
    out = tmp_path / "run"
    before = _store(out, with_good_latency(stored))
    host = Host([0.5])
    assert _run(out, host) == latency_run.EXIT_REFUSED == 2
    assert (out / "report.json").read_bytes() == before
    assert host.events == [] and host.sleeps == []


def test_a_limited_run_is_not_refused_and_a_blank_reason_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: dict[str, Any]
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "run"
    before = _store(out, with_good_latency(stored))
    assert _run(out, Host([0.5]), limit=1) == 0  # a smoke run never attaches: nothing to refuse
    assert (out / "report.json").read_bytes() == before
    with pytest.raises(SystemExit, match="non-empty"):
        _run(out, Host([0.5]), supersede_reason="  ")


def test_latency_json_is_the_attached_section_when_the_report_has_none(
    tmp_path: Path, stored: dict[str, Any]
) -> None:
    """``eval run`` attaches latency.json of its directory: it counts as attached (finding 4)."""
    out = tmp_path / "run"
    before = _store(out, stored)  # no latency section in the report
    valid = with_good_latency(stored)["latency"]
    (out / "latency.json").write_text(canonical_json(valid, indent=1) + "\n", encoding="utf-8")
    assert latency_run.write_latency_outputs(out, _blocks(stored), limit=None) == 2
    assert (out / "report.json").read_bytes() == before
    code = latency_run.write_latency_outputs(out, _blocks(stored), limit=None, supersede_reason="d")
    assert code == latency_run.EXIT_ATTACHED
    kept = json.loads((out / "latency.superseded.1.json").read_text(encoding="utf-8"))
    assert kept == valid
    # an invalid latency.json section is replaced without a reason and kept
    other = tmp_path / "other"
    _store(other, stored)
    busy = {k: {**v, "latency_valid": False} for k, v in valid.items()}
    (other / "latency.json").write_text(canonical_json(busy, indent=1) + "\n", encoding="utf-8")
    when = datetime(2026, 12, 5, tzinfo=UTC)
    code = latency_run.write_latency_outputs(other, _blocks(stored), limit=None, now=lambda: when)
    assert code == latency_run.EXIT_ATTACHED
    replaced = json.loads((other / "latency.replaced.20261205T000000Z.json").read_text("utf-8"))
    assert replaced == busy


def test_an_invalid_block_with_a_provenance_mismatch_is_unfit_not_invalid(
    tmp_path: Path, stored: dict[str, Any]
) -> None:
    """Only validity problems may be retried (exit 10); any other problem is exit 11."""
    out = tmp_path / "run"
    _store(out, stored)
    busy = _blocks(stored)
    busy["scene_discovery"].update(latency_valid=False, load_avg_start=9.0)
    assert latency_run.write_latency_outputs(out, busy, limit=None) == latency_run.EXIT_INVALID
    both = copy.deepcopy(busy)
    both["sim_config_match"]["n_queries"] = 1
    assert latency_run.write_latency_outputs(out, both, limit=None) == latency_run.EXIT_UNFIT


def test_a_config_override_of_the_latency_block_is_refused_for_an_attachable_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored)

    def never(*args: object, **kwargs: object) -> object:
        raise AssertionError("the stack must not open for a refused run")

    out = tmp_path / "run"
    before = _store(out, stored)
    path = _legacy_config(tmp_path)
    monkeypatch.setattr("robosearch.ltr._eval.stack.open_eval_stack", never)
    host = Host([0.5])
    assert _run(out, host, config=path) == latency_run.EXIT_UNFIT
    assert (out / "report.json").read_bytes() == before and host.events == []
    assert "--config changes the latency settings" in capsys.readouterr().out
    # a limited smoke run may use it (it is never attached)
    _fake_harness(monkeypatch, tmp_path, stored)
    assert _run(out, Host([0.5]), limit=1, config=path) == latency_run.EXIT_ATTACHED


def test_the_cli_passes_the_latency_codes_through() -> None:
    from robosearch import cli

    passthrough = cli._LATENCY_PASSTHROUGH_CODES  # pyright: ignore[reportPrivateUsage]
    assert passthrough == {
        latency_run.EXIT_REFUSED,
        latency_run.EXIT_INVALID,
        latency_run.EXIT_UNFIT,
    }
    assert latency_run.EXIT_ATTACHED == 0 and 1 not in passthrough


@pytest.mark.parametrize("code", [0, 1, 2, 10, 11])
def test_eval_latency_exit_codes_reach_the_shell(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    from typer.testing import CliRunner

    from robosearch import cli

    def harness(argv: list[str], *, as_json: bool) -> tuple[int, list[str]]:
        return code, []

    monkeypatch.setattr(cli, "_run_harness", harness)
    result = CliRunner().invoke(cli.app, ["eval", "latency"])
    assert result.exit_code == code, result.output
