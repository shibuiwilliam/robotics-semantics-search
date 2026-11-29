"""``eval latency``: the bounded settle wait (m7) and what may be attached to a report (M1).

The protocol runs here over a FAKE stack (no embedder, no index, no lake, no real report): fake
load, clock and sleep drive the settle wait, and the blocks it produces must be accepted by the
gate (producer and consumer share ``ltr/_eval/latency_gate``).
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robosearch.ltr._eval import gate, latency_run
from robosearch.ltr._eval.fsio import canonical_json
from robosearch.ltr._eval.latency import Settle, wait_for_settle
from robosearch.ltr._eval.latency_gate import (
    FALLBACK_RERANKER_LABEL,
    GATED_LATENCY_PROFILES,
    MODEL_RERANKER_LABEL,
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
    """A fake host: ``load`` follows ``loads`` (the last value repeats); sleep advances time."""

    loads: list[float]
    now: float = 1000.0
    sleeps: list[float] = field(default_factory=lambda: [])
    reads: int = 0

    def load(self) -> float:
        value = self.loads[min(self.reads, len(self.loads) - 1)]
        self.reads += 1
        return value

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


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
    def search(self, text: str | None = None, **kw: Any) -> Any:
        return _response(20.0, dtw=11.0, n_fused=300, wave=True)


class _Stack:
    router = similar = waveform_maker = None

    def make_orchestrator(self, reranker: object, **kw: Any) -> _Orchestrator:
        return _Orchestrator()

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
        "robosearch.ltr._eval.stack.open_eval_stack": returns(_Stack()),
        "robosearch.ltr.feature_logger.FeatureLogger": _Closeable,
        "robosearch.ltr.ranker.LTRReranker": _Closeable,
    }
    for target, value in replacements.items():
        monkeypatch.setattr(target, value)


def _args(out_dir: Path, limit: int | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        config=None,
        data_dir=None,
        tier1_version=None,
        model_root=None,
        out_dir=str(out_dir),
        run_id=None,
        limit_per_profile=limit,
    )


def _store(out_dir: Path, report: dict[str, Any]) -> bytes:
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = (canonical_json(report, indent=1) + "\n").encode()
    (out_dir / "report.json").write_bytes(blob)
    return blob


def _run(out_dir: Path, host: Host, limit: int | None = None) -> int:
    return latency_run.run_latency(
        _args(out_dir, limit), load=host.load, clock=host.clock, sleep=host.sleep
    )


@pytest.fixture(scope="module")
def stored() -> dict[str, Any]:
    return with_model_shas(_rev1_report())


def _names(out_dir: Path) -> set[str]:
    return {p.name for p in out_dir.iterdir()}


def test_a_fit_run_is_attached_and_the_gate_accepts_its_blocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored: dict[str, Any]
) -> None:
    _fake_harness(monkeypatch, tmp_path, stored)
    out = tmp_path / "run"
    _store(out, stored)
    # profile 1 waits two polls for the load; the others start settled
    host = Host([6.0, 3.0, 1.2])
    assert _run(out, host) == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    assert report["quality_digest"] == stored["quality_digest"]  # latency is outside it
    assert report["quality"] == stored["quality"]
    assert {"report.json", "report.md", "latency.json"} <= _names(out)
    first, *others = [report["latency"][p] for p in ALL_PROFILES]
    assert (first["settle_wait_sec"], first["settled"], first["load_avg_start"]) == (
        10.0,
        True,
        1.2,
    )
    assert all(b["settle_wait_sec"] == 0.0 and b["settled"] for b in others)
    assert host.sleeps == [5.0, 5.0]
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


def test_a_load_that_never_settles_is_invalid_and_not_attached(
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
    host = Host([8.0])
    assert _run(out, host) == 1
    assert (out / "report.json").read_bytes() == before
    assert (out / "latency.json").read_text(encoding="utf-8") == "{}"
    assert "report.md" not in _names(out)
    blocks = json.loads((out / "latency.unfit.json").read_text(encoding="utf-8"))
    for block in blocks.values():
        assert block["settle_wait_sec"] == CFG.latency.settle_max_wait_sec == 300.0
        assert block["settled"] is False and block["latency_valid"] is False
    assert sum(host.sleeps) == 300.0 * len(ALL_PROFILES)
    text = capsys.readouterr().out
    assert "NOT attached" in text and "load_avg_start is 8.0" in text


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
    assert _run(out, Host([0.5])) == 1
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
    assert _run(out, Host([0.5])) == 1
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
    assert latency_run.write_latency_outputs(out, old_rule, limit=None) == 1
    assert (out / "report.json").read_bytes() == before
    assert latency_run.write_latency_outputs(out, _blocks(legacy), limit=None) == 0
    attached = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert "g3_rule" not in attached and set(attached["latency"]) == set(ALL_PROFILES)


def test_an_unreadable_report_is_left_alone(tmp_path: Path, stored: dict[str, Any]) -> None:
    (tmp_path / "report.json").write_text("{not json", encoding="utf-8")
    assert latency_run.write_latency_outputs(tmp_path, _blocks(stored), limit=None) == 1
    assert (tmp_path / "report.json").read_text(encoding="utf-8") == "{not json"
    assert not (tmp_path / "latency.json").exists()
