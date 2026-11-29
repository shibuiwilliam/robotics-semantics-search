"""Facade helpers of ``ltr/evaluation.py`` and the latency protocol of ``_eval/latency.py``."""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval.data import (
    check_training_leak,
    config_hashes,
    held_out_segments,
    load_tier1_dir,
    resolve_models,
)
from robosearch.ltr._eval.groundtruth import GroundTruthIndex
from robosearch.ltr._eval.latency import TimedQuery, measure_profile, p95, status_of
from robosearch.ltr._eval.runner import RunResult
from robosearch.ltr.evaluation import (
    OmpThreadsError,
    RunContext,
    assemble_report,
    main,
    omp_guard,
    run_id_of,
    stage_b_of,
)
from robosearch.schemas import ParsedSearchPlan, RankingProfile
from robosearch.search.orchestrator import SearchResponse, SearchTimings
from robosearch.search.ranker import QueryContext

from .test_eval_planted import good, planted_records
from .test_eval_support import cfg, ep, sid, spans

pytestmark = pytest.mark.unit
CFG = cfg()


# ------------------------------------------------------------------------------------ omp guard
def test_omp_guard_refuses_torch_plus_lightgbm_without_one_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    importlib.import_module("lightgbm")

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    with pytest.raises(OmpThreadsError, match="OMP_NUM_THREADS"):
        omp_guard()
    monkeypatch.delenv("OMP_NUM_THREADS")
    with pytest.raises(OmpThreadsError):
        omp_guard()
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    omp_guard()  # fine


def test_omp_guard_is_silent_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    omp_guard()


def test_run_id_is_a_function_of_the_inputs() -> None:
    a = run_id_of({"x": 1, "y": [1, 2]})
    assert a == run_id_of({"y": [1, 2], "x": 1}) and a.startswith("p3-eval-")
    assert a != run_id_of({"x": 2, "y": [1, 2]})


# -------------------------------------------------------------------------------------- data
def test_training_leak_check_flags_queries_and_episodes() -> None:
    assert check_training_leak(["q1"], {"e1"}, ["q2"], ["e2"]) == []
    assert "query" in check_training_leak(["q1"], {"e1"}, ["q1"], ["e2"])[0]
    assert "episodes" in check_training_leak(["q1"], {"e1"}, ["q2"], ["e1"])[0]
    assert len(check_training_leak(["q1"], {"e1"}, ["q1"], ["e1"])) == 2


def test_load_tier1_dir_reports_a_missing_corpus(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_tier1_dir(tmp_path, "nothing", None)
    with pytest.raises(FileNotFoundError):
        load_tier1_dir(tmp_path, "nothing", "v1")


def test_models_are_not_run_when_the_root_has_none(tmp_path: Path) -> None:
    got = resolve_models(list(RankingProfile), tmp_path / "absent", None)
    assert all(r.model is None and r.masked is None for r in got.values())
    assert got[RankingProfile.scene_discovery].info["sha256"] is None
    empty = tmp_path / "models"
    empty.mkdir()
    assert (
        resolve_models([RankingProfile.sim_config_match], empty, None)[
            RankingProfile.sim_config_match
        ].model
        is None
    )


def test_config_hashes_cover_search_and_ltr_yaml() -> None:
    repo = Path(__file__).resolve().parents[3]
    h = config_hashes(repo)
    assert "search/profiles.yaml" in h and "ltr/eval.yaml" in h and "ltr/labels.yaml" in h
    assert all(len(v) == 64 for v in h.values())


# ------------------------------------------------------------------------------------ assemble
def _context(records_gt: dict[str, Any], tier2: Any = None) -> RunContext:
    return RunContext(
        cfg=CFG,
        spans=spans(),
        gt=GroundTruthIndex(records_gt),
        tier2=tier2,
        n_folds=5,
        fold_seed=0,
        tier1_info={"version": "v", "manifest_sha256": "m", "config_sha256": "c"},
        index_info={"name": "i", "manifest_sha256": "m", "corpus_fingerprint": "f"},
        configs={"search/profiles.yaml": "x"},
        models={},
        query_vectors_sha256="v",
        n_test_queries_by_profile={p.value: 80 for p in RankingProfile},
    )


def _run() -> tuple[RunResult, dict[str, Any]]:
    run = RunResult()
    truth: dict[str, Any] = {}
    for p in RankingProfile:
        recs, gt = planted_records(p.value, model=good, masked=good)
        run.records.extend(recs)
        for s in gt.ids():
            truth[s] = gt.get(s)
        run.rows[p.value] = [
            (r.tier, r.query_id, name, rank, s, score, r.grade_of.get(s) or r.judged.get(s))
            for r in recs
            for name, lst in sorted(r.lists.items())
            for rank, (s, score) in enumerate(zip(lst.ids, lst.scores, strict=True), start=1)
        ]
    return run, truth


def test_assemble_report_covers_all_profiles_and_is_deterministic() -> None:
    run, truth = _run()
    ctx = _context(truth)
    r1, pq1, rows1 = _assemble(run, ctx)
    r2, pq2, rows2 = _assemble(run, ctx)
    assert r1["quality_digest"] == r2["quality_digest"] and pq1 == pq2 and rows1 == rows2
    assert set(r1["quality"]) == {p.value for p in RankingProfile}
    assert set(r1["decisions"]) == {p.value for p in RankingProfile} | {"g3"}
    assert r1["quality"]["training_data_mining"]["diversity"]["gain_vs_unranked"] is not None
    assert r1["quality"]["sim_config_match"]["param_error"]["pe_oracle"] is not None
    assert r1["inputs"]["models"]["scene_discovery"]["sha256"] is None  # not run: all four present
    # planted good model + good masked model + fully judged Tier 2: every profile passes
    assert r1["decisions"]["g3"] == "pass"
    assert r1["quality"]["scene_discovery"]["tier2"]["judge_precheck"] is None  # no Tier 2 data


def _assemble(run: RunResult, ctx: RunContext) -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
    return assemble_report(
        run, ctx, run_id="p3-eval-t", generated_at="2026-01-01T00:00:00+00:00", host=_host()
    )


def _host() -> dict[str, Any]:
    return {"chip": "c", "os": "o", "load_avg_start": 0.0, "load_avg_end": 0.0}


def test_stage_b_pairs_come_from_tier2_records_of_the_compared_rankers() -> None:
    run, truth = _run()
    from robosearch.ltr._eval.tier2 import Tier2Data, Tier2Query
    from robosearch.ltr._labels.judge_cache import JudgeIdentity, Tier2Qrels

    t2recs = [r for r in run.records if r.tier == 2 and r.profile == "scene_discovery"]
    queries = tuple(
        Tier2Query(r.query_id, r.lang or "en", r.profile, "t", f"h-{r.query_id}", {})
        for r in t2recs
    )
    judged_first = {(f"h-{queries[0].query_id}", t2recs[0].pool_ids[0]): 3}
    ident = JudgeIdentity(provider="p", model="m", prompt_version="v", options_hash="o")
    t2 = Tier2Data(queries, Tier2Qrels(ident, judged_first, {}, frozenset()), "q", {}, "part")
    ctx = _context(truth, tier2=t2)
    pairs = stage_b_of(
        RunResult(records=[r for r in run.records if r.profile == "scene_discovery"]), ctx
    )
    assert pairs and all(p["profile"] == "scene_discovery" for p in pairs)
    top10_union = 10 * len(t2recs)  # rrf and model show the same 10 of 12 candidates... or more
    assert len(pairs) >= top10_union - 1  # minus the one judged pair
    assert (queries[0].query_id, t2recs[0].pool_ids[0]) not in {
        (p["query_id"], p["segment_id"]) for p in pairs
    }
    assert stage_b_of(run, _context(truth)) == []  # no Tier 2 data: nothing to judge


def test_held_out_segments_are_the_test_fold_episodes() -> None:
    _, truth = _run()
    held = held_out_segments(GroundTruthIndex(truth), 5, 0)
    from robosearch.ltr._labels.tier1_splits import episode_split

    assert held and all(episode_split(g.episode_id, 5, 0) == "test" for g in held)
    assert len(held) < len(truth)


# ------------------------------------------------------------------------------------- latency
def _response(
    total: float, dtw: float = 0.0, n_fused: int = 300, wave: bool = False
) -> SearchResponse:
    plan = ParsedSearchPlan(
        ts_query_waveform=[[0.1] * 16 for _ in range(20)] if wave else None,
    )
    ctx = QueryContext(query_id="q", plan=plan, query_vectors={})
    return SearchResponse(
        query_id="q",
        plan=plan,
        ranking_profile=RankingProfile.scene_discovery,
        context=ctx,
        candidates=(),
        scores=(),
        legs=(),
        timings=SearchTimings(
            plan_ms=1,
            vectors_ms=2,
            recall_ms=3,
            fusion_ms=4,
            hydrate_ms=5,
            dtw_ms=dtw,
            rerank_ms=7,
            postprocess_ms=8,
            total_ms=total,
        ),
        rank_pre_postprocess={},
        n_fused=n_fused,
    )


def test_p95_uses_the_higher_interpolation() -> None:
    xs = list(range(1, 101))  # 1..100
    assert p95(xs) == 96.0  # np.percentile(..., 95, method="higher") on 100 samples
    assert p95([1.0, 2.0]) == 2.0
    assert p95([]) is None


def test_measure_profile_runs_a_warmup_then_enough_passes_for_100_samples() -> None:
    calls: list[int] = []

    def make(i: int) -> TimedQuery:
        def run() -> SearchResponse:
            calls.append(i)
            return _response(float(10 + i))

        return TimedQuery(f"q{i}", run)

    qs = [make(i) for i in range(7)]
    block = measure_profile(qs, CFG, dtw_profile=False, target_ms=300.0, load_avg_start=0.5)
    assert len(calls) == 7 * (1 + 15)  # warm-up + ceil(100 / 7) = 15 measured passes
    assert block["n_samples"] == 105 and block["n_passes"] == 15 and block["n_queries"] == 7
    assert block["latency_valid"] is True and block["status"] == "met"
    assert block["p95"] == 16.0 and block["target_ms"] == 300.0
    assert set(block["stages_p95"]) == {
        "plan", "vectors", "recall", "fusion", "hydrate", "dtw", "rerank", "postprocess",
    }  # fmt: skip


def test_at_least_two_passes_even_for_many_queries() -> None:
    qs = [TimedQuery(f"q{i}", lambda: _response(5.0)) for i in range(150)]
    block = measure_profile(qs, CFG, dtw_profile=False, target_ms=None, load_avg_start=0.0)
    assert block["n_passes"] == 2 and block["n_samples"] == 300
    assert block["status"] == "reported"  # no target (training_data_mining)


def test_pre_ms_is_added_to_the_total_and_the_plan_stage() -> None:
    q = TimedQuery("q", lambda: _response(10.0), pre_ms=lambda: 5.0)
    block = measure_profile([q], CFG, dtw_profile=False, target_ms=20.0, load_avg_start=0.0)
    assert block["p95"] == 15.0 and block["stages_p95"]["plan"] == 6.0


def test_a_busy_machine_invalidates_the_latency_run() -> None:
    qs = [TimedQuery("q", lambda: _response(5.0))]
    block = measure_profile(qs, CFG, dtw_profile=False, target_ms=300.0, load_avg_start=2.5)
    assert block["latency_valid"] is False and block["status"] == "not_evaluable"
    assert measure_profile(qs, CFG, dtw_profile=False, target_ms=300.0, load_avg_start=2.0)[
        "latency_valid"
    ]


def test_not_met_when_p95_reaches_the_target() -> None:
    assert status_of(300.0, 300.0, True, True) == "not_met"  # the target is strict: < 300
    assert status_of(299.9, 300.0, True, True) == "met"
    assert status_of(1.0, 300.0, True, False) == "not_evaluable"  # fewer than 100 samples


def test_dtw_p95_needs_a_waveform_and_enough_candidates() -> None:
    seq = iter(
        [(_response(50.0, dtw=11.0, n_fused=300, wave=True))] * 2
        + [(_response(50.0, dtw=999.0, n_fused=150, wave=True))] * 2  # too few candidates
        + [(_response(50.0, dtw=888.0, n_fused=300, wave=False))] * 2  # no waveform: no DTW
    )
    by_query = [
        TimedQuery("a", lambda: _response(50.0, dtw=11.0, n_fused=300, wave=True)),
        TimedQuery("b", lambda: _response(50.0, dtw=999.0, n_fused=150, wave=True)),
        TimedQuery("c", lambda: _response(50.0, dtw=888.0, n_fused=300, wave=False)),
    ]
    del seq
    block = measure_profile(by_query, CFG, dtw_profile=True, target_ms=800.0, load_avg_start=0.0)
    assert block["dtw_p95_ms"] == 11.0 and block["n_dtw_samples"] == 34
    other = measure_profile(by_query, CFG, dtw_profile=False, target_ms=800.0, load_avg_start=0.0)
    assert other["dtw_p95_ms"] is None


# ----------------------------------------------------------------------------------------- CLI
def test_verdict_command_rederives_and_checks_a_stored_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run, truth = _run()
    report, _, _ = assemble_report(
        run,
        _context(truth),
        run_id="p3-eval-t",
        generated_at="2026-01-01T00:00:00+00:00",
        host=_host(),
    )
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert main(["verdict", "--report", str(path)]) == 0
    out = capsys.readouterr().out
    assert "G3:" in out and "scene_discovery" in out
    # a stored decision that disagrees with its own evidence (but keeps a valid digest) exits 1
    forged = json.loads(path.read_text(encoding="utf-8"))
    forged["decisions"]["scene_discovery"]["verdict"] = "FAIL"
    from robosearch.ltr._eval.report import quality_digest

    forged["quality_digest"] = quality_digest(forged["quality"], forged["decisions"])
    path.write_text(json.dumps(forged), encoding="utf-8")
    assert main(["verdict", "--report", str(path)]) == 1


def test_environment_is_untouched_by_the_guard_tests() -> None:
    assert os.environ.get("OMP_NUM_THREADS") != "8"
    assert ep(1) in sid(1)
