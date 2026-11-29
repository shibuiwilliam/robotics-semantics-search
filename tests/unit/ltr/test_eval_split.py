"""``--split {test,val}`` and ``--profiles-config`` of the harness (task P3-18, decision D-030).

Planted corpus fakes only (a scripted backend behind the REAL ``SearchOrchestrator``, no models, no
lake): a val run evaluates the validation fold with the same pool / NMS / MMR machinery, never
touches Tier 2, computes no verdict, has its own run id; a scratch profiles file changes what the
orchestrator sees (``mmr_lambda``) and the run id; a test run is untouched.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml

from robosearch.ltr._eval.data import held_out_segments
from robosearch.ltr._eval.groundtruth import GroundTruthIndex
from robosearch.ltr._eval.metrics import episode_of
from robosearch.ltr._eval.profiles import flatten_diff, load_profiles_source
from robosearch.ltr._eval.quality import build_profile_quality
from robosearch.ltr._eval.report import render_markdown, validate_report
from robosearch.ltr._eval.runner import PoolCapture, run_evaluation
from robosearch.ltr._eval.split import (
    G3_NOT_APPLICABLE_VAL,
    SplitError,
    check_split_inputs,
    tier2_enabled,
)
from robosearch.ltr._eval.stack import EvalStack
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._eval.vectors import VectorCache
from robosearch.ltr._labels.queries import LabeledQuery, QueryIntent
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.ltr.evaluation import (
    RunContext,
    assemble_report,
    build_run_parts,
    main,
    rederive_decisions,
    run_id_of,
)
from robosearch.schemas import RankingProfile, SegmentDocument, query_hash_of
from robosearch.search._orchestrator.config import default_profiles_path
from robosearch.search.query_router import default_router
from tests.integration.contract_support import episode_id_of, make_doc
from tests.unit.search.test_orchestrator_support import hits, make_backend, make_orchestrator

from .test_eval_facade import _context, _host, _run  # pyright: ignore[reportPrivateUsage]
from .test_eval_runner import FakeStack, GradeScorer
from .test_eval_support import cfg

pytestmark = pytest.mark.unit
CFG = cfg()
N_FOLDS, FOLD_SEED = 5, 0


def _split(n: int) -> str:
    return episode_split(episode_id_of(n), N_FOLDS, FOLD_SEED)


VAL_EPS = [n for n in range(1, 600) if _split(n) == "val"][:12]
TEST_EPS = [n for n in range(1, 600) if _split(n) == "test"][:12]
TRAIN_EPS = [n for n in range(1, 600) if _split(n) == "train"][:6]


def _split_of_id(segment_id: str) -> str:
    return episode_split(episode_of(segment_id), N_FOLDS, FOLD_SEED)


def _query(split: str, seed_ep: int, profile: RankingProfile, ordinal: int = 0) -> LabeledQuery:
    return LabeledQuery.build(
        profile=profile,
        kind="text",
        intent=QueryIntent(failure_mode="drop"),
        seed_episode_id=episode_id_of(seed_ep),
        seed_segment_id=f"{episode_id_of(seed_ep)}:sliding_2s:{seed_ep * 10:04d}",
        split=split,  # type: ignore[arg-type]
        fold=N_FOLDS - 2 if split == "val" else N_FOLDS - 1,
        ordinal=ordinal,
        lang="en",
        text="franka grasp and drop",
    )


class World:
    """Docs of val, test and train episodes; one val query and one test query over them."""

    def __init__(self, profile: RankingProfile = RankingProfile.scene_discovery) -> None:
        self.docs: list[SegmentDocument] = []
        for e in VAL_EPS + TEST_EPS + TRAIN_EPS:
            for k, start in enumerate((0.0, 10.0)):
                self.docs.append(make_doc(e * 10 + k, episode=e, start_sec=start))
        self.val_seed, self.test_seed = VAL_EPS[0], TEST_EPS[0]
        self.val_q = _query("val", self.val_seed, profile)
        self.test_q = _query("test", self.test_seed, profile)
        ids = [d.segment_id for d in self.docs]
        # every fold has grade-4 / grade-2 candidates, so a leak of the wrong fold is visible
        self.grades: dict[str, int] = {}
        for fold in ("val", "test"):
            held = [s for s in ids if _split_of_id(s) == fold]
            for i, s in enumerate(held):
                self.grades[s] = 4 if i >= len(held) - 4 else (2 if i >= len(held) - 8 else 0)
        self.profile = profile

    def qrels(self) -> Qrels:
        positives = {s: g for s, g in self.grades.items() if g > 0}
        keys = sorted(positives)
        return Qrels(
            corpus="fake",
            fingerprint="f",
            seed=0,
            config_sha256="c",
            n_folds=N_FOLDS,
            fold_seed=FOLD_SEED,
            pool_scope="split",
            exclude_seed_episode=True,
            n_episodes=len(VAL_EPS) + len(TEST_EPS) + len(TRAIN_EPS),
            n_segments=len(self.docs),
            episodes_per_split={},
            queries=(self.val_q, self.test_q),
            query_ids=np.array([self.val_q.query_id] * len(keys), dtype=np.str_),
            segment_ids=np.array(keys, dtype=np.str_),
            episode_ids=np.array([episode_of(s) for s in keys], dtype=np.str_),
            grades=np.array([positives[s] for s in keys], dtype=np.int8),
            stats={},
        )

    def stack(self, profiles: Any = None) -> FakeStack:
        by_id = {d.segment_id: d for d in self.docs}
        ranking = [d.segment_id for d in self.docs]
        backend = make_backend(by_id.values(), script={"bm25f": hits(*ranking)})
        capture = PoolCapture()
        orch = make_orchestrator(backend, reranker=capture, profiles=profiles)
        return FakeStack(orch, capture, default_router(), orch.profiles.similar)


# ------------------------------------------------------------------------------- split helpers
def test_val_implies_no_tier2_and_unknown_splits_are_refused() -> None:
    assert tier2_enabled("test", False) is True
    assert tier2_enabled("test", True) is False
    assert tier2_enabled("val", False) is False  # implied --no-tier2
    assert tier2_enabled("val", True) is False
    with pytest.raises(SplitError, match="unknown split"):
        tier2_enabled("train", False)
    check_split_inputs("test", True)
    check_split_inputs("val", False)
    with pytest.raises(SplitError, match="Tier 2"):
        check_split_inputs("val", True)


# ---------------------------------------------------------------------------------- the runner
def test_a_val_run_pools_validation_episodes_only_and_excludes_the_seed() -> None:
    w = World()
    run = run_evaluation(
        w.stack(),  # type: ignore[arg-type]
        cfg=CFG,
        qrels=w.qrels(),
        tier1_queries=[w.val_q],
        tier2_queries=[],
        tier2_judged={},
        scorers={"model": {RankingProfile.scene_discovery: GradeScorer(w.grades)}},
        split="val",
    )
    (rec,) = run.records
    assert not rec.empty_pool and rec.pool_ids
    assert all(_split_of_id(s) == "val" for s in rec.pool_ids)
    assert episode_id_of(w.val_seed) not in {episode_of(s) for s in rec.pool_ids}
    assert rec.n_before_filter > len(rec.pool_ids)  # test and train candidates were filtered out
    # relevance and recall are about validation episodes (grade >= 3 of the val fold)
    assert rec.relevant_episodes and all(
        episode_split(e, N_FOLDS, FOLD_SEED) == "val" for e in rec.relevant_episodes
    )
    for name, lst in rec.lists.items():
        assert set(lst.ids) <= set(rec.pool_ids), name
    # the planted grade-aware scorer wins on the val queries too (same machinery as test)
    pq = build_profile_quality(
        profile="scene_discovery",
        records=run.records,
        dropped=[],
        cfg=CFG,
        spans=_spans(),
        gt=GroundTruthIndex({}),
        tier2=None,
        mask_empty=False,
        div_random=None,
        compute_verdict=False,
    )
    t1 = pq.block["tier1"]
    assert t1["model"]["ndcg@10"] > t1["rrf"]["ndcg@10"]
    assert "_decision" in pq.block and pq.block["_decision"] is None  # no verdict computed


def _spans() -> Any:
    from .test_eval_support import spans

    return spans()


def test_the_default_split_is_test_and_pools_test_episodes() -> None:
    w = World()
    run = run_evaluation(
        w.stack(),  # type: ignore[arg-type]
        cfg=CFG,
        qrels=w.qrels(),
        tier1_queries=[w.test_q],
        tier2_queries=[],
        tier2_judged={},
        scorers={},
    )
    (rec,) = run.records
    assert rec.pool_ids and all(_split_of_id(s) == "test" for s in rec.pool_ids)


def test_a_val_run_refuses_tier2_and_queries_of_another_split() -> None:
    w = World()
    stack = w.stack()
    text = "franka grasp"
    tq = Tier2Query("sd-en-01", "en", "scene_discovery", text, query_hash_of(text), {})
    common: dict[str, Any] = {"cfg": CFG, "qrels": w.qrels(), "scorers": {}, "split": "val"}
    with pytest.raises(SplitError, match="Tier 2"):
        run_evaluation(
            stack,  # type: ignore[arg-type]
            tier1_queries=[w.val_q],
            tier2_queries=[tq],
            tier2_judged={},
            **common,
        )
    with pytest.raises(SplitError, match="Tier 2"):  # judgments alone are Tier 2 data as well
        run_evaluation(
            stack,  # type: ignore[arg-type]
            tier1_queries=[w.val_q],
            tier2_queries=[],
            tier2_judged={tq.query_hash: {}},
            **common,
        )
    with pytest.raises(SplitError, match="not of the val split"):
        run_evaluation(
            stack,  # type: ignore[arg-type]
            tier1_queries=[w.test_q],
            tier2_queries=[],
            tier2_judged={},
            **common,
        )
    # and a test run refuses val queries the same way
    with pytest.raises(SplitError, match="not of the test split"):
        run_evaluation(
            stack,  # type: ignore[arg-type]
            cfg=CFG,
            qrels=w.qrels(),
            tier1_queries=[w.val_q],
            tier2_queries=[],
            tier2_judged={},
            scorers={},
        )


# ---------------------------------------------------------------------------------- the report
def _tier1_only_run() -> Any:
    run, truth = _run()
    run.records[:] = [r for r in run.records if r.tier == 1]
    for name in list(run.rows):
        run.rows[name] = [r for r in run.rows[name] if r[0] == 1]
    return run, truth


def _val_context(truth: dict[str, Any]) -> RunContext:
    return replace(
        _context(truth),
        split="val",
        profiles_info={"sha256": "p", "override": False, "overridden_keys": []},
    )


def test_a_val_report_records_the_split_computes_no_verdict_and_validates() -> None:
    run, truth = _tier1_only_run()
    report, _, _ = assemble_report(
        run,
        _val_context(truth),
        run_id="p3-eval-val-x",
        generated_at="2026-01-01T00:00:00+00:00",
        host=_host(),
    )
    validate_report(report)
    assert report["split"] == "val"
    assert report["decisions"]["g3"] == G3_NOT_APPLICABLE_VAL == "not_applicable_val_split"
    for p in RankingProfile:
        d = report["decisions"][p.value]
        assert d["verdict"] == G3_NOT_APPLICABLE_VAL
        assert d["t1_strict"] is None and d["t2_positive"] is None and d["rule_relearning"] is None
    # metrics and deltas are there
    q = report["quality"]["scene_discovery"]["tier1"]
    assert q["delta"]["ndcg@10"]["mean"] > 0.0 and q["model"] is not None
    assert report["quality"]["training_data_mining"]["diversity"]["gain_evaluated"] is False
    assert report["inputs"]["tier2"] == {
        "queries_sha256": None,
        "qrels_files": {},
        "judge_partition_id": None,
    }
    assert report["inputs"]["profiles"] == {
        "sha256": "p",
        "override": False,
        "overridden_keys": [],
    }
    assert rederive_decisions(report) == report["decisions"]
    md = render_markdown(report)
    assert "split: **val**" in md and "| profile | verdict |" not in md
    assert "Tier 1 val queries" in md


def test_a_test_report_has_no_split_key_and_keeps_its_verdicts() -> None:
    run, truth = _run()
    report, _, _ = assemble_report(
        run,
        _context(truth),
        run_id="p3-eval-t",
        generated_at="2026-01-01T00:00:00+00:00",
        host=_host(),
    )
    assert "split" not in report and "profiles" not in report["inputs"]
    assert report["decisions"]["g3"] == "pass"
    assert "| profile | verdict |" in render_markdown(report)
    # the planted run's digest is a pinned function of its quality / decisions (test split)
    assert report["quality_digest"] == PLANTED_TEST_DIGEST


# Re-pinned in P3-22 (fix A): scene_discovery now has a non-empty ablation mask, so its
# ``quality.mask_empty`` is False (it was True); nothing else in the digest input changed.
PLANTED_TEST_DIGEST = "a4f05e5b3db48dab4588f4f35f91359b07feffc1c746a3e0e101f5c02edfb4f7"


def test_a_val_context_with_tier2_data_is_refused_by_assemble_report() -> None:
    run, truth = _tier1_only_run()
    t2 = cast("Any", object())
    ctx = replace(_val_context(truth), tier2=t2)
    with pytest.raises(SplitError, match="Tier 2"):
        assemble_report(
            run, ctx, run_id="x", generated_at="2026-01-01T00:00:00+00:00", host=_host()
        )


def test_a_forged_val_report_with_tier2_inputs_or_a_verdict_does_not_validate() -> None:
    from robosearch.ltr._eval.report import ReportSchemaError

    run, truth = _tier1_only_run()
    report, _, _ = assemble_report(
        run,
        _val_context(truth),
        run_id="x",
        generated_at="2026-01-01T00:00:00+00:00",
        host=_host(),
    )
    forged = json.loads(json.dumps(report))
    forged["inputs"]["tier2"]["queries_sha256"] = "q"
    with pytest.raises(ReportSchemaError, match="Tier 2"):
        validate_report(forged)
    forged = json.loads(json.dumps(report))
    forged["split"] = "train"
    with pytest.raises(ReportSchemaError, match="split"):
        validate_report(forged)


def test_the_verdict_command_accepts_a_val_report_and_prints_no_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run, truth = _tier1_only_run()
    report, _, _ = assemble_report(
        run,
        _val_context(truth),
        run_id="x",
        generated_at="2026-01-01T00:00:00+00:00",
        host=_host(),
    )
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert main(["verdict", "--report", str(path)]) == 0
    out = capsys.readouterr().out
    assert "G3: not_applicable_val_split" in out and "PASS" not in out


def test_held_out_segments_follow_the_requested_split() -> None:
    w = World()
    truth = {d.segment_id: _gt(d.segment_id) for d in w.docs}
    index = GroundTruthIndex(truth)
    val = held_out_segments(index, N_FOLDS, FOLD_SEED, "val")
    test = held_out_segments(index, N_FOLDS, FOLD_SEED)
    assert val and test
    assert all(episode_split(g.episode_id, N_FOLDS, FOLD_SEED) == "val" for g in val)
    assert all(episode_split(g.episode_id, N_FOLDS, FOLD_SEED) == "test" for g in test)


def _gt(segment_id: str) -> Any:
    from .test_eval_support import gt

    return gt(segment_id)


# ------------------------------------------------------------------------------------- run id
def _parts(**over: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "eval_sha256": "e",
        "config_hashes": {"ltr/collect.yaml": "c", "search/profiles.yaml": "repo"},
        "tier1_manifest_sha256": "t1",
        "tier2": None,
        "models": {"scene_discovery": ["m", None]},
        "limit": None,
        "split": "test",
        "profiles_sha256": "repo",
    }
    kw.update(over)
    return build_run_parts(**kw)


def test_the_run_id_differs_by_split_and_by_profiles_hash() -> None:
    test = run_id_of(_parts())
    val = run_id_of(_parts(split="val"))
    scratch = run_id_of(_parts(profiles_sha256="scratch"))
    assert len({test, val, scratch}) == 3
    assert val.startswith("p3-eval-val-") and test.startswith("p3-eval-")
    assert not test.startswith("p3-eval-val-")
    # the val id also depends on the profiles hash (a sweep point is a run of its own)
    assert run_id_of(_parts(split="val", profiles_sha256="a")) != run_id_of(
        _parts(split="val", profiles_sha256="b")
    )
    # the hash that matters is the one of the profile settings USED
    parts = _parts(profiles_sha256="scratch")
    assert parts["configs"]["search/profiles.yaml"] == "scratch"


def test_a_test_runs_parts_are_those_of_the_runs_made_before_the_split_option() -> None:
    legacy = {
        "eval": "e",
        "collect": "c",
        "tier1": "t1",
        "tier2": None,
        "models": {"scene_discovery": ["m", None]},
        "limit": None,
        "configs": {"ltr/collect.yaml": "c", "search/profiles.yaml": "repo"},
    }
    assert _parts() == legacy
    assert run_id_of(_parts()) == run_id_of(legacy)


# ------------------------------------------------------------------------------ profiles file
def _scratch(tmp_path: Path, **mining: Any) -> Path:
    doc = yaml.safe_load(default_profiles_path().read_text(encoding="utf-8"))
    doc["profiles"]["training_data_mining"] = {
        **(doc["profiles"]["training_data_mining"] or {}),
        **mining,
    }
    path = tmp_path / "scratch_profiles.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return path


def test_the_default_profiles_source_is_the_repository_file() -> None:
    src = load_profiles_source(None)
    assert src.override is False and src.overridden_keys == ()
    assert src.config.get(RankingProfile.training_data_mining).mmr_lambda == pytest.approx(
        load_profiles_source(None).config.get(RankingProfile.training_data_mining).mmr_lambda
    )
    import hashlib

    assert src.sha256 == hashlib.sha256(default_profiles_path().read_bytes()).hexdigest()


def test_a_scratch_profiles_file_is_recorded_as_hash_and_keys_never_a_path(
    tmp_path: Path,
) -> None:
    base = load_profiles_source(None)
    path = _scratch(tmp_path, mmr_lambda=0.9)
    src = load_profiles_source(path)
    assert src.override is True and src.sha256 != base.sha256
    assert src.overridden_keys == ("profiles.training_data_mining.mmr_lambda",)
    blob = json.dumps(src.info())
    assert str(tmp_path) not in blob and path.name not in blob
    assert src.config.get(RankingProfile.training_data_mining).mmr_lambda == 0.9
    with pytest.raises(FileNotFoundError) as err:
        load_profiles_source(tmp_path / "missing.yaml")
    assert str(tmp_path) not in str(err.value)


def test_flatten_diff_names_the_changed_leaves() -> None:
    a = {"x": {"y": 1, "z": [1, 2]}, "k": 3}
    assert flatten_diff(a, a) == []
    assert flatten_diff(a, {"x": {"y": 2, "z": [1, 2]}, "k": 3}) == ["x.y"]
    assert flatten_diff(a, {"x": {"y": 1, "z": [1, 3]}, "k": 3}) == ["x.z"]
    assert flatten_diff(a, {"x": {"y": 1}, "k": 3}) == ["x.z"]
    assert flatten_diff(1, 2) == ["<root>"]


def test_the_profile_override_reaches_the_orchestrator_the_stack_builds(tmp_path: Path) -> None:
    src = load_profiles_source(_scratch(tmp_path, mmr_lambda=0.9))
    stack = EvalStack(
        backend=make_backend([]),
        text=cast("Any", None),
        image=cast("Any", None),
        ts=cast("Any", None),
        dtw=cast("Any", None),
        router_=default_router(),
        waveform_maker_=cast("Any", None),
        capture_=PoolCapture(),
        cache=VectorCache(),
        index_manifest_sha256="m",
        profiles_cfg=src.config,
    )
    orch = stack.make_orchestrator(PoolCapture(), replay=False)
    assert orch.profiles.get(RankingProfile.training_data_mining).mmr_lambda == 0.9
    assert stack.profiles_cfg is src.config
    plain = EvalStack(
        backend=make_backend([]),
        text=cast("Any", None),
        image=cast("Any", None),
        ts=cast("Any", None),
        dtw=cast("Any", None),
        router_=default_router(),
        waveform_maker_=cast("Any", None),
        capture_=PoolCapture(),
        cache=VectorCache(),
        index_manifest_sha256="m",
    )
    prod = plain.make_orchestrator(PoolCapture(), replay=False)
    prod_lambda = prod.profiles.get(RankingProfile.training_data_mining).mmr_lambda
    assert prod_lambda != 0.9  # the repository file is what an override replaces


def test_the_overridden_mmr_lambda_changes_the_displayed_baseline(tmp_path: Path) -> None:
    """MMR is part of the baseline list: lambda 1.0 (off) vs 0.6 (the repository's) differ."""
    w = World(RankingProfile.training_data_mining)
    qrels = w.qrels()
    lists: dict[float, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for lam in (0.6, 1.0):
        src = load_profiles_source(_scratch(tmp_path, mmr_lambda=lam))
        run = run_evaluation(
            w.stack(src.config),  # type: ignore[arg-type]
            cfg=CFG,
            qrels=qrels,
            tier1_queries=[w.val_q],
            tier2_queries=[],
            tier2_judged={},
            scorers={},
            split="val",
        )
        (rec,) = run.records
        lists[lam] = (rec.lists["rrf"].ids, rec.lists["rrf_nms_only"].ids)
    assert lists[1.0][0] == lists[1.0][1]  # MMR off: baseline = RRF + NMS
    assert lists[0.6][0] != lists[0.6][1]  # MMR on: the baseline is reordered
    assert set(lists[0.6][0]) == set(lists[1.0][0])


# ----------------------------------------------------------------------------- the CLI command
class _Stop(Exception):
    """Raised by a patched step to end ``_cmd_run`` right after the Tier 2 decision."""


def _patched_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, w: World) -> dict[str, Any]:
    """``_cmd_run`` up to the corpus table: a fake Tier 1 directory, Tier 2 loader recorded."""
    import robosearch.ltr._labels.tier1_table as table_mod
    import robosearch.ltr.evaluation as ev
    from robosearch.ltr._labels.tier1_config import config_sha256, load_tier1_config

    seen: dict[str, Any] = {"tier2_calls": 0, "queries": None}
    t1cfg = load_tier1_config()
    qrels = replace(
        w.qrels(),
        config_sha256=config_sha256(t1cfg),
        n_folds=t1cfg.splits.n_folds,
        fold_seed=t1cfg.splits.seed,
    )

    class _T1Dir:
        pass

    t1 = _T1Dir()
    t1.qrels = qrels  # type: ignore[attr-defined]
    t1.version = "v"  # type: ignore[attr-defined]
    t1.manifest_sha256 = "m"  # type: ignore[attr-defined]

    def fake_tier1(*a: object, **k: object) -> object:
        return t1

    monkeypatch.setattr(ev, "load_tier1_dir", fake_tier1)

    def fake_tier2(*a: object, **k: object) -> object:
        seen["tier2_calls"] += 1
        raise _Stop("tier2 loaded")

    monkeypatch.setattr(ev, "load_tier2", fake_tier2)

    def stop_at_table(*a: object, **k: object) -> object:
        raise _Stop("reached the corpus table")

    monkeypatch.setattr(table_mod, "load_corpus_table", stop_at_table)
    real_limit = ev._limit  # pyright: ignore[reportPrivateUsage]

    def spy_limit(queries: Any, limit: Any) -> Any:
        out = real_limit(queries, limit)
        seen["queries"] = [q.split for q in out]
        return out

    monkeypatch.setattr(ev, "_limit", spy_limit)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    return seen


def test_cli_val_selects_val_queries_and_never_loads_tier2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    w = World()
    seen = _patched_cli(monkeypatch, tmp_path, w)
    with pytest.raises(_Stop, match="corpus table"):
        main(["run", "--split", "val", "--data-dir", str(tmp_path)])
    assert seen["tier2_calls"] == 0  # Tier 2 untouched: implied --no-tier2
    assert seen["queries"] == ["val"]


def test_cli_test_is_the_default_split_and_still_loads_tier2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    w = World()
    seen = _patched_cli(monkeypatch, tmp_path, w)
    with pytest.raises(_Stop, match="tier2 loaded"):
        main(["run", "--data-dir", str(tmp_path)])
    assert seen["tier2_calls"] == 1 and seen["queries"] == ["test"]


def test_cli_rejects_an_unknown_split(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["run", "--split", "train", "--data-dir", str(tmp_path)])


def test_div_random_of_a_report_is_drawn_from_the_evaluated_split() -> None:
    """The scale reference of the diversity metric uses the episodes of the split being scored."""
    from robosearch.ltr._eval.groundtruth import random_pair_diversity

    from .test_eval_support import gt

    run, truth = _tier1_only_run()
    extra = dict(truth)
    for n in VAL_EPS:  # validation episodes: varied robots and masses
        s = f"{episode_id_of(n)}:sliding_2s:{n * 10:04d}"
        extra[s] = gt(s, robot=f"robot{n % 3}", mass=0.1 + 0.05 * (n % 7))
    for n in TEST_EPS:  # test episodes: all alike
        s = f"{episode_id_of(n)}:sliding_2s:{n * 10:04d}"
        extra[s] = gt(s)
    ctx = replace(_context(extra), split="val")
    report, _, _ = assemble_report(
        run, ctx, run_id="x", generated_at="2026-01-01T00:00:00+00:00", host=_host()
    )
    got = report["quality"]["training_data_mining"]["diversity"]["div_random"]
    index = GroundTruthIndex(extra)
    c = CFG.diversity
    want_val = random_pair_diversity(
        held_out_segments(index, N_FOLDS, FOLD_SEED, "val"), _spans(), c.random_pairs, c.random_seed
    )
    want_test = random_pair_diversity(
        held_out_segments(index, N_FOLDS, FOLD_SEED, "test"),
        _spans(),
        c.random_pairs,
        c.random_seed,
    )
    assert want_val is not None and want_test is not None and want_val != want_test
    assert got == want_val
