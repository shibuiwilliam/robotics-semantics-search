"""The report-only ``diagnostics`` block (ADR-0019 D-4).

It describes what the rankers did and is OUTSIDE ``quality_digest``: altering it, or failing to
compute it, changes neither a decision nor the digest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._promotion import run as run_module
from robosearch.ltr._promotion.diagnostics import (
    DIAGNOSTICS_SCHEMA,
    KINDS,
    LANGUAGES,
    RENDER_STATUS_FEATURES,
)
from robosearch.ltr._promotion.ledger import LookEndBody
from robosearch.ltr._promotion.report import (
    DIGEST_KEYS,
    OPTIONAL_DIGEST_KEYS,
    promotion_digest,
    read_report,
)
from robosearch.ltr._promotion.run import replay_run

from .test_promotion_support import GateWorld

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _look(world: GateWorld) -> tuple[Any, dict[str, Any]]:
    world.bootstrap("weak")
    eval_set = world.register(1)
    out = world.promote(world.candidate("strong"), eval_set)
    assert out.candidate_decision == "promote", out.reasons
    end = world.ledger().end_of_run(str(out.run_id))
    assert isinstance(end, LookEndBody)
    return out, read_report(world.paths.run_dir(str(out.run_id)), end.report_sha256)


def test_the_block_is_in_the_report_but_not_in_the_digest_keys() -> None:
    assert "diagnostics" not in DIGEST_KEYS and "diagnostics" not in OPTIONAL_DIGEST_KEYS
    assert OPTIONAL_DIGEST_KEYS == ("null_models",)


def test_altering_the_diagnostics_changes_neither_digest_nor_decision(world: GateWorld) -> None:
    _, report = _look(world)
    altered = {**report, "diagnostics": {"anything": [1, 2, 3]}}
    assert promotion_digest(altered) == promotion_digest(report) == report["quality_digest"]
    removed = {k: v for k, v in report.items() if k != "diagnostics"}
    assert promotion_digest(removed) == report["quality_digest"]


def test_a_replay_with_other_or_failing_diagnostics_reproduces_the_digest(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, _ = _look(world)

    def other_block(**kwargs: Any) -> dict[str, Any]:
        return {"garbage": True}

    monkeypatch.setattr(run_module, "safe_diagnostics", other_block)
    garbage = replay_run(world.settings, str(out.run_id), dependencies=world.deps())

    def boom(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("diagnostics failed")

    monkeypatch.setattr(run_module, "safe_diagnostics", boom)
    failing = replay_run(world.settings, str(out.run_id), dependencies=world.deps())

    # the failing variant raises out of measure: that is a replay failure, never a changed digest
    assert garbage.digest_match is True and garbage.candidate_decision == "promote"
    assert failing.digest_match is False


def test_a_failure_inside_the_diagnostics_is_recorded_not_raised(world: GateWorld) -> None:
    from robosearch.ltr._promotion.diagnostics import safe_diagnostics

    got = safe_diagnostics(all_records=None, records=None, models=None, z=None, cfg=None)
    assert got["report_only"] is True and got["error"] and got["schema"] == DIAGNOSTICS_SCHEMA


def test_the_content_of_the_block(world: GateWorld) -> None:
    out, report = _look(world)
    d = report["diagnostics"]
    assert d["schema"] == DIAGNOSTICS_SCHEMA and d["report_only"] is True
    t1 = d["tier1"]

    # per ranker deltas against RRF, by language and by query kind
    assert set(t1["by_language"]) == set(LANGUAGES)
    assert set(KINDS) <= set(t1["by_kind"])
    for group in (*t1["by_language"].values(), *(t1["by_kind"][k] for k in KINDS)):
        assert group["n_queries"] > 0
        assert {"candidate", "candidate_masked", "served"} <= set(group["rankers"])
        cand = group["rankers"]["candidate"]
        assert cand["mrr"]["mean_delta_vs_rrf"] > 0 and cand["ndcg@10"]["n"] == group["n_queries"]
        assert group["rankers"]["null_shuffled"]["mrr"]["n_members"] == 3
    assert (
        sum(t1["by_language"][lang]["n_queries"] for lang in LANGUAGES)
        == (t1["overall"]["n_queries"])
    )
    # RRF against the random family, by language (an almost-random RRF order: close to zero)
    for lang in LANGUAGES:
        gap = t1["by_language"][lang]["rrf_minus_random"]
        assert gap["mrr"]["n"] > 0 and abs(gap["mrr"]["mean"]) < 0.5

    # the null members' distribution against the candidate
    for family in ("shuffled", "random"):
        for metric in ("ndcg@10", "mrr"):
            dist = t1["null_distribution"][family][metric]
            assert dist["n_members"] == 3 and dist["min"] <= dist["median"] <= dist["max"]
            assert dist["share_at_or_above_candidate"] == 0.0  # a planted signal beats them all

    # share of queries whose top score is tied: RRF scores are distinct in the planted world
    tied = t1["top_score_tied_share"]
    assert tied["rrf"]["share"] == 0.0 and {"candidate", "served"} <= set(tied)

    # tree count, used features and the render-status share of the split gain
    models = d["models"]
    assert {"candidate", "candidate_masked", "served"} <= set(models)
    assert (
        models["candidate"]["n_trees"] > 0
        and "cos_text_caption" in models["candidate"]["used_features"]
    )
    share = models["candidate"]["render_status_gain_share"]
    assert share == 0.0 or share is None  # the planted model reads one non-render column
    assert set(models["candidate"]["render_status_features_used"]) <= set(RENDER_STATUS_FEATURES)

    # Tier 2: better / equal / worse and the split by whether the plan has an event query
    t2 = d["tier2"]
    row = t2["rankers"]["candidate"]["mrr"]
    assert row["better"] + row["equal"] + row["worse"] == row["n"] > 0
    assert row["with_event_query"]["n"] + row["without_event_query"]["n"] == row["n"]
    assert t2["queries_with_event_query"] > 0
    # null rankers are not judged: nothing of them on Tier 2
    assert not any(name.startswith("null") for name in t2["rankers"])
    assert out.run_id is not None
