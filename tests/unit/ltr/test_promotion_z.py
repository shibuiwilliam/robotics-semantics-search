"""Condition Z through the gate (ADR-0019 D-3) on the planted world.

The world's null ensembles are REAL label-shuffled models (3 per family unless a test says
otherwise: ``GateWorld(n_null=...)``); the evaluator can alias null members to another ranker to
plant ties and degenerate ensembles. Tests of the statistic itself are ``test_nulls_zstat.py``;
these show what the gate does with it: boundaries, ``not_evaluable``, planted signal and noise,
the negative control without Z, no judging of null rankers and the replay rule.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._nulls import DEFAULT_SPEC
from robosearch.ltr._promotion.ledger import LookEndBody, RunRejectedBody
from robosearch.ltr._promotion.nullz import random_name, shuffled_name
from robosearch.ltr._promotion.report import promotion_digest, read_report
from robosearch.ltr._promotion.run import replay_run

from .test_promotion_support import ANOMALY, GateWorld

pytestmark = pytest.mark.unit

Z_NAMES = ("Z.shuffled.ndcg@10", "Z.shuffled.mrr", "Z.random.ndcg@10", "Z.random.mrr")


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _report(world: GateWorld, run_id: str | None) -> dict[str, Any]:
    assert run_id is not None
    end = world.ledger().end_of_run(run_id)
    assert isinstance(end, LookEndBody)
    return read_report(world.paths.run_dir(run_id), end.report_sha256)


def _failed(out: Any) -> set[str]:
    return {cid for cid, ok, _ in out.conditions if not ok}


def _look(world: GateWorld, candidate: str = "strong", incumbent: str = "weak") -> Any:
    world.bootstrap(incumbent)  # type: ignore[arg-type]
    eval_set = world.register(1)
    return world.promote(world.candidate(candidate), eval_set)  # type: ignore[arg-type]


# ------------------------------------------------------------------------- planted signal
def test_a_planted_signal_promotes_and_the_report_holds_the_null_means(world: GateWorld) -> None:
    out = _look(world)
    assert (out.candidate_decision, out.action) == ("promote", "promotion"), out.reasons
    passed = {cid for cid, ok, _ in out.conditions if ok}
    assert {*Z_NAMES, "P.null_models", "A"} <= passed
    report = _report(world, out.run_id)
    nulls = report["null_models"]
    assert nulls["status"] == "pass" and nulls["degenerate"] is False
    assert [c["name"] for c in nulls["comparisons"]] == list(Z_NAMES)
    assert len(nulls["null_means"]["shuffled"]["mrr"]) == 3
    assert len(nulls["null_means"]["random"]["ndcg@10"]) == 3
    assert nulls["candidate_means"]["mrr"] > max(nulls["null_means"]["random"]["mrr"])
    assert report["settings"]["null_models"]["n_random"] == 3  # the stored rule of this run
    assert report["inputs"]["candidate"]["null_ensemble_sha256"] is not None
    # the null means are INSIDE the digest: altering them changes it
    changed = {**report, "null_models": {**nulls, "candidate_means": {"mrr": 0.0}}}
    assert promotion_digest(changed) != report["quality_digest"]
    assert promotion_digest(report) == report["quality_digest"]


def test_a_candidate_that_is_no_better_than_noise_is_refused(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    names = [shuffled_name(k) for k in range(3)] + [random_name(k) for k in range(3)]
    world.evaluator.alias = {n: "candidate" for n in names}  # every null ranker IS the candidate

    out = world.promote(candidate, eval_set)

    assert (out.candidate_decision, out.action, out.pointer_written) == ("refuse", "none", False)
    assert _failed(out) == set(Z_NAMES), out.reasons  # A, N1 to N5 and P all pass


def test_noise_models_do_not_pass_condition_z(world: GateWorld) -> None:
    out = _look(world, candidate="noise", incumbent="weak")
    assert out.candidate_decision == "refuse"
    z = [ok for cid, ok, _ in out.conditions if cid in Z_NAMES]
    assert len(z) == 4 and not all(z), out.conditions


# ------------------------------------------------------------------------------ boundaries
def test_equality_with_a_null_member_fails_the_strict_rank_test(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    world.evaluator.alias = {shuffled_name(1): "candidate"}  # one member ties the candidate

    out = world.promote(candidate, eval_set)

    assert out.candidate_decision == "refuse"
    assert _failed(out) == {"Z.shuffled.ndcg@10", "Z.shuffled.mrr"}, out.conditions
    nulls = _report(world, out.run_id)["null_models"]
    shuffled = [c for c in nulls["comparisons"] if c["family"] == "shuffled"]
    assert all(c["rank_pass"] is False and c["interval_pass"] is True for c in shuffled)
    assert all(c["null_max"] == c["candidate_mean"] for c in shuffled)  # equality, not greater


def test_an_interval_lower_bound_of_exactly_zero_fails(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    world.evaluator.alias = {
        shuffled_name(k): "candidate" for k in range(3)
    }  # gain is 0 everywhere

    out = world.promote(candidate, eval_set)

    nulls = _report(world, out.run_id)["null_models"]
    shuffled = [c for c in nulls["comparisons"] if c["family"] == "shuffled"]
    assert all(c["ci95"] == [0.0, 0.0] and c["interval_pass"] is False for c in shuffled)
    assert {"Z.shuffled.ndcg@10", "Z.shuffled.mrr"} <= _failed(out)


def test_the_interval_bound_of_the_config_is_applied(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    stricter = world.config.null_models.model_copy(update={"ci_lower_bound_gt": 5.0})
    world.config = world.config.model_copy(update={"null_models": stricter})

    out = world.promote(candidate, eval_set)

    assert out.candidate_decision == "refuse" and _failed(out) == set(Z_NAMES)


# ---------------------------------------------------------------------- not evaluable
def test_a_degenerate_shuffled_ensemble_makes_the_candidate_not_evaluable(
    world: GateWorld,
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    # 2 of 3 members return exactly the RRF list on every query: more than half
    world.evaluator.alias = {shuffled_name(0): "rrf", shuffled_name(1): "rrf"}

    out = world.promote(candidate, eval_set)

    assert out.candidate_decision == "not_evaluable" and out.action == "none"
    assert any(cid == "P.null_models" and not ok for cid, ok, _ in out.conditions)
    nulls = _report(world, out.run_id)["null_models"]
    assert nulls["status"] == "not_evaluable" and nulls["degenerate"] is True
    assert nulls["n_shuffled_identical_to_rrf"] == 2 and nulls["comparisons"] is None


def test_exactly_half_identical_to_rrf_is_not_degenerate(tmp_path: Path) -> None:
    world = GateWorld(tmp_path, n_null=4)
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    world.evaluator.alias = {shuffled_name(0): "rrf", shuffled_name(1): "rrf"}  # 2 of 4

    out = world.promote(candidate, eval_set)

    nulls = _report(world, out.run_id)["null_models"]
    assert nulls["degenerate"] is False and nulls["n_shuffled_identical_to_rrf"] == 2
    assert out.candidate_decision == "promote", out.reasons


# -------------------------------------------------------------- the ensemble is required
@pytest.mark.parametrize("members", [98, 100])
def test_a_member_count_other_than_99_is_rejected_before_the_look(
    tmp_path: Path, members: int
) -> None:
    world = GateWorld(tmp_path, n_null=DEFAULT_SPEC.n_shuffled)  # the committed 99 per family
    assert world.config.null_models.n_shuffled == 99
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong", n_null=members)

    out = world.promote(candidate, eval_set)

    assert out.kind == "rejected" and out.run_id is not None
    assert any(f"{members} shuffled members, expected 99" in r for r in out.reasons), out.reasons
    view = world.ledger()
    assert view.looks(eval_set, ANOMALY) == () and world.evaluator.calls == []
    assert isinstance(view.records[-1].body, RunRejectedBody)  # recorded; no look used


def test_an_altered_member_is_rejected_before_the_look(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    member = next((world.paths.candidates_null / ANOMALY.value / candidate).glob("s-001/*.txt"))
    member.write_text(member.read_text() + "\n", encoding="utf-8")

    out = world.promote(candidate, eval_set)

    assert out.kind == "rejected" and any("member 1" in r for r in out.reasons), out.reasons
    assert world.ledger().looks(eval_set, ANOMALY) == () and world.evaluator.calls == []


# ------------------------------------------------------------------- negative control
def test_the_negative_control_is_judged_by_the_rule_without_z(world: GateWorld) -> None:
    world.bootstrap("bad")
    eval_set = world.register(1)
    first = world.promote(world.candidate("weak"), eval_set)
    assert first.candidate_decision == "promote", first.reasons
    # a "control" of a strong model: it satisfies P, A and N1 to N4 and needs no ensemble
    control = world.candidate("strong", negative=True, seed=5)
    assert not (world.paths.candidates_null / ANOMALY.value / control).exists()

    out = world.promote(control, eval_set, negative=True)

    assert out.kind == "negative_control" and out.satisfies_promote_rule is True  # G4 would fail
    assert not any(cid.startswith("Z.") or cid == "P.null_models" for cid, _, _ in out.conditions)
    request = world.evaluator.calls[-1]
    assert request.random_seeds == {} and not any(n.startswith("null_") for n in request.models)
    report = read_report(
        world.paths.run_dir(str(out.run_id)),
        world.ledger().end_of_run(str(out.run_id)).report_sha256,  # type: ignore[union-attr]
    )
    assert "null_models" not in report and "null_models" not in report["settings"]


# ------------------------------------------------------ null rankers are never judged
def test_null_rankers_add_no_judge_pair_and_no_coverage(world: GateWorld) -> None:
    """The ghost null lists name segments that no grade table knows: a judge asked about one would
    fail the run. The gate removes the null lists before judging, coverage and ``lists.parquet``."""
    world.evaluator.ghost_nulls = True
    out = _look(world)
    assert out.candidate_decision == "promote", out.reasons
    assert world.judge.asked and sum(world.judge.asked) > 0
    report = _report(world, out.run_id)
    assert report["inputs"]["judged_pairs"] == sum(world.judge.asked)
    table = importlib.import_module("pyarrow.parquet").read_table(
        world.paths.run_dir(str(out.run_id)) / "lists.parquet"
    )
    rankers = set(table.column("ranker").to_pylist())
    assert rankers and not any(r.startswith("null_") for r in rankers), rankers
    coverage = report["quality"]["candidate"]["tier2"]
    assert "null_s_000" not in str(coverage) and "null_r_000" not in str(coverage)


# ----------------------------------------------------------------------------- replay
def test_a_replay_reproduces_the_digest_with_z_and_uses_the_stored_settings(
    world: GateWorld,
) -> None:
    out = _look(world)
    stricter = world.config.null_models.model_copy(update={"n_shuffled": 2, "n_random": 2})
    world.config = world.config.model_copy(update={"null_models": stricter})  # not the stored rule

    replay = replay_run(world.settings, str(out.run_id), dependencies=world.deps())

    assert replay.digest_match is True, replay.reasons
    assert any(cid in Z_NAMES for cid, _, _ in replay.conditions)


def test_a_replay_needs_the_null_ensemble_when_the_stored_settings_hold_null_models(
    world: GateWorld,
) -> None:
    out = _look(world)
    assert out.candidate_decision == "promote"
    version = _report(world, out.run_id)["inputs"]["candidate"]["version"]
    nulls = world.paths.candidates_null / ANOMALY.value / version
    (nulls / "nulls.json").write_text("{}", encoding="utf-8")

    replay = replay_run(world.settings, str(out.run_id), dependencies=world.deps())

    assert replay.digest_match is False
    assert any("null ensemble" in r for r in replay.reasons), replay.reasons


def test_a_report_without_null_models_replays_without_z(
    world: GateWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of the earlier rule (Z not applied, no ``null_models`` in its settings) keeps
    replaying with its stored digest: the new rule never changes an older run's digest."""
    from robosearch.ltr._promotion import run as run_module

    original = run_module._PromoteRun._settings_json  # pyright: ignore[reportPrivateUsage]

    def pre_z(self: Any, kind: str) -> dict[str, Any]:
        settings = original(self, "negative_control")  # no null_models
        return settings

    def no_problems(self: Any, candidate: Any) -> list[str]:
        return []

    monkeypatch.setattr(run_module._PromoteRun, "_training_problems", no_problems)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(run_module._PromoteRun, "_settings_json", pre_z)  # pyright: ignore[reportPrivateUsage]
    world.bootstrap("weak")
    eval_set = world.register(1)
    out = world.promote(world.candidate("strong", nulls=False), eval_set)
    assert out.candidate_decision == "promote", out.reasons
    assert not any(cid.startswith("Z.") for cid, _, _ in out.conditions)
    report = _report(world, out.run_id)
    assert "null_models" not in report and "null_models" not in report["settings"]
    monkeypatch.undo()  # the real code from here on

    replay = replay_run(world.settings, str(out.run_id), dependencies=world.deps())

    assert replay.digest_match is True, replay.reasons
    assert not any(cid.startswith("Z.") for cid, _, _ in replay.conditions)
    assert promotion_digest(report) == report["quality_digest"]  # the old formula, unchanged


# ------------------------------------------------------------------- compute_z directly
def _record(i: int, lists: dict[str, str], relevant: bool) -> Any:
    """A Tier 1 record whose lists are pool orders given as digit strings ("012345" = best)."""
    from robosearch.ltr._eval.scoring import QueryRecord, RankedList

    from .test_eval_support import plain_display

    pool = tuple(f"01JDK3M9Q2R7T5V8X1ZB4C{9000 + i:04d}:sliding_2s:{k:04d}" for k in range(6))
    return QueryRecord(
        tier=1,
        query_id=f"q{i:03d}",
        profile=ANOMALY.value,
        cluster=f"c{i // 2}",
        pool_ids=pool,
        n_before_filter=6,
        lists={
            n: RankedList(tuple(pool[int(k)] for k in order), tuple(float(-j) for j in range(6)))
            for n, order in lists.items()
        },
        display=plain_display,
        grade_of={pool[0]: 4, pool[1]: 2} if relevant else {pool[1]: 1},
    )


def test_compute_z_averages_over_the_queries_where_the_metric_is_defined() -> None:
    """MRR is undefined on a query without a relevant item: the means and the comparison use the
    defined queries only (never ``None`` because some query is undefined)."""
    from robosearch.ltr._eval.config import load_eval_config
    from robosearch.ltr._nulls import NullSpec
    from robosearch.ltr._promotion.config import load_promotion_config
    from robosearch.ltr._promotion.nullz import compute_z

    best, worst = "012345", "543210"
    names = {"rrf": worst, "candidate": best}
    names |= {shuffled_name(k): o for k, o in enumerate(("543201", "543120", "534210"))}
    names |= {random_name(k): worst for k in range(3)}
    records = [_record(i, names, relevant=i % 3 != 0) for i in range(24)]
    config = load_promotion_config().null_models

    z = compute_z(
        records,
        profile=ANOMALY,
        spec=NullSpec(n_shuffled=3, n_random=3),
        config=config,
        cfg=load_eval_config(),
    )

    assert z.candidate_means["mrr"] == 1.0 and z.candidate_means["ndcg@10"] is not None
    assert z.result is not None
    mrr = next(c for c in z.result.comparisons if c.name == "Z.shuffled.mrr")
    assert mrr.n_queries == 16 and mrr.candidate_mean == z.candidate_means["mrr"]
    assert all(v is not None for v in z.null_means["random"]["mrr"])
    assert z.status == "pass" and z.n_queries == 24
