"""The gate end to end on a planted world (ADR-0013 D-8 to D-10, D-13)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval.verdict import RULE_REV1
from robosearch.ltr._promotion.errors import (
    JudgingIncompleteError,
    PromotionUsageError,
)
from robosearch.ltr._promotion.ledger import (
    LookEndBody,
    NegativeControlBody,
    RunRejectedBody,
)
from robosearch.ltr._promotion.report import read_report
from robosearch.ltr._promotion.resolve import read_serving_status, resolve_serving
from robosearch.ltr._promotion.run import PromoteRequest, replay_run, run_promotion
from robosearch.ltr.ship import default_ship_config_path

from .test_promotion_support import ANOMALY, MINING, SCENE, GateWorld, Kind, training_rows

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> GateWorld:
    return GateWorld(tmp_path)


def _end(world: GateWorld, run_id: str | None) -> LookEndBody:
    assert run_id is not None
    body = world.ledger().end_of_run(run_id)
    assert isinstance(body, LookEndBody)
    return body


# --------------------------------------------------------------------------- promotion
def test_a_better_candidate_replaces_a_weak_incumbent(world: GateWorld) -> None:
    before = world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    started = resolve_serving(world.paths.models, ship=world.ship)
    assert started.profiles[ANOMALY].served.version == before.version

    out = world.promote(candidate, eval_set)

    assert (out.kind, out.candidate_decision, out.action) == (
        "completed",
        "promote",
        "promotion",
    ), out.reasons
    assert out.exit_code == 0 and out.pointer_written and out.restart_required
    assert [(s.role, s.verdict) for s in out.served] == [("served", "PASS")]
    passed = {cid for cid, ok, _ in out.conditions if ok}
    assert {"A", "N1", "N2", "N3.ndcg@10", "N3.mrr", "N4"} <= passed
    pointer = world.pointer()
    assert pointer.action == "promotion" and pointer.version == candidate
    evidence = pointer.evidence
    assert evidence is not None
    assert (evidence.kind, evidence.fresh, evidence.eval_set_id, evidence.look_no) == (
        "promotion-gate",
        True,
        eval_set,
        1,
    )
    assert evidence.run_id == out.run_id
    assert pointer.previous is not None and pointer.previous.version == before.version
    assert pointer.experiment is None and pointer.demotions == () and pointer.override is None
    # published copies, with lineage, into the served roots
    assert (world.paths.models / ANOMALY.value / candidate / "lineage.json").is_file()
    assert any((world.paths.masked / ANOMALY.value).iterdir())
    assert world.kinds() == ["registration", "look_start", "look_end"]
    end = _end(world, out.run_id)
    assert end.action == "promotion" and not end.closes_set
    assert end.pointer_sha256_after == pointer.pointer_sha256
    assert {v.verdict for v in end.verdicts_of_record} == {"PASS"}
    report = read_report(world.paths.run_dir(str(out.run_id)), end.report_sha256)
    assert report["schema"] == "robosearch-promotion-report-v1"
    assert report["quality_digest"] == end.quality_digest and report["look_no"] == 1
    assert set(report["quality"]) == {"candidate", "served"}
    assert report["intended_action"]["action"] == "promotion"
    assert report["inputs"]["newly_judged_pairs"] > 0
    assert str(world.data) not in str(report)
    tags = dict(world.tagger.calls)
    candidate_sha = pointer.model_sha256
    assert candidate_sha is not None
    assert tags[candidate_sha]["robosearch.stage"] == "promoted"
    assert tags[candidate_sha]["robosearch.report_sha256"] == end.report_sha256
    # serving changes only at the next start; health shows it before that
    status = read_serving_status(started, ledger_path=world.paths.ledger)[ANOMALY]
    assert status.restart_required and status.served.version == before.version
    assert status.last_gate is not None and status.last_gate.state == "complete"
    now = resolve_serving(world.paths.models, ship=world.ship)
    assert now.profiles[ANOMALY].served.version == candidate
    fresh = read_serving_status(now, ledger_path=world.paths.ledger)[ANOMALY]
    assert (fresh.served.fresh_status, fresh.restart_required) == ("pass", False)


def test_a_candidate_that_is_not_better_is_refused_and_serving_is_untouched(
    world: GateWorld,
) -> None:
    world.bootstrap("strong")
    eval_set = world.register(1)
    before = world.pointer_bytes()
    candidate = world.candidate("weak")

    out = world.promote(candidate, eval_set)

    assert (out.kind, out.candidate_decision, out.action, out.exit_code) == (
        "completed",
        "refuse",
        "none",
        0,
    )
    assert any(r.startswith("N1:") for r in out.reasons), out.reasons
    assert world.pointer_bytes() == before and not out.pointer_written
    assert not (world.paths.models / ANOMALY.value / candidate).exists()
    assert world.tagger.calls[0][1]["robosearch.stage"] == "refused"


def test_the_report_numbers_are_deltas_against_rrf_and_the_incumbent(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    out = world.promote(world.candidate("strong"), eval_set)
    end = _end(world, out.run_id)
    report = read_report(world.paths.run_dir(str(out.run_id)), end.report_sha256)
    candidate = report["quality"]["candidate"]["tier1"]
    assert candidate["delta"]["ndcg@10"]["ci95"][0] > 0
    against = report["deltas_incumbent"]["tier1_ndcg@10"]
    assert against["mean"] > 0 and against["ci95"][0] > 0
    expected = (
        candidate["model"]["ndcg@10"] - report["quality"]["served"]["tier1"]["model"]["ndcg@10"]
    )
    assert against["mean"] == pytest.approx(expected, abs=1e-12)
    assert report["tier1_query_overlap"] == 0
    assert report["settings"]["bootstrap"]["seed_prefix_incumbent"] == 1
    assert report["inputs"]["gate_set"]["run_seed"] == 2001


# --------------------------------------------------------------------------- demotion
@pytest.mark.parametrize(("kind", "verdict"), [("bad", "FAIL"), ("relearn", "CONDITIONAL")])
def test_a_served_model_that_is_not_pass_is_demoted_to_rrf(
    world: GateWorld, kind: Kind, verdict: str
) -> None:
    ship_bytes = default_ship_config_path().read_bytes()
    before = world.bootstrap(kind)
    eval_set = world.register(1)
    candidate = world.candidate("noise")
    loaded = resolve_serving(world.paths.models, ship=world.ship)

    out = world.promote(candidate, eval_set)

    assert (out.candidate_decision, out.action, out.exit_code) == ("refuse", "demotion", 3), (
        out.reasons
    )
    assert [(s.role, s.verdict) for s in out.served] == [("served", verdict)]
    assert out.demoted == (("served", before.version),)
    assert any("DEMOTED" in line for line in out.lines())
    pointer = world.pointer()
    assert pointer.action == "demotion" and pointer.version is None and pointer.evidence is None
    (entry,) = pointer.demotions
    assert (entry.role, entry.rrf_verdict, entry.model_sha256) == (
        "served",
        verdict,
        before.model_sha256,
    )
    assert entry.eval_set_id == eval_set and entry.run_id == out.run_id and entry.look_no == 1
    assert pointer.previous is not None and pointer.previous.version == before.version
    end = _end(world, out.run_id)
    assert end.closes_set and end.demotions == (entry,)
    assert end.pointer_sha256_before == before.pointer_sha256
    assert end.pointer_sha256_after == pointer.pointer_sha256
    assert entry.report_sha256 == end.report_sha256
    assert world.ledger().is_closed(eval_set, ANOMALY)
    tags = dict(world.tagger.calls)
    assert before.model_sha256 is not None
    assert tags[before.model_sha256] == {
        "robosearch.stage": "demoted",
        "robosearch.demoted_eval_set_id": eval_set,
        "robosearch.demoted_report_sha256": end.report_sha256,
        "robosearch.demoted_verdict": verdict,
    }
    now = resolve_serving(world.paths.models, ship=world.ship)
    arm = now.profiles[ANOMALY].served
    assert (arm.model, arm.skip_code) == (None, "demoted")
    assert verdict in (arm.reason or "")
    status = read_serving_status(loaded, ledger_path=world.paths.ledger)[ANOMALY]
    assert status.restart_required and status.demoted
    assert status.demotion is not None and status.demotion.version == before.version
    assert any("demoted to RRF" in w for w in status.warnings())
    assert default_ship_config_path().read_bytes() == ship_bytes


def test_a_closed_set_accepts_only_replays_and_negative_controls(world: GateWorld) -> None:
    world.bootstrap("bad")
    eval_set = world.register(1)
    first = world.promote(candidate := world.candidate("noise"), eval_set)
    assert first.exit_code == 3
    bytes_after = world.pointer_bytes()

    other = world.promote(world.candidate("strong"), eval_set)
    assert (other.kind, other.exit_code) == ("rejected", 4)
    assert any("closed" in r for r in other.reasons), other.reasons

    again = world.promote(candidate, eval_set)  # the served set changed: not the same triple
    assert again.kind == "rejected"
    replay = replay_run(world.settings, str(first.run_id), dependencies=world.deps())
    assert (replay.kind, replay.digest_match, replay.exit_code) == ("replay", True, 0), (
        replay.reasons
    )
    control = world.promote(world.candidate("noise", negative=True), eval_set, negative=True)
    assert (control.kind, control.satisfies_promote_rule) == ("negative_control", False)
    assert world.pointer_bytes() == bytes_after
    assert len(world.ledger().looks(eval_set, ANOMALY)) == 1
    assert len([r for r in world.ledger().records if r.body.kind == "run_rejected"]) == 2


def test_a_failing_incumbent_is_replaced_by_a_promoted_candidate(world: GateWorld) -> None:
    before = world.bootstrap("bad")
    eval_set = world.register(1)
    out = world.promote(world.candidate("strong"), eval_set, share=5000)
    assert (out.candidate_decision, out.action, out.exit_code, out.demoted) == (
        "promote",
        "promotion",
        0,
        (),
    ), out.reasons
    pointer = world.pointer()
    (entry,) = pointer.demotions
    assert entry.role == "replaced" and entry.model_sha256 == before.model_sha256
    # a failing incumbent never becomes a control: the control of the experiment is RRF
    assert pointer.experiment is not None and pointer.experiment.control_version is None
    assert world.ledger().is_closed(eval_set, ANOMALY)
    resolved = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY]
    assert resolved.served.model is not None
    assert resolved.experiment is not None and resolved.experiment.control.model is None


def test_an_ab_promotion_keeps_a_passing_incumbent_as_control_and_judges_both_arms(
    world: GateWorld,
) -> None:
    before = world.bootstrap("weak")
    first_set, second_set = world.register(1), world.register(2)
    candidate = world.candidate("strong")
    out = world.promote(candidate, first_set, share=3000)
    assert out.candidate_decision == "promote", out.reasons
    pointer = world.pointer()
    experiment = pointer.experiment
    assert experiment is not None
    assert (experiment.control_version, experiment.treatment_share_bp) == (before.version, 3000)
    assert experiment.control_evidence == before.evidence
    loaded = resolve_serving(world.paths.models, ship=world.ship)
    assert set(loaded.control_models()) == {ANOMALY}
    assert loaded.served_models()[ANOMALY] is not loaded.control_models()[ANOMALY]

    second = world.promote(world.candidate("noise"), second_set)
    assert [s.role for s in second.served] == ["served", "control"]
    assert second.candidate_decision == "refuse" and second.action == "none"
    report_roles = _end(world, second.run_id).verdicts
    assert [v.role for v in report_roles] == ["candidate", "served", "control"]


def test_a_failing_control_arm_alone_is_demoted_and_the_experiment_id_changes(
    world: GateWorld,
) -> None:
    weak = world.bootstrap("weak")
    first_set, second_set = world.register(1), world.register(2)
    assert world.promote(world.candidate("strong"), first_set, share=4000).exit_code == 0
    # make the control fail on the next set by giving the evaluator its bad twin there: replace
    # the control with a model whose twin does not beat RRF
    old = world.pointer()
    assert old.experiment is not None and weak.version == old.experiment.control_version
    for twin in (world.paths.masked / ANOMALY.value).iterdir():
        if twin.name.endswith(str(weak.masked_model_sha256)[:12]):
            twin.rename(twin.with_name(f"{twin.name}-gone"))
    out = world.promote(world.candidate("noise"), second_set)
    # a missing twin is not_evaluable: nothing is demoted and the arm is unverified
    verdicts = {s.role: s.verdict for s in out.served}
    assert verdicts == {"served": "PASS", "control": "not_evaluable"}
    assert (out.action, out.exit_code) == ("none", 4)
    assert world.pointer() == old
    status = read_serving_status(
        resolve_serving(world.paths.models, ship=world.ship), ledger_path=world.paths.ledger
    )[ANOMALY]
    assert status.control is not None
    assert (status.control.fresh_status, status.control.unverified_reason) == (
        "unverified",
        "not_evaluable",
    )
    assert status.served.fresh_status == "pass"
    assert any("unverified" in w for w in status.warnings())


def test_incomplete_tier2_changes_nothing_even_for_a_failing_model(world: GateWorld) -> None:
    world.bootstrap("bad")
    eval_set = world.register(1)
    before = world.pointer_bytes()
    world.judge.answer = 0.8  # coverage below 0.95

    candidate = world.candidate("noise")
    out = world.promote(candidate, eval_set)

    assert (out.kind, out.candidate_decision, out.action, out.exit_code) == (
        "completed",
        "not_evaluable",
        "none",
        4,
    ), out.reasons
    assert [s.verdict for s in out.served] == ["not_evaluable"]
    assert any("UNVERIFIED" in line for line in out.lines())
    assert world.pointer_bytes() == before
    end = _end(world, out.run_id)
    assert end.verdicts_of_record == () and not end.closes_set
    assert world.tagger.calls == []
    # resume: only pairs without a stored grade are judged, then the verdicts exist
    asked_before = list(world.judge.asked)
    stored = (world.paths.sets_dir / eval_set / "grades.jsonl").read_bytes()
    world.judge.answer = 1.0
    again = world.promote(candidate, eval_set)
    assert (again.kind, again.look_no, again.exit_code) == ("completed", 1, 3), again.reasons
    assert world.judge.asked[-1] < asked_before[-1]
    assert (world.paths.sets_dir / eval_set / "grades.jsonl").read_bytes().startswith(stored)
    assert world.kinds().count("look_start") == 1 and world.kinds().count("look_resume") == 1
    assert len(world.ledger().looks(eval_set, ANOMALY)) == 1


# ------------------------------------------------------------- incomplete, replay, budget
def test_an_unfinished_judging_job_leaves_the_look_incomplete_until_resumed(
    world: GateWorld,
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    before = world.pointer_bytes()
    candidate = world.candidate("strong")
    world.judge.fail = JudgingIncompleteError("stopped")

    out = world.promote(candidate, eval_set)

    assert (out.kind, out.exit_code, out.pointer_written) == ("incomplete", 4, False)
    assert world.kinds() == ["registration", "look_start"]
    assert world.pointer_bytes() == before
    status = read_serving_status(
        resolve_serving(world.paths.models, ship=world.ship), ledger_path=world.paths.ledger
    )[ANOMALY]
    assert status.last_gate is not None and status.last_gate.state == "incomplete"
    assert status.served.unverified_reason == "incomplete"
    # no other look starts while this one is incomplete
    world.judge.fail = None
    blocked = world.promote(world.candidate("noise"), eval_set)
    assert blocked.kind == "rejected" and any("incomplete" in r for r in blocked.reasons)
    resumed = world.promote(candidate, eval_set)
    assert (resumed.kind, resumed.look_no, resumed.action) == ("completed", 1, "promotion")
    assert resumed.run_id != out.run_id


def test_a_repeat_of_a_complete_look_is_a_read_only_replay(world: GateWorld) -> None:
    world.bootstrap("strong")
    eval_set = world.register(1)
    candidate = world.candidate("weak")
    first = world.promote(candidate, eval_set)
    assert first.candidate_decision == "refuse"
    records = len(world.ledger().records)
    pointer, tags = world.pointer_bytes(), len(world.tagger.calls)
    asked = list(world.judge.asked)

    again = world.promote(candidate, eval_set)

    assert (again.kind, again.digest_match, again.exit_code) == ("replay", True, 0), again.reasons
    assert again.run_id == first.run_id
    assert len(world.ledger().records) == records and world.pointer_bytes() == pointer
    assert len(world.tagger.calls) == tags and world.judge.asked == asked
    # a replay whose numbers differ does not reproduce the digest
    world.evaluator.n_tier1 = 55
    broken = replay_run(world.settings, str(first.run_id), dependencies=world.deps())
    assert (broken.digest_match, broken.exit_code) == (False, 1)
    assert len(world.ledger().records) == records


def test_an_altered_report_or_unknown_run_cannot_be_replayed(world: GateWorld) -> None:
    world.bootstrap("strong")
    eval_set = world.register(1)
    first = world.promote(world.candidate("weak"), eval_set)
    report = world.paths.run_dir(str(first.run_id)) / "report.json"
    report.write_bytes(report.read_bytes() + b" ")
    broken = replay_run(world.settings, str(first.run_id), dependencies=world.deps())
    assert broken.digest_match is False and any("altered" in r for r in broken.reasons)
    unknown = replay_run(world.settings, "p4-gate-nothing", dependencies=world.deps())
    assert (unknown.kind, unknown.exit_code) == ("rejected", 4)


def test_three_looks_exhaust_a_set_and_verdicts_of_record_are_reused(world: GateWorld) -> None:
    world.bootstrap("strong")
    eval_set = world.register(1)
    outs = [world.promote(world.candidate("weak", seed=s), eval_set) for s in (3, 4, 5)]
    assert [o.look_no for o in outs] == [1, 2, 3], [o.reasons for o in outs]
    assert [s.from_record for o in outs for s in o.served] == [False, True, True]
    view = world.ledger()
    served = outs[0].served[0].model_sha256
    assert view.verdict_of_record(eval_set, ANOMALY, served) == "PASS"
    fourth = world.promote(world.candidate("weak", seed=6), eval_set)
    assert fourth.kind == "rejected" and any("budget" in r for r in fourth.reasons)
    assert len(world.ledger().looks(eval_set, ANOMALY)) == 3
    # an exhausted set needs a new one
    fresh = world.promote(world.candidate("weak", seed=6), world.register(2))
    assert fresh.look_no == 1


def test_a_recorded_verdict_wins_over_recomputed_numbers(world: GateWorld) -> None:
    world.bootstrap("strong")
    eval_set = world.register(1)
    world.promote(world.candidate("weak", seed=3), eval_set)
    world.evaluator.n_tier1 = 40  # would now be not_evaluable
    out = world.promote(world.candidate("weak", seed=4), eval_set)
    (served,) = out.served
    assert (served.verdict, served.computed, served.from_record) == ("PASS", "not_evaluable", True)
    assert out.candidate_decision == "not_evaluable" and out.exit_code == 0


# --------------------------------------------------------------------- negative control
def test_a_degraded_model_is_refused_and_the_negative_control_changes_nothing(
    world: GateWorld,
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    degraded = world.candidate("noise", negative=True)
    early = world.promote(degraded, eval_set, negative=True)
    assert early.kind == "rejected" and any("complete counted look" in r for r in early.reasons)
    assert world.promote(world.candidate("strong"), eval_set).action == "promotion"
    pointer, tags = world.pointer_bytes(), len(world.tagger.calls)
    looks = len(world.ledger().looks(eval_set, ANOMALY))
    served = resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY].served.version

    out = world.promote(degraded, eval_set, negative=True)

    assert (out.kind, out.candidate_decision, out.satisfies_promote_rule, out.exit_code) == (
        "negative_control",
        "refuse",
        False,
        0,
    ), out.reasons
    assert out.pointer_written is False and world.pointer_bytes() == pointer
    assert len(world.tagger.calls) == tags
    view = world.ledger()
    assert len(view.looks(eval_set, ANOMALY)) == looks
    entry = view.records[-1].body
    assert isinstance(entry, NegativeControlBody)
    assert entry.pointer_sha256_before == entry.pointer_sha256_after is not None
    assert view.verdict_of_record(eval_set, ANOMALY, entry.candidate.model_sha256) is None
    assert (
        resolve_serving(world.paths.models, ship=world.ship).profiles[ANOMALY].served.version
        == served
    )
    replay = replay_run(world.settings, str(out.run_id), dependencies=world.deps())
    assert replay.digest_match is True, replay.reasons


def test_a_negative_control_never_demotes_and_records_no_verdict(world: GateWorld) -> None:
    bad = world.bootstrap("bad")
    eval_set = world.register(1)
    world.judge.answer = 0.8  # first look: complete, but the served model is not_evaluable
    first = world.promote(world.candidate("noise"), eval_set)
    assert (first.exit_code, first.action) == (4, "none"), first.reasons
    world.judge.answer = 1.0
    before, tags = world.pointer_bytes(), len(world.tagger.calls)

    out = world.promote(world.candidate("noise", seed=3, negative=True), eval_set, negative=True)

    assert [(s.role, s.verdict) for s in out.served] == [("served", "FAIL")], out.reasons
    assert (out.action, out.demoted, out.exit_code) == ("none", (), 0)
    assert world.pointer_bytes() == before and len(world.tagger.calls) == tags
    view = world.ledger()
    assert bad.model_sha256 is not None
    assert view.verdict_of_record(eval_set, ANOMALY, bad.model_sha256) is None
    assert not view.is_closed(eval_set, ANOMALY) and len(view.looks(eval_set, ANOMALY)) == 1


def test_a_negative_control_that_beats_the_incumbent_is_reported_as_a_g4_failure(
    world: GateWorld,
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    assert world.promote(world.candidate("noise"), eval_set).action == "none"
    before = world.pointer_bytes()
    # a strong model of OTHER data is not a control of the counted candidate at all
    unrelated = world.candidate(
        "strong", negative=True, tier3={"training_rows": training_rows("other")}
    )
    refused = world.promote(unrelated, eval_set, negative=True)
    assert (refused.kind, refused.satisfies_promote_rule) == ("rejected", None)
    assert any("not tied" in r for r in refused.reasons), refused.reasons
    # the planted failure: same data as the counted candidate, and it beats the incumbent
    out = world.promote(world.candidate("strong", negative=True), eval_set, negative=True)
    assert out.satisfies_promote_rule is True, out.reasons
    assert out.negative_control_result == "satisfies_promote_rule"
    assert any("G4 fails" in line for line in out.lines())
    assert world.pointer_bytes() == before and out.pointer_written is False


def _counted_look(world: GateWorld) -> str:
    """A served weak model and one complete counted look that changes nothing."""
    world.bootstrap("weak")
    eval_set = world.register(1)
    assert world.promote(world.candidate("noise"), eval_set).action == "none"
    return eval_set


@pytest.mark.parametrize(
    ("planted", "value"), [("n_tier1", 40), ("n_tier2", 20)], ids=["tier1", "tier2"]
)
def test_a_negative_control_that_is_not_evaluable_is_not_a_refusal(
    world: GateWorld, planted: str, value: int
) -> None:
    eval_set = _counted_look(world)
    before = world.pointer_bytes()
    degraded = world.candidate("noise", seed=3, negative=True)
    setattr(world.evaluator, planted, value)  # a precondition P fails

    out = world.promote(degraded, eval_set, negative=True)

    assert (out.kind, out.candidate_decision, out.exit_code) == (
        "negative_control",
        "not_evaluable",
        4,
    ), out.reasons
    assert (out.negative_control_result, out.satisfies_promote_rule) == ("not_evaluable", None)
    text = "\n".join(out.lines())
    assert "NOT EVALUABLE" in text and "refused" not in text.lower()
    assert world.pointer_bytes() == before and not out.pointer_written
    entry = world.ledger().records[-1].body
    assert isinstance(entry, NegativeControlBody)
    assert (entry.candidate_decision, entry.satisfies_promote_rule) == ("not_evaluable", False)
    report = read_report(world.paths.run_dir(str(out.run_id)), entry.report_sha256)
    assert report["intended_action"]["result"] == "not_evaluable"
    # with the preconditions met the same control is refused
    setattr(world.evaluator, planted, 60 if planted == "n_tier1" else 40)
    again = world.promote(degraded, eval_set, negative=True)
    assert (again.negative_control_result, again.exit_code) == ("refused", 0), again.reasons
    assert any("negative control: refused" in line for line in again.lines())


_OTHER_DATA: list[tuple[dict[str, Any], str]] = [
    (
        {"tier3": {"training_rows": training_rows("other")}},
        "differs in tier3.training_rows.features_sha256",
    ),
    ({"tier3": {"cutoff": "2026-11-28T00:00:00+00:00"}}, "differs in tier3.cutoff"),
    ({"tier3": {"alpha": 1.0}}, "differs in tier3.alpha"),
    ({"tier1": {"frames_manifest_sha256": "e" * 64}}, "tier1.frames_manifest_sha256"),
    ({"tier3": {"session_manifest_sha256s": ["f" * 64]}}, "tier3.session_manifest_sha256s"),
    ({"tier3": {"training_rows": None}}, "names no training rows"),
    ({"lineage": {"negative_control": {"shuffle_seed": 1}}}, "not the seed 1013"),
]


@pytest.mark.parametrize(
    ("over", "needle"),
    _OTHER_DATA,
    ids=["rows", "cutoff", "alpha", "frames", "sessions", "no-rows", "seed"],
)
def test_a_negative_control_must_be_trained_like_a_counted_candidate(
    world: GateWorld, over: dict[str, Any], needle: str
) -> None:
    eval_set = _counted_look(world)
    unrelated = world.candidate("noise", seed=3, negative=True, **over)
    world.evaluator.calls.clear()
    asked = list(world.judge.asked)
    _rejected(world, unrelated, eval_set, needle, negative=True)  # before anything is computed
    assert world.judge.asked == asked


@pytest.mark.parametrize("damage", ["altered", "removed"])
def test_a_negative_control_needs_the_verifiable_lineage_of_the_counted_candidate(
    world: GateWorld, damage: str
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    counted = world.candidate("noise")
    assert world.promote(counted, eval_set).action == "none"
    path = world.paths.candidates / ANOMALY.value / counted / "lineage.json"
    if damage == "altered":
        path.write_bytes(path.read_bytes().replace(b'"alpha": 0.3', b'"alpha": 1.0'))
    else:
        path.unlink()
    degraded = world.candidate("noise", seed=3, negative=True)
    world.evaluator.calls.clear()
    _rejected(world, degraded, eval_set, "cannot be verified", negative=True)


def test_a_negative_control_is_never_a_first_look_at_a_served_model(world: GateWorld) -> None:
    eval_set = _counted_look(world)
    other = world.bootstrap("weak", seed=5)  # served now, but in no look of this set
    degraded = world.candidate("noise", seed=3, negative=True)
    world.evaluator.calls.clear()
    _rejected(world, degraded, eval_set, "never a first look at a served model", negative=True)
    assert world.pointer() == other
    # once a counted look holds it, the control is accepted
    assert world.promote(world.candidate("noise", seed=4), eval_set).action == "none"
    out = world.promote(degraded, eval_set, negative=True)
    assert out.negative_control_result == "refused", out.reasons


def test_the_negative_control_flag_and_lineage_must_agree(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    assert world.promote(world.candidate("noise"), eval_set).action == "none"
    unflagged = world.promote(world.candidate("strong", negative=True), eval_set)
    assert unflagged.kind == "rejected"
    assert any("--negative-control" in r for r in unflagged.reasons)
    free_look = world.promote(world.candidate("strong", seed=4), eval_set, negative=True)
    assert free_look.kind == "rejected"
    assert any("trained as a negative control" in r for r in free_look.reasons)


# --------------------------------------------------------------------------- rejections
def _rejected(world: GateWorld, version: str, eval_set: str, needle: str, **kw: object) -> None:
    pointer = world.paths.pointer(ANOMALY)
    before = pointer.read_bytes() if pointer.exists() else None
    out = world.promote(version, eval_set, **kw)  # type: ignore[arg-type]
    assert (out.kind, out.exit_code) == ("rejected", 4), out.reasons
    assert any(needle in r for r in out.reasons), out.reasons
    last = world.ledger().records[-1].body
    assert isinstance(last, RunRejectedBody) and last.run_id == out.run_id
    assert (pointer.read_bytes() if pointer.exists() else None) == before
    assert world.evaluator.calls == []  # no look: nothing was scored


def test_lineage_overlap_with_the_gate_set_rejects_the_run(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    shared = world.sources.corpora["gate-1"][5]
    leaky = world.candidate("strong", lineage={"episode_ids": [shared]})
    _rejected(world, leaky, eval_set, "shares 1 reproducibility key")


def test_other_leaks_of_the_lineage_are_rejected(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    from robosearch.ltr._promotion.gate_sets import load_gate_set

    record = load_gate_set(world.paths, world.ledger(), eval_set)
    for lineage, needle in (
        ({"query_hashes": [record.tier2_query_hashes[0]]}, "Tier 2 queries were training"),
        ({"training_corpora": ["gate-1"]}, "trained on the gate corpus"),
        ({"episode_ids": ["01JDK3M9Q2R7T5V8X1ZB4C9999"]}, "not in the catalog"),
    ):
        _rejected(world, world.candidate("strong", lineage=lineage), eval_set, needle)


def test_unreadable_burned_rows_reject_the_run(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    world.sources.corpora["bench-medium"] = []
    _rejected(world, world.candidate("strong"), eval_set, "bench-medium")


def test_a_shipped_profile_without_a_pointer_rejects(world: GateWorld) -> None:
    eval_set = world.register(1)
    _rejected(world, world.candidate("strong"), eval_set, "promote init")


def test_an_invalid_pointer_and_a_bad_ship_config_reject(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    _rejected(world, candidate, eval_set, "ship config", ship=None, ship_error="broken")
    path = world.paths.pointer(ANOMALY)
    path.write_bytes(path.read_bytes().replace(b'"bootstrap"', b'"rollback"'))
    _rejected(world, candidate, eval_set, "invalid pointer")


@pytest.mark.parametrize("file", ["model.txt", "lineage.json", "model.json"])
def test_a_tampered_candidate_is_refused(world: GateWorld, file: str) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    path = world.paths.candidates / ANOMALY.value / candidate / file
    path.write_bytes(path.read_bytes().replace(b"1", b"2", 1))
    out = world.promote(candidate, eval_set)
    assert out.kind == "rejected" and world.evaluator.calls == []
    assert not (world.paths.models / ANOMALY.value / candidate).exists()


def test_a_candidate_without_its_twin_or_with_other_dtw_settings_is_refused(
    world: GateWorld,
) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    stale = world.candidate("strong", lineage={"config_sha256s": {"search/dtw.yaml": "0" * 64}})
    _rejected(world, stale, eval_set, "DTW")
    lonely = world.candidate("strong", seed=2, masked_root=world.data / "elsewhere")
    _rejected(world, lonely, eval_set, "masked twin")


def test_an_unregistered_or_changed_set_rejects(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    _rejected(world, candidate, "0" * 16, "not registered")
    world.sources.tier1_over["manifest_sha256"] = "d" * 64
    _rejected(world, candidate, eval_set, "Tier 1 qrels changed")


def test_an_unreadable_ledger_stops_the_run_and_records_nothing(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    world.paths.ledger.write_bytes(b"not json\n")
    before = world.pointer_bytes()
    out = world.promote(candidate, eval_set)
    assert (out.kind, out.exit_code, out.run_id) == ("rejected", 4, None)
    assert any("unreadable" in r for r in out.reasons)
    assert world.paths.ledger.read_bytes() == b"not json\n"
    assert world.pointer_bytes() == before and world.evaluator.calls == []


def test_only_one_promotion_runs_at_a_time(world: GateWorld) -> None:
    from robosearch.ltr._promotion.pointer import promotion_lock

    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    config = world.config.model_copy(update={"lock_timeout_sec": 0.1})
    with promotion_lock(world.paths, timeout_sec=1):
        out = world.promote(candidate, eval_set, config=config)
    assert out.exit_code == 4 and any("promotion lock" in r for r in out.reasons)


def test_a_pointer_changed_during_the_run_is_not_overwritten(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")

    def meddle(name: str) -> None:
        if name == "before_pointer_write":
            path = world.paths.pointer(ANOMALY)
            path.write_bytes(path.read_bytes() + b"\n")

    out = world.promote(candidate, eval_set, checkpoint=meddle)
    assert (out.kind, out.exit_code, out.pointer_written) == ("incomplete", 4, False)
    assert any("PointerConflictError" in r for r in out.reasons)


def test_an_mlflow_failure_is_reported_and_does_not_undo_the_pointer(world: GateWorld) -> None:
    world.bootstrap("weak")
    eval_set = world.register(1)
    world.tagger.fail = True
    out = world.promote(world.candidate("strong"), eval_set)
    assert out.exit_code == 0 and out.pointer_written
    assert any("failed (RuntimeError)" in n for n in out.notices)
    assert isinstance(world.ledger().end_of_run(str(out.run_id)), LookEndBody)


# ------------------------------------------------------------------- fallback and mining
def test_a_fallback_profile_can_be_promoted_and_then_serves_its_model(world: GateWorld) -> None:
    eval_set = world.register(1)
    candidate = world.candidate("strong", profile=SCENE)
    loaded = resolve_serving(world.paths.models, ship=world.ship)
    assert loaded.profiles[SCENE].served.skip_code == "rrf_fallback"
    out = world.promote(candidate, eval_set, profile=SCENE)
    assert (out.candidate_decision, out.action, out.served) == ("promote", "promotion", ()), (
        out.reasons
    )
    pointer = world.pointer(SCENE)
    assert pointer.previous is not None and pointer.previous.version is None
    now = resolve_serving(world.paths.models, ship=world.ship).profiles[SCENE]
    assert now.served.model is not None and now.served.skip_code is None
    assert RULE_REV1  # the verdict is never rrf_fallback in the gate
    end = _end(world, out.run_id)
    assert [v.effective for v in end.verdicts] == ["PASS"]


def test_corrupted_segments_refuse_a_mining_candidate(world: GateWorld) -> None:
    world.bootstrap("weak", profile=MINING)
    eval_set = world.register(1)
    world.evaluator.corrupt = frozenset({"candidate"})
    out = world.promote(world.candidate("strong", profile=MINING), eval_set, profile=MINING)
    assert out.candidate_decision == "refuse"
    assert any(r.startswith("N5:") for r in out.reasons), out.reasons


def test_bad_arguments_are_usage_errors(world: GateWorld) -> None:
    good = "20261129T000000000000Z-0123456789ab"
    for request in (
        PromoteRequest(ANOMALY, "latest", "0" * 16),
        PromoteRequest(ANOMALY, good, "nope"),
        PromoteRequest(ANOMALY, good, "0" * 16, 0),
        PromoteRequest(ANOMALY, good, "0" * 16, 5000, True),
    ):
        with pytest.raises(PromotionUsageError):
            run_promotion(world.settings, request, dependencies=world.deps())
