"""ADR-0012 on the harness side: rev1 reports, served targets and ``verdict.<rule>.json``.

Planted corpus (no stack, no lake). The assembled four-profile report is the rev1 report of a
perfect model; the stored-report tests re-derive the verdicts of reports built here and never
modify them.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval.fsio import canonical_json
from robosearch.ltr._eval.report import (
    ReportSchemaError,
    quality_digest,
    render_markdown,
    validate_report,
)
from robosearch.ltr._eval.served import rebase_targets, served_targets_for_report
from robosearch.ltr._eval.verdict import RULE_ADR_0009, RULE_REV1
from robosearch.ltr._eval.verdict_file import (
    EVALUATED_AFTER_TEST_LOOKS,
    VERDICT_SCHEMA,
    verdict_path,
)
from robosearch.ltr.evaluation import (
    RunContext,
    assemble_report,
    derive_verdict,
    main,
    rederive_decisions,
)
from robosearch.ltr.ship import GATE_TARGET_IDS, ShipConfig, load_ship_config

from .test_eval_facade import _context, _host, _run  # pyright: ignore[reportPrivateUsage]

pytestmark = pytest.mark.unit

SHIP = load_ship_config()


def _assemble(ctx: RunContext) -> dict[str, Any]:
    run, truth = _run()
    ctx = replace(ctx, gt=_context(truth).gt)
    report, _, _ = assemble_report(
        run, ctx, run_id="p3-eval-t", generated_at="2026-01-01T00:00:00+00:00", host=_host()
    )
    return report


def _rev1_report(ship: ShipConfig = SHIP) -> dict[str, Any]:
    _, truth = _run()
    return _assemble(replace(_context(truth), g3_rule=RULE_REV1, ship=ship))


def _legacy_report() -> dict[str, Any]:
    _, truth = _run()
    return _assemble(_context(truth))  # RunContext default: adr-0009


@pytest.fixture(scope="module")
def rev1() -> dict[str, Any]:
    return _rev1_report()


@pytest.fixture(scope="module")
def legacy() -> dict[str, Any]:
    return _legacy_report()


# --------------------------------------------------------------------------------- the report
def test_a_rev1_report_carries_rule_ship_decisions_and_validates(rev1: dict[str, Any]) -> None:
    validate_report(rev1)
    assert rev1["g3_rule"] == RULE_REV1 and rev1["adr"] == "0009"
    assert rev1["ship"] == SHIP.report_block()
    assert rev1["settings"]["t2_no_harm_ci_upper_min"] == 0.0
    d = rev1["decisions"]
    assert d["g3"] == "pass"  # the planted good model passes both shipped profiles
    for name in ("sensor_anomaly_debug", "training_data_mining"):
        assert d[name]["verdict"] == "PASS" and d[name]["serving"] == "model"
        assert "evidence_verdict" not in d[name]
        assert d[name]["t2_no_harm"] is True and d[name]["tier2_note"] is not None
    for name in ("scene_discovery", "sim_config_match"):
        assert d[name]["verdict"] == "rrf_fallback" and d[name]["serving"] == "rrf_fallback"
        assert d[name]["evidence_verdict"] == "PASS"  # informational: the table result


def test_the_legacy_report_has_none_of_the_new_keys(legacy: dict[str, Any]) -> None:
    assert "g3_rule" not in legacy and "ship" not in legacy
    assert "t2_no_harm_ci_upper_min" not in legacy["settings"]
    assert set(legacy["decisions"]["scene_discovery"]) == {
        "t1_strict",
        "t2_positive",
        "t2_strong",
        "rule_relearning",
        "verdict",
        "reasons",
    }
    assert all("ranker" not in t for q in legacy["quality"].values() for t in q["targets"].values())
    assert legacy["decisions"]["g3"] == "pass"


def test_the_digest_differs_between_the_rules_by_construction(
    rev1: dict[str, Any], legacy: dict[str, Any]
) -> None:
    assert rev1["quality_digest"] != legacy["quality_digest"]
    assert rev1["quality_digest"] == quality_digest(rev1["quality"], rev1["decisions"])


def test_a_rev1_run_without_a_ship_config_is_refused() -> None:
    _, truth = _run()
    with pytest.raises(ValueError, match="ship config"):
        _assemble(replace(_context(truth), g3_rule=RULE_REV1, ship=None))


def test_a_stored_rev1_report_rederives_to_itself_even_if_the_ship_config_changed(
    rev1: dict[str, Any],
) -> None:
    assert rederive_decisions(rev1) == rev1["decisions"]
    other = copy.deepcopy(SHIP.model_dump(mode="json"))
    other["shipped_model_profiles"] = ["scene_discovery", "training_data_mining"]
    other["rrf_fallback_profiles"] = {
        "sensor_anomaly_debug": {"reason": "x"},
        "sim_config_match": {"reason": "x"},
    }
    other["approved_deviations"] = []
    other["approved_on"] = None
    # no explicit ship: the report's own ship block decides (stable over time)
    assert rederive_decisions(rev1)["sensor_anomaly_debug"]["serving"] == "model"
    # an explicit ship config re-partitions the profiles
    swapped = rederive_decisions(rev1, ship=ShipConfig.model_validate(other))
    assert swapped["sensor_anomaly_debug"]["serving"] == "rrf_fallback"
    assert swapped["scene_discovery"]["serving"] == "model"


def test_a_rev1_report_rederived_under_adr_0009_gives_the_old_shape(rev1: dict[str, Any]) -> None:
    old = rederive_decisions(rev1, RULE_ADR_0009)
    assert "t2_no_harm" not in old["scene_discovery"]
    assert old["scene_discovery"]["verdict"] == "PASS"  # the perfect planted model passes it too


REV1_MUTATIONS: list[Callable[[dict[str, Any]], object]] = [
    lambda r: r.pop("ship"),
    lambda r: r.__setitem__("g3_rule", "adr-9999"),
    lambda r: r["ship"].pop("sha256"),
    lambda r: r["ship"].__setitem__("shipped_model_profiles", []),
    lambda r: r["ship"].__setitem__("rrf_fallback_profiles", ["sensor_anomaly_debug"]),  # overlap
    lambda r: r["ship"].__setitem__("rrf_fallback_profiles", ["scene_discovery"]),  # gap
    lambda r: r["decisions"]["scene_discovery"].pop("serving"),
    lambda r: r["decisions"]["scene_discovery"].__setitem__("verdict", "PASS"),
    lambda r: r["decisions"]["sensor_anomaly_debug"].__setitem__("verdict", "rrf_fallback"),
    lambda r: r["decisions"]["scene_discovery"].pop("evidence_verdict"),
    lambda r: r["decisions"]["sensor_anomaly_debug"].__setitem__("evidence_verdict", "PASS"),
]


@pytest.mark.parametrize("mutate", REV1_MUTATIONS)
def test_rev1_structure_violations_are_rejected(
    mutate: Callable[[dict[str, Any]], object], rev1: dict[str, Any]
) -> None:
    report = copy.deepcopy(rev1)
    mutate(report)
    # keep the digest consistent so only the structural rule can reject it
    report["quality_digest"] = quality_digest(report["quality"], report["decisions"])
    with pytest.raises(ReportSchemaError):
        validate_report(report)


def test_the_rev1_verdict_value_is_refused_in_an_adr_0009_report(legacy: dict[str, Any]) -> None:
    report = copy.deepcopy(legacy)
    report["decisions"]["scene_discovery"]["verdict"] = "rrf_fallback"
    report["quality_digest"] = quality_digest(report["quality"], report["decisions"])
    with pytest.raises(ReportSchemaError, match="verdict"):
        validate_report(report)


def test_markdown_prints_pass_rev1_the_rule_and_the_ranker_of_each_target(
    rev1: dict[str, Any], legacy: dict[str, Any]
) -> None:
    md = render_markdown(rev1)
    assert "PASS(rev1)" in md and "adr-0012-rev1" in md and "five test-fold" in md
    assert "rrf_fallback (evidence PASS)" in md
    assert "[rrf]" in md and "[model]" in md
    old = render_markdown(legacy)
    assert "PASS(rev1)" not in old and "G3 rule" not in old and "[rrf]" not in old


# --------------------------------------------------------------------------- targets served
def test_targets_follow_the_list_that_is_served(rev1: dict[str, Any]) -> None:
    scene = rev1["quality"]["scene_discovery"]["targets"]["ndcg@10"]
    assert scene["ranker"] == "rrf" and scene["value"] == scene["rrf_value"]
    assert scene["model_value"] is not None
    anomaly = rev1["quality"]["sensor_anomaly_debug"]["targets"]["mrr"]
    assert anomaly["ranker"] == "model" and "model_value" not in anomaly
    sim = rev1["quality"]["sim_config_match"]["targets"]["param_error"]
    assert sim["ranker"] == "rrf" and sim["value"] == sim["rrf_value"]
    mining = rev1["quality"]["training_data_mining"]["targets"]
    assert mining["diversity_gain"]["ranker"] == "model"


def _entry(**kw: Any) -> dict[str, Any]:
    base = {"value": 0.65, "rrf_value": 0.49, "masked_value": 0.58, "threshold": 0.8,
            "set": "tier1_test", "status": "not_met"}  # fmt: skip
    return base | kw


def test_rebase_scene_uses_the_rrf_value_and_its_threshold_both_sides() -> None:
    q = {"tier2": {"rrf": {"ndcg@10": 0.77}}}
    out = rebase_targets({"ndcg@10": _entry(tier2_value=0.8)}, q, fallback=True)["ndcg@10"]
    assert (out["value"], out["status"], out["ranker"]) == (0.49, "not_met", "rrf")
    assert (out["model_value"], out["model_status"]) == (0.65, "not_met")
    assert out["model_masked_value"] == 0.58 and out["model_tier2_value"] == 0.8
    assert out["tier2_value"] == 0.77  # the RRF list's Tier 2 value
    meets = rebase_targets({"ndcg@10": _entry(rrf_value=0.80)}, q, fallback=True)["ndcg@10"]
    assert meets["status"] == "met"  # >= threshold, inclusive
    just_below = rebase_targets({"ndcg@10": _entry(rrf_value=0.7999)}, q, fallback=True)
    assert just_below["ndcg@10"]["status"] == "not_met"
    none = rebase_targets({"ndcg@10": _entry(rrf_value=None)}, q, fallback=True)["ndcg@10"]
    assert none["status"] == "not_evaluable" and none["value"] is None


def test_rebase_param_error_keeps_unattainable_when_the_oracle_cannot_reach_it() -> None:
    e = _entry(value=0.17, rrf_value=0.1956, threshold=0.1, pe_oracle=0.1715,
               status="unattainable_on_corpus")  # fmt: skip
    out = rebase_targets({"param_error": e}, {}, fallback=True)["param_error"]
    assert out["status"] == "unattainable_on_corpus" and out["value"] == 0.1956
    attainable = rebase_targets(
        {"param_error": _entry(rrf_value=0.1, threshold=0.1, pe_oracle=0.05, status="met")},
        {},
        fallback=True,
    )["param_error"]
    assert attainable["status"] == "met"  # <= threshold, inclusive
    over = rebase_targets(
        {"param_error": _entry(rrf_value=0.1001, threshold=0.1, pe_oracle=0.05)},
        {},
        fallback=True,
    )["param_error"]
    assert over["status"] == "not_met"


def test_rebase_recall_and_mrr_of_a_fallback_anomaly_profile() -> None:
    rec = _entry(rrf_value=0.32, threshold=0.9, oracle_value=0.335, status="unattainable_on_corpus")
    out = rebase_targets({"recall_episode@50": rec}, {}, fallback=True)["recall_episode@50"]
    assert out["status"] == "unattainable_on_corpus" and out["value"] == 0.32
    mrr = rebase_targets({"mrr": _entry(rrf_value=0.75, threshold=0.75)}, {}, fallback=True)["mrr"]
    assert mrr["status"] == "met"


def test_rebase_mining_corrupted_reads_the_baseline_counts_and_diversity_is_not_evaluable() -> None:
    quality = {
        "corrupted": {
            "tier1": {"baseline_rate": 0.0, "baseline_count": 0},
            "tier2": {"baseline_rate": 0.0, "baseline_count": 0},
        }
    }
    targets = {
        "corrupted_rate": _entry(value=0.0, threshold=0.0, status="met"),
        "diversity_gain": _entry(value=0.13, threshold=0.2, ci95=[0.1, 0.16]),
    }
    out = rebase_targets(targets, quality, fallback=True)
    assert out["corrupted_rate"]["status"] == "met" and out["corrupted_rate"]["ranker"] == "rrf"
    assert out["diversity_gain"]["status"] == "not_evaluable"
    assert out["diversity_gain"]["model_ci95"] == [0.1, 0.16]
    quality["corrupted"]["tier2"]["baseline_count"] = 1
    assert rebase_targets(targets, quality, fallback=True)["corrupted_rate"]["status"] == "not_met"


def test_rebase_is_idempotent_and_leaves_shipped_values_alone() -> None:
    q = {"tier2": {"rrf": {"ndcg@10": 0.77}}}
    t = {"ndcg@10": _entry()}
    shipped = rebase_targets(t, q, fallback=False)
    assert shipped["ndcg@10"]["value"] == 0.65 and shipped["ndcg@10"]["ranker"] == "model"
    assert rebase_targets(shipped, q, fallback=True) == shipped  # already tagged: untouched
    fb = rebase_targets(t, q, fallback=True)
    assert rebase_targets(fb, q, fallback=True) == fb
    assert t["ndcg@10"] == _entry()  # the input is not mutated


def test_served_targets_for_report_partitions_by_the_fallback_set(legacy: dict[str, Any]) -> None:
    out = served_targets_for_report(legacy, frozenset({"scene_discovery"}))
    assert out["scene_discovery"]["ndcg@10"]["ranker"] == "rrf"
    assert out["sim_config_match"]["param_error"]["ranker"] == "model"


# ------------------------------------------------------------------------ verdict file / CLI
def _store(tmp_path: Path, report: dict[str, Any]) -> Path:
    path = tmp_path / "report.json"
    path.write_text(canonical_json(report, indent=1) + "\n", encoding="utf-8")
    return path


def test_verdict_write_puts_the_document_beside_the_report_and_never_touches_it(
    tmp_path: Path, legacy: dict[str, Any]
) -> None:
    path = _store(tmp_path, legacy)
    before = path.read_bytes()
    out = derive_verdict(path, rule=RULE_REV1, write=True)
    assert path.read_bytes() == before  # report.json is evidence: byte-identical
    assert out.written is not None
    assert out.written == verdict_path(path, RULE_REV1) == tmp_path / "verdict.adr-0012-rev1.json"
    doc = json.loads(out.written.read_text(encoding="utf-8"))
    assert doc["schema"] == VERDICT_SCHEMA == "robosearch-g3-verdict-v1"
    assert doc["g3_rule"] == RULE_REV1 and doc["source_g3_rule"] == RULE_ADR_0009
    assert doc["source_run_id"] == "p3-eval-t"
    assert doc["source_report_sha256"] == hashlib.sha256(before).hexdigest()
    assert doc["source_quality_digest"] == legacy["quality_digest"]
    assert doc["ship_config_sha256"] == SHIP.report_block()["sha256"]
    assert doc["evaluated_after_test_looks"] == EVALUATED_AFTER_TEST_LOOKS == 5
    assert doc["decisions"] == out.decisions == rederive_decisions(legacy, RULE_REV1)
    assert doc["ship"] == {
        "shipped_model_profiles": ["sensor_anomaly_debug", "training_data_mining"],
        "rrf_fallback_profiles": ["scene_discovery", "sim_config_match"],
    }
    assert doc["t2_no_harm_ci_upper_min"] == 0.0
    assert doc["targets"]["scene_discovery"]["ndcg@10"]["ranker"] == "rrf"
    assert doc["targets"]["sensor_anomaly_debug"]["mrr"]["ranker"] == "model"
    assert "generated_at" not in doc  # deterministic: no timestamp


def test_the_verdict_document_is_deterministic(tmp_path: Path, legacy: dict[str, Any]) -> None:
    path = _store(tmp_path, legacy)
    first = derive_verdict(path, rule=RULE_REV1, write=True).written
    assert first is not None
    one = first.read_bytes()
    derive_verdict(path, rule=RULE_REV1, write=True)
    assert first.read_bytes() == one


def test_derive_without_write_writes_nothing(tmp_path: Path, legacy: dict[str, Any]) -> None:
    path = _store(tmp_path, legacy)
    out = derive_verdict(path, rule=RULE_REV1)
    assert out.written is None and sorted(p.name for p in tmp_path.iterdir()) == ["report.json"]


def test_the_stored_rule_decides_the_equality_flag(tmp_path: Path, legacy: dict[str, Any]) -> None:
    path = _store(tmp_path, legacy)
    out = derive_verdict(path, rule=RULE_REV1)
    assert out.rule == RULE_REV1 and out.stored_rule == RULE_ADR_0009
    assert out.stored_equals_rederived is True  # compared under the STORED rule
    default = derive_verdict(path)
    assert default.rule == RULE_ADR_0009 and default.stored_equals_rederived is True
    # a forged decision (valid digest) is caught under the stored rule, whatever --rule says
    forged = copy.deepcopy(legacy)
    forged["decisions"]["scene_discovery"]["verdict"] = "FAIL"
    forged["quality_digest"] = quality_digest(forged["quality"], forged["decisions"])
    fpath = _store(tmp_path / "x", forged) if (tmp_path / "x").mkdir() is None else path
    assert derive_verdict(fpath).stored_equals_rederived is False
    assert derive_verdict(fpath, rule=RULE_REV1).stored_equals_rederived is False


def test_a_rev1_report_rederives_under_rev1_by_default(
    tmp_path: Path, rev1: dict[str, Any]
) -> None:
    path = _store(tmp_path, rev1)
    out = derive_verdict(path)
    assert out.rule == RULE_REV1 and out.stored_rule == RULE_REV1
    assert out.stored_equals_rederived is True
    other = derive_verdict(path, rule=RULE_ADR_0009)
    assert other.rule == RULE_ADR_0009 and other.stored_equals_rederived is True
    assert "ship" not in other.document


def _with_approvals(ids: list[str]) -> ShipConfig:
    raw = SHIP.model_dump(mode="json")
    raw["approved_deviations"] = ids
    raw["approved_on"] = "2026-11-29" if ids else None
    return ShipConfig.model_validate(raw)


def test_no_approval_changes_a_status_or_value_in_the_verdict_document(
    tmp_path: Path, legacy: dict[str, Any]
) -> None:
    """Approving every gate id must leave not_met items not_met, with their numbers."""
    report = copy.deepcopy(legacy)
    planted = {
        ("scene_discovery", "ndcg@10"): {"value": 0.65, "rrf_value": 0.49},
        ("sensor_anomaly_debug", "mrr"): {"value": 0.64, "rrf_value": 0.51},
        ("training_data_mining", "diversity_gain"): {"value": 0.13},
    }
    for (profile, target), values in planted.items():
        report["quality"][profile]["targets"][target].update(status="not_met", **values)
    report["quality_digest"] = quality_digest(report["quality"], report["decisions"])
    path = _store(tmp_path, report)
    before = path.read_bytes()

    none = derive_verdict(path, rule=RULE_REV1, ship=_with_approvals([]))
    every = derive_verdict(
        path, rule=RULE_REV1, ship=_with_approvals(sorted(GATE_TARGET_IDS)), write=True
    )

    assert every.written is not None
    doc = json.loads(every.written.read_text(encoding="utf-8"))
    served = {"scene_discovery": 0.49, "sensor_anomaly_debug": 0.64, "training_data_mining": 0.13}
    for profile, target in planted:
        entry = doc["targets"][profile][target]
        assert (entry["status"], entry["value"]) == ("not_met", served[profile]), profile
    assert doc["targets"] == none.document["targets"]
    assert doc["decisions"] == none.document["decisions"]
    differing = {k for k in doc if doc[k] != none.document[k]}
    assert differing == {"ship_config_sha256"}  # the only trace of an approval
    assert path.read_bytes() == before


def test_no_approval_changes_what_a_new_report_stores_or_prints() -> None:
    every = _rev1_report(_with_approvals(sorted(GATE_TARGET_IDS)))
    none = _rev1_report(_with_approvals([]))
    assert every["quality"] == none["quality"]  # targets: statuses and numbers
    assert every["decisions"] == none["decisions"]
    assert every["quality_digest"] == none["quality_digest"]
    differing = [
        (a, b)
        for a, b in zip(
            render_markdown(every).splitlines(), render_markdown(none).splitlines(), strict=True
        )
        if a != b
    ]
    assert len(differing) == 1 and "ship sha256" in differing[0][0]


def test_a_val_report_has_no_verdict_to_write(tmp_path: Path) -> None:
    from .test_eval_split import _tier1_only_run, _val_context  # pyright: ignore[reportPrivateUsage]

    run, truth = _tier1_only_run()
    report, _, _ = assemble_report(
        run, _val_context(truth), run_id="p3-eval-val-x",
        generated_at="2026-01-01T00:00:00+00:00", host=_host(),
    )  # fmt: skip
    path = _store(tmp_path, report)
    with pytest.raises(ValueError, match="val report"):
        derive_verdict(path, rule=RULE_REV1, write=True)
    assert derive_verdict(path).decisions["g3"] == "not_applicable_val_split"
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]


def test_main_verdict_rule_write_and_exit_codes(
    tmp_path: Path, legacy: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    path = _store(tmp_path, legacy)
    assert main(["verdict", "--report", str(path), "--rule", RULE_REV1, "--write"]) == 0
    out = capsys.readouterr().out
    assert "PASS(rev1)" in out and "rrf_fallback" in out and "G3: pass" in out
    assert "derived under adr-0012-rev1; the report was stored under adr-0009" in out
    assert (tmp_path / "verdict.adr-0012-rev1.json").is_file()
    assert main(["verdict", "--report", str(path)]) == 0  # stored rule: adr-0009
    assert "PASS(rev1)" not in capsys.readouterr().out
    forged = copy.deepcopy(legacy)
    forged["decisions"]["scene_discovery"]["verdict"] = "FAIL"
    forged["quality_digest"] = quality_digest(forged["quality"], forged["decisions"])
    sub = tmp_path / "forged"
    sub.mkdir()
    fpath = _store(sub, forged)
    assert main(["verdict", "--report", str(fpath), "--rule", RULE_REV1]) == 1


def test_main_rejects_an_unknown_rule_and_a_tampered_report(
    tmp_path: Path, legacy: dict[str, Any]
) -> None:
    path = _store(tmp_path, legacy)
    with pytest.raises(SystemExit):
        main(["verdict", "--report", str(path), "--rule", "adr-9999"])  # argparse choices
    tampered = copy.deepcopy(legacy)
    tampered["quality"]["scene_discovery"]["tier1"]["model"]["ndcg@10"] = 0.5
    sub = tmp_path / "t"
    sub.mkdir()
    bad = _store(sub, tampered)
    with pytest.raises(SystemExit, match="invalid report"):
        main(["verdict", "--report", str(bad)])
