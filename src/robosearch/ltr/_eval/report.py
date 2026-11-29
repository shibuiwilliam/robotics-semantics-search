"""``report.json`` (schema ``robosearch-eval-report-v1``, ADR-0009 D7), its validation, digest, the
Markdown rendering and atomic file output.

The schema is the ADR's, plus these ADDITIVE keys (the ADR leaves them open; listed in the harness
docstring): ``quality.<p>.mask_empty``, ``quality.<p>.n.{empty_pool_tier1, empty_pool_tier2,
error_tier1, error_tier2}``, ``quality.<p>.tier1.{rrf_nms_only, masked_delta,
delta_recall_episode@50_mean}``, ``quality.<p>.tier2.{masked, mrr@>=4 in the ranker rows}``, the
Tier 2 diversity under ``quality.<p>.diversity.tier2``, ``quality.<p>.determinism`` (hashes of the
per-query values and of the displayed lists, so the ``quality_digest`` covers them) and
``latency.<p>.status``.

``quality_digest`` = sha256 of the canonical JSON of ``{"quality": ..., "decisions": ...}``;
latency, ``generated_at``, host and load-average fields are outside it.

ADR-0012 (rule ``adr-0012-rev1``) adds, for NEW test-split reports only (a report without
``g3_rule`` is an ``adr-0009`` report and keeps its exact historical shape): top-level ``g3_rule``
and
``ship`` (``{sha256, shipped_model_profiles, rrf_fallback_profiles}``), ``settings.
t2_no_harm_ci_upper_min``, per decision ``t2_no_harm`` / ``tier2_note`` / ``serving`` (and
``evidence_verdict`` for a fallback profile), the verdict value ``rrf_fallback`` and ``ranker`` on
every target.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, cast

from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._eval.quality import ProfileQuality, as_map, digest_of
from robosearch.ltr._eval.split import (
    G3_NOT_APPLICABLE_VAL,
    SPLITS,
    check_split_inputs,
    not_applicable_decisions,
)
from robosearch.ltr._eval.verdict import (
    REV1_DECISION_KEYS,
    RULE_ADR_0009,
    RULE_REV1,
    RULES,
    Decision,
    decide_g3,
    decision_to_json,
    display_verdict,
)
from robosearch.ltr.ship import ShipConfig

__all__ = [
    "REPORT_SCHEMA",
    "ReportSchemaError",
    "as_map",
    "atomic_write_bytes",
    "build_report",
    "canonical_json",
    "lists_digest",
    "lists_parquet_bytes",
    "quality_digest",
    "render_markdown",
    "validate_report",
    "write_lists_parquet",
]

REPORT_SCHEMA: Final[str] = "robosearch-eval-report-v1"
SETTINGS_KEYS: Final[frozenset[str]] = frozenset(
    {
        "relevance_threshold",
        "ndcg_k",
        "recall_k",
        "top_k_eval",
        "bootstrap",
        "tau",
        "corrupt_stability_below",
        "min_queries",
        "min_coverage",
        "max_empty_pool_share",
    }
)
TOP_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "adr",
        "run_id",
        "generated_at",
        "host",
        "inputs",
        "settings",
        "quality",
        "decisions",
        "latency",
        "quality_digest",
    }
)
N_KEYS: Final[frozenset[str]] = frozenset(
    {"tier1_test", "tier1_defined_ndcg", "tier2", "tier2_defined", "empty_pool", "clipped"}
)
DECISION_KEYS: Final[frozenset[str]] = frozenset(
    {"t1_strict", "t2_positive", "t2_strong", "rule_relearning", "verdict", "reasons"}
)
VERDICTS: Final[frozenset[str]] = frozenset({"PASS", "FAIL", "CONDITIONAL", "not_evaluable"})
REV1_VERDICTS: Final[frozenset[str]] = VERDICTS | {"rrf_fallback"}
SHIP_KEYS: Final[frozenset[str]] = frozenset(
    {"sha256", "shipped_model_profiles", "rrf_fallback_profiles"}
)
TARGET_STATUSES: Final[frozenset[str]] = frozenset(
    {"met", "not_met", "unattainable_on_corpus", "not_evaluable"}
)
PROFILE_ONLY: Final[dict[str, str]] = {
    "training_data_mining": "diversity",
    "sim_config_match": "param_error",
}


class ReportSchemaError(ValueError):
    """``report.json`` does not satisfy ``robosearch-eval-report-v1``."""


# ------------------------------------------------------------------------------------- lists
ListRow = tuple[int, str, str, int, str, float, "int | None"]
"""``(tier, query_id, ranker, rank, segment_id, score, grade)``."""


def lists_digest(rows: Sequence[ListRow]) -> str:
    """sha256 of the displayed lists (canonical text of every row, in the given order)."""
    h = hashlib.sha256()
    for tier, qid, ranker, rank, sid, score, grade in rows:
        h.update(f"{tier}|{qid}|{ranker}|{rank}|{sid}|{score!r}|{grade}\n".encode())
    return h.hexdigest()


def lists_parquet_bytes(rows: Sequence[ListRow]) -> bytes:
    """Parquet bytes of the displayed lists (pyarrow ships no usable type information)."""
    pa = importlib.import_module("pyarrow")
    pq = importlib.import_module("pyarrow.parquet")
    table = pa.table(
        {
            "tier": pa.array([r[0] for r in rows], type=pa.int8()),
            "query_id": pa.array([r[1] for r in rows], type=pa.string()),
            "ranker": pa.array([r[2] for r in rows], type=pa.string()),
            "rank": pa.array([r[3] for r in rows], type=pa.int32()),
            "segment_id": pa.array([r[4] for r in rows], type=pa.string()),
            "score": pa.array([r[5] for r in rows], type=pa.float64()),
            "grade": pa.array([r[6] for r in rows], type=pa.int8()),
        }
    )
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    return bytes(sink.getvalue().to_pybytes())


def write_lists_parquet(path: Path, rows: Sequence[ListRow]) -> None:
    atomic_write_bytes(path, lists_parquet_bytes(rows))


# ------------------------------------------------------------------------------------- report
def quality_digest(quality: Mapping[str, Any], decisions: Mapping[str, Any]) -> str:
    return digest_of({"quality": quality, "decisions": decisions})


def build_report(
    *,
    run_id: str,
    generated_at: str,
    host: Mapping[str, Any],
    inputs: Mapping[str, Any],
    settings: Mapping[str, Any],
    profiles: Mapping[str, ProfileQuality],
    lists_digests: Mapping[str, str],
    latency: Mapping[str, Any] | None = None,
    split: str = "test",
    rule: str = RULE_ADR_0009,
    ship: ShipConfig | None = None,
) -> dict[str, Any]:
    """Assemble and validate the report; the digest is computed last.

    ``split="val"`` (D-030) writes no verdict: every decision and ``g3`` read
    ``not_applicable_val_split``. The ``split`` key (absent from test reports) is outside the
    quality digest.

    ``rule="adr-0012-rev1"`` (test split) requires the ``ship`` config: the report is stamped with
    ``g3_rule`` and ``ship``, the decisions were made by ``build_profile_quality`` with the same
    rule, and ``decisions.g3`` is the conjunction over the shipped profiles only. The default
    ``adr-0009`` writes none of the new keys.
    """
    if rule not in RULES:
        raise ReportSchemaError(f"unknown g3 rule {rule!r}")
    if rule == RULE_REV1 and split != "val" and ship is None:
        raise ReportSchemaError("the adr-0012-rev1 rule needs the ship config")
    quality: dict[str, Any] = {}
    decisions: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    for name, pq_ in profiles.items():
        block = {k: v for k, v in pq_.block.items() if k != "_decision"}
        block["determinism"] = {
            "per_query_sha256": digest_of(pq_.per_query),
            "lists_sha256": lists_digests.get(name),
        }
        quality[name] = block
        if split == "val":
            continue
        decision = cast("Decision", pq_.block["_decision"])
        decisions[name] = decision_to_json(decision)
        verdicts[name] = decision.verdict
    if split == "val":
        decisions = not_applicable_decisions(list(quality))
    elif rule == RULE_REV1:
        assert ship is not None  # checked above
        decisions["g3"] = decide_g3(verdicts, ship.shipped)
    else:
        decisions["g3"] = decide_g3(verdicts)
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "adr": "0009",
        "run_id": run_id,
        "generated_at": generated_at,
        "host": dict(host),
        "inputs": dict(inputs),
        "settings": dict(settings),
        "quality": quality,
        "decisions": decisions,
        "latency": dict(latency or {}),
        "quality_digest": quality_digest(quality, decisions),
    }
    if split != "test":  # the key is absent from test reports (byte-compatible with earlier runs)
        report["split"] = split
    elif rule == RULE_REV1:
        assert ship is not None
        report["g3_rule"] = RULE_REV1
        report["ship"] = ship.report_block()
    validate_report(report)
    return report


def _need(obj: object, keys: frozenset[str] | set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise ReportSchemaError(f"{where} must be an object")
    m = cast("Mapping[str, Any]", obj)
    missing = sorted(set(keys) - set(m))
    if missing:
        raise ReportSchemaError(f"{where} is missing {missing}")
    return m


def validate_report(report: Mapping[str, Any]) -> None:
    """Structural validation of ``robosearch-eval-report-v1`` (raises :class:`ReportSchemaError`).

    Also recomputes ``quality_digest``; a report whose digest does not match its own ``quality`` /
    ``decisions`` sections is rejected.
    """
    top = _need(report, TOP_KEYS, "report")
    if top["schema"] != REPORT_SCHEMA:
        raise ReportSchemaError(f"unknown schema {top['schema']!r}")
    if top["adr"] != "0009":
        raise ReportSchemaError("adr must be '0009'")
    split = top.get("split", "test")  # reports written before P3-18 have no key: test
    if split not in SPLITS:
        raise ReportSchemaError(f"unknown split {split!r}")
    rule = top.get("g3_rule", RULE_ADR_0009)  # reports written before ADR-0012 have no key
    if rule not in RULES:
        raise ReportSchemaError(f"unknown g3_rule {rule!r}")
    fallback: frozenset[str] = frozenset()
    shipped_names: frozenset[str] = frozenset()
    if rule == RULE_REV1:
        ship = _need(top.get("ship"), SHIP_KEYS, "ship")
        shipped_list = ship["shipped_model_profiles"]
        fallback_list = ship["rrf_fallback_profiles"]
        if not isinstance(shipped_list, list) or not isinstance(fallback_list, list):
            raise ReportSchemaError("ship profile lists must be arrays")
        shipped_names = frozenset(cast("list[str]", shipped_list))
        fallback = frozenset(cast("list[str]", fallback_list))
        if not shipped_names or shipped_names & fallback:
            raise ReportSchemaError(
                "ship: shipped and fallback profiles must be disjoint, non-empty"
            )
    _need(top["host"], {"chip", "os", "load_avg_start", "load_avg_end"}, "host")
    inputs = _need(
        top["inputs"],
        {"tier1", "tier2", "index", "configs", "models", "query_vectors_sha256"},
        "inputs",
    )
    _need(
        inputs["tier1"],
        {"version", "manifest_sha256", "config_sha256", "n_test_queries_by_profile"},
        "inputs.tier1",
    )
    t2in = _need(
        inputs["tier2"], {"queries_sha256", "qrels_files", "judge_partition_id"}, "inputs.tier2"
    )
    if split == "val":
        try:
            has_tier2 = t2in["queries_sha256"] is not None or bool(t2in["qrels_files"])
            check_split_inputs("val", has_tier2)
        except ValueError as exc:
            raise ReportSchemaError(str(exc)) from exc
    _need(inputs["index"], {"name", "manifest_sha256", "corpus_fingerprint"}, "inputs.index")
    settings = _need(top["settings"], SETTINGS_KEYS, "settings")
    _need(settings["bootstrap"], {"B", "seed_prefix", "ci"}, "settings.bootstrap")
    quality = _need(top["quality"], set(), "quality")
    decisions = _need(top["decisions"], {"g3"}, "decisions")
    for name, q in quality.items():
        qm = _need(
            q,
            {"n", "tier1", "tier2", "targets", "dropped_queries", "determinism"},
            f"quality.{name}",
        )
        _need(qm["n"], N_KEYS, f"quality.{name}.n")
        t1 = _need(qm["tier1"], {"rrf", "model", "masked", "delta"}, f"quality.{name}.tier1")
        t2 = _need(
            qm["tier2"],
            {"rrf", "model", "delta", "coverage", "by_lang", "judge_precheck"},
            f"quality.{name}.tier2",
        )
        del t1, t2
        extra = PROFILE_ONLY.get(name)
        if extra is not None:
            _need(qm, {extra}, f"quality.{name}")
        if name == "training_data_mining":
            _need(qm, {"corrupted"}, f"quality.{name}")
        for tname, target in cast("Mapping[str, Any]", qm["targets"]).items():
            tm = _need(
                target, {"value", "threshold", "set", "status"}, f"quality.{name}.targets.{tname}"
            )
            if tm["status"] not in TARGET_STATUSES:
                raise ReportSchemaError(f"quality.{name}.targets.{tname}.status {tm['status']!r}")
        dm = _need(decisions.get(name), DECISION_KEYS, f"decisions.{name}")
        if split == "val":
            if dm["verdict"] != G3_NOT_APPLICABLE_VAL:
                raise ReportSchemaError(f"decisions.{name}: a val report carries no verdict")
        elif rule == RULE_REV1:
            _need(dm, REV1_DECISION_KEYS, f"decisions.{name}")
            if dm["verdict"] not in REV1_VERDICTS:
                raise ReportSchemaError(f"decisions.{name}.verdict {dm['verdict']!r}")
            if (dm["verdict"] == "rrf_fallback") != (name in fallback):
                raise ReportSchemaError(
                    f"decisions.{name}: verdict rrf_fallback iff the profile is in "
                    "ship.rrf_fallback_profiles"
                )
            if (name in fallback) != ("evidence_verdict" in dm):
                raise ReportSchemaError(
                    f"decisions.{name}: evidence_verdict is present exactly for fallback profiles"
                )
        elif dm["verdict"] not in VERDICTS:
            raise ReportSchemaError(f"decisions.{name}.verdict {dm['verdict']!r}")
    if set(decisions) - {"g3"} != set(quality):
        raise ReportSchemaError("decisions and quality must cover the same profiles")
    if rule == RULE_REV1 and split != "val" and (shipped_names | fallback) != frozenset(quality):
        raise ReportSchemaError("ship must partition the profiles of the report")
    if split == "val" and decisions["g3"] != G3_NOT_APPLICABLE_VAL:
        raise ReportSchemaError(f"decisions.g3 of a val report must be {G3_NOT_APPLICABLE_VAL!r}")
    if not isinstance(top["latency"], dict):
        raise ReportSchemaError("latency must be an object")
    expected = quality_digest(quality, decisions)
    if top["quality_digest"] != expected:
        raise ReportSchemaError("quality_digest does not match the quality / decisions sections")


# -------------------------------------------------------------------------------------- render
def _f(x: object, nd: int = 4) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _delta(d: Mapping[str, Any] | None) -> str:
    if not d:
        return "-"
    lo, hi = d["ci95"]
    return f"{d['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] (q={d['n_queries']}, c={d['n_clusters']})"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Human tables rendered from the report only (no extra computation)."""
    split = report.get("split", "test")
    out: list[str] = [
        f"# Ranking evaluation {report['run_id']} (ADR-{report['adr']})",
        "",
        f"- generated: {report['generated_at']}; schema `{report['schema']}`",
        f"- quality_digest: `{report['quality_digest']}`",
        f"- G3: **{report['decisions']['g3']}**",
    ]
    rule = str(report.get("g3_rule", RULE_ADR_0009))
    if rule == RULE_REV1:
        ship = as_map(report.get("ship"))
        out += [
            f"- G3 rule: `{rule}` (ADR-0012; shipped {ship.get('shipped_model_profiles')}, "
            f"rrf_fallback {ship.get('rrf_fallback_profiles')}; "
            f"ship sha256 `{ship.get('sha256')}`)",
            "- honesty: this rule was adopted after five test-fold evaluations (ADR-0012 D-5)",
        ]
    if split == "val":
        out += [
            "- split: **val** (Tier 1 validation fold only; no Tier 2, no verdict: "
            "the G3 verdict is test-only)",
        ]
    else:
        out += [
            "",
            "| profile | verdict | t1_strict | t2_positive | t2_strong | rule_relearning |",
            "| :-- | :-- | :-- | :-- | :-- | :-- |",
        ]
        for name, d in report["decisions"].items():
            if name == "g3":
                continue
            shown = display_verdict(d["verdict"], rule)
            if "evidence_verdict" in d:
                shown += f" (evidence {d['evidence_verdict']})"
            out.append(
                f"| {name} | {shown} | {d['t1_strict']} | {d['t2_positive']} | "
                f"{d['t2_strong']} | {d['rule_relearning']} |"
            )
        for name, d in report["decisions"].items():
            if name != "g3" and d["reasons"]:
                out.append(f"\n{name}: " + "; ".join(d["reasons"]))
    for name, q in report["quality"].items():
        n = q["n"]
        out += [
            "",
            f"## {name}",
            "",
            f"Tier 1 {split} queries {n['tier1_test']} (defined NDCG {n['tier1_defined_ndcg']}, "
            f"empty pool {n['empty_pool_tier1']}, clipped {n['clipped']}); Tier 2 queries "
            f"{n['tier2']} (defined {n['tier2_defined']}, empty pool {n['empty_pool_tier2']}).",
            "",
            "| tier | ranker | NDCG@10 | MRR | Recall_ep@50 | MRR>=4 |",
            "| :-- | :-- | --: | --: | --: | --: |",
        ]
        for ranker in ("rrf", "rrf_nms_only", "model", "masked"):
            r = q["tier1"].get(ranker)
            if r is None:
                out.append(f"| 1 | {ranker} | not_run | | | |")
            else:
                out.append(
                    f"| 1 | {ranker} | {_f(r['ndcg@10'])} | {_f(r['mrr'])} | "
                    f"{_f(r['recall_episode@50'])} | |"
                )
        for ranker in ("rrf", "model", "masked"):
            r = q["tier2"].get(ranker)
            if r is None:
                out.append(f"| 2 | {ranker} | not_run | | | |")
            else:
                out.append(
                    f"| 2 | {ranker} | {_f(r['ndcg@10'])} | {_f(r['mrr'])} | | {_f(r['mrr@>=4'])} |"
                )
        out += ["", "| delta vs RRF | NDCG@10 | MRR |", "| :-- | :-- | :-- |"]
        rows = (
            ("Tier 1 model", as_map(q["tier1"]["delta"])),
            ("Tier 1 masked", as_map(q["tier1"].get("masked_delta"))),
            ("Tier 2 model", as_map(q["tier2"]["delta"])),
        )
        for label, dd in rows:
            out.append(f"| {label} | {_delta(dd.get('ndcg@10'))} | {_delta(dd.get('mrr'))} |")
        cov = as_map(q["tier2"].get("coverage"))
        if cov:
            out += [
                "",
                "Tier 2 top-10 coverage: "
                + ", ".join(f"{k} {_f(v['top10_coverage'], 3)}" for k, v in cov.items()),
            ]
        jp = q["tier2"].get("judge_precheck")
        if jp:
            out.append(
                f"Judge precheck (top - hard_negative): {_f(jp['diff'], 3)} {jp['ci95']} "
                f"annotation: {jp['annotation']}"
            )
        if "diversity" in q:
            d = q["diversity"]
            out.append(
                f"Diversity (Tier 1): model {_f(d['div_model'])}, "
                f"rrf_nms_only {_f(d['div_rrf_nms_only'])}, rrf {_f(d['div_rrf'])}, "
                f"random {_f(d['div_random'])}; gain vs unranked "
                f"{d['gain_vs_unranked']}, vs baseline {d['gain_vs_baseline']}"
            )
        if "corrupted" in q:
            c = q["corrupted"]
            out.append(f"Corrupted ({c['ranker']}): Tier 1 {c['tier1']}; Tier 2 {c['tier2']}")
        if "param_error" in q:
            out.append(f"Parameter error: {q['param_error']}")
        out += [
            "",
            "| target | value | rrf | masked | threshold | set | status |",
            "| :-- | --: | --: | --: | --: | :-- | :-- |",
        ]
        for tname, t in q["targets"].items():
            label = tname if "ranker" not in t else f"{tname} [{t['ranker']}]"
            out.append(
                f"| {label} | {_f(t['value'])} | {_f(t.get('rrf_value'))} | "
                f"{_f(t.get('masked_value'))} | {_f(t['threshold'])} | {t['set']} | {t['status']} |"
            )
    lat = as_map(report.get("latency"))
    if lat:
        out += [
            "",
            "## Latency",
            "",
            "| profile | n | p50 ms | p95 ms | identity p95 | dtw p95 | valid | target | status |",
            "| :-- | --: | --: | --: | --: | --: | :-- | --: | :-- |",
        ]
        for name, v in lat.items():
            out.append(
                f"| {name} | {v.get('n_samples')} | {_f(v.get('p50'), 1)} | "
                f"{_f(v.get('p95'), 1)} | "
                f"{_f(v.get('identity_rerank_p95'), 1)} | {_f(v.get('dtw_p95_ms'), 1)} | "
                f"{v.get('latency_valid')} | {v.get('target_ms')} | {v.get('status')} |"
            )
    return "\n".join(out) + "\n"
