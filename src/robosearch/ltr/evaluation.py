"""The ranking-evaluation harness of Gate G3 (ADR-0009; task P3-12).

Facade and CLI::

    python -m robosearch.ltr.evaluation run     [--model-root DIR] [--masked-model-root DIR] ...
                                                [--split {test,val}] [--profiles-config PATH]
    python -m robosearch.ltr.evaluation latency [--model-root DIR] ...
    python -m robosearch.ltr.evaluation verdict --report data/reports/p3-eval/<run-id>/report.json
                                                [--rule {adr-0009,adr-0012-rev1}] [--write]

``run`` evaluates, per ranking profile, the Tier 1 TEST-fold queries of a qrels version and the 150
Tier 2 hand-written queries through the real search stack on identical held-out pools: the RRF
baseline (``IdentityReranker`` + production NMS / MMR), the profile's LTR model and the masked
ablation model (both optional: absent means ``not_run``) and the ``rrf_nms_only`` list that is the
diversity reference. Metrics, bootstrap, the verdict rule and the report schema are those of
ADR-0009 (``ltr/_eval/*`` hold the pure, unit-tested building blocks; ``ltr/_training/metrics.py``
stays the trainer's pool-relative monitor and is not used here). The real runs hold the exclusive
index lock, so they go through the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 --label p3-12-eval -- \\
        env ROBOSEARCH_WORKERS=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \\
        uv run --no-sync python -m robosearch.ltr.evaluation run

``--split val`` (D-030) evaluates the Tier 1 VALIDATION fold instead of the test fold, with the same
pool, NMS / MMR and metrics, for choosing settings (``mmr_lambda``, model options) without reading
the test fold: it implies ``--no-tier2`` (Tier 2 is a held-out test set; a val run never loads
it and refuses it), computes no verdict (``decisions.g3`` reads ``not_applicable_val_split``),
records ``split: val`` and writes to another run id. ``--profiles-config PATH`` runs the
orchestrator with a scratch copy of ``configs/search/profiles.yaml`` (read only; the report
records its sha256 and the overridden keys, never the path, and the run id depends on it).

``latency`` waits a bounded time for the preconditions of its validity rule before each profile
(``adr-0020-v1``: own heavy lock, no ``pytest`` process, a quiet host CPU; ADR-0020) and attaches
its blocks to the report of ``--out-dir`` only when the gate could accept them as evidence (never
for a ``--limit-per-profile`` smoke run; see ``ltr/_eval/latency_run.py``). A valid block that is
already attached is replaced only with ``--supersede-reason TEXT`` (defects only; the old section
is kept as ``latency.superseded.<n>.json``); without it the run is refused with exit code 2. Exit
codes of ``latency``: 0 attached (or a limited smoke run), 2 refused, 10 invalid only (may be
repeated), 11 not attachable for another reason, 1 an uncaught error (``ltr/_eval/latency_run.py``).
Run it under ``scripts/heavy_lock.py`` with the venv Python as the DIRECT child of the wrapper
(``heavy_lock.py -- .venv/bin/python -m robosearch.ltr.evaluation latency ...``): the run checks
that the lock holder is its parent, so ``uv run`` in between makes every block invalid.

``verdict`` re-derives the decisions of a stored report (no test fold is scored) under the report's
own ``g3_rule`` (absent: ``adr-0009``) or under ``--rule``; with ``--write`` it writes
``verdict.<rule>.json`` BESIDE the report (never into it, ADR-0012 D-7.4). The exit code is 1 only
when the stored decisions differ from the ones re-derived under the STORED rule; deriving another
rule is data (exit 0). New runs use the rule of ``configs/ltr/eval.yaml`` (``g3_rule``,
``adr-0012-rev1`` with the ship config ``configs/ltr/ship.yaml``).

``run`` and ``latency`` evaluate the SERVED models: those the promoted pointers under
``--model-root`` resolve to, with the resolver serving uses (ADR-0013 D-6; never "the latest
export"). A profile served by RRF has no model row (``not_run``). ``run --split val
--model-selection latest`` evaluates the newest exports instead, for choosing settings on
validation data; it is refused for the test split, so no verdict is ever computed on it.
Candidates are compared with the served model only by ``promote run`` (``ltr/promotion.py``).

``OMP_NUM_THREADS=1`` is REQUIRED whenever torch and LightGBM share a process (finding F2:
segfault otherwise); the entry point refuses to continue without it.

Outputs, all under ``data/reports/p3-eval/<run-id>/`` (the run id is a hash of the inputs, so a
rerun writes the same directory; every file is written atomically): ``report.json`` (schema
``robosearch-eval-report-v1``, authoritative), ``report.md``, ``lists.parquet``, ``per_query.json``,
``stage_b_pairs.json`` (Tier 2 pairs without a judgment, the union of the compared top-10s),
``query_vectors.npz`` / ``.json`` (persisted query vectors, replayed on rerun).

Additive keys beyond the ADR schema (the ADR leaves them open): see ``ltr/_eval/report.py``. The
bootstrap seed indices 2..4 for the diversity gains and the judge precheck are this harness'
extension of the ADR's ``metric_idx`` (0 = NDCG@10, 1 = MRR).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from robosearch.ltr._eval.config import (
    EvalConfig,
    Spans,
    default_eval_config_path,
    eval_config_sha256,
    load_eval_config,
    load_spans,
    repo_root,
    resolve_collect_config,
)
from robosearch.ltr._eval.data import (
    ResolvedModel,
    check_training_leak,
    config_hashes,
    ground_truth_from_table,
    held_out_segments,
    host_info,
    load_tier1_dir,
    resolve_models,
    resolve_settings,
    sha256_of_file,
)
from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._eval.groundtruth import GroundTruthIndex, random_pair_diversity
from robosearch.ltr._eval.profiles import load_profiles_source
from robosearch.ltr._eval.quality import ProfileQuality, build_profile_quality
from robosearch.ltr._eval.rederive import VerdictOutcome, derive_verdict, rederive_decisions
from robosearch.ltr._eval.report import (
    ListRow,
    ReportSchemaError,
    as_map,
    build_report,
    lists_digest,
    render_markdown,
    write_lists_parquet,
)
from robosearch.ltr._eval.runner import ModelScorer, RunResult
from robosearch.ltr._eval.split import (
    SPLITS,
    EvalSplit,
    SplitError,
    check_split_inputs,
    tier2_enabled,
)
from robosearch.ltr._eval.tier2 import Tier2Data, load_tier2, stage_b_pairs
from robosearch.ltr._eval.verdict import RULE_ADR_0009, RULE_REV1, RULES, display_verdict
from robosearch.ltr._labels.leakage import ablation_feature_mask
from robosearch.ltr.ship import ShipConfig, load_ship_config
from robosearch.schemas import RankingProfile

__all__ = [
    "OmpThreadsError",
    "RunContext",
    "SplitError",
    "VerdictOutcome",
    "assemble_report",
    "build_run_parts",
    "derive_verdict",
    "main",
    "omp_guard",
    "rederive_decisions",
    "run_id_of",
    "stage_b_of",
]

REPORT_FILE = "report.json"
MD_FILE = "report.md"
LISTS_FILE = "lists.parquet"
PER_QUERY_FILE = "per_query.json"
STAGE_B_FILE = "stage_b_pairs.json"
LATENCY_FILE = "latency.json"
OMP_MESSAGE = (
    "OMP_NUM_THREADS must be 1 when torch and LightGBM are loaded in one process (finding F2: "
    "segfault otherwise). Re-run with `env OMP_NUM_THREADS=1 ...`."
)


class OmpThreadsError(RuntimeError):
    """torch and lightgbm are both loaded and ``OMP_NUM_THREADS`` is not 1."""


def omp_guard() -> None:
    """Fail fast (finding F2) if torch and lightgbm are both loaded and OMP_NUM_THREADS != 1."""
    if (
        "torch" in sys.modules
        and "lightgbm" in sys.modules
        and os.environ.get("OMP_NUM_THREADS") != "1"
    ):
        raise OmpThreadsError(OMP_MESSAGE)


# ------------------------------------------------------------------------------------- assemble
@dataclass(frozen=True, slots=True, eq=False)
class RunContext:
    """Everything ``assemble_report`` needs besides the run result."""

    cfg: EvalConfig
    spans: Spans
    gt: GroundTruthIndex
    tier2: Tier2Data | None
    n_folds: int
    fold_seed: int
    tier1_info: Mapping[str, Any]
    index_info: Mapping[str, Any]
    configs: Mapping[str, str]
    models: Mapping[RankingProfile, ResolvedModel] = field(default_factory=lambda: {})
    query_vectors_sha256: str = ""
    n_test_queries_by_profile: Mapping[str, int] = field(default_factory=lambda: {})
    leak_checks: Mapping[str, Any] = field(default_factory=lambda: {})
    split: EvalSplit = "test"
    profiles_info: Mapping[str, Any] | None = None  # ``ProfilesSource.info()``: hash, keys
    g3_rule: str = RULE_ADR_0009  # ``_cmd_run`` passes ``cfg.g3_rule`` (rev1 for the repo config)
    ship: ShipConfig | None = None  # required under the rev1 rule (``configs/ltr/ship.yaml``)


def run_id_of(parts: Mapping[str, object]) -> str:
    """``p3-eval-[val-]<12 hex>`` of the canonical JSON of the run's inputs (same inputs, same id).

    The split is part of the hash (``build_run_parts`` adds it for ``val``); a ``val`` id also
    carries the marker so that a validation directory is recognisable by its name.
    """
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    marker = "val-" if parts.get("split") == "val" else ""
    return f"p3-eval-{marker}" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def build_run_parts(
    *,
    eval_sha256: str,
    config_hashes: Mapping[str, str],
    tier1_manifest_sha256: str,
    tier2: object,
    models: Mapping[str, object],
    limit: int | None,
    split: str,
    profiles_sha256: str,
) -> dict[str, Any]:
    """The inputs the run id is a hash of.

    ``search/profiles.yaml`` in ``configs`` is the hash of the profile settings the run USES (the
    scratch file of ``--profiles-config`` or the repository's), so another ``mmr_lambda`` is
    another id. A ``test`` run adds no ``split`` key, so its parts (and id) are those of the runs
    made before the split option existed.
    """
    parts: dict[str, Any] = {
        "eval": eval_sha256,
        "collect": config_hashes.get("ltr/collect.yaml"),
        "tier1": tier1_manifest_sha256,
        "tier2": tier2,
        "models": dict(models),
        "limit": limit,
        "configs": {**config_hashes, "search/profiles.yaml": profiles_sha256},
    }
    if split != "test":
        parts["split"] = split
    return parts


def stage_b_of(run: RunResult, ctx: RunContext) -> list[dict[str, Any]]:
    """Tier 2 pairs without a judgment: the union of the displayed top-10 of ``rrf``, ``model`` and
    ``masked`` (D5.2)."""
    if ctx.tier2 is None:
        return []
    queries = {q.query_id: q for q in ctx.tier2.queries}
    lists: dict[tuple[str, str], dict[str, Sequence[str]]] = {}
    for rec in run.records:
        if rec.tier != 2 or rec.empty_pool:
            continue
        lists[(rec.profile, rec.query_id)] = {
            name: lst.ids for name, lst in rec.lists.items() if name != "rrf_nms_only"
        }
    return stage_b_pairs(lists, queries, ctx.tier2.by_hash(), ctx.cfg.ndcg_k)


def _settings_for(cfg: EvalConfig, ctx: RunContext) -> dict[str, Any]:
    """The ``settings`` block; the harm-guard margin is recorded under the rev1 rule only."""
    block = cfg.settings_block(ctx.spans.corrupt_stability_below)
    if ctx.g3_rule == RULE_REV1:
        block["t2_no_harm_ci_upper_min"] = cfg.t2_no_harm.ci_upper_min
    else:
        block.pop("t2_no_harm_ci_upper_min", None)
    return block


def assemble_report(
    run: RunResult,
    ctx: RunContext,
    *,
    run_id: str,
    generated_at: str,
    host: Mapping[str, Any],
    latency: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[ListRow]]:
    """Build the validated report from a run result: ``(report, per_query dump, all list rows)``."""
    cfg = ctx.cfg
    check_split_inputs(ctx.split, ctx.tier2 is not None)
    rule = ctx.g3_rule
    if rule == RULE_REV1 and ctx.ship is None and ctx.split == "test":
        raise ValueError("the adr-0012-rev1 rule needs the ship config in the RunContext")
    fallback: frozenset[str] = frozenset() if ctx.ship is None else ctx.ship.fallback
    held = held_out_segments(ctx.gt, ctx.n_folds, ctx.fold_seed, ctx.split)
    div_random = random_pair_diversity(
        held, ctx.spans, cfg.diversity.random_pairs, cfg.diversity.random_seed
    )
    profiles: dict[str, ProfileQuality] = {}
    digests: dict[str, str] = {}
    all_rows: list[ListRow] = []
    for profile in RankingProfile:
        name = profile.value
        recs = [r for r in run.records if r.profile == name]
        profiles[name] = build_profile_quality(
            profile=name,
            records=recs,
            dropped=run.dropped,
            cfg=cfg,
            spans=ctx.spans,
            gt=ctx.gt,
            tier2=ctx.tier2,
            # "mask_empty" is about the leakage ABLATION mask (is a twin expected?); a full model's
            # training exclusion (ADR-0019 D-7) does not change it
            mask_empty=not ablation_feature_mask(profile),
            div_random=div_random,
            compute_verdict=ctx.split == "test",
            rule=rule,
            rrf_fallback=name in fallback,
            t2_ci_upper_min=cfg.t2_no_harm.ci_upper_min,
        )
        rows = run.rows.get(name, [])
        digests[name] = lists_digest(rows)
        all_rows.extend(rows)
    models_block: dict[str, Any] = {
        p.value: {**r.info, "leak_check": ctx.leak_checks.get(p.value)}
        for p, r in ctx.models.items()
    }
    for p in RankingProfile:
        models_block.setdefault(
            p.value,
            {
                "sha256": None,
                "feature_spec_hash": None,
                "trainer_config_sha256": None,
                "masked_sha256": None,
            },
        )
    inputs: dict[str, Any] = {
        "tier1": dict(ctx.tier1_info)
        | {"n_test_queries_by_profile": dict(ctx.n_test_queries_by_profile)},
        "tier2": (
            {"queries_sha256": None, "qrels_files": {}, "judge_partition_id": None}
            if ctx.tier2 is None
            else {
                "queries_sha256": ctx.tier2.queries_sha256,
                "qrels_files": dict(ctx.tier2.qrels_files),
                "judge_partition_id": ctx.tier2.partition_id,
            }
        ),
        "index": dict(ctx.index_info),
        "configs": dict(ctx.configs),
        "models": models_block,
        "query_vectors_sha256": ctx.query_vectors_sha256,
    }
    if ctx.profiles_info is not None:
        inputs["profiles"] = dict(ctx.profiles_info)
    report = build_report(
        run_id=run_id,
        generated_at=generated_at,
        host=host,
        inputs=inputs,
        settings=_settings_for(cfg, ctx),
        profiles=profiles,
        lists_digests=digests,
        latency=latency,
        split=ctx.split,
        rule=rule,
        ship=ctx.ship,
    )
    per_query = {name: pq.per_query for name, pq in profiles.items()}
    return report, per_query, all_rows


# ----------------------------------------------------------------------------------- printing
def _baseline_table(report: Mapping[str, Any]) -> str:
    cols = (
        "profile", "tier1_q", "def_ndcg", "empty", "NDCG@10", "MRR", "Recall_ep@50", "PE|oracle",
        "div(rrf)", "div(nms)", "corrupt%", "t2_q", "cov10",
    )  # fmt: skip
    lines = [" | ".join(cols)]
    for name, q in cast("Mapping[str, Any]", report["quality"]).items():
        n, t1, t2 = q["n"], q["tier1"], q["tier2"]
        rrf = as_map(t1["rrf"])
        pe = q.get("param_error")
        div = q.get("diversity")
        corr = q.get("corrupted")
        cov = as_map(as_map(t2.get("coverage")).get("rrf"))

        def f(x: object, nd: int = 4) -> str:
            return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

        lines.append(
            " | ".join(
                [
                    name,
                    str(n["tier1_test"]),
                    str(n["tier1_defined_ndcg"]),
                    str(n["empty_pool_tier1"]),
                    f(rrf.get("ndcg@10")),
                    f(rrf.get("mrr")),
                    f(rrf.get("recall_episode@50")),
                    "-" if pe is None else f"{f(pe['pe_rrf'])}|{f(pe['pe_oracle'])}",
                    "-" if div is None else f(div["div_rrf"]),
                    "-" if div is None else f(div["div_rrf_nms_only"]),
                    "-" if corr is None else f(corr["tier1"]["baseline_rate"]),
                    str(n["tier2"]),
                    f(cov.get("top10_coverage"), 3),
                ]
            )
        )
    return "\n".join(lines)


def _metrics_table(report: Mapping[str, Any]) -> str:
    """Metrics and deltas of every profile (printed for a ``val`` run: no verdict exists)."""

    def f(x: object, nd: int = 4) -> str:
        return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

    def delta(d: object) -> str:
        m = as_map(d)
        if not m:
            return "-"
        lo, hi = m["ci95"]
        return f"{m['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] q={m['n_queries']} c={m['n_clusters']}"

    lines = [
        f"split {report.get('split', 'test')}; Tier 1 only; G3 {report['decisions']['g3']}",
        "profile | ranker | NDCG@10 | MRR | Recall_ep@50",
    ]
    for name, q in cast("Mapping[str, Any]", report["quality"]).items():
        t1 = q["tier1"]
        n = q["n"]
        lines.append(
            f"{name}: {n['tier1_test']} queries (defined NDCG {n['tier1_defined_ndcg']}, "
            f"empty pool {n['empty_pool_tier1']})"
        )
        for ranker in ("rrf", "rrf_nms_only", "model", "masked"):
            r = t1.get(ranker)
            if r is None:
                lines.append(f"  {name} | {ranker} | not_run")
            else:
                lines.append(
                    f"  {name} | {ranker} | {f(r['ndcg@10'])} | {f(r['mrr'])} | "
                    f"{f(r['recall_episode@50'])}"
                )
        for label, key in (("model", "delta"), ("masked", "masked_delta")):
            d = as_map(t1.get(key))
            lines.append(
                f"  delta {label} vs rrf: NDCG@10 {delta(d.get('ndcg@10'))}; "
                f"MRR {delta(d.get('mrr'))}"
            )
        if "diversity" in q:
            d = q["diversity"]
            lines.append(
                f"  diversity: model {f(d.get('div_model'))}, rrf_nms_only "
                f"{f(d.get('div_rrf_nms_only'))}, rrf {f(d.get('div_rrf'))}; gain vs unranked "
                f"{d.get('gain_vs_unranked')}; vs baseline {d.get('gain_vs_baseline')}"
            )
        if "corrupted" in q:
            lines.append(f"  corrupted (Tier 1): {q['corrupted']['tier1']}")
        if "param_error" in q:
            lines.append(f"  param_error: {q['param_error']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------- CLI
def _write_outputs(
    out_dir: Path,
    report: Mapping[str, Any],
    per_query: Mapping[str, Any],
    rows: Sequence[ListRow],
    stage_b: Sequence[Mapping[str, Any]],
) -> None:
    atomic_write_bytes(
        out_dir / PER_QUERY_FILE, (canonical_json(per_query, indent=1) + "\n").encode()
    )
    write_lists_parquet(out_dir / LISTS_FILE, rows)
    atomic_write_bytes(
        out_dir / STAGE_B_FILE, (canonical_json(list(stage_b), indent=1) + "\n").encode()
    )
    atomic_write_bytes(out_dir / MD_FILE, render_markdown(report).encode("utf-8"))
    atomic_write_bytes(out_dir / REPORT_FILE, (canonical_json(report, indent=1) + "\n").encode())


def _cmd_run(args: argparse.Namespace) -> int:
    omp_guard()
    if args.model_selection == "latest" and args.split != "val":
        raise SystemExit(
            "--model-selection latest is a val-split diagnostic: a test run evaluates the served "
            "models (ADR-0013 D-6)"
        )
    from robosearch.ltr._collect.config import load_collect_config
    from robosearch.ltr._eval.runner import run_evaluation
    from robosearch.ltr._eval.stack import open_eval_stack
    from robosearch.ltr._eval.vectors import VectorCache
    from robosearch.ltr._labels.tier1_config import config_sha256 as tier1_config_sha
    from robosearch.ltr._labels.tier1_config import load_tier1_config
    from robosearch.ltr._labels.tier1_table import load_corpus_table
    from robosearch.settings import DeviceChoice
    from robosearch.storage.lake_paths import LakePaths

    cfg = load_eval_config(args.config)
    cfg_path = Path(args.config) if args.config else default_eval_config_path()
    ship = load_ship_config() if cfg.g3_rule == RULE_REV1 else None
    settings = resolve_settings(args.data_dir)
    data_dir = Path(settings.data_dir)
    collect_path = resolve_collect_config(cfg, cfg_path)
    collect_cfg = load_collect_config(collect_path)
    tier1_cfg = load_tier1_config()
    spans = load_spans(tier1_cfg, cfg.tau)
    labels_root = data_dir / collect_cfg.labels_root
    t1dir = load_tier1_dir(
        labels_root, collect_cfg.corpus, args.tier1_version or cfg.inputs.tier1_version
    )
    qrels = t1dir.qrels
    if qrels.config_sha256 != tier1_config_sha(tier1_cfg):
        raise SystemExit(
            "the Tier 1 qrels were built with another labels.yaml than the running one"
        )
    if (qrels.n_folds, qrels.fold_seed) != (tier1_cfg.splits.n_folds, tier1_cfg.splits.seed):
        raise SystemExit("the qrels' fold settings differ from labels.yaml")

    split = cast("EvalSplit", args.split)
    use_tier2 = tier2_enabled(split, args.no_tier2)
    if split == "val":
        print(
            "split val: Tier 1 validation fold only; Tier 2 is a held-out test set and is not "
            "loaded (implied --no-tier2); no verdict is computed",
            flush=True,
        )
    profiles = load_profiles_source(args.profiles_config)
    limit = args.limit_per_profile
    tier1_queries = [q for q in qrels.queries if q.split == split]
    tier1_queries = _limit(tier1_queries, limit)
    n_test = {p.value: sum(1 for q in tier1_queries if q.profile is p) for p in RankingProfile}
    tier2 = load_tier2(data_dir, cfg.inputs.tier2) if use_tier2 else None
    tier2_queries = [] if tier2 is None else _limit_t2(tier2, limit)

    lake = LakePaths.from_settings(settings)
    table = load_corpus_table(
        lake, collect_cfg.corpus, phase_min_overlap_frac=tier1_cfg.phase_min_overlap_frac
    )
    if table.fingerprint != qrels.fingerprint:
        raise SystemExit("the annotated corpus changed since the Tier 1 qrels were built")
    gt = ground_truth_from_table(lake, table)

    models_root = (
        Path(args.model_root)
        if args.model_root
        else (Path(cfg.inputs.models_root) if cfg.inputs.models_root else Path(settings.models_dir))
    )
    masked_root = Path(args.masked_model_root) if args.masked_model_root else None
    models = resolve_models(
        list(RankingProfile),
        models_root,
        masked_root,
        selection=args.model_selection,
        ship=ship,
    )

    hashes = {
        **config_hashes(repo_root()),
        "ltr/collect.yaml": sha256_of_file(collect_path),  # the file actually used, never a path
        "search/profiles.yaml": profiles.sha256,
    }
    run_parts = build_run_parts(
        eval_sha256=eval_config_sha256(cfg),
        config_hashes=hashes,
        tier1_manifest_sha256=t1dir.manifest_sha256,
        tier2=None if tier2 is None else [tier2.queries_sha256, sorted(tier2.qrels_files.items())],
        models={p.value: [r.info["sha256"], r.info["masked_sha256"]] for p, r in models.items()},
        limit=limit,
        split=split,
        profiles_sha256=profiles.sha256,
    )
    run_id = args.run_id or run_id_of(run_parts)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / cfg.inputs.out_root / run_id
    previous = _previous_digest(out_dir)
    cache = VectorCache() if args.fresh_vectors else VectorCache.load(out_dir)
    print(
        f"run_id {run_id} (vectors cached: {len(cache)}; previous digest: {previous})", flush=True
    )

    host = host_info()
    stack = open_eval_stack(
        settings,
        collect_cfg,
        device=DeviceChoice.CPU,
        cache=cache,
        replay=True,
        episode_ids=table.episodes,
        profiles=profiles.config,
    )
    scorers: dict[str, dict[RankingProfile, ModelScorer]] = {"model": {}, "masked": {}}
    try:
        omp_guard()
        for p, r in models.items():
            if r.model is not None:
                scorers["model"][p] = ModelScorer(r.model)
            if r.masked is not None:
                scorers["masked"][p] = ModelScorer(r.masked)

        def progress(i: int, n: int, what: str) -> None:
            if i % 25 == 0 or i == n:
                print(f"[{i}/{n}] {what}", flush=True)

        run = run_evaluation(
            stack,
            cfg=cfg,
            qrels=qrels,
            tier1_queries=tier1_queries,
            tier2_queries=tier2_queries,
            tier2_judged={} if tier2 is None else tier2.by_hash(),
            scorers=scorers,
            progress=progress,
            split=split,
        )
    finally:
        for by_profile in scorers.values():
            for s in by_profile.values():
                s.close()
        stack.close()
    vectors_sha = cache.save(out_dir)
    host["load_avg_end"] = os.getloadavg()[0]
    ctx = RunContext(
        cfg=cfg,
        spans=spans,
        gt=gt,
        tier2=tier2,
        n_folds=qrels.n_folds,
        fold_seed=qrels.fold_seed,
        tier1_info={
            "version": t1dir.version,
            "manifest_sha256": t1dir.manifest_sha256,
            "config_sha256": qrels.config_sha256,
            "test_query_ids_sha256": hashlib.sha256(
                "\n".join(sorted(q.query_id for q in tier1_queries)).encode()
            ).hexdigest(),
        },
        index_info={
            "name": collect_cfg.index_name,
            "manifest_sha256": stack.index_manifest_sha256,
            "corpus_fingerprint": table.fingerprint,
        },
        configs=hashes,
        models=models,
        query_vectors_sha256=vectors_sha,
        n_test_queries_by_profile=n_test,
        leak_checks=_leak_checks(models, run, tier1_queries, data_dir, collect_cfg.corpus, split),
        split=split,
        profiles_info=profiles.info(),
        g3_rule=cfg.g3_rule,
        ship=ship,
    )
    generated = datetime.now(UTC).isoformat(timespec="seconds")
    report, per_query, rows = assemble_report(
        run, ctx, run_id=run_id, generated_at=generated, host=host, latency=_keep_latency(out_dir)
    )
    _write_outputs(out_dir, report, per_query, rows, stage_b_of(run, ctx))
    print(f"wrote {out_dir} in {run.seconds:.1f}s")
    print(f"quality_digest {report['quality_digest']}")
    if previous is not None:
        print(f"digest equals previous run: {previous == report['quality_digest']}")
    print(_baseline_table(report))
    print("G3:", report["decisions"]["g3"])
    if split == "val":
        print(_metrics_table(report))
    return 0


def _limit(queries: Sequence[Any], limit: int | None) -> list[Any]:
    if limit is None:
        return sorted(queries, key=lambda q: q.query_id)
    out: list[Any] = []
    for p in RankingProfile:
        out += sorted((q for q in queries if q.profile is p), key=lambda q: q.query_id)[:limit]
    return out


def _limit_t2(tier2: Tier2Data, limit: int | None) -> list[Any]:
    qs = list(tier2.queries)
    if limit is None:
        return qs
    out: list[Any] = []
    for p in RankingProfile:
        out += [q for q in qs if q.profile == p.value][:limit]
    return out


def _previous_digest(out_dir: Path) -> str | None:
    path = out_dir / REPORT_FILE
    if not path.is_file():
        return None
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("quality_digest"))
    except (OSError, ValueError):
        return None


def _keep_latency(out_dir: Path) -> dict[str, Any]:
    """The latency block of an earlier ``latency`` run of this directory (outside the digest)."""
    path = out_dir / LATENCY_FILE
    if not path.is_file():
        return {}
    try:
        return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def _leak_checks(
    models: Mapping[RankingProfile, ResolvedModel],
    run: RunResult,
    tier1_queries: Sequence[Any],
    data_dir: Path,
    corpus: str,
    split: str = "test",
) -> dict[str, Any]:
    """ADR D1.9 against the frames set a model was trained on (found by dataset fingerprint).

    For ``val`` the training rows are the ``train`` split only: the validation fold was the model's
    early-stopping set (it picked the number of trees, so a model is mildly optimistic there; the
    RRF baseline is not), which the entry records under ``note``.
    """
    from robosearch.ltr._collect.frames import load_frames

    out: dict[str, Any] = {}
    frames_root = data_dir / "labels" / "frames" / corpus
    manifests: list[tuple[Path, dict[str, Any]]] = []
    if frames_root.is_dir():
        for m in sorted(frames_root.glob("*/manifest.json")):
            manifests.append((m.parent, json.loads(m.read_text(encoding="utf-8"))))
    for profile, r in models.items():
        fp = r.info.get("dataset_fingerprint")
        if r.model is None or fp is None:
            out[profile.value] = {"status": "no_model"}
            continue
        hit = next(
            (
                d
                for d, man in manifests
                if cast("dict[str, Any]", man["profiles"])
                .get(profile.value, {})
                .get("dataset_fingerprint")
                == fp
            ),
            None,
        )
        if hit is None:
            out[profile.value] = {
                "status": "not_checked",
                "reason": "no frames set with the model's dataset fingerprint",
            }
            continue
        sets, _ = load_frames(hit)
        ts = sets[profile]
        train = ts.splits == "train" if split == "val" else ts.splits != "test"
        problems = check_training_leak(
            [q.query_id for q in tier1_queries if q.profile is profile],
            run.pool_episodes.get(profile.value, set()),
            [str(x) for x in ts.query_ids[train]],
            [str(x) for x in ts.episode_ids[train]],
        )
        out[profile.value] = {
            "status": "leak" if problems else "checked",
            "problems": problems,
            "frames": hit.name,
        } | ({"note": "val fold was the early-stopping set of the model"} if split == "val" else {})
        if problems:
            raise SystemExit(f"training leak for {profile.value}: {problems}")
    return out


def _print_decisions(decisions: Mapping[str, Any], rule: str) -> None:
    for name, d in decisions.items():
        if name == "g3":
            print(f"G3: {d}  (rule {rule})")
            continue
        flags = (
            f"t1_strict={d['t1_strict']} t2_positive={d['t2_positive']} "
            f"t2_strong={d['t2_strong']} rule_relearning={d['rule_relearning']}"
        )
        if "t2_no_harm" in d:
            flags += f" t2_no_harm={d['t2_no_harm']} serving={d['serving']}"
        extra = f" [evidence {d['evidence_verdict']}]" if "evidence_verdict" in d else ""
        print(f"{name}: {display_verdict(d['verdict'], rule)}{extra} ({flags})")
        for reason in d["reasons"]:
            print(f"    - {reason}")


def _cmd_verdict(args: argparse.Namespace) -> int:
    try:
        out = derive_verdict(args.report, rule=args.rule, write=args.write)
    except ReportSchemaError as exc:  # schema or quality_digest of the stored report
        raise SystemExit(f"invalid report: {exc}") from exc
    except ValueError as exc:  # unknown rule, a val report with --write
        raise SystemExit(str(exc)) from exc
    _print_decisions(out.decisions, out.rule)
    if out.rule != out.stored_rule:
        print(f"derived under {out.rule}; the report was stored under {out.stored_rule}")
    print(f"stored decisions equal the re-derived ones: {out.stored_equals_rederived}")
    if out.written is not None:
        print(f"wrote {out.written.name} beside the report (report.json is unchanged)")
    return 0 if out.stored_equals_rederived else 1


def _cmd_latency(args: argparse.Namespace) -> int:
    from robosearch.ltr._eval.latency_run import run_latency

    return run_latency(args)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m robosearch.ltr.evaluation {run|latency|verdict}`` (see the module docstring)."""
    parser = argparse.ArgumentParser(prog="robosearch.ltr.evaluation")
    parser.add_argument("--config", type=Path, default=None, help="eval.yaml override")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--model-root", default=None, help="exported models (default: the models dir)"
        )
        p.add_argument("--masked-model-root", default=None)
        p.add_argument("--tier1-version", default=None, help="qrels version (default: newest)")
        p.add_argument(
            "--limit-per-profile", type=int, default=None, help="smoke: first N per profile"
        )
        p.add_argument("--run-id", default=None, help="override the hash-derived run id")
        p.add_argument("--data-dir", default=None, help="data directory (default: the settings')")
        p.add_argument(
            "--out-dir",
            default=None,
            help="write the run here instead of data/reports/p3-eval/<id>",
        )

    run = sub.add_parser("run", help="quality evaluation (baseline, model, masked, tiers 1 and 2)")
    common(run)
    run.add_argument("--no-tier2", action="store_true")
    run.add_argument(
        "--model-selection",
        choices=("served", "latest"),
        default="served",
        help="served: the models of the promoted pointers (default); latest: newest exports "
        "(--split val only)",
    )
    run.add_argument(
        "--split",
        choices=SPLITS,
        default="test",
        help="Tier 1 fold to evaluate; val implies --no-tier2 and computes no verdict (D-030)",
    )
    run.add_argument(
        "--profiles-config",
        type=Path,
        default=None,
        help="profiles.yaml to run the orchestrator with (default configs/search/profiles.yaml; "
        "read only, recorded as a hash and the overridden keys)",
    )
    run.add_argument("--fresh-vectors", action="store_true", help="ignore the stored query vectors")
    lat = sub.add_parser("latency", help="latency protocol of ADR-0009 D3 (validity: ADR-0020)")
    common(lat)
    lat.add_argument(
        "--supersede-reason",
        default=None,
        help="replace an attached VALID latency block (defects only; ADR-0020 item 6): the old "
        "section is kept as latency.superseded.<n>.json and the new blocks record this reason",
    )
    ver = sub.add_parser("verdict", help="re-derive the verdicts from a stored report")
    ver.add_argument("--report", required=True)
    ver.add_argument(
        "--rule",
        choices=RULES,
        default=None,
        help="G3 rule to derive under (default: the rule stored in the report, else adr-0009)",
    )
    ver.add_argument(
        "--write",
        action="store_true",
        help="write verdict.<rule>.json beside the report (report.json is never modified)",
    )
    args = parser_args = parser.parse_args(list(argv) if argv is not None else None)
    del parser_args
    t0 = time.perf_counter()
    if args.command == "run":
        code = _cmd_run(args)
    elif args.command == "latency":
        code = _cmd_latency(args)
    else:
        code = _cmd_verdict(args)
    print(f"done in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
