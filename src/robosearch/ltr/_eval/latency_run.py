"""``python -m robosearch.ltr.evaluation latency``: the ADR-0009 latency protocol on the real stack.

Production settings (``top_k`` 20, no candidate filter, the whole corpus), the real
``LTRReranker`` with its asynchronous ``FeatureLogger`` (logs go under the run directory), the real
query embedders on the DEFAULT device, the DTW episode cache PREWARMED; the same set is measured
again with ``IdentityReranker`` so the cost added by LTR is visible, and the DTW cold number is
taken on a fresh, un-prewarmed DTW attach (one pass, so later queries of the pass are warmer).

The models are the SERVED ones: those the promoted pointers under ``--model-root`` (default: the
models dir) resolve to, with the resolver serving uses (ADR-0013 D-6). A profile that is demoted,
not promoted or has an invalid pointer has no model and is timed on the RRF path.

Under the ``adr-0012-rev1`` rule (``configs/ltr/eval.yaml``) the reranker is built WITHOUT the
models of the ``rrf_fallback`` profiles of ``configs/ltr/ship.yaml`` (ADR-0012 D-7.7) unless a
fresh promotion lets one serve its model (ADR-0013 D-7): they are timed on the RRF path they
actually serve, with feature logging unchanged, and their block says
``reranker: "rrf (fallback: not served)"``.

Before each profile the run waits, at most ``latency.settle_max_wait_sec``, for the preconditions
of the validity rule in force (``latency.validity_rule``). Under ``adr-0020-v1`` (ADR-0020): the
heavy lock is held by this process's parent (checked at the start of the run and before each
profile), no ``pytest`` process runs and the whole-host CPU busy mean of the last 60 s is within the
limit; the sampler stops before the warm-up pass and nothing is checked during the passes. Under
``adr-0009-load``: the 1-minute load average settles. ``load_avg_start`` / ``load_avg_end`` are
always recorded. ``latency_valid`` is computed with the gate's ``latency_gate.validity_problems``.
Each block also records what it measured: the served model sha256 (``None`` for a fallback
profile), the ship config sha256 and any query limit.

The blocks are ATTACHED to ``<out-dir>/report.json`` (and written as ``latency.json``, which a later
``eval run`` of that directory picks up) only when the gate could accept them as evidence
(``latency_gate.attach_problems``, judged against the COMMITTED eval and ship configs): never for a
``--limit-per-profile`` run, an invalid (busy host) measurement or a run that timed other queries,
models or budgets than the report's. A refused run writes ``latency.limited.json`` /
``latency.unfit.json`` only, states why, and leaves ``report.json``, ``report.md`` and
``latency.json`` unchanged.

A non-limited run must use the committed ``latency`` settings: a ``--config`` whose ``latency``
block differs from the committed one is refused before anything is measured (the gate also
requires the stamped window settings to equal the committed ones).

Exit codes (``python -m robosearch.ltr.evaluation latency``; ``robosearch eval latency`` passes
them through):

* ``0`` (:data:`EXIT_ATTACHED`): attached, or a limited smoke run that wrote its own file;
* ``2`` (:data:`EXIT_REFUSED`): a valid block is attached and no ``--supersede-reason`` was given
  (argparse usage errors also exit 2);
* ``10`` (:data:`EXIT_INVALID`): not attached ONLY because of validity problems (busy host, a
  ``pytest`` process, the lock, a wait that ran out): repeating the run may succeed;
* ``11`` (:data:`EXIT_UNFIT`): not attachable for another reason (provenance or consistency
  mismatch, an unreadable report, a ``--config`` latency override): repeating will not help;
* ``1``: an uncaught error (Python's own code).

Replacing an attached block (ADR-0020 item 6): a VALID block already attached to the report (one
that passes ``validity_problems``) is never replaced silently. Without ``--supersede-reason`` the
run is refused before anything is measured, and again before anything is written (exit 2, nothing
changes). With a reason the old ``latency`` section is kept as ``latency.superseded.<n>.json`` and
every new block records ``supersedes`` (that file name) and ``supersede_reason``. An attached
INVALID section is replaced without a reason and kept as ``latency.replaced.<UTC>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from robosearch.ltr._collect.calls import RouterLike
from robosearch.ltr._eval.config import (
    EvalConfig,
    default_eval_config_path,
    load_eval_config,
    resolve_collect_config,
)
from robosearch.ltr._eval.data import (
    ResolvedModel,
    load_tier1_dir,
    resolve_models,
    resolve_settings,
)
from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._eval.hostcpu import TickSource, default_tick_source
from robosearch.ltr._eval.latency import (
    STAGES,
    TimedQuery,
    heavy_lock_held_by_parent,
    load_avg_1min,
    measure_profile,
    p95,
    precondition_fields,
    process_seen,
    wait_for_preconditions,
    wait_for_settle,
)
from robosearch.ltr._eval.latency_gate import (
    FALLBACK_RERANKER_LABEL,
    GATED_LATENCY_PROFILES,
    VALIDITY_V1,
    attach_problems,
    reranker_label,
    validity_problems,
)
from robosearch.ltr._eval.report import render_markdown, validate_report
from robosearch.ltr._eval.runner import split_plannable
from robosearch.ltr._eval.stack import EvalStack
from robosearch.ltr._eval.tier2 import Tier2Query, load_tier2
from robosearch.ltr._eval.vectors import VectorCache
from robosearch.ltr._eval.verdict import RULE_REV1, RULES
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr.ship import ShipConfig, load_ship_config, ship_config_sha256
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RankingProfile
from robosearch.search.dtw_reranker import make_dtw_attach
from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse
from robosearch.search.ranker import IdentityReranker

__all__ = [
    "EXIT_ATTACHED",
    "EXIT_INVALID",
    "EXIT_REFUSED",
    "EXIT_UNFIT",
    "FALLBACK_RERANKER_LABEL",
    "LIMITED_FILE",
    "UNFIT_FILE",
    "attached_valid_profiles",
    "block_provenance",
    "reranker_label",
    "run_latency",
    "served_models",
    "write_latency_outputs",
]

LATENCY_FILE = "latency.json"
LIMITED_FILE = "latency.limited.json"
UNFIT_FILE = "latency.unfit.json"
REPORT_FILE = "report.json"
MD_FILE = "report.md"
SUPERSEDED_PREFIX = "latency.superseded."
REPLACED_PREFIX = "latency.replaced."
EXIT_ATTACHED = 0
EXIT_REFUSED = 2
"""A valid block is attached and no ``--supersede-reason`` was given."""
EXIT_INVALID = 10
"""Not attached only because of validity problems (the only code a wrapper should retry)."""
EXIT_UNFIT = 11
"""Not attachable for a reason other than validity (repeating the run will not help)."""


def served_models(
    models: Mapping[RankingProfile, ResolvedModel], fallback: frozenset[str]
) -> dict[RankingProfile, TrainedModel]:
    """The models the latency reranker gets: loaded, and not of an ``rrf_fallback`` profile."""
    return {
        p: r.model for p, r in models.items() if r.model is not None and p.value not in fallback
    }


def block_provenance(
    profile: RankingProfile,
    models: Mapping[RankingProfile, ResolvedModel],
    fallback: frozenset[str],
    ship_sha256: str | None,
    limit: int | None,
) -> dict[str, Any]:
    """What the block of ``profile`` measured (checked by the gate and before attaching)."""
    resolved = models[profile]
    served = profile in served_models(models, fallback)
    return {
        "reranker": reranker_label(profile, resolved.model is not None, fallback),
        "served_model_sha256": resolved.info.get("sha256") if served else None,
        "ship_config_sha256": ship_sha256,
        "limit_per_profile": limit,
    }


def _tier1_runner(
    stack: EvalStack, orch: SearchOrchestrator, q: LabeledQuery, top_k: int
) -> TimedQuery:
    from robosearch.ltr._collect.calls import plan_call

    cell = [0.0]

    def run() -> SearchResponse:
        t0 = time.perf_counter()
        call = plan_call(
            q, router=stack.router, similar=stack.similar, waveform_maker=stack.waveform_maker
        )
        cell[0] = (time.perf_counter() - t0) * 1000.0
        return orch.search(
            call.text,
            plan=call.plan,
            profile=call.profile,
            waveform=call.waveform,
            query_id=call.query_id,
            top_k=top_k,
        )

    return TimedQuery(q.query_id, run, lambda: cell[0])


def _tier2_runner(
    orch: SearchOrchestrator,
    router: RouterLike,
    query_id: str,
    text: str,
    profile: str,
    top_k: int,
) -> TimedQuery:
    from robosearch.ltr._collect.calls import plan_text_query

    cell = [0.0]

    def run() -> SearchResponse:
        t0 = time.perf_counter()
        # the text-to-video legs rule of the collection (B-30); None: the orchestrator routes
        plan = plan_text_query(router, text, RankingProfile(profile))
        cell[0] = (time.perf_counter() - t0) * 1000.0 if plan is not None else 0.0
        return orch.search(text, plan=plan, profile=profile, query_id=query_id, top_k=top_k)

    return TimedQuery(query_id, run, lambda: cell[0])


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        loaded: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else None


def _attached_latency(out_dir: Path) -> dict[str, Any]:
    """The latency section attached in ``out_dir``: the report's when it has a non-empty one,
    else ``latency.json``'s (a later ``eval run`` of the directory attaches that file)."""
    report = _read_json_object(out_dir / REPORT_FILE)
    if report is not None:
        section = report.get("latency")
        if isinstance(section, dict) and section:
            return cast("dict[str, Any]", section)
    return _read_json_object(out_dir / LATENCY_FILE) or {}


def attached_valid_profiles(attached: Mapping[str, Any], cfg: EvalConfig) -> list[str]:
    """The gated profiles whose ATTACHED block is valid (``met`` / ``not_met`` evidence)."""
    found: list[str] = []
    for profile in GATED_LATENCY_PROFILES:
        block = attached.get(profile)
        if isinstance(block, Mapping) and not validity_problems(
            cast("Mapping[str, Any]", block), cfg
        ):
            found.append(profile)
    return found


def _validity_messages(result: Mapping[str, Any], cfg: EvalConfig) -> list[str]:
    """The validity problems of ``result`` as ``attach_problems`` words them."""
    found: list[str] = []
    for profile in GATED_LATENCY_PROFILES:
        block = result.get(profile)
        if isinstance(block, Mapping):
            mapped = cast("Mapping[str, Any]", block)
            found += [f"{profile}: {p}" for p in validity_problems(mapped, cfg)]
    return found


def _refusal(valid: list[str]) -> str:
    return (
        f"a VALID latency block is already attached ({', '.join(valid)}); it is never replaced "
        "silently (ADR-0020 item 6): give --supersede-reason TEXT (defects only; the reason goes "
        "to the progress log)"
    )


def _next_superseded(out_dir: Path) -> Path:
    n = 1
    while (out_dir / f"{SUPERSEDED_PREFIX}{n}.json").exists():
        n += 1
    return out_dir / f"{SUPERSEDED_PREFIX}{n}.json"


def _replaced_path(out_dir: Path, now: datetime) -> Path:
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{REPLACED_PREFIX}{stamp}.json"
    n = 1
    while path.exists():
        n += 1
        path = out_dir / f"{REPLACED_PREFIX}{stamp}.{n}.json"
    return path


def write_latency_outputs(
    out_dir: Path,
    result: Mapping[str, Any],
    *,
    limit: int | None,
    cfg: EvalConfig | None = None,
    ship: ShipConfig | None = None,
    supersede_reason: str | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> int:
    """Write the blocks of a run and attach them to ``out_dir/report.json`` when they are fit.

    ``cfg`` / ``ship`` default to the COMMITTED configs (never the ``--config`` override: the gate
    judges against the committed ones). An attached valid block is replaced only with
    ``supersede_reason``; an attached invalid one is archived and replaced (module docstring).
    Returns the exit code (module docstring).
    """
    committed = cfg if cfg is not None else load_eval_config()
    report_path = out_dir / REPORT_FILE
    report: dict[str, Any] | None = None
    problems: list[str] = []
    if report_path.is_file():
        report = _read_json_object(report_path)
        if report is None:
            problems.append("report.json of the output directory is not a readable report")
    rule = committed.g3_rule
    if report is not None and report.get("g3_rule") in RULES:
        rule = str(report["g3_rule"])
    used_ship: ShipConfig | None = None
    if rule == RULE_REV1:
        used_ship = ship if ship is not None else load_ship_config()
    problems += attach_problems(
        report, result, limit=limit, rule=rule, ship=used_ship, cfg=committed
    )
    payload = (canonical_json(dict(result), indent=1) + "\n").encode()
    if problems:
        name = LIMITED_FILE if limit is not None else UNFIT_FILE
        atomic_write_bytes(out_dir / name, payload)
        print(f"latency NOT attached; wrote {name} only (report.json, report.md and "
              f"{LATENCY_FILE} are unchanged). Reasons:")  # fmt: skip
        for problem in problems:
            print(f"    - {problem}")
        if limit is not None:
            return EXIT_ATTACHED
        other = set(problems) - set(_validity_messages(result, committed))
        if other:
            print(f"not attachable for reasons other than validity (exit {EXIT_UNFIT})")
            return EXIT_UNFIT
        print(f"invalid measurement only (exit {EXIT_INVALID}): the run may be repeated")
        return EXIT_INVALID
    attached = _attached_latency(out_dir)
    valid_attached = attached_valid_profiles(attached, committed)
    if valid_attached and supersede_reason is None:
        print(f"latency NOT attached and nothing written: {_refusal(valid_attached)}")
        return EXIT_REFUSED
    if attached:
        if valid_attached:
            archive = _next_superseded(out_dir)
            result = {
                name: (
                    {
                        **cast("Mapping[str, Any]", block),
                        "supersedes": archive.name,
                        "supersede_reason": supersede_reason,
                    }
                    if isinstance(block, Mapping)
                    else block
                )
                for name, block in result.items()
            }
            payload = (canonical_json(dict(result), indent=1) + "\n").encode()
        else:
            archive = _replaced_path(out_dir, now())
        atomic_write_bytes(archive, (canonical_json(attached, indent=1) + "\n").encode())
        print(f"the attached latency section is kept as {archive.name}")
    atomic_write_bytes(out_dir / LATENCY_FILE, payload)
    if report is not None:
        report["latency"] = dict(result)
        validate_report(report)
        atomic_write_bytes(report_path, (canonical_json(report, indent=1) + "\n").encode())
        atomic_write_bytes(out_dir / MD_FILE, render_markdown(report).encode("utf-8"))
        print("latency attached to report.json")
    return EXIT_ATTACHED


def run_latency(
    args: argparse.Namespace,
    *,
    load: Callable[[], float] = load_avg_1min,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    tick_source: Callable[[], TickSource | None] = default_tick_source,
    process_check: Callable[[], bool] | None = None,
    lock_check: Callable[[], bool] = heavy_lock_held_by_parent,
) -> int:
    """The latency protocol.

    ``load`` / ``clock`` / ``sleep`` drive the waits; ``tick_source`` (the host CPU sampler),
    ``process_check`` (an excluded process runs; default ``pgrep -f`` over the committed patterns)
    and ``lock_check`` (the run holds its own heavy lock) drive the ``adr-0020-v1`` preconditions.
    All are injected by the tests.
    """
    from robosearch.ltr._collect.config import load_collect_config
    from robosearch.ltr._eval.stack import open_eval_stack
    from robosearch.ltr._labels.tier1_config import load_tier1_config
    from robosearch.ltr._labels.tier1_table import load_corpus_table
    from robosearch.ltr.evaluation import omp_guard
    from robosearch.ltr.feature_logger import FeatureLogger
    from robosearch.ltr.ranker import LTRReranker, RankerConfig
    from robosearch.storage.lake_paths import LakePaths

    omp_guard()
    cfg = load_eval_config(args.config)
    cfg_path = Path(args.config) if args.config else default_eval_config_path()
    settings = resolve_settings(args.data_dir)
    data_dir = Path(settings.data_dir)
    collect_cfg = load_collect_config(resolve_collect_config(cfg, cfg_path))
    tier1_cfg = load_tier1_config()
    t1dir = load_tier1_dir(
        data_dir / collect_cfg.labels_root,
        collect_cfg.corpus,
        args.tier1_version or cfg.inputs.tier1_version,
    )
    tier1 = sorted((q for q in t1dir.qrels.queries if q.split == "test"), key=lambda q: q.query_id)
    tier2 = load_tier2(data_dir, cfg.inputs.tier2)
    lake = LakePaths.from_settings(settings)
    table = load_corpus_table(
        lake, collect_cfg.corpus, phase_min_overlap_frac=tier1_cfg.phase_min_overlap_frac
    )
    models_root = Path(args.model_root) if args.model_root else Path(settings.models_dir)
    ship = load_ship_config() if cfg.g3_rule == RULE_REV1 else None
    models = resolve_models(list(RankingProfile), models_root, None, selection="served", ship=ship)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else data_dir / cfg.inputs.out_root / (args.run_id or "latency")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = args.limit_per_profile
    reason = _supersede_reason(args)
    if limit is None and args.config:
        committed_lat = load_eval_config().latency
        if cfg.latency != committed_lat:
            print(
                "latency run refused, nothing measured: --config changes the latency settings; "
                "a run that may be attached uses the committed configs/ltr/eval.yaml latency block "
                f"(exit {EXIT_UNFIT})"
            )
            return EXIT_UNFIT
    # refuse before the stack opens: a valid attached block needs a reason (ADR-0020 item 6)
    if limit is None and reason is None:
        valid = attached_valid_profiles(_attached_latency(out_dir), load_eval_config())
        if valid:
            print(f"latency run refused, nothing measured: {_refusal(valid)}")
            return EXIT_REFUSED
    lat = cfg.latency
    v1 = lat.validity_rule == VALIDITY_V1
    patterns = tuple(lat.host_cpu.excluded_process_patterns)
    seen = process_check if process_check is not None else (lambda: process_seen(patterns))
    sampler = tick_source() if v1 else None
    lock_at_start = lock_check() if v1 else False
    if v1 and not lock_at_start:
        print("the heavy lock is not held by this run's parent: every block will be invalid")
    if v1 and sampler is None:
        print("no host CPU sampler on this platform: every block will be invalid")

    stack = open_eval_stack(
        settings,
        collect_cfg,
        device=settings.device,
        cache=VectorCache(),
        replay=False,
        episode_ids=table.episodes,
    )
    logger = FeatureLogger(out_dir / ("latency_logs" if limit is None else "latency_logs.limited"))
    promoted = {p.value for p, r in models.items() if getattr(r, "promoted_fallback", False)}
    fallback = frozenset[str]() if ship is None else ship.fallback - promoted
    ship_sha = None if ship is None else ship_config_sha256(ship)
    ltr = LTRReranker(
        models=served_models(models, fallback),
        logger=logger,
        config=RankerConfig(log_only=False, on_missing_model="rrf"),
    )
    try:
        omp_guard()
        orch_ltr = stack.make_orchestrator(ltr, replay=False)
        orch_id = stack.make_orchestrator(IdentityReranker(), replay=False)
        cold_dtw = make_dtw_attach(workers=settings.workers)
        orch_cold = stack.make_orchestrator(IdentityReranker(), replay=False, dtw=cold_dtw)
        top_k = cfg.latency.production_top_k
        result: dict[str, Any] = {}
        for profile in RankingProfile:
            t1q = [q for q in tier1 if q.profile is profile]
            # the quality run's rule (shared code): an unplannable query is skipped and counted
            t1q, plan_dropped = split_plannable(stack, t1q)
            n_plan_error = len(plan_dropped)
            t2q = [q for q in tier2.queries if q.profile == profile.value]
            if limit is not None:
                t1q, t2q = t1q[:limit], t2q[:limit]
            target = cfg.targets.latency_p95_ms.get(profile.value)
            dtw_profile = profile is RankingProfile.sensor_anomaly_debug

            def build(
                o: SearchOrchestrator,
                t1: list[LabeledQuery] = t1q,
                t2: list[Tier2Query] = t2q,
            ) -> list[TimedQuery]:
                return [_tier1_runner(stack, o, q, top_k) for q in t1] + [
                    _tier2_runner(o, stack.router, q.query_id, q.text, q.profile, top_k) for q in t2
                ]

            fields: dict[str, Any] | None = None
            if v1:
                pre = wait_for_preconditions(
                    lat,
                    sampler=sampler,
                    clock=clock,
                    sleep=sleep,
                    process_check=seen,
                    lock_check=(lambda: lock_at_start and lock_check()),
                )
                fields = precondition_fields(
                    pre, lock_ok_at_start=lock_at_start, n_cpu=os.cpu_count(), host_cpu=lat.host_cpu
                )
                wait_sec, settled = pre.wait_sec, pre.settled
                start = load()  # recorded only under adr-0020-v1
                if not settled:
                    mean = None if pre.stats is None else pre.stats.mean
                    print(
                        f"{profile.value}: the preconditions did not hold within "
                        f"{wait_sec:.0f} s (lock ok {pre.heavy_lock_holder_ok}, pytest seen "
                        f"{pre.pytest_seen}, host busy mean {mean}, limit "
                        f"{lat.host_cpu.max_host_busy_mean})",
                        flush=True,
                    )
            else:
                settle = wait_for_settle(
                    lat.max_load_avg_start,
                    lat.settle_max_wait_sec,
                    lat.settle_poll_sec,
                    load=load,
                    clock=clock,
                    sleep=sleep,
                )
                wait_sec, settled = settle.wait_sec, settle.settled
                start = load()  # sampled after the wait; the validity rule reads this value only
                if not settled:
                    print(
                        f"{profile.value}: the load did not settle within {wait_sec:.0f} s "
                        f"(now {start:.2f}, limit {lat.max_load_avg_start})",
                        flush=True,
                    )
            # from here on nothing is sampled or checked until the next profile's wait
            block = measure_profile(
                build(orch_ltr),
                cfg,
                dtw_profile=dtw_profile,
                target_ms=target,
                load_avg_start=start,
                load_avg_end=load,
                preconditions=fields,
            )
            ident = measure_profile(
                build(orch_id),
                cfg,
                dtw_profile=dtw_profile,
                target_ms=None,
                load_avg_start=start,
                load_avg_end=load,
                preconditions=fields,
            )
            block["identity_rerank_p95"] = ident.get("p95")
            block["identity_stages_p95"] = ident.get("stages_p95")
            block.update(block_provenance(profile, models, fallback, ship_sha, limit))
            block["settle_wait_sec"] = wait_sec
            block["settled"] = settled
            block["device"] = str(settings.device)
            block["n_plan_error_skipped"] = n_plan_error
            if dtw_profile:
                cold: list[float] = []
                for q in build(orch_cold):
                    resp = q.run()
                    if (
                        resp.context.ts_query_waveform is not None
                        and resp.n_fused >= cfg.latency.dtw_min_candidates
                    ):
                        cold.append(resp.timings.dtw_ms)
                block["dtw_cold_p95_ms"] = p95(cold, cfg.latency.percentile_method)
                warm = block.get("dtw_p95_ms")
                block["dtw_status"] = (
                    "not_evaluable"
                    if warm is None or not block["latency_valid"]
                    else ("met" if warm < cfg.targets.dtw_p95_ms else "not_met")
                )
                block["dtw_target_ms"] = cfg.targets.dtw_p95_ms
            result[profile.value] = block
            print(f"{profile.value}: p95 {block.get('p95')} ms ({block['status']})", flush=True)
    finally:
        ltr.close()
        logger.close()
        stack.close()
    code = write_latency_outputs(out_dir, result, limit=limit, supersede_reason=reason)
    print(f"stage columns: {', '.join(STAGES)}")
    return code


def _supersede_reason(args: argparse.Namespace) -> str | None:
    """``--supersede-reason`` (absent in older callers); a blank reason is a usage error."""
    raw: object = getattr(args, "supersede_reason", None)
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        raise SystemExit("--supersede-reason needs a non-empty reason")
    return text
