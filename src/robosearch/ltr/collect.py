"""Training-frame collection (CLAUDE.md 3.2 step 4, 4.6; task P3-16).

Runs labeled Tier 1 queries through the REAL search stack with the L5 reranker in LOG-ONLY mode
(the RRF order is served; features of ALL fused candidates are logged with ``rank_pre`` = RRF
position), joins the logged features with the Tier 1 grades and writes one ``TrainingSet`` per
profile::

    prepare_tier1(settings, cfg)            -> Tier 1 queries + qrels of the corpus (created once)
    load_pinned_tier1(settings, cfg, ver)   -> ONE existing Tier 1 version (never created)
    collect_frames(cfg=..., tier1_version=ver) -> collect (resumable) -> join -> verify -> write
    verify_frames(...)                      -> parity replay + join / coverage / leak checks
    load_frames(directory)                  -> the written sets, sha256 and fingerprint verified

A collection run takes an EXPLICIT Tier 1 version (``tier1_version=`` / ``--tier1-version``;
ADR-0019 D-6, D-8): an unpinned, floating ("latest") or missing version is refused before any stack
is opened, and the run never lists the labels directory, never picks the newest version and never
creates one (``tier1`` is the separate, explicit creation command).

Orchestrator call per query kind, join semantics (seed episode and foreign split DROPPED and
counted,
label = Tier 1 total function), durability protocol and file layout are documented in
``ltr/_collect/calls.py``, ``run.py`` and ``frames.py``. Heavy: opens ``data/index/<name>`` with its
EXCLUSIVE writer lock and loads the query-side embedders, so the real run goes through the heavy
lock::

    uv run --no-sync python scripts/heavy_lock.py --timeout 1800 --label p3-16-collect -- \\
        env ROBOSEARCH_WORKERS=2 HF_HUB_OFFLINE=1 \\
        uv run --no-sync python -m robosearch.ltr.collect run --tier1-version <version> \\
        [--limit-per-profile 5]

Layering: imports L1, L2, L4 and L5 siblings; never ``api``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from robosearch.ltr._collect.calls import plan_call
from robosearch.ltr._collect.config import (
    CollectConfig,
    CollectConfigError,
    config_sha256,
    identity_sha256,
    load_collect_config,
)
from robosearch.ltr._collect.frames import (
    BuiltFrames,
    FramesError,
    JoinedQuery,
    ProfileMismatchError,
    UnknownQueryError,
    build_training_sets,
    frames_version,
    join_frame,
    load_frames,
    write_frames,
)
from robosearch.ltr._collect.journal import (
    Journal,
    JournalEntry,
    RunDescriptor,
    RunMismatchError,
)
from robosearch.ltr._collect.pin import Tier1PinError, validate_pin
from robosearch.ltr._collect.pin import load_pinned_tier1 as _read_pinned_tier1
from robosearch.ltr._collect.run import (
    CollectError,
    CollectReport,
    collect,
    finished_queries,
    logged_row_counts,
)
from robosearch.ltr._collect.stack import Stack, StackLike, open_stack
from robosearch.ltr._collect.tier1 import Tier1Dir, ensure_tier1, tier1_version
from robosearch.ltr._collect.verify import VerificationError, VerifyReport, verify_frames
from robosearch.ltr._collect.video_legs import (
    VideoLegsConfig,
    default_video_legs,
    video_legs_sha256,
)
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_config import Tier1Config, load_tier1_config
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._labels.tier1_table import load_corpus_table
from robosearch.ltr.feature_logger import iter_training_frames
from robosearch.schemas import RankingProfile, feature_spec_hash
from robosearch.settings import Settings, get_settings
from robosearch.storage.lake_paths import LakePaths

__all__ = [
    "BuiltFrames",
    "CollectConfig",
    "CollectConfigError",
    "CollectError",
    "CollectReport",
    "CollectResult",
    "FramesError",
    "JoinedQuery",
    "Journal",
    "JournalEntry",
    "ProfileMismatchError",
    "RunDescriptor",
    "RunMismatchError",
    "Stack",
    "StackLike",
    "Tier1Dir",
    "Tier1PinError",
    "UnknownQueryError",
    "VerificationError",
    "VerifyReport",
    "build_training_sets",
    "collect",
    "collect_frames",
    "config_sha256",
    "ensure_tier1",
    "finished_queries",
    "frames_version",
    "join_frame",
    "load_collect_config",
    "load_frames",
    "load_pinned_tier1",
    "logged_row_counts",
    "main",
    "open_stack",
    "plan_call",
    "prepare_tier1",
    "select_queries",
    "tier1_version",
    "validate_pin",
    "verify_frames",
    "write_frames",
]


@dataclass(frozen=True, slots=True, eq=False)
class CollectResult:
    """The outcome of :func:`collect_frames`."""

    run_id: str
    frames_version: str
    frames_dir: Path
    log_root: Path
    report: CollectReport
    verify: VerifyReport
    built: BuiltFrames
    manifest: dict[str, Any]


def prepare_tier1(
    settings: Settings, cfg: CollectConfig, t1cfg: Tier1Config | None = None
) -> tuple[Tier1Dir, tuple[str, ...]]:
    """Generate (or read back) the corpus' Tier 1 qrels; also returns the corpus' episode ids."""
    t1 = t1cfg or load_tier1_config()
    table = load_corpus_table(
        LakePaths.from_settings(settings),
        cfg.corpus,
        phase_min_overlap_frac=t1.phase_min_overlap_frac,
    )
    per_profile = {p: cfg.queries_per_profile for p in RankingProfile}
    tier1 = ensure_tier1(
        table,
        settings.data_dir / cfg.labels_root,
        seed=cfg.seed,
        cfg=t1,
        per_profile=per_profile,
    )
    return tier1, tuple(table.episodes)


def load_pinned_tier1(settings: Settings, cfg: CollectConfig, version: str) -> Tier1Dir:
    """The existing Tier 1 version ``version`` of ``cfg.corpus`` (read only, see ``pin``)."""
    return _read_pinned_tier1(settings.data_dir / cfg.labels_root, cfg.corpus, version)


def _pinned_episode_ids(
    settings: Settings, cfg: CollectConfig, tier1: Tier1Dir, t1cfg: Tier1Config | None = None
) -> tuple[str, ...]:
    """Episode ids of the corpus (DTW prewarm); the lake must be the one the version labelled."""
    t1 = t1cfg or load_tier1_config()
    table = load_corpus_table(
        LakePaths.from_settings(settings),
        cfg.corpus,
        phase_min_overlap_frac=t1.phase_min_overlap_frac,
    )
    if table.fingerprint != tier1.qrels.fingerprint:
        raise Tier1PinError(
            f"Tier 1 version {tier1.version} was labelled on another state of corpus "
            f"{cfg.corpus!r} (fingerprint differs from the annotated lake)"
        )
    return tuple(table.episodes)


def select_queries(qrels: Qrels, limit_per_profile: int | None = None) -> list[LabeledQuery]:
    """The queries to collect: all, or the first ``limit_per_profile`` (by ordinal) of each
    profile."""
    out: list[LabeledQuery] = []
    for profile in RankingProfile:
        mine = sorted(
            (q for q in qrels.queries if q.profile is profile),
            key=lambda q: (q.ordinal, q.query_id),
        )
        out.extend(mine if limit_per_profile is None else mine[:limit_per_profile])
    return out


def _stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"n": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": float(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "sum": float(arr.sum()),
    }


def collect_frames(
    *,
    cfg: CollectConfig | None = None,
    settings: Settings | None = None,
    run_id: str | None = None,
    limit_per_profile: int | None = None,
    version: str | None = None,
    tier1_version: str | None = None,
    tier1: Tier1Dir | None = None,
    stack: StackLike | None = None,
    episode_ids: Sequence[str] = (),
    frames_root: Path | None = None,
    logs_root: Path | None = None,
    progress: Callable[[int, int, JournalEntry], None] | None = None,
    video_legs: VideoLegsConfig | None = None,
) -> CollectResult:
    """Collect (resumable), join, verify and write the training frames of one run.

    ``video_legs`` (default: ``configs/ltr/video_legs.yaml``) adds the text-to-video query legs to
    the text queries of its profiles (B-30). When active it is part of the run identity: the default
    run id and the frames version carry its hash, a resume with other legs is refused, and the
    manifest records it.

    ``tier1_version`` PINS the Tier 1 version (an existing directory under
    ``<labels_root>/<corpus>/``; read back, never created, never "the newest"). Without it (and
    without an injected ``tier1``) the run is refused with :class:`Tier1PinError` before anything is
    opened or written.

    ``limit_per_profile`` collects only the first N queries of each profile (a pilot). ``version``
    overrides the frames version (default: a function of the qrels, the selected queries and the
    config). ``tier1`` / ``stack`` / ``frames_root`` / ``logs_root`` are injection points for
    tests; the real stack is opened by default.
    Raises :class:`VerificationError` (nothing is written) when a check fails and
    :class:`CollectError` when rows are not durable or too many queries had to be excluded.
    """
    cfg = cfg or load_collect_config()
    settings = settings or get_settings()
    t_total = time.perf_counter()
    timings: dict[str, float] = {}
    if tier1 is None:
        if tier1_version is None:
            raise Tier1PinError(
                "the Tier 1 version is not pinned: pass tier1_version / --tier1-version "
                "(a collection run never follows the newest version)"
            )
        t0 = time.perf_counter()
        tier1 = load_pinned_tier1(settings, cfg, tier1_version)
        if stack is None and not episode_ids:
            episode_ids = _pinned_episode_ids(settings, cfg, tier1)
        timings["tier1_sec"] = time.perf_counter() - t0
    elif tier1_version is not None and tier1.version != validate_pin(tier1_version):
        raise Tier1PinError("tier1_version differs from the Tier 1 directory that was passed")
    qrels = tier1.qrels
    queries = select_queries(qrels, limit_per_profile)
    if not queries:
        raise CollectError("no query selected")
    selected = [q.query_id for q in queries]
    legs = video_legs if video_legs is not None else default_video_legs()
    legs_sha = video_legs_sha256(legs) if legs.active else None
    tag = "" if legs_sha is None else f"-vl{legs_sha[:8]}"
    rid = run_id or (
        f"{tier1.version}{tag}"
        if limit_per_profile is None
        else f"{tier1.version}{tag}-pilot{limit_per_profile}"
    )
    own_stack = stack is None
    if stack is None:
        t0 = time.perf_counter()
        base = logs_root if logs_root is not None else settings.data_dir / cfg.log_root
        stack = open_stack(settings, cfg, base / rid, episode_ids=episode_ids)
        timings["open_stack_sec"] = time.perf_counter() - t0
    try:
        return _run(
            cfg, settings, stack, tier1, queries, selected, rid, limit_per_profile, version,
            frames_root, progress, timings, t_total, legs, legs_sha,
        )  # fmt: skip
    finally:
        if own_stack:
            stack.close()
        else:
            stack.close_logging()


def _run(
    cfg: CollectConfig,
    settings: Settings,
    stack: StackLike,
    tier1: Tier1Dir,
    queries: list[LabeledQuery],
    selected: list[str],
    rid: str,
    limit_per_profile: int | None,
    version: str | None,
    frames_root: Path | None,
    progress: Callable[[int, int, JournalEntry], None] | None,
    timings: dict[str, float],
    t_total: float,
    legs: VideoLegsConfig,
    legs_sha: str | None,
) -> CollectResult:
    qrels = tier1.qrels
    log_root = stack.log_root
    descriptor = RunDescriptor(
        run_id=rid,
        corpus=cfg.corpus,
        qrels_version=tier1.version,
        qrels_manifest_sha256=tier1.manifest_sha256,
        feature_spec_hash=feature_spec_hash(),
        config_sha256=identity_sha256(cfg, legs_sha),
    )
    maker = stack.waveform_maker
    report = collect(
        queries,
        orchestrator=stack.orchestrator,
        reranker=stack.reranker,
        logger=stack.logger,
        plan_of=lambda q: plan_call(
            q, router=stack.router, similar=stack.similar, waveform_maker=maker, video_legs=legs
        ),
        root=log_root,
        descriptor=descriptor,
        checkpoint_every=cfg.checkpoint_every,
        flush_timeout_sec=cfg.flush_timeout_sec,
        progress=progress,
    )
    timings["collect_sec"] = report.seconds
    stack.close_logging()  # reranker first (flushes pending rows), then the logger
    lstats = stack.logger.stats
    if lstats.dropped or lstats.errors:
        raise CollectError(
            f"the feature logger lost rows (dropped={lstats.dropped}, errors={lstats.errors}); "
            "re-run to resume"
        )

    # -- exclusions: queries without a usable candidate list (reported, never silent)
    journal = Journal(log_root).read()
    exclusions: dict[str, list[str]] = {
        "error": [],
        "no_candidates": [],
        "unsearchable_query": [],
        "not_run": [],
    }
    ok: list[str] = []
    for qid in selected:
        entry = journal.get(qid)
        if entry is None:
            exclusions["not_run"].append(qid)
        elif entry.status == "ok":
            ok.append(qid)
        elif entry.status == "empty":
            exclusions["no_candidates"].append(qid)
        elif entry.status == "skipped":
            exclusions["unsearchable_query"].append(qid)
        else:
            exclusions["error"].append(qid)

    t0 = time.perf_counter()
    frames = list(iter_training_frames(log_root, query_ids=ok))
    built = build_training_sets(frames, qrels, selection=ok)
    timings["build_sec"] = time.perf_counter() - t0
    exclusions["all_candidates_dropped"] = sorted(
        q for q, jq in built.joined.items() if not jq.kept
    )
    unlogged = sorted(set(ok) - set(built.joined))
    if unlogged:
        exclusions["error"].extend(unlogged)
    excluded = {q for ids in exclusions.values() for q in ids}
    expected = [q for q in selected if q not in excluded]
    if limit_per_profile is None:  # a pilot is a smoke test: its exclusions are only listed
        _guard_exclusions(cfg, queries, excluded)

    t0 = time.perf_counter()
    rep = cfg.replay
    verified = verify_frames(
        built.sets,
        qrels,
        log_root=log_root,
        fetch=stack.fetch,
        selection=expected,
        sample_rows=rep.sample_rows,
        sample_queries=rep.sample_queries,
        seed=rep.seed,
        tolerance=rep.tolerance,
        strict=True,
    )
    timings["verify_sec"] = time.perf_counter() - t0

    per_profile_seconds: dict[str, list[float]] = {p.value: [] for p in RankingProfile}
    per_route: dict[str, int] = {}
    for q in queries:
        entry = journal.get(q.query_id)
        if entry is not None:
            per_profile_seconds[q.profile.value].append(entry.seconds)
            per_route[entry.route] = per_route.get(entry.route, 0) + 1
    timings["total_sec"] = time.perf_counter() - t_total
    cfg_fingerprint = config_sha256(cfg)
    if legs_sha is not None:  # frames of other legs are another version (identity unchanged if off)
        cfg_fingerprint = hashlib.sha256(f"{cfg_fingerprint}|{legs_sha}".encode()).hexdigest()
    fversion = version or frames_version(tier1.version, selected, cfg_fingerprint)
    manifest_extra: dict[str, Any] = {
        "run_id": rid,
        "collection_log_root": f"{cfg.log_root}/{rid}",
        "mode": "log_only (RRF order served; features of all fused candidates logged)",
        "pilot_limit_per_profile": limit_per_profile,
        "qrels": {
            "version": tier1.version,
            "manifest_sha256": tier1.manifest_sha256,
            "seed": qrels.seed,
            "tier1_config_sha256": qrels.config_sha256,
            "corpus_fingerprint": qrels.fingerprint,
            "per_profile_queries": {p: s.n_queries for p, s in sorted(qrels.stats.items())},
            "pinned": True,
            **(
                {"augmentation": tier1.manifest["augmentation"]}
                if "augmentation" in tier1.manifest
                else {}
            ),
        },
        "collect_config_sha256": config_sha256(cfg),
        "video_legs": {
            "active": legs_sha is not None,
            "sha256": legs_sha,
            "profiles": [p.value for p in legs.profiles] if legs_sha is not None else [],
            "keys": [k.value for k in legs.keys] if legs_sha is not None else [],
        },
        "recall_settings": stack.recall_settings(),
        "queries": {
            "selected": len(selected),
            "used": len(expected),
            "excluded": {k: v for k, v in exclusions.items() if v},
            "routes": dict(sorted(per_route.items())),
        },
        "collect": {
            "resumed_log_root": report.resumed_log_root,
            "run_now": report.n_run,
            "resumed": report.n_resumed,
            "ok": report.n_ok,
            "empty": report.n_empty,
            "skipped": report.n_skipped,
            "error": report.n_error,
        },
        "reranker_stats": _as_dict(stack.reranker.stats),
        "logger_stats": _as_dict(lstats),
        "query_seconds": {p: _stats(v) for p, v in per_profile_seconds.items()},
        "timings_sec": {k: round(v, 3) for k, v in timings.items()},
        "verify": verified.to_json(),
    }
    root = frames_root if frames_root is not None else settings.data_dir / cfg.frames_root
    target = write_frames(root, cfg.corpus, fversion, built, manifest_extra)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    return CollectResult(
        run_id=rid,
        frames_version=fversion,
        frames_dir=target,
        log_root=log_root,
        report=report,
        verify=verified,
        built=built,
        manifest=manifest,
    )


def _as_dict(obj: object) -> dict[str, int]:
    import dataclasses

    return {k: int(v) for k, v in dataclasses.asdict(obj).items()}  # type: ignore[call-overload]


def _guard_exclusions(
    cfg: CollectConfig, queries: Sequence[LabeledQuery], excluded: set[str]
) -> None:
    for profile in RankingProfile:
        mine = [q.query_id for q in queries if q.profile is profile]
        if not mine:
            continue
        share = sum(1 for q in mine if q in excluded) / len(mine)
        if share > cfg.max_excluded_share:
            raise CollectError(
                f"{share:.0%} of the {profile.value} queries have no usable candidate list "
                f"(limit {cfg.max_excluded_share:.0%}); see the journal of the run"
            )


# ------------------------------------------------------------------------------------ CLI
def _print_result(result: CollectResult) -> None:
    m = result.manifest
    print(f"run_id: {result.run_id}")
    print(f"frames: {result.frames_version}")
    r = result.report  # THIS invocation (the manifest of an existing version is never rewritten)
    print(
        f"collect (this run): ok={r.n_ok} empty={r.n_empty} skipped={r.n_skipped} "
        f"error={r.n_error} resumed={r.n_resumed} run_now={r.n_run} sec={r.seconds:.1f}"
    )
    v = result.verify
    print(
        f"verify_frames: ok={v.ok} replay_rows={v.replay_rows} replay_queries={v.replay_queries} "
        f"max_deviation={v.max_deviation:.3g} worst={v.worst_feature or '-'}"
    )
    header = (
        "profile", "queries", "with_pos", "share", "rows", "pos_rows", "dtw_share",
        "dropped_seed", "dropped_foreign", "file_bytes",
    )  # fmt: skip
    print(" | ".join(header))
    for profile in RankingProfile:
        entry = m["profiles"].get(profile.value, {})
        cov = v.coverage.get(profile.value, {})
        size = entry.get("file", {}).get("bytes", 0)
        dtw = cov.get("has_dtw_share", float("nan"))
        print(
            " | ".join(
                str(x)
                for x in (
                    profile.value,
                    cov.get("queries", 0),
                    cov.get("queries_with_positive", 0),
                    f"{cov.get('share_with_positive', 0.0):.2f}",
                    cov.get("rows", 0),
                    cov.get("positive_rows", 0),
                    "nan" if math.isnan(dtw) else f"{dtw:.2f}",
                    entry.get("dropped_seed", 0),
                    entry.get("dropped_foreign", 0),
                    size,
                )
            )
        )
    print("excluded:", json.dumps(m["queries"]["excluded"])[:2000])


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    """``python -m robosearch.ltr.collect {tier1|run} ...`` (see the module docstring).

    ``run`` needs ``--tier1-version``; a floating, empty or missing version is refused (exit 2)
    before anything is opened. ``settings`` is an injection point for tests.
    """
    parser = argparse.ArgumentParser(prog="robosearch.ltr.collect")
    parser.add_argument("--config", type=Path, default=None, help="collect.yaml override")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tier1", help="create (or read back) the Tier 1 queries and qrels only")
    run = sub.add_parser("run", help="collect, join, verify and write the frames")
    run.add_argument(
        "--limit-per-profile", type=int, default=None, help="pilot: first N per profile"
    )
    run.add_argument("--run-id", default=None)
    run.add_argument("--version", default=None, help="frames version override")
    run.add_argument(
        "--tier1-version",
        required=True,
        help="the EXISTING Tier 1 version to collect (explicit; never the newest)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_collect_config(args.config)
    settings = settings or get_settings()
    if args.command == "tier1":
        tier1, _ = prepare_tier1(settings, cfg)
        print(f"tier1 version: {tier1.version} created={tier1.created}")
        for name, st in sorted(tier1.qrels.stats.items()):
            print(f"  {name}: queries={st.n_queries} pairs={st.pairs} positives={st.positives}")
        return 0

    def show(i: int, n: int, entry: JournalEntry) -> None:
        if i % 20 == 0 or i == n or entry.status != "ok":
            print(
                f"[{i}/{n}] {entry.profile} {entry.route} {entry.status} "
                f"n={entry.n_candidates} {entry.seconds:.2f}s",
                flush=True,
            )

    try:
        result = collect_frames(
            cfg=cfg,
            settings=settings,
            run_id=args.run_id,
            limit_per_profile=args.limit_per_profile,
            version=args.version,
            tier1_version=args.tier1_version,
            progress=show,
        )
    except Tier1PinError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    _print_result(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
