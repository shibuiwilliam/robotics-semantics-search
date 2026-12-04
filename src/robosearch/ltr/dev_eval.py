"""Development tooling of the second Phase 4 iteration (ADR-0019 D-5, D-6, D-9; task P4-14 WP-2).

CLI::

    python -m robosearch.ltr.dev_eval ja-select     --tier1-version V --index-name I
    python -m robosearch.ltr.dev_eval ja-confirm    --tier1-version V --index-name I
                                                    --selection-report F
    python -m robosearch.ltr.dev_eval augment-adopt --tier1-version V-aug<8> --index-name I
                                                    --aug-candidate D --aug-masked D
                                                    --without-candidate D
    python -m robosearch.ltr.dev_eval criteria      --tier1-version V --index-name I
                                                    --candidate D [--masked D] [--null-dir D]
    python -m robosearch.ltr.dev_eval breakdown     --fold {train,val} --tier1-version V
                                                    --index-name I [--candidate D]
    python -m robosearch.ltr.dev_eval null-pass-share --tier1-version V --index-name I
                                                    --candidate D [--null-dir D]
    python -m robosearch.ltr.dev_eval record-defect --kind ja-confirm --note TEXT
    python -m robosearch.ltr.dev_eval ledger

``ja-select`` scores the TRAIN fold; every command that scores the VAL fold (``ja-confirm`` once,
``augment-adopt`` once, ``criteria``, ``breakdown --fold val``, ``null-pass-share``) appends a
record to the dev ledger BEFORE scoring and prints the number of val evaluations so far. A second
``ja-confirm`` or ``augment-adopt`` needs a recorded defect (``record-defect``). The test split,
any Tier 2 data, the gate corpora, the original index name ``bench-medium`` (only clones
``bench-medium-i<N>`` may be opened: opening takes the writer lock) and unpinned or floating
Tier 1 versions are refused. Every path argument is checked as written and RESOLVED (symlinks,
``..``) against the protected directories of the data directory. Reports go to ``--report-dir``
(default ``<data_dir>/reports/p4-iter2``) as ``<kind>-<digest12>.json`` with a deterministic
digest; ``<report-dir>/dev_ledger.jsonl`` is the append-only ledger. A report directory whose
ledger is empty is refused for a val evaluation (and a defect) while another dev ledger under
``<data_dir>/reports`` (and, with ``--data-dir``, the default data directory's ``reports``)
already counts val evaluations: the count cannot be reset by changing ``--report-dir``.

Real runs hold the exclusive index lock and load embedders, so they go through the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 --label p4-iter2-ja-select -- \\
        env ROBOSEARCH_WORKERS=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \\
        uv run --no-sync python -m robosearch.ltr.dev_eval ja-select ...

Exit codes: 0 done (a "no fix" or a failed criterion is data), 2 refused or unusable input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from robosearch.ltr._dev.data import PinnedQrels, load_pinned_qrels
from robosearch.ltr._dev.guards import (
    DEV_CORPUS,
    DevInputError,
    check_corpus,
    check_fold,
    check_index_name,
    check_no_protected_path,
    check_profile,
    check_version,
)
from robosearch.ltr._dev.ja import ja_confirm, ja_select
from robosearch.ltr._dev.ledger import VAL_KINDS, DevLedger
from robosearch.ltr._dev.models import CandidateScorers, augment_adopt, breakdown, criteria
from robosearch.ltr._dev.report import make_report, render_text, write_report
from robosearch.ltr._dev.stacks import StackProvider
from robosearch.schemas import RankingProfile

__all__ = ["main"]

DEFAULT_REPORT_SUBDIR = "reports/p4-iter2"


# ------------------------------------------------------------------------------------ seams
def _settings(data_dir: str | None) -> Any:
    from robosearch.settings import Settings, get_settings

    base = get_settings()
    return base if data_dir is None else Settings(data_dir=Path(data_dir), workers=base.workers)


def _require_omp() -> None:
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise DevInputError(
            "OMP_NUM_THREADS must be 1 when torch and LightGBM share a process (finding F2: "
            "segfault otherwise); re-run with `env OMP_NUM_THREADS=1 ...`"
        )


def _load_qrels(args: argparse.Namespace, settings: Any) -> PinnedQrels:
    root = Path(args.labels_root) if args.labels_root else Path(settings.data_dir) / "labels/tier1"
    return load_pinned_qrels(root, args.corpus, args.tier1_version)


def _open_provider(args: argparse.Namespace, settings: Any) -> StackProvider:
    from robosearch.ltr._collect.config import load_collect_config
    from robosearch.ltr._dev.stacks import open_real_provider
    from robosearch.search._orchestrator.config import load_profiles_config
    from robosearch.search._router.config import load_router_config

    _require_omp()
    collect = load_collect_config().model_copy(update={"index_name": args.index_name})
    return open_real_provider(settings, collect, load_router_config(), load_profiles_config())


def _load_candidate(
    directory: str,
    masked: str | None,
    null_dir: str | None,
    settings: Any,
    profile: RankingProfile,
    *,
    with_nulls: bool,
) -> tuple[CandidateScorers, list[Any]]:
    from robosearch.ltr._dev.candidates import load_candidate

    return load_candidate(
        Path(directory),
        None if masked is None else Path(masked),
        None if null_dir is None else Path(null_dir),
        Path(settings.data_dir),
        profile,
        with_nulls=with_nulls,
    )


# ---------------------------------------------------------------------------------- plumbing
def _data_dir(settings: Any) -> Path:
    return Path(settings.data_dir)


def _report_dir(args: argparse.Namespace, settings: Any) -> Path:
    """The checked report directory, RESOLVED (what was checked is what is written)."""
    data_dir = _data_dir(settings)
    path = Path(args.report_dir) if args.report_dir else data_dir / DEFAULT_REPORT_SUBDIR
    check_no_protected_path(path, data_dir=data_dir)
    return path.expanduser().resolve()


def _ledger_roots(args: argparse.Namespace, settings: Any) -> list[Path]:
    """Where the other dev ledgers are looked for (see the module docstring)."""
    roots = [_data_dir(settings) / "reports"]
    if args.data_dir is not None:
        roots.append(_data_dir(_settings(None)) / "reports")
    return roots


def _open_ledger(
    args: argparse.Namespace, settings: Any, directory: Path, kind: str | None
) -> DevLedger:
    """The report directory's ledger with its peers; ``kind`` is prechecked (once-only kinds,
    continuity) BEFORE anything is opened."""
    ledger = DevLedger(directory, peer_roots=_ledger_roots(args, settings))
    if kind is not None:
        ledger.precheck(kind)
    return ledger


def _validate_common(
    args: argparse.Namespace,
    settings: Any,
    *,
    base_only: bool = False,
    augmented_only: bool = False,
) -> None:
    """Every refusal that needs no I/O, BEFORE anything is opened."""
    check_version(args.tier1_version, base_only=base_only, augmented_only=augmented_only)
    check_index_name(args.index_name)
    check_corpus(args.corpus)
    data_dir = _data_dir(settings)
    for value in (args.labels_root, args.report_dir):
        if value:
            check_no_protected_path(Path(value), data_dir=data_dir)


def _inputs(args: argparse.Namespace, pinned: PinnedQrels) -> dict[str, Any]:
    from robosearch.ltr._eval.config import eval_config_sha256, load_eval_config

    return {
        "tier1_version": pinned.version,
        "tier1_manifest_sha256": pinned.manifest_sha256,
        "index_name": args.index_name,
        "corpus": args.corpus,
        "eval_config_sha256": eval_config_sha256(load_eval_config()),
    }


def _progress(i: int, n: int, what: str) -> None:
    if i % 25 == 0 or i == n:
        print(f"[{i}/{n}] {what}", flush=True)


def _emit(kind: str, body: dict[str, Any], directory: Path, ledger: DevLedger | None) -> int:
    report = make_report(kind, body, ledger=None if ledger is None else ledger.summary())
    path = write_report(directory, report)
    print(render_text(report))
    print(f"report: {path.name}")
    return 0


def _cmd_ja_select(args: argparse.Namespace) -> int:
    from robosearch.ltr._eval.config import load_eval_config
    from robosearch.search._orchestrator.config import load_profiles_config
    from robosearch.search._router.config import load_router_config

    settings = _settings(args.data_dir)
    _validate_common(args, settings, base_only=True)
    directory = _report_dir(args, settings)
    pinned = _load_qrels(args, settings)
    provider = _open_provider(args, settings)
    try:
        body = ja_select(
            provider,
            qrels=pinned.qrels,
            cfg=load_eval_config(),
            inputs=_inputs(args, pinned),
            base_router=load_router_config(),
            base_profiles=load_profiles_config(),
            limit_per_profile=args.limit_per_profile,
            progress=_progress,
        )
    finally:
        provider.close()
    return _emit("ja-select", body, directory, None)


def _cmd_ja_confirm(args: argparse.Namespace) -> int:
    from robosearch.ltr._eval.config import load_eval_config
    from robosearch.search._orchestrator.config import load_profiles_config
    from robosearch.search._router.config import load_router_config

    settings = _settings(args.data_dir)
    _validate_common(args, settings, base_only=True)
    check_no_protected_path(Path(args.selection_report), data_dir=_data_dir(settings))
    directory = _report_dir(args, settings)
    ledger = _open_ledger(args, settings, directory, "ja-confirm")
    try:
        selection = json.loads(Path(args.selection_report).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DevInputError(f"the selection report cannot be read ({type(exc).__name__})") from None
    pinned = _load_qrels(args, settings)
    provider = _open_provider(args, settings)
    try:
        body = ja_confirm(
            provider,
            qrels=pinned.qrels,
            cfg=load_eval_config(),
            inputs=_inputs(args, pinned),
            selection=selection,
            ledger=ledger,
            base_router=load_router_config(),
            base_profiles=load_profiles_config(),
            progress=_progress,
        )
    finally:
        provider.close()
    return _emit("ja-confirm", body, directory, ledger)


def _cmd_augment_adopt(args: argparse.Namespace) -> int:
    from robosearch.ltr._eval.config import load_eval_config

    settings = _settings(args.data_dir)
    _validate_common(args, settings, augmented_only=True)
    profile = check_profile(args.profile)
    directory = _report_dir(args, settings)
    ledger = _open_ledger(args, settings, directory, "augment-adopt")
    pinned = _load_qrels(args, settings)
    aug, closers = _load_candidate(
        args.aug_candidate, args.aug_masked, None, settings, profile, with_nulls=False
    )
    without, closers2 = _load_candidate(
        args.without_candidate, None, None, settings, profile, with_nulls=False
    )
    provider = _open_provider(args, settings)
    try:
        body = augment_adopt(
            provider,
            qrels=pinned.qrels,
            cfg=load_eval_config(),
            profile=profile,
            aug_model=aug.model,
            aug_masked=aug.masked,
            without_model=without.model,
            inputs=_inputs(args, pinned),
            ledger=ledger,
            identity={"aug": dict(aug.identity), "without": dict(without.identity)},
            progress=_progress,
        )
    finally:
        provider.close()
        for c in [*closers, *closers2]:
            c.close()
    return _emit("augment-adopt", body, directory, ledger)


def _cmd_criteria(args: argparse.Namespace) -> int:
    from robosearch.ltr._eval.config import load_eval_config

    settings = _settings(args.data_dir)
    _validate_common(args, settings)
    profile = check_profile(args.profile)
    directory = _report_dir(args, settings)
    ledger = _open_ledger(args, settings, directory, "criteria")
    pinned = _load_qrels(args, settings)
    cand, closers = _load_candidate(
        args.candidate, args.masked, args.null_dir, settings, profile, with_nulls=True
    )
    provider = _open_provider(args, settings)
    try:
        body = criteria(
            provider,
            qrels=pinned.qrels,
            cfg=load_eval_config(),
            profile=profile,
            cand=cand,
            inputs=_inputs(args, pinned),
            ledger=ledger,
            progress=_progress,
        )
    finally:
        provider.close()
        for c in closers:
            c.close()
    return _emit("criteria", body, directory, ledger)


def _cmd_breakdown(args: argparse.Namespace) -> int:
    from robosearch.ltr._eval.config import load_eval_config

    fold = check_fold(args.fold)
    settings = _settings(args.data_dir)
    _validate_common(args, settings)
    profile = check_profile(args.profile) if args.candidate else None
    directory = _report_dir(args, settings)
    ledger = _open_ledger(args, settings, directory, "breakdown" if fold == "val" else None)
    pinned = _load_qrels(args, settings)
    cand: CandidateScorers | None = None
    closers: list[Any] = []
    if args.candidate:
        assert profile is not None
        cand, closers = _load_candidate(
            args.candidate, None, None, settings, profile, with_nulls=False
        )
    provider = _open_provider(args, settings)
    try:
        body = breakdown(
            provider,
            qrels=pinned.qrels,
            cfg=load_eval_config(),
            fold=fold,
            candidate=None if cand is None else cand.model,
            candidate_profile=profile,
            inputs={
                **_inputs(args, pinned),
                "candidate": {} if cand is None else dict(cand.identity),
            },
            ledger=ledger,
            limit_per_profile=args.limit_per_profile,
            progress=_progress,
        )
    finally:
        provider.close()
        for c in closers:
            c.close()
    return _emit("breakdown", body, directory, ledger if fold == "val" else None)


def _cmd_null_pass_share(args: argparse.Namespace) -> int:
    from robosearch.ltr._dev.models import null_pass_share
    from robosearch.ltr._eval.config import load_eval_config

    settings = _settings(args.data_dir)
    _validate_common(args, settings)
    profile = check_profile(args.profile)
    directory = _report_dir(args, settings)
    ledger = _open_ledger(args, settings, directory, "null-pass-share")
    pinned = _load_qrels(args, settings)
    cand, closers = _load_candidate(
        args.candidate, None, args.null_dir, settings, profile, with_nulls=True
    )
    provider = _open_provider(args, settings)
    try:
        body = null_pass_share(
            provider,
            qrels=pinned.qrels,
            cfg=load_eval_config(),
            profile=profile,
            cand=cand,
            inputs=_inputs(args, pinned),
            ledger=ledger,
            progress=_progress,
        )
    finally:
        provider.close()
        for c in closers:
            c.close()
    return _emit("null-pass-share", body, directory, ledger)


def _cmd_record_defect(args: argparse.Namespace) -> int:
    settings = _settings(args.data_dir)
    directory = _report_dir(args, settings)
    ledger = _open_ledger(args, settings, directory, None)
    ledger.record_defect(args.kind, args.note)
    print(f"defect recorded for {args.kind}; {json.dumps(ledger.summary(), sort_keys=True)}")
    return 0


def _cmd_ledger(args: argparse.Namespace) -> int:
    ledger = DevLedger(_report_dir(args, _settings(args.data_dir)))  # read only
    print(json.dumps(ledger.summary(), sort_keys=True, indent=1))
    return 0


# ----------------------------------------------------------------------------------- parser
def _add_common(p: argparse.ArgumentParser, *, scoring: bool = True) -> None:
    p.add_argument("--data-dir", default=None, help="data directory (default: ROBOSEARCH_DATA_DIR)")
    p.add_argument(
        "--report-dir",
        default=None,
        help=f"reports and the dev ledger (default: <data_dir>/{DEFAULT_REPORT_SUBDIR})",
    )
    if not scoring:
        return
    p.add_argument("--tier1-version", required=True, help="EXPLICIT pinned Tier 1 version name")
    p.add_argument(
        "--index-name", required=True, help="an index clone, bench-medium-i<N> (never bench-medium)"
    )
    p.add_argument("--corpus", default=DEV_CORPUS)
    p.add_argument("--labels-root", default=None, help="default: <data_dir>/labels/tier1")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m robosearch.ltr.dev_eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ja-select", help="D-5 train-fold selection (RRF only)")
    _add_common(p)
    p.add_argument(
        "--limit-per-profile", type=int, default=None, help="smoke run (marks the report)"
    )
    p.set_defaults(func=_cmd_ja_select)

    p = sub.add_parser("ja-confirm", help="D-5 val confirmation, ONCE, the chosen candidate only")
    _add_common(p)
    p.add_argument("--selection-report", required=True, help="the ja-select report to confirm")
    p.set_defaults(func=_cmd_ja_confirm)

    p = sub.add_parser("augment-adopt", help="D-6 adoption on the val description queries")
    _add_common(p)
    p.add_argument("--profile", default="sensor_anomaly_debug")
    p.add_argument("--aug-candidate", required=True)
    p.add_argument("--aug-masked", default=None, help="masked twin of the augmented candidate")
    p.add_argument("--without-candidate", required=True)
    p.set_defaults(func=_cmd_augment_adopt)

    p = sub.add_parser("criteria", help="D-9 S1, S2 and S3 of a candidate on val")
    _add_common(p)
    p.add_argument("--profile", default="sensor_anomaly_debug")
    p.add_argument("--candidate", required=True)
    p.add_argument("--masked", default=None)
    p.add_argument(
        "--null-dir", default=None, help="default: models-candidates-null/<profile>/<version>"
    )
    p.set_defaults(func=_cmd_criteria)

    p = sub.add_parser("breakdown", help="per profile, language and kind means (train or val)")
    _add_common(p)
    p.add_argument("--fold", default="train", help="train or val (val is a counted evaluation)")
    p.add_argument("--profile", default="sensor_anomaly_debug")
    p.add_argument("--candidate", default=None)
    p.add_argument("--limit-per-profile", type=int, default=None, help="train only")
    p.set_defaults(func=_cmd_breakdown)

    p = sub.add_parser(
        "null-pass-share",
        help="report only: share of the shuffled null members meeting T1_strict on val",
    )
    _add_common(p)
    p.add_argument("--profile", default="sensor_anomaly_debug")
    p.add_argument("--candidate", required=True)
    p.add_argument(
        "--null-dir", default=None, help="default: models-candidates-null/<profile>/<version>"
    )
    p.set_defaults(func=_cmd_null_pass_share)

    p = sub.add_parser("record-defect", help="record a defect that releases one rerun")
    _add_common(p, scoring=False)
    p.add_argument("--kind", required=True, choices=VAL_KINDS)
    p.add_argument("--note", required=True)
    p.set_defaults(func=_cmd_record_defect)

    p = sub.add_parser("ledger", help="print the val-evaluation count and history summary")
    _add_common(p, scoring=False)
    p.set_defaults(func=_cmd_ledger)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.func(args))
    except DevInputError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
