"""``python -m robosearch.orchestration`` (not a ``robosearch`` subcommand: ``cli`` may not import
a layer above it).

    run     [--config P] [--data-dir D] [--workers N] [--json]
    tick    [--config P] [--data-dir D] [--workers N] [--at ISO8601] [--json]
    compare [--config P] --data-dir-a A --data-dir-b B --exit-codes-a 0,0,0,0
            --exit-codes-b 0,0,0,0 [--workers N] [--json]

``compare`` needs two different runs: the same data directory or the same data lake is refused.

Exit codes: 0 success / equal; 1 the run failed, the runs are unequal, or an error; 2 usage or
config error; 3 ``compare`` makes no equality claim (real models).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from robosearch.orchestration import evidence, runner
from robosearch.orchestration.compare import RunEvidence, Verdict, compare_runs
from robosearch.orchestration.config import (
    OrchestrationConfig,
    OrchestrationConfigError,
    load_orchestration_config,
)
from robosearch.orchestration.home import DagsterHomeError
from robosearch.orchestration.scrub import scrub
from robosearch.orchestration.stages import STAGES
from robosearch.schemas.uri import is_local, local_path_from_uri
from robosearch.settings import Settings, get_settings, install_settings, override_settings

__all__ = ["main"]

_EXIT_BY_VERDICT = {Verdict.EQUAL: 0, Verdict.UNEQUAL: 1, Verdict.NO_CLAIM: 3}


class _UsageError(ValueError):
    """Arguments that parse but make no sense together (exit 2)."""


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _aware_time(text: str) -> datetime:
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an ISO 8601 time") from None
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError("the time needs a UTC offset, e.g. +00:00")
    return moment


def _exit_codes(text: str) -> dict[str, int]:
    parts = text.split(",")
    try:
        codes = [int(p) for p in parts]
    except ValueError:
        codes = []
    if len(codes) != len(STAGES):
        raise argparse.ArgumentTypeError(
            f"expected {len(STAGES)} comma-separated exit codes ({', '.join(STAGES)})"
        )
    return dict(zip(STAGES, codes, strict=True))


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="default: configs/orchestration/smoke.yaml")
    common.add_argument("--workers", type=_positive, help="worker processes of the stages")
    common.add_argument("--json", action="store_true", help="print the result as JSON")
    parser = argparse.ArgumentParser(
        prog="python -m robosearch.orchestration",
        description="Optional Dagster scheduling of the robosearch CLI stages (ADR-0017).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "run the pipeline once"), ("tick", "run one schedule tick")):
        sub = commands.add_parser(name, parents=[common], help=text)
        sub.add_argument("--data-dir", type=Path, help="default: ROBOSEARCH_DATA_DIR or ./data")
        if name == "tick":
            sub.add_argument("--at", type=_aware_time, help="scheduled time (default: now)")
    compare = commands.add_parser("compare", parents=[common], help="does run B reproduce run A?")
    for side in ("a", "b"):
        compare.add_argument(f"--data-dir-{side}", type=Path, required=True)
        compare.add_argument(
            f"--exit-codes-{side}",
            type=_exit_codes,
            required=True,
            help=f"exit codes of {', '.join(STAGES)} of run {side.upper()}",
        )
    return parser


def _settings(data_dir: Path | None, workers: int | None) -> Settings:
    overrides: dict[str, Any] = {}
    if data_dir is not None:
        overrides["data_dir"] = data_dir
    if workers is not None:
        overrides["workers"] = workers
    return override_settings(**overrides) if overrides else get_settings()


def _emit(payload: dict[str, Any], lines: Sequence[str], *, as_json: bool) -> None:
    print(json.dumps(payload, indent=2) if as_json else "\n".join(lines), flush=True)


def _same_place(a: Path, b: Path) -> bool:
    """Whether two paths name one directory (links and case-insensitive spellings included)."""
    try:
        return os.path.samefile(a, b)
    except OSError:  # one of them does not exist
        return a.resolve() == b.resolve()


def _require_two_runs(a: Settings, b: Settings) -> None:
    """A run compared with itself would always be "equal": refuse."""
    if _same_place(a.data_dir, b.data_dir):
        raise _UsageError("--data-dir-a and --data-dir-b are the same data directory")
    one, two = a.lake_root_uri, b.lake_root_uri
    if is_local(one) and is_local(two):
        shared = _same_place(local_path_from_uri(one), local_path_from_uri(two))
    else:
        shared = one.rstrip("/") == two.rstrip("/")
    if shared:
        raise _UsageError(
            "both runs use the same data lake, so they are not two runs; is ROBOSEARCH_LAKE_URI "
            "set? Each data directory needs a lake of its own"
        )


def _dispatch(args: argparse.Namespace, config: OrchestrationConfig) -> int:
    if args.command == "compare":
        a = _settings(args.data_dir_a, args.workers)
        b = _settings(args.data_dir_b, args.workers)
        _require_two_runs(a, b)
        runs: list[RunEvidence] = []
        for settings, codes in ((a, args.exit_codes_a), (b, args.exit_codes_b)):
            install_settings(settings)
            runs.append(evidence.collect_evidence(config, settings, codes))
        report = compare_runs(runs[0], runs[1])
        _emit(report.to_dict(), report.lines(), as_json=args.json)
        return _EXIT_BY_VERDICT[report.verdict]
    settings = _settings(args.data_dir, args.workers)
    if args.command == "tick":
        summary = runner.tick_schedule(config, settings, at=args.at)
    else:
        summary = runner.run_job(config, settings)
    _emit(summary.to_dict(), summary.lines(), as_json=args.json)
    return 0 if summary.success else 1


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse already printed the message
        return exc.code if isinstance(exc.code, int) else 2
    try:
        return _dispatch(args, load_orchestration_config(args.config))
    except (OrchestrationConfigError, ValidationError, _UsageError) as exc:
        print(f"error: {scrub(str(exc))}", file=sys.stderr)
        return 2
    except (runner.OrchestrationError, DagsterHomeError, evidence.EvidenceError) as exc:
        print(f"error: {scrub(str(exc))}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {scrub(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
