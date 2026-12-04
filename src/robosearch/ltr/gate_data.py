"""The data of a fresh gate set: Tier 1 build and Tier 2 file check (ADR-0013 D-9; task P4-10).

L5 facade and command line. Both steps come BEFORE ``eval gate-set register``; neither registers,
scores or changes anything that exists. Settings: ``configs/ltr/gate_data.yaml`` (since ADR-0019
D-10: corpus and index ``bench-gate2``, Tier 1 seed 5101, Tier 2 ``gate-v2``; ``smoke-runtime`` on
the clone ``bench-medium-i2``, never the frozen ``bench-medium`` index).

``tier1`` writes ``<data_dir>/labels/tier1/<corpus>/<version>/`` (create only; pool scope = the
whole corpus, its own Tier 1 seed). The gate corpus must be built and annotated. No model weights
are loaded; run it under the heavy lock when other jobs share the machine::

    uv run python scripts/heavy_lock.py --label p4-10-tier1 -- \\
        env HF_HUB_OFFLINE=1 uv run --no-sync python -m robosearch.ltr.gate_data tier1

``check-tier2`` validates a candidate Tier 2 query file (read only, light)::

    uv run --no-sync python -m robosearch.ltr.gate_data check-tier2 \\
        [--queries labels/tier2/queries/gate-v2/queries.yaml]

``smoke-runtime`` (heavy; BEFORE a counted look) loads the search stack on a few queries of a
burned corpus, scores with LightGBM and loads the local judge for a couple of pairs, to find
native-library crashes. It touches no ledger, gate set or gate judge cache
(``_promotion/smoke.py``); a crash kills the process after the step it names on stderr::

    uv run python scripts/heavy_lock.py --label p4-smoke -- \\
        env OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \\
        uv run --no-sync python -m robosearch.ltr.gate_data smoke-runtime

Options of all: ``--config`` (a ``gate_data.yaml`` override), ``--data-dir``, ``--json``.
Exit codes: 0 ok; 1 refused, or the result has problems; 2 usage (a native crash: the signal).

Layering: imports L1, L2 and L5 siblings; never ``api``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from robosearch.ltr._eval.data import resolve_settings
from robosearch.ltr._labels.tier1_table import LabelDataError
from robosearch.ltr._promotion.errors import PromotionError
from robosearch.ltr._promotion.gate_data_config import (
    GateDataConfig,
    load_gate_data_config,
)
from robosearch.ltr._promotion.gate_tier1 import (
    GateTier1Profile,
    GateTier1Result,
    build_gate_tier1,
    gate_labels_config,
)
from robosearch.ltr._promotion.gate_tier2_check import (
    Tier2CheckReport,
    Tier2ProfileCount,
    check_gate_tier2,
)
from robosearch.ltr._promotion.smoke import SmokeResult, run_smoke_runtime
from robosearch.settings import Settings

__all__ = [
    "GateDataConfig",
    "GateTier1Profile",
    "GateTier1Result",
    "SmokeResult",
    "Tier2CheckReport",
    "Tier2ProfileCount",
    "build_gate_tier1",
    "check_gate_tier2",
    "gate_labels_config",
    "load_gate_data_config",
    "main",
    "run_smoke_runtime",
]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robosearch.ltr.gate_data")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("tier1", "create (or verify) the Tier 1 queries and qrels of the gate corpus"),
        ("check-tier2", "validate a candidate Tier 2 query file"),
        ("smoke-runtime", "load the gate's native stack on non-gate data (heavy)"),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("--config", type=Path, default=None, help="gate_data.yaml override")
        command.add_argument("--data-dir", default=None, help="default: the settings' data dir")
        command.add_argument("--json", action="store_true", help="print the result as JSON")
        if name == "check-tier2":
            command.add_argument(
                "--queries", default=None, help="file relative to the data directory"
            )
    return parser


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    """``python -m robosearch.ltr.gate_data {tier1,check-tier2,smoke-runtime}`` (module
    docstring)."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        resolved = settings or resolve_settings(args.data_dir)
        config = load_gate_data_config(args.config)
        result: GateTier1Result | Tier2CheckReport | SmokeResult
        if args.command == "tier1":
            result = build_gate_tier1(resolved, config)
        elif args.command == "smoke-runtime":
            result = run_smoke_runtime(resolved, config)
        else:
            result = check_gate_tier2(resolved, args.queries, config=config)
    except (PromotionError, LabelDataError, FileExistsError) as exc:
        message = "a version with other content exists" if isinstance(exc, OSError) else str(exc)
        print(f"error: {message}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:  # no path in the message (invariant 14)
        print(f"error: the command failed with {type(exc).__name__}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result.to_json(), indent=1, sort_keys=True, ensure_ascii=False))
    else:
        print("\n".join(result.lines()))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
