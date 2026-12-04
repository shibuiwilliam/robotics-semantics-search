"""``reports/p4-gate/<run-id>/report.json`` (schema ``robosearch-promotion-report-v1``, D-8.3).

The report is written BEFORE the pointer (the pointer and the ledger pin its sha256). Its
``quality_digest`` covers what a replay must reproduce: the per-ranker quality blocks, the deltas
against the incumbent, every condition, the decisions and the hash of the displayed lists; run id,
times, look number and host facts are outside it. A report written under ADR-0019 also covers the
``null_models`` section (condition Z: per-ranker means of every null ranker and the four
comparisons); a report without that section keeps its original digest. The ``diagnostics`` block
(report-only, D-4) is deliberately NOT covered and is never an input of a decision.

``ledger_end`` holds the ``look_end`` entry the run intends to append, so that a crash between the
pointer write and that append can be repaired from the hash-verified report (D-13.6). Reports hold
no absolute path.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, cast

from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._export.fsio import fsync_dir
from robosearch.ltr._promotion.errors import PromotionError

__all__ = [
    "DIGEST_KEYS",
    "OPTIONAL_DIGEST_KEYS",
    "REPORT_FILE",
    "REPORT_SCHEMA",
    "promotion_digest",
    "read_report",
    "write_report",
]

REPORT_SCHEMA: Final[str] = "robosearch-promotion-report-v1"
REPORT_FILE: Final[str] = "report.json"
DIGEST_KEYS: Final[tuple[str, ...]] = (
    "quality",
    "deltas_incumbent",
    "conditions",
    "decisions",
    "lists_sha256",
)
OPTIONAL_DIGEST_KEYS: Final[tuple[str, ...]] = ("null_models",)
"""Covered when present (ADR-0019 D-3), so that the digest of an older report is unchanged."""


def promotion_digest(report: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of the :data:`DIGEST_KEYS` sections (plus the
    :data:`OPTIONAL_DIGEST_KEYS` that the report has)."""
    covered = {key: report[key] for key in DIGEST_KEYS}
    covered.update({key: report[key] for key in OPTIONAL_DIGEST_KEYS if key in report})
    blob = canonical_json(covered)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def write_report(run_dir: Path, report: Mapping[str, Any]) -> str:
    """Atomically write the report (never over an existing one); returns its file sha256."""
    path = Path(run_dir) / REPORT_FILE
    if path.exists():
        raise PromotionError(f"a report of run {Path(run_dir).name} exists already")
    data = (canonical_json(dict(report), indent=1) + "\n").encode("utf-8")
    atomic_write_bytes(path, data)
    fsync_dir(path.parent)
    return hashlib.sha256(data).hexdigest()


def read_report(run_dir: Path, expected_sha256: str) -> dict[str, Any]:
    """The report of a run, verified against the sha256 recorded for it."""
    try:
        data = (Path(run_dir) / REPORT_FILE).read_bytes()
    except OSError as exc:
        raise PromotionError(
            f"the report of run {Path(run_dir).name} cannot be read ({exc.strerror})"
        ) from None
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise PromotionError(f"the report of run {Path(run_dir).name} was altered")
    loaded = cast("dict[str, Any]", json.loads(data.decode("utf-8")))
    if loaded.get("schema") != REPORT_SCHEMA:
        raise PromotionError(f"the report of run {Path(run_dir).name} has an unknown schema")
    return loaded
