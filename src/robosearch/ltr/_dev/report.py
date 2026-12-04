"""Deterministic reports of the development tool.

A report is ``{schema, kind, digest, body, ledger, generated_at}``: ``digest`` is the sha256 of
the canonical JSON of ``body`` only, so the same inputs give the same digest; the ledger summary
(the running count of val evaluations) and the timestamp sit outside it. Inputs are carried in
``body["inputs"]`` by hash (never by path). Files are written atomically and named after the
digest, so a rerun with the same inputs writes the same file.

Pairing rule of the Japanese-baseline reports (``ja-select``, ``ja-confirm``): C0 and a candidate
recall different pools, so a metric may be defined under one configuration only. The decision
statistic is the paired delta over the queries defined under BOTH (unchanged, so the recorded D-5
decision reproduces); beside it every report carries, per profile and metric, ``n_base_only``
(defined under C0 only), ``n_candidate_only``, ``n_neither`` and ``mean_zero_filled`` (undefined
counted as 0.0 over every query). These are diagnostics and decide nothing (``_dev.stats``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from robosearch.ltr._dev.guards import DevInputError
from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json

__all__ = [
    "REPORT_SCHEMA",
    "make_report",
    "render_text",
    "sha256_json",
    "verify_report",
    "write_report",
]

REPORT_SCHEMA: Final[str] = "robosearch-dev-report-v1"


def sha256_json(obj: object) -> str:
    """sha256 of the canonical (sorted, compact, NaN-free) JSON of ``obj``."""
    blob = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_report(
    kind: str,
    body: Mapping[str, Any],
    *,
    ledger: Mapping[str, Any] | None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Wrap ``body`` (see the module docstring)."""
    return {
        "schema": REPORT_SCHEMA,
        "kind": kind,
        "digest": sha256_json(body),
        "body": dict(body),
        "ledger": None if ledger is None else dict(ledger),
        "generated_at": generated_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def verify_report(report: Mapping[str, Any]) -> bool:
    """True iff ``report`` has the schema, a body and a digest that matches that body."""
    body = report.get("body")
    return (
        report.get("schema") == REPORT_SCHEMA
        and isinstance(body, dict)
        and report.get("digest") == sha256_json(body)  # pyright: ignore[reportUnknownArgumentType]
    )


def write_report(directory: Path, report: Mapping[str, Any]) -> Path:
    """Write ``<kind>-<digest12>.json`` into ``directory`` (atomic; an identical rerun rewrites
    the same bytes' file)."""
    if not verify_report(report):
        raise DevInputError("refusing to write a report whose digest does not match its body")
    path = directory / f"{report['kind']}-{str(report['digest'])[:12]}.json"
    atomic_write_bytes(path, (canonical_json(report, indent=1) + "\n").encode("utf-8"))
    return path


def render_text(report: Mapping[str, Any]) -> str:
    """A short human summary: kind, digest, verdict lines and the val-evaluation count."""
    body = report["body"]
    lines = [f"{report['kind']} digest {report['digest']}"]
    for key in ("verdict", "fold", "smoke"):
        if key in body:
            lines.append(f"{key}: {body[key]}")
    if "selection" in body:
        sel = body["selection"]
        lines.append(f"chosen: {sel['chosen']} ({sel['reason']})")
    if "confirmation" in body:
        for cond in body["confirmation"]["conditions"]:
            lines.append(f"condition {cond['name']}: {'ok' if cond['ok'] else 'FAILED'}")
    if "adoption" in body:
        lines.append(f"adoption: {body['adoption']['adopted']} {body['adoption']['reasons']}")
    ledger = report.get("ledger")
    if ledger is not None:
        lines.append(
            f"val evaluations so far: {ledger['val_evaluations']} "
            f"(by kind {ledger['by_kind']}, failed {ledger['failed']}, defects {ledger['defects']})"
        )
    else:
        lines.append("val evaluations so far: not applicable (train fold, no ledger entry)")
    return "\n".join(lines)
