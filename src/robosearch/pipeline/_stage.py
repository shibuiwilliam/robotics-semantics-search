"""Shared plumbing of the annotate and index stages: run ids and resumable stage manifests.

Both stages keep their resume state in a ``storage.run_manifest`` run of their own
(``annotate-<run_id>-<config8>`` and ``index-<index_name>``) next to the Pass 1 / Pass 2 runs.
``create_run`` points ``<runs_dir>/LATEST`` at the run it creates, which is what makes
``--run-id latest`` mean "the newest Pass 1 run" for the simulator stages; a pipeline stage must not
steal that pointer, so :func:`open_stage_manifest` restores it after creating its run, and
:func:`resolve_source_run` strips stage prefixes if some other writer did move it.
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from pydantic import JsonValue

from robosearch.settings import Settings
from robosearch.storage.run_manifest import (
    LATEST_NAME,
    RunManifest,
    create_run,
    open_run,
    resolve_run_id,
)

__all__ = ["STAGE_RUN_PREFIXES", "check_name", "open_stage_manifest", "resolve_source_run"]

STAGE_RUN_PREFIXES: Final[tuple[str, ...]] = ("pass2-", "annotate-", "index-")
_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RESERVED: Final[frozenset[str]] = frozenset({"latest", "manifest.json", "events.jsonl"})


def check_name(value: str, what: str) -> str:
    """Validate a run id or index name: ``[A-Za-z0-9._-]``, no separators, not reserved."""
    if not _NAME_RE.fullmatch(value) or value.lower() in _RESERVED:
        raise ValueError(f"invalid {what} {value!r}: expected [A-Za-z0-9._-], no separators")
    return value


def resolve_source_run(runs_dir: Path, value: str) -> str:
    """The Pass 1 run id behind ``value`` (``latest`` resolves through ``<runs_dir>/LATEST``)."""
    if value != "latest":
        return check_name(value, "run id")
    run_id = resolve_run_id(runs_dir, "latest")
    stripped = True
    while stripped:
        stripped = False
        for prefix in STAGE_RUN_PREFIXES:
            if run_id.startswith(prefix) and len(run_id) > len(prefix):
                run_id = run_id[len(prefix) :]
                stripped = True
    return check_name(run_id, "run id")


def _restore_latest(runs_dir: Path, previous: str | None, created: str) -> None:
    latest = runs_dir / LATEST_NAME
    try:
        current = latest.read_text(encoding="utf-8").strip()
    except OSError:
        return
    if current != created:
        return  # someone else moved it since: leave it alone
    if previous is None:
        with contextlib.suppress(OSError):
            latest.unlink()
        return
    fd, tmp_name = tempfile.mkstemp(dir=runs_dir, prefix=".latest.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(previous + "\n")
        os.replace(tmp_name, latest)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def open_stage_manifest(
    runs_dir: Path,
    stage: str,
    run_id: str,
    identity: Mapping[str, JsonValue],
    *,
    max_attempts: int,
    settings: Settings | None = None,
) -> RunManifest:
    """Open (identity and data lake must match) or create the stage run ``run_id``; ``LATEST``
    is preserved.

    ``settings`` are the stage's: their data lake is what the run is bound to (ADR-0015;
    default ``get_settings()``).

    Raises :class:`~robosearch.storage.run_manifest.ConfigMismatchError` when the run exists with
    another identity or belongs to another data lake.
    """
    run_dir = runs_dir / run_id
    if run_dir.is_dir():
        return open_run(run_dir, identity, max_attempts=max_attempts, settings=settings)
    latest = runs_dir / LATEST_NAME
    try:
        previous = latest.read_text(encoding="utf-8").strip() or None
    except OSError:
        previous = None
    manifest = create_run(runs_dir, stage, identity, run_id=run_id, settings=settings)
    _restore_latest(runs_dir, previous, run_id)
    return manifest
