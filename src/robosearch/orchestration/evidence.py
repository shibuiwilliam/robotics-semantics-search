"""What ``compare`` needs from one data directory: the corpus fingerprint and the index documents
(two read-only CLI commands) and the shard tallies of the stage run manifests.

A shard is done when its manifest says so, except for Pass 2: the renderer RELEASES a claim once
the catalog (the source of truth) says the episode is rendered and never marks it done. A Pass 2
shard therefore counts as done when it is done or released AND that many episodes of the run are
rendered in the catalog; a failed, claimed or stale shard never does.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from robosearch.orchestration.compare import RunEvidence, ShardTally, snapshot_from_dump
from robosearch.orchestration.config import OrchestrationConfig
from robosearch.orchestration.scrub import scrub
from robosearch.orchestration.stages import child_env, cli_argv
from robosearch.settings import Settings
from robosearch.storage.catalog import Catalog, CatalogError
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.run_manifest import RunManifestError, RunSummary, read_run_summary

__all__ = ["EvidenceError", "collect_evidence", "run_capture"]

_TIMEOUT_SEC: Final[float] = 600.0
_ERROR_LINES: Final[int] = 5


class EvidenceError(RuntimeError):
    """A run cannot be examined (the message is scrubbed)."""


def run_capture(argv: Sequence[str], *, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv), env=env, capture_output=True, text=True, timeout=_TIMEOUT_SEC, check=False
    )


def _query(settings: Settings, args: Sequence[str]) -> str:
    argv = cli_argv(args, data_dir=settings.data_dir, workers=settings.workers)
    done = run_capture(argv, env=child_env(settings))
    if done.returncode != 0:
        detail = " | ".join(done.stderr.strip().splitlines()[-_ERROR_LINES:])
        raise EvidenceError(
            scrub(
                f"`robosearch {' '.join(args[:2])}` failed (exit {done.returncode}): {detail}",
                roots=[settings.data_dir],
            )
        )
    return done.stdout


def _stage_run_dirs(runs_dir: Path, config: OrchestrationConfig) -> dict[str, list[Path]]:
    run_id = config.run_id
    annotate = re.compile(rf"annotate-{re.escape(run_id)}-[0-9a-f]{{8}}")
    entries = sorted(runs_dir.iterdir()) if runs_dir.is_dir() else []
    wanted = {
        "pass1": [runs_dir / run_id],
        "pass2": [runs_dir / f"pass2-{run_id}"],
        "annotate": [p for p in entries if annotate.fullmatch(p.name)],
        "index": [runs_dir / f"index-{config.index.index_name}"],
    }
    return {stage: [p for p in paths if p.is_dir()] for stage, paths in wanted.items()}


def _rendered_episodes(settings: Settings, run_id: str) -> int:
    rows = Catalog(LakePaths.from_settings(settings)).query_episodes(run_id=run_id)
    return sum(1 for row in rows if row.rendered)


def _tally(
    stage: str, summaries: Sequence[RunSummary], settings: Settings, config: OrchestrationConfig
) -> ShardTally:
    total = sum(sum(s.counts.values()) for s in summaries)
    done = sum(s.counts.get("done", 0) for s in summaries)
    if stage == "pass2":  # see the module docstring
        released = sum(s.counts.get("idle", 0) for s in summaries)
        done = min(done + released, _rendered_episodes(settings, config.run_id))
    return ShardTally(total=total, done=done)


def _shards(settings: Settings, config: OrchestrationConfig) -> dict[str, ShardTally]:
    found: dict[str, ShardTally] = {}
    for stage, directories in _stage_run_dirs(settings.runs_dir, config).items():
        if not directories:
            continue
        try:
            summaries = [read_run_summary(d) for d in directories]
            found[stage] = _tally(stage, summaries, settings, config)
        except (RunManifestError, CatalogError, OSError) as exc:
            raise EvidenceError(
                scrub(
                    f"cannot read the {stage} run state: {type(exc).__name__}: {exc}",
                    roots=[settings.data_dir],
                )
            ) from None
    return found


def collect_evidence(
    config: OrchestrationConfig, settings: Settings, exit_codes: Mapping[str, int]
) -> RunEvidence:
    """The evidence of the run of ``config`` in ``settings.data_dir``.

    ``exit_codes`` come from whoever ran the stages: they cannot be read back afterwards.
    """
    fingerprint = _query(settings, ["corpus", "fingerprint", config.run_id]).strip()
    dump = _query(
        settings,
        ["corpus", "documents", config.run_id, "--index-name", config.index.index_name],
    )
    try:
        index = snapshot_from_dump(json.loads(dump))
    except ValueError as exc:
        raise EvidenceError(f"unreadable index dump: {type(exc).__name__}") from None
    return RunEvidence(dict(exit_codes), _shards(settings, config), fingerprint, index)
