"""``robosearch`` command line (CLAUDE.md sections 2.2, 9.3, 10.6; PLAN.md P0-13).

Layer L6: this module may import anything below it, but importing *it* must stay cheap (no
torch, transformers, mujoco, zarr, numpy): every heavy or optional dependency is imported
lazily inside the command that needs it, and ``--help`` / ``version`` never touch them.

Global options (given before the command, e.g. ``robosearch --allow-api status``)::

    --data-dir PATH        override ``Settings.data_dir``
    --workers N            override ``Settings.workers``
    --allow-api/--no-allow-api   opt in/out of the API tier (CLAUDE.md section 2.2)
    --verbose              tracebacks on error plus DEBUG logging

Each option that is given is applied with :func:`robosearch.settings.override_settings`, which
installs the new cached ``Settings`` *and* exports the overridden non-secret fields as
``ROBOSEARCH_*`` environment variables, so ``spawn``-ed worker processes (CLAUDE.md section
2.3) inherit them. Options that are not given leave the environment / ``.env`` untouched.
``--verbose`` is CLI-only: it is not a ``Settings`` field and does not reach workers.

Commands: ``pass1``, ``pass2`` and ``corpus build|fingerprint`` (PLAN.md P1-13) drive the
``robosearch.sim`` modules; ``annotate``, ``index`` and ``train`` are stubs until their PLAN.md
tasks land (a one-line notice on stderr, exit 0); ``status``, ``doctor`` and ``version`` are
functional. The Phase 1 commands are heavy: for more than ``_HEAVY_EPISODES`` episodes they print
a hint to run under ``scripts/heavy_lock.py`` (CLAUDE.md 10.6) and warn when another process
holds the machine-wide lock; they never take the lock themselves. Summaries go to stdout,
progress and diagnostics to stderr. Importing this module has no side effects beyond creating
the Typer app, so ``spawn``-ed workers re-importing ``__main__`` are safe.

Exit codes: 0 success; 2 usage error (typer/click standard, invalid or unknown options);
1 any other failure (one ``error:`` line on stderr, a traceback only with ``--verbose``);
``doctor`` also exits 1 when a check FAILs.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, cast

import typer
import typer.exceptions
from pydantic import ValidationError

from robosearch import __version__
from robosearch.schemas.ltr import RankingProfile
from robosearch.settings import (
    PROVIDER_TASKS,
    ProvidersConfigError,
    Settings,
    Tier,
    get_settings,
    override_settings,
)

if TYPE_CHECKING:
    from robosearch.sim.pass1_physics import Pass1Progress

__all__ = ["app"]

app = typer.Typer(
    name="robosearch",
    help="RoboSearch: semantic search over robot simulation episodes.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
corpus_app = typer.Typer(
    name="corpus",
    help="Benchmark corpora (bench-tiny, bench-small, bench-medium).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(corpus_app, name="corpus")


class Backend(StrEnum):
    """Index backend (CLAUDE.md section 9.3)."""

    LOCAL = "local"
    VESPA = "vespa"


@dataclass
class _State:
    verbose: bool = False
    overridden: dict[str, str] = field(default_factory=dict[str, str])
    """Settings field -> the option that overrode it (everything else came from the environment)."""


_STATE: Final[_State] = _State()


# --------------------------------------------------------------------------- error handling
_OPTION_FOR_FIELD: Final[dict[str, str]] = {
    "data_dir": "--data-dir",
    "workers": "--workers",
    "allow_api": "--allow-api",
}


def _usage_exit(message: str) -> typer.Exit:
    """Print ``Error: <message>`` on stderr and return the exit-2 (usage error) exception."""
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(2)


def _settings_usage_error(exc: ValidationError) -> typer.Exit:
    """Usage error (exit 2, already printed) naming the invalid option or environment variable.

    A field that no option overrode came from the environment (``ROBOSEARCH_*``, or ``.env``),
    so the message says so instead of blaming the command line.
    """
    parts: list[str] = []
    for err in exc.errors():
        loc = str(err["loc"][0]) if err["loc"] else ""
        msg = str(err["msg"])
        if loc in _STATE.overridden:
            parts.append(f"invalid value for {_STATE.overridden[loc]}: {msg}")
        elif loc:
            env = loc if loc.isupper() else f"ROBOSEARCH_{loc.upper()}"
            parts.append(f"invalid environment variable {env}: {msg}")
        else:
            parts.append(f"invalid settings: {msg}")
    return _usage_exit("; ".join(parts))


def _silence_stdout() -> None:
    """Point fd 1 at /dev/null so the interpreter's exit-time flush cannot fail again."""
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, ValueError, OSError):  # not a real fd (e.g. under CliRunner)
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
    finally:
        os.close(devnull)


def _guarded[**P](func: Callable[P, None]) -> Callable[P, None]:
    """One-line ``error:`` report and exit 1 for unexpected exceptions.

    Typer/click control-flow exceptions (usage errors, ``typer.Exit``, ``Abort``) pass through
    so their standard exit codes (2, requested, 130/1) are preserved. Invalid ``Settings``
    (usually a bad ``ROBOSEARCH_*`` variable) is a usage error (exit 2). A closed stdout pipe
    (``robosearch status | head -1``) is silent and exits 0. With ``--verbose`` the traceback
    is printed as well.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            func(*args, **kwargs)
            sys.stdout.flush()  # surface a closed pipe here, not in interpreter shutdown
        except (typer.exceptions.TyperException, typer.Exit, typer.Abort):
            raise
        except BrokenPipeError:
            _silence_stdout()
            raise typer.Exit(0) from None
        except ValidationError as exc:
            if exc.title != "Settings":
                _report_unexpected(exc)
                raise typer.Exit(1) from exc
            raise _settings_usage_error(exc) from exc
        except Exception as exc:
            _report_unexpected(exc)
            raise typer.Exit(1) from exc

    return wrapper


_SECRET_KEYWORD: Final[str] = (
    r"(?:(?<![A-Za-z])(?i:key|token|secret|password|passwd)"  # api_key, TOKEN, "secret"
    r"|(?<=[a-z0-9])(?:Key|Token|Secret|Password|Passwd)"  # camelCase: apiKey
    r"|(?<=[A-Z])(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD))"  # ALLCAPS env style: OPENAIKEY
)
"""A secret-ish identifier *segment*: ``monkey`` / ``turkey`` do not match, ``api_key`` does."""
_ASSIGNMENT: Final[re.Pattern[str]] = re.compile(
    rf"({_SECRET_KEYWORD})([\"']?)(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&\"'}}\])]+)"
)


def _looks_like_secret(value: str) -> bool:
    """Unquoted ``key: value`` prose (``passwd: top level ...``) is not a secret; tokens are."""
    return (
        any(c.isdigit() for c in value)
        or len(value) >= 16
        or (len(value) >= 8 and value != value.lower() and value != value.upper())
    )


def _redact_assignment(match: re.Match[str]) -> str:
    keyword, quote, separator, value = match.groups()
    quoted = value[:1] in {'"', "'"}
    if not quoted and "=" not in separator and not _looks_like_secret(value):
        return match.group(0)  # a colon in running prose, not an assignment of a secret
    return f"{keyword}{quote}{separator}<redacted>"


_SCRUBBERS: Final[tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...]] = (
    (re.compile(r"(?i)\bBearer\s+[^\s'\"]+"), "Bearer <redacted>"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "<redacted>"),
    (_ASSIGNMENT, _redact_assignment),
    (re.compile(r"(?<![\w])[A-Za-z]:\\[^\s'\"`<>|)\]},;]+"), "<path>"),
    (re.compile(r"(?<![\w])~/[^\s'\"`<>|)\]},;:]+"), "<path>"),
    (re.compile(r"(?<![\w:/.~-])/[^\s'\"`<>|)\]},;:]+"), "<path>"),
)
_MAX_ERROR_CHARS: Final[int] = 400
_RUN_STEM_CHARS: Final[int] = 40  # default run id = <stem>-s<seed>-n<episodes> must fit 64 chars


def _scrub(text: str) -> str:
    """One line with secrets and absolute paths removed (errors may name either)."""
    for pattern, replacement in _SCRUBBERS:
        text = pattern.sub(replacement, text)
    return " ".join(text.split())[:_MAX_ERROR_CHARS]


def _fail(message: str) -> typer.Exit:
    """Print a scrubbed one-line ``error:`` on stderr and return the exit-1 exception."""
    typer.echo(f"error: {_scrub(message)}", err=True)
    return typer.Exit(1)


def _report_unexpected(exc: Exception) -> None:
    if _STATE.verbose:
        typer.echo(traceback.format_exc(), err=True, nl=False)
    typer.echo(f"error: {type(exc).__name__}: {_scrub(str(exc))}", err=True)


@app.callback()
def _root(  # pyright: ignore[reportUnusedFunction]
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Data directory (default: ROBOSEARCH_DATA_DIR or ./data)."),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, help="Worker processes for sharded stages."),
    ] = None,
    allow_api: Annotated[
        bool | None,
        typer.Option(
            "--allow-api/--no-allow-api",
            help="Opt in to the paid API tier (default: off; ROBOSEARCH_ALLOW_API).",
        ),
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Print tracebacks and debug logging.")
    ] = False,
) -> None:
    """Global options; each one given goes through ``override_settings`` (workers inherit it)."""
    _STATE.verbose = verbose
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
    overrides: dict[str, Any] = {}
    if data_dir is not None:
        overrides["data_dir"] = data_dir
    if workers is not None:
        overrides["workers"] = workers
    if allow_api is not None:
        overrides["allow_api"] = allow_api
    _STATE.overridden = {name: _OPTION_FOR_FIELD[name] for name in overrides}
    if overrides:
        try:
            override_settings(**overrides)
        except ValidationError as exc:
            raise _settings_usage_error(exc) from exc
        except ValueError as exc:
            raise _usage_exit(str(exc)) from exc


# --------------------------------------------------------------------------- stage stubs
def _stub(stage: str, tasks: str) -> None:
    typer.echo(f"{stage} is not implemented yet (planned in PLAN.md {tasks})", err=True)


# --------------------------------------------------------------------------- Phase 1 helpers
_HEAVY_EPISODES: Final[int] = 20
"""Above this many episodes the Phase 1 commands recommend the heavy-job lock (CLAUDE.md 10.6)."""
_LATEST_FILE: Final[str] = "LATEST"
_PASS2_PREFIX: Final[str] = "pass2-"


def _human_bytes(count: float) -> str:
    value = float(count)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1024.0 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"  # pragma: no cover - loop always returns


def _find_config(path: Path, *extra_dirs: str) -> Path:
    """``path`` as given, else under the repository root, else ``<root>/<dir>/<name>``.

    The documented command ``--config configs/sim/franka_pick.yaml`` thus finds
    ``configs/sim/pass1/franka_pick.yaml``. Errors name the file, never an absolute path.
    """
    if path.is_file():
        return path
    from robosearch.sim.robot_descriptor import repo_root

    root = repo_root()
    candidates = [root / path] if not path.is_absolute() else []
    candidates += [root / extra / path.name for extra in extra_dirs]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"config file not found: {path.name}")


def _ancestor_pids() -> frozenset[int]:
    """This process and its ancestors (best effort), to recognise a lock held by our wrapper."""
    pids = {os.getpid()}
    pid = os.getppid()
    for _ in range(32):
        if pid <= 1 or pid in pids:
            break
        pids.add(pid)
        try:
            out = subprocess.run(
                ["ps", "-o", "ppid=", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            ).stdout.strip()
            pid = int(out)
        except (OSError, ValueError, subprocess.SubprocessError):
            break
    return frozenset(pids)


def _heavy_job_notice(stage: str, size: int | None, settings: Settings) -> None:
    """Advice on stderr, never a block: warn when another process holds the heavy lock and, for
    big jobs not already running under it, hint at ``scripts/heavy_lock.py`` (CLAUDE.md 10.6).

    ``size=None`` means unknown (treated as big). Read-only: it never takes the lock.
    """
    try:
        from robosearch.storage.heavy_lock import describe_holder, format_holder

        holder = describe_holder(settings.heavy_lock_path)
        held_by_us = holder is not None and holder.pid in _ancestor_pids()
        if holder is not None and not held_by_us:
            typer.echo(f"warning: heavy lock is {_scrub(format_holder(holder))}", err=True)
    except Exception as exc:  # advice must never fail the job
        logging.getLogger(__name__).debug("heavy-lock probe failed: %s", exc)
        held_by_us = False
    if not held_by_us and (size is None or size > _HEAVY_EPISODES):
        typer.echo(
            f"heavy job: run it as  uv run python scripts/heavy_lock.py -- robosearch {stage} …",
            err=True,
        )


def _point_latest(runs_dir: Path, run_id: str) -> None:
    """Make ``<runs_dir>/LATEST`` name ``run_id`` (atomic, best effort).

    ``create_run`` only repoints it for a *new* run; resuming an older run, or a Pass 2 manifest
    created later, would leave ``pass2 --run-id latest`` on the wrong run.
    """
    from robosearch.storage.run_manifest import resolve_run_id

    try:
        if resolve_run_id(runs_dir, "latest") == run_id:
            return
    except (FileNotFoundError, ValueError):
        pass
    tmp = runs_dir / f".{_LATEST_FILE}.{os.getpid()}.tmp"
    try:
        tmp.write_text(run_id + "\n", encoding="utf-8")
        os.replace(tmp, runs_dir / _LATEST_FILE)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        logging.getLogger(__name__).debug("could not update LATEST: %s", exc)


def _default_pass1_run_id(config_path: Path, episodes: int, seed: int) -> str:
    """Deterministic id, so re-running the same command resumes the same run."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", config_path.stem)
    stem = re.sub(r"\.{2,}", ".", stem)[:_RUN_STEM_CHARS]  # check_run_id forbids ".."
    stem = stem.strip("-._") or "run"  # must start alphanumeric (check_run_id)
    return f"{stem}-s{seed}-n{episodes}"


def _check_explicit_run_id(run_id: str | None) -> None:
    """Usage error (exit 2) for an unsafe ``--run-id``, before any path is built from it.

    ``None`` (derive one) and the alias ``latest`` pass; everything else must satisfy
    :func:`robosearch.sim.episode_ids.check_run_id` (RV-1 A-2: ``../../x`` used to be opened).
    """
    if run_id is None or run_id == "latest":
        return
    from robosearch.sim.episode_ids import check_run_id

    try:
        check_run_id(run_id)
    except ValueError as exc:
        raise _usage_exit(str(exc)) from exc


def _pass1_progress_printer() -> Callable[[Pass1Progress], None]:
    last = {"printed": -1}

    def report(p: Pass1Progress) -> None:
        finished = p.shards_done + p.shards_failed
        step = max(1, p.shards_total // 20)
        if finished == p.shards_total or finished - last["printed"] >= step:
            last["printed"] = finished
            typer.echo(
                f"pass1: {finished}/{p.shards_total} shards ({p.shards_failed} failed), "
                f"{p.episodes_done} episodes simulated",
                err=True,
            )

    return report


# --------------------------------------------------------------------------- pass1
@app.command()
@_guarded
def pass1(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            help="Pass 1 config YAML (configs/sim/pass1/*.yaml).",
        ),
    ] = Path("configs/sim/franka_pick.yaml"),
    episodes: Annotated[
        int | None,
        typer.Option(
            "--episodes",
            min=1,
            max=10_000_000,
            help="Episodes to simulate (default: the config's).",
        ),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option(
            "--seed", min=0, max=2**63 - 1, help="Base random seed (default: the config's)."
        ),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run-id",
            help="Run to create or resume; 'latest' resumes the newest. Default: derived from "
            "the config name, seed and episode count, so repeating a command resumes it.",
        ),
    ] = None,
) -> None:
    """Pass 1: physics-only simulation and event detection (no rendering). Resumable."""
    from robosearch.sim._pass1.config import load_pass1_config
    from robosearch.sim.pass1_physics import run_pass1
    from robosearch.storage.run_manifest import ConfigMismatchError

    _check_explicit_run_id(run_id)
    settings = get_settings()
    config_path = _find_config(config, "configs/sim/pass1")
    loaded = load_pass1_config(config_path)
    updates: dict[str, Any] = {}
    if episodes is not None:
        updates["n_episodes"] = episodes
    if seed is not None:
        updates["run_seed"] = seed
    cfg = loaded.model_copy(update=updates) if updates else loaded
    rid = run_id or _default_pass1_run_id(config_path, cfg.n_episodes, cfg.run_seed)
    _heavy_job_notice("pass1", cfg.n_episodes, settings)
    try:
        summary = run_pass1(
            cfg,
            run_id=rid,
            settings=settings,
            progress=_pass1_progress_printer(),
        )
    except ConfigMismatchError as exc:
        raise _fail(
            f"run {rid} already exists with a different configuration ({exc}); "
            "use another --run-id to start a new run"
        ) from exc
    _point_latest(settings.runs_dir, summary.run_id)
    typer.echo(f"pass1 run_id={summary.run_id}")
    typer.echo(
        f"episodes: {summary.episodes_done}/{summary.n_episodes} done "
        f"(simulated {summary.episodes_run}, recovered {summary.episodes_recovered}); "
        f"shards {summary.shards_done}/{summary.shards_total}"
    )
    modes = " ".join(f"{k}={v}" for k, v in summary.failures_by_mode.items()) or "none recorded"
    typer.echo(f"failure modes: {modes}")
    if summary.sec_per_episode is not None and summary.episodes_per_hour is not None:
        typer.echo(
            f"throughput: {summary.sec_per_episode:.2f} s/episode, "
            f"{summary.episodes_per_hour:.0f} episodes/hour "
            f"({summary.workers} workers, {summary.wall_sec:.1f} s wall)"
        )
    else:
        typer.echo(f"throughput: nothing simulated in this call ({summary.wall_sec:.1f} s wall)")
    typer.echo(f"telemetry: {_human_bytes(summary.bytes_written)} ({summary.bytes_written} B)")
    incomplete = [*summary.failed_shards, *summary.skipped_shards]
    if incomplete:
        raise _fail(
            f"pass1 incomplete: {len(summary.failed_shards)} failed shard(s) and "
            f"{len(summary.skipped_shards)} skipped shard(s): {', '.join(incomplete)}; "
            f"completed shards are saved, re-run with --run-id {summary.run_id} to resume"
        )


# --------------------------------------------------------------------------- pass2
def _resolve_pass1_run(settings: Settings, value: str) -> str:
    """The Pass 1 run named by ``value``; ``latest`` skips a Pass 2 manifest (``pass2-<id>``)
    that ``run_pass2`` created after the Pass 1 run and so became LATEST."""
    from robosearch.storage.run_manifest import read_run_summary, resolve_run_id

    runs_dir = settings.runs_dir
    resolved = resolve_run_id(runs_dir, value)
    if value == "latest" and resolved.startswith(_PASS2_PREFIX):
        stage = read_run_summary(runs_dir / resolved).meta.stage
        if stage == "pass2":
            return resolve_run_id(runs_dir, resolved[len(_PASS2_PREFIX) :])
    return resolved


@app.command()
@_guarded
def pass2(
    run_id: Annotated[
        str, typer.Option("--run-id", help="Pass 1 run whose episodes are candidates ('latest').")
    ] = "latest",
    max_render: Annotated[
        int | None,
        typer.Option(
            "--max-render",
            min=1,
            help="Render up to N episodes (overrides the config's render budget).",
        ),
    ] = None,
    episodes: Annotated[
        list[str] | None,
        typer.Option("--episodes", help="Render exactly these episode ids (repeatable)."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Pass 2 config YAML (default: configs/sim/pass2.yaml)."),
    ] = None,
) -> None:
    """Pass 2: replay selected episodes' stored states and render RGB/depth/seg video."""
    from robosearch.sim.pass2_render import Pass2Config, load_pass2_config, run_pass2

    _check_explicit_run_id(run_id)
    settings = get_settings()
    cfg = load_pass2_config(None if config is None else _find_config(config, "configs/sim"))
    if max_render is not None:  # a count budget replaces the fraction (CLAUDE.md 9.3)
        selection = cfg.selection.model_copy(
            update={"render_count": max_render, "render_fraction": None}
        )
        cfg = Pass2Config(selection=selection, render=cfg.render)
    resolved = _resolve_pass1_run(settings, run_id)
    size = max_render if max_render is not None else (len(episodes) if episodes else None)
    _heavy_job_notice("pass2", size, settings)
    summary = run_pass2(
        cfg,
        run_id=resolved,
        settings=settings,
        episode_ids=episodes or None,
        max_render=max_render,
    )
    frames_per_sec = summary.frames / summary.wall_sec if summary.wall_sec > 0 else 0.0
    skipped = (
        summary.skipped_rendered
        + summary.skipped_diverged
        + summary.skipped_missing
        + summary.skipped_not_claimable
    )
    typer.echo(f"pass2 run_id={summary.run_id}")
    typer.echo(
        f"rendered: {len(summary.rendered)} of {summary.selected} selected; "
        f"skipped {skipped} (already rendered {summary.skipped_rendered}, "
        f"diverged {summary.skipped_diverged}, missing {summary.skipped_missing}, "
        f"not claimable {summary.skipped_not_claimable}); failed {len(summary.failed)}"
    )
    typer.echo(
        f"frames: {summary.frames} ({frames_per_sec:.1f} fps, {summary.workers} workers, "
        f"{summary.wall_sec:.1f} s wall)"
    )
    total = summary.mp4_bytes + summary.depth_bytes + summary.seg_bytes
    typer.echo(
        f"bytes: {_human_bytes(total)} (mp4 {summary.mp4_bytes}, depth {summary.depth_bytes}, "
        f"seg {summary.seg_bytes})"
    )
    if summary.failed or summary.unprocessed:
        detail = "; ".join(f"{eid}: {_scrub(msg)}" for eid, msg in list(summary.failed.items())[:5])
        ids = [*summary.failed, *summary.unprocessed]
        raise _fail(
            f"pass2 incomplete: {len(ids)} episode(s) not rendered ({', '.join(ids[:10])}"
            f"{', …' if len(ids) > 10 else ''}); {detail}; re-run to retry"
        )


# --------------------------------------------------------------------------- corpus
def _format_report_value(key: str, value: object) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, dict):
        items = cast("dict[str, object]", value)
        return " ".join(f"{k}={v}" for k, v in items.items()) or "-"
    if isinstance(value, (int, float)) and "bytes" in key:
        raw = f"{value}" if isinstance(value, int) else f"{value:.1f}"
        return f"{_human_bytes(value)} ({raw} B)"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


@corpus_app.command("build")
@_guarded
def corpus_build(
    name_or_path: Annotated[
        str, typer.Argument(help="Corpus name (bench-tiny, ...) or path to a corpus YAML.")
    ],
) -> None:
    """Build (or resume) a benchmark corpus end to end and print its report."""
    from robosearch.sim.corpus import build_corpus, load_corpus_config

    settings = get_settings()
    size = load_corpus_config(name_or_path).pass1.n_episodes
    _heavy_job_notice("corpus build", size, settings)
    report = build_corpus(
        name_or_path, settings=settings, progress=lambda message: typer.echo(message, err=True)
    )
    data: dict[str, object] = report.model_dump(mode="json")
    width = max((len(k) for k in data), default=0)
    for key, value in data.items():
        typer.echo(f"{key:<{width}}  {_format_report_value(key, value)}")
    if not report.balance_ok:
        typer.echo("warning: corpus is not balanced (balance_ok=False)", err=True)


@corpus_app.command("fingerprint")
@_guarded
def corpus_fingerprint_cmd(
    name: Annotated[str, typer.Argument(help="Corpus name (bench-tiny, ...).")],
) -> None:
    """Print the deterministic fingerprint of a built corpus."""
    from robosearch.sim.corpus import corpus_fingerprint

    typer.echo(corpus_fingerprint(name, get_settings()))


@app.command()
@_guarded
def annotate(
    run_id: Annotated[str, typer.Option("--run-id", help="Run to annotate ('latest').")] = "latest",
) -> None:
    """Caption segments with the configured captioner and write segment documents."""
    _ = run_id
    _stub("annotate", "P2-09")


@app.command()
@_guarded
def index(
    run_id: Annotated[str, typer.Option("--run-id", help="Run to index ('latest').")] = "latest",
    backend: Annotated[
        Backend, typer.Option("--backend", help="Index backend.", case_sensitive=False)
    ] = Backend.LOCAL,
    export_vespa: Annotated[
        bool, typer.Option("--export-vespa", help="Also export a Vespa feed.")
    ] = False,
) -> None:
    """Embed segments and build the search index."""
    _ = (run_id, backend, export_vespa)
    _stub("index", "P2-09/P2-10")


@app.command()
@_guarded
def train(
    profile: Annotated[
        RankingProfile,
        typer.Option("--profile", help="Ranking profile to train.", case_sensitive=False),
    ] = RankingProfile.scene_discovery,
) -> None:
    """Train the learning-to-rank model for a ranking profile."""
    _ = profile
    _stub("train", "P3-07")


# --------------------------------------------------------------------------- version
@app.command()
@_guarded
def version() -> None:
    """Print the robosearch version."""
    typer.echo(__version__)


# --------------------------------------------------------------------------- status
def _collect_runs(runs_dir: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Run records newest first, and the LATEST pointer (``None`` when unset/invalid).

    Uses the lock-free :func:`read_run_summary`: nothing is created or written, so a read-only
    or shared runs directory works. A run that cannot be read is listed with an ``error`` entry
    and never hides the others.
    """
    from robosearch.storage.run_manifest import read_run_summary, resolve_run_id

    records: list[tuple[datetime | None, str, dict[str, Any]]] = []
    if runs_dir.is_dir():
        for entry in sorted(runs_dir.iterdir()):
            if not entry.is_dir():
                continue
            try:
                summary = read_run_summary(entry)
                meta = summary.meta
                record: dict[str, Any] = {
                    "run_id": meta.run_id,
                    "stage": meta.stage,
                    "created": meta.created.isoformat(),
                    "shards": summary.counts,
                    "corrupt_lines": summary.corrupt_lines,
                    "ignored_events": summary.ignored_events,
                }
                records.append((meta.created, meta.run_id, record))
            except Exception as exc:  # one broken run must not hide the others
                broken: dict[str, Any] = {
                    "run_id": entry.name,
                    "stage": None,
                    "created": None,
                    "shards": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                records.append((None, entry.name, broken))
    records.sort(key=lambda r: (r[0] is not None, r[0] or datetime.min, r[1]), reverse=True)
    try:
        latest: str | None = resolve_run_id(runs_dir, "latest") if runs_dir.is_dir() else None
    except (FileNotFoundError, ValueError, OSError):
        latest = None
    return [r[2] for r in records], latest


def _shard_line(shards: dict[str, int]) -> str:
    parts = [f"{name}={count}" for name, count in shards.items() if count]
    return " ".join(parts) if parts else "no shards recorded"


@app.command()
@_guarded
def status(
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """List runs (newest first) with stage and per-state shard counts, plus the LATEST pointer."""
    settings = get_settings()
    runs, latest = _collect_runs(settings.runs_dir)
    if as_json:
        payload = {"runs_dir": str(settings.runs_dir), "latest": latest, "runs": runs}
        typer.echo(json.dumps(payload, indent=2))
        return
    if not runs:
        typer.echo(f"No runs yet under {settings.runs_dir}. Start one with `robosearch pass1`.")
        return
    typer.echo(f"Runs under {settings.runs_dir} (newest first):")
    for rec in runs:
        mark = "*" if rec["run_id"] == latest else " "
        if rec.get("error"):
            typer.echo(f" {mark} {rec['run_id']}  [unreadable: {rec['error']}]")
            continue
        typer.echo(
            f" {mark} {rec['run_id']}  stage={rec['stage']}  created={rec['created']}  "
            f"{_shard_line(rec['shards'])}"
        )
    typer.echo(f"LATEST -> {latest if latest else '(not set)'}")


# --------------------------------------------------------------------------- doctor
Level = Literal["PASS", "WARN", "FAIL"]
_GB: Final[int] = 1024**3
_DISK_WARN_GB: Final[int] = 50
_DISK_FAIL_GB: Final[int] = 5


@dataclass(frozen=True)
class _Check:
    name: str
    level: Level
    detail: str


def _check_python() -> _Check:
    v = sys.version_info
    text = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) >= (3, 12):
        return _Check("python", "PASS", text)
    return _Check("python", "FAIL", f"{text} (3.12 or newer required)")


def _check_platform() -> _Check:
    return _Check("platform", "PASS", f"{sys.platform} {platform.machine()}")


def _check_mujoco_gl() -> _Check:
    # Importing robosearch.sim exports MUJOCO_GL (never imports mujoco itself); ask what it
    # would choose against a copy of the environment so doctor changes nothing further.
    try:
        from robosearch.sim import configure_mujoco_gl

        backend = configure_mujoco_gl(env=dict(os.environ))
    except ValueError as exc:
        return _Check("mujoco_gl", "FAIL", str(exc))
    installed = importlib.util.find_spec("mujoco") is not None
    if not installed:
        return _Check(
            "mujoco_gl", "WARN", f"MUJOCO_GL={backend}, but the mujoco package is missing"
        )
    return _Check("mujoco_gl", "PASS", f"MUJOCO_GL={backend}; mujoco installed")


_DEVICE_PROBE_TIMEOUT_SEC: float = 30.0  # a cold torch import takes several seconds
_DEVICE_PROBE_SCRIPT: Final[str] = """
import json, sys
from robosearch.providers.device import resolve_device
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import DeviceChoice

def available(choice):
    try:
        resolve_device(choice)
        return True
    except ProviderUnavailableError:
        return False

out = {"mps": available(DeviceChoice.MPS), "cuda": available(DeviceChoice.CUDA)}
try:
    out["chosen"] = resolve_device(DeviceChoice(sys.argv[1]))
except ProviderUnavailableError as exc:
    out["error"] = str(exc)
print(json.dumps(out))
"""


def _check_device(settings: Settings) -> _Check:
    """Report mps/cuda availability from a short-lived child process.

    The probe imports torch (slow) and ``resolve_device`` may touch process state; a child keeps
    the CLI's own environment untouched and, unlike a thread, can really be killed on timeout.
    """
    if importlib.util.find_spec("torch") is None:
        return _Check("device", "WARN", "torch not installed; models would run on cpu")
    limit = _DEVICE_PROBE_TIMEOUT_SEC
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _DEVICE_PROBE_SCRIPT, settings.device.value],
            capture_output=True,
            text=True,
            timeout=limit,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _Check("device", "WARN", f"timed out after {limit:g}s (torch import hung?)")
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        return _Check("device", "FAIL", f"probe failed: {lines[-1] if lines else proc.returncode}")
    probe: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    detail = f"mps={'yes' if probe['mps'] else 'no'} cuda={'yes' if probe['cuda'] else 'no'}; "
    if "error" in probe:
        return _Check("device", "FAIL", detail + str(probe["error"]))
    chosen = str(probe["chosen"])
    detail += f"device={settings.device.value} -> {chosen}"
    return _Check("device", "PASS" if chosen != "cpu" else "WARN", detail)


def _check_libomp() -> _Check:
    brew = [Path("/opt/homebrew/opt/libomp"), Path("/usr/local/opt/libomp")]
    prefix = next((p for p in brew if p.exists()), None)
    if prefix is not None:
        return _Check("libomp", "PASS", f"found at {prefix}")
    if importlib.util.find_spec("lightgbm") is None:
        return _Check("libomp", "WARN", "no brew libomp and lightgbm is not installed")
    try:
        importlib.import_module("lightgbm")
    except (ImportError, OSError) as exc:
        return _Check(
            "libomp", "WARN", f"lightgbm cannot load ({type(exc).__name__}); brew install libomp"
        )
    return _Check("libomp", "PASS", "lightgbm imports (OpenMP runtime loadable)")


def _check_ffmpeg() -> _Check:
    binary = shutil.which("ffmpeg")
    if binary is not None:
        return _Check("ffmpeg", "PASS", binary)
    if importlib.util.find_spec("imageio_ffmpeg") is not None:
        return _Check("ffmpeg", "PASS", "imageio-ffmpeg bundled binary")
    return _Check("ffmpeg", "WARN", "no ffmpeg binary or imageio-ffmpeg (brew install ffmpeg)")


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _check_disk(settings: Settings) -> _Check:
    probe = _existing_ancestor(settings.data_dir)
    free_gb = shutil.disk_usage(probe).free / _GB
    detail = f"{free_gb:.1f} GB free at {probe}"
    if free_gb < _DISK_FAIL_GB:
        return _Check("disk", "FAIL", f"{detail} (need at least {_DISK_FAIL_GB} GB)")
    if free_gb < _DISK_WARN_GB:
        return _Check("disk", "WARN", f"{detail} (under {_DISK_WARN_GB} GB)")
    return _Check("disk", "PASS", detail)


def _check_data_dir(settings: Settings) -> _Check:
    path = settings.data_dir
    if path.exists():
        if not path.is_dir():
            return _Check("data_dir", "FAIL", f"{path} exists but is not a directory")
        if os.access(path, os.W_OK | os.X_OK):
            return _Check("data_dir", "PASS", f"{path} is writable")
        return _Check("data_dir", "FAIL", f"{path} is not writable")
    ancestor = _existing_ancestor(path)
    if os.access(ancestor, os.W_OK | os.X_OK):
        return _Check("data_dir", "WARN", f"{path} does not exist yet (will be created)")
    return _Check("data_dir", "FAIL", f"{path} does not exist and {ancestor} is not writable")


def _check_providers(settings: Settings) -> _Check:
    try:
        config = settings.load_providers()
    except ProvidersConfigError as exc:
        return _Check("providers", "FAIL", str(exc))
    tasks = config.tasks()
    for name, conf in tasks.items():  # defensive: the loader already enforces this
        if name not in PROVIDER_TASKS[conf.provider]:
            return _Check("providers", "FAIL", f"{name}: {conf.provider} cannot serve it")
    by_tier = {tier: [n for n, c in tasks.items() if c.tier is tier] for tier in Tier}
    summary = "; ".join(
        f"{tier.value}: {', '.join(names)}" for tier, names in by_tier.items() if names
    )
    return _Check("providers", "PASS", f"{settings.providers_config_path.name} valid ({summary})")


def _check_api(settings: Settings) -> _Check:
    keys = {
        provider: settings.has_api_key(provider) for provider in ("openai_api", "gemini_api")
    }  # booleans only: key values are never read out
    key_text = " ".join(f"{p}_key={'present' if ok else 'absent'}" for p, ok in keys.items())
    detail = f"allow_api={str(settings.allow_api).lower()}; {key_text}"
    level: Level = "PASS"
    ledger = settings.api_ledger_path
    if ledger.exists():
        from robosearch.providers.api_guard import ApiGuard

        spent = ApiGuard(settings).spent_usd()
        detail += f"; ledger ${spent:.4f} of ${settings.api_budget_usd:.2f}"
        if spent >= settings.api_budget_usd:
            level = "WARN"
    else:
        detail += f"; no ledger yet (budget ${settings.api_budget_usd:.2f})"
    return _Check("api", level, detail)


def _check_heavy_lock(settings: Settings) -> _Check:
    lock_path = settings.heavy_lock_path  # machine-wide, not under data_dir
    try:
        from robosearch.storage.heavy_lock import describe_holder, format_holder
    except ImportError:
        return _Check("heavy_lock", "WARN", f"heavy lock module not available (lock: {lock_path})")
    holder = describe_holder(lock_path)
    if holder is None:
        return _Check("heavy_lock", "PASS", f"free (lock: {lock_path})")
    return _Check("heavy_lock", "WARN", f"{format_holder(holder)} (lock: {lock_path})")


_CHECK_TIMEOUT_SEC: float = 3.0
_SLOW_CHECK_TIMEOUT_SEC: float = 30.0  # first torch / lightgbm import is legitimately slow


_PROBE_THREADS: Final[list[threading.Thread]] = []
"""Every probe thread started by ``_with_timeout`` (tests drain it to await abandoned probes)."""


def _with_timeout[T](fn: Callable[[], T], timeout: float) -> T:
    """Run ``fn`` in a daemon thread; raise ``TimeoutError`` if it is not done in ``timeout`` s.

    Protects ``doctor`` from probes that block forever (a stale network mount). The abandoned
    thread is a daemon, so it cannot keep the process alive.
    """
    values: list[T] = []
    errors: list[BaseException] = []

    def target() -> None:
        try:
            values.append(fn())
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    _PROBE_THREADS.append(thread)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"timed out after {timeout:g}s")
    if errors:
        raise errors[0]
    return values[0]


def _run_check(name: str, fn: Callable[[], _Check], timeout: float | None = None) -> _Check:
    limit = _CHECK_TIMEOUT_SEC if timeout is None else timeout
    try:
        return _with_timeout(fn, limit)
    except TimeoutError:
        return _Check(name, "WARN", f"timed out after {limit:g}s (stale mount or hung probe?)")
    except Exception as exc:
        return _Check(name, "FAIL", f"check crashed: {type(exc).__name__}: {exc}")


@app.command()
@_guarded
def doctor() -> None:
    """Read-only environment report: one PASS/WARN/FAIL line per check; exit 1 on any FAIL."""
    settings = get_settings()
    checks = [
        _run_check("python", _check_python),
        _run_check("platform", _check_platform),
        _run_check("mujoco_gl", _check_mujoco_gl),
        _run_check("device", lambda: _check_device(settings), _DEVICE_PROBE_TIMEOUT_SEC + 5),
        _run_check("libomp", _check_libomp, _SLOW_CHECK_TIMEOUT_SEC),
        _run_check("ffmpeg", _check_ffmpeg),
        _run_check("disk", lambda: _check_disk(settings)),
        _run_check("data_dir", lambda: _check_data_dir(settings)),
        _run_check("providers", lambda: _check_providers(settings)),
        _run_check("api", lambda: _check_api(settings)),
        _run_check("heavy_lock", lambda: _check_heavy_lock(settings)),
    ]
    for check in checks:
        typer.echo(f"[{check.level}] {check.name}: {check.detail}")
    failed = sum(1 for c in checks if c.level == "FAIL")
    warned = sum(1 for c in checks if c.level == "WARN")
    typer.echo(f"{len(checks) - failed - warned} passed, {warned} warning(s), {failed} failure(s)")
    if failed:
        raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    app()
