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
``robosearch.sim`` modules; ``annotate``, ``index``, ``search``, ``train-ts`` and ``serve``
(PLAN.md P2-17) drive the Phase 2 stages of ``robosearch.pipeline`` / ``robosearch.api`` and take
``--json`` to print the stage report for scripting; ``train`` (LightGBM LambdaMART per ranking
profile) and ``eval run|verdict|latency`` (the Gate G3 harness ``robosearch.ltr.evaluation``)
drive the Phase 3 stages (PLAN.md P3-15) and take ``--json`` too; ``simulate run|fit-eta|verify``
(PLAN.md P4-08) drives ``robosearch.ltr.simulation`` against the in-process API
(``robosearch.api.inprocess``) and prints its JSON; ``retrain``, ``promote
init|run|rollback|share|replay|status`` and ``eval gate-set register`` (ADR-0013; PLAN.md P4-06)
drive ``robosearch.ltr.retrain`` / ``robosearch.ltr.promotion`` (the only way to change what is
served; no HTTP route can) and never ask a question; ``status``, ``doctor`` and ``version`` are
functional. Phase 5: ``logs sync`` sends the local serving logs to the optional ClickHouse mirror
(ADR-0016); ``corpus documents`` prints the indexed documents of a run, read-only, for the
reproduction check of ADR-0017; ``pass1 --backend mjx`` and ``index --backend vespa`` are opt-in
(their packages are imported only when chosen); ``serve`` refuses a remote data lake (ADR-0015).
The orchestrator of ADR-0017 is NOT a command here: it is ``python -m robosearch.orchestration``,
which runs these commands as subprocesses. The
Phase 1 commands (and ``index`` / ``search``, which load models) are heavy: for more than
``_HEAVY_EPISODES`` episodes they print a hint to run under ``scripts/heavy_lock.py`` (CLAUDE.md
10.6) and warn when another process holds the machine-wide lock; they never take the lock
themselves. Summaries go to stdout, progress and diagnostics to stderr. Importing this module
has no side effects beyond creating the Typer app, so ``spawn``-ed workers re-importing
``__main__`` are safe.

Exit codes: 0 success; 2 usage error (typer/click standard, invalid or unknown options);
1 any other failure (one ``error:`` line on stderr, a traceback only with ``--verbose``; a
refused promotion command prints one ``error: refused:`` line per reason; ``retrain`` without a
candidate); ``doctor`` also exits 1 when a check FAILs; ``simulate run|fit-eta`` exit 3 when the
swap sample gave no usable ``eta`` or one outside the tolerance; ``promote run`` exits 3 when a
served model was demoted to RRF and 4 when the run was rejected or incomplete or a served model
ended ``not_evaluable`` (ADR-0013 D-14); ``promote replay`` exits 1 when the recorded digest is
not reproduced (changed inputs included) and 4 when the ledger holds no completed run of that id
or cannot be read.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.util
import io
import ipaddress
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
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Protocol, cast

import typer
import typer.exceptions
from pydantic import ValidationError

from robosearch import __version__
from robosearch.cli_casp import casp_app
from robosearch.cli_er import er_app
from robosearch.schemas.ltr import RankingProfile
from robosearch.schemas.physics import PhysicsBackend
from robosearch.schemas.usecase import OutcomeRelation
from robosearch.settings import (
    PROVIDER_TASKS,
    ProvidersConfigError,
    Settings,
    Tier,
    get_settings,
    override_settings,
)

if TYPE_CHECKING:
    from robosearch.ltr.promotion import LookSummary
    from robosearch.ltr.trainer import TrainerConfig
    from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse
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
eval_app = typer.Typer(
    name="eval",
    help="Ranking evaluation of Gate G3 (run, verdict, latency) and fresh gate sets.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(eval_app, name="eval")
gate_set_app = typer.Typer(
    name="gate-set",
    help="Fresh evaluation sets of the promotion gate (ADR-0013 D-9).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
eval_app.add_typer(gate_set_app, name="gate-set")
promote_app = typer.Typer(
    name="promote",
    help="The promotion gate and the promoted pointers: what `serve` loads (ADR-0013).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(promote_app, name="promote")
simulate_app = typer.Typer(
    name="simulate",
    help="Simulated-user feedback sessions against the in-process API, and the eta fit.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(simulate_app, name="simulate")
logs_app = typer.Typer(
    name="logs",
    help="The optional ClickHouse mirror of the serving logs; the local logs are the source of "
    "truth (ADR-0016).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(logs_app, name="logs")
app.add_typer(er_app, name="er")  # Phase 7 ER-Sim-Bench commands (cli_er.py, ADR-0023)
app.add_typer(casp_app, name="casp")  # Phase 8 Code as Search Policies (cli_casp.py, ADR-0024)


class EvalSplit(StrEnum):
    """Tier 1 fold of ``eval run`` (== ``robosearch.ltr._eval.split.SPLITS``; a test pins it)."""

    TEST = "test"
    VAL = "val"


class VerdictRule(StrEnum):
    """G3 rule of ``eval verdict --rule`` (== ``ltr._eval.verdict.RULES``; a test pins it)."""

    ADR_0009 = "adr-0009"
    ADR_0012_REV1 = "adr-0012-rev1"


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
)
_MAX_ERROR_CHARS: Final[int] = 400
_RUN_STEM_CHARS: Final[int] = 40  # default run id = <stem>-s<seed>-n<episodes> must fit 64 chars
_RUN_ID_CHARS: Final[int] = 64


def _redact(text: str) -> str:
    """``text`` without secrets, absolute paths (spaces included) and ``file://`` URIs."""
    from robosearch.api.scrubbing import scrub_paths  # pure ``re``: cheap on the error path

    for pattern, replacement in _SCRUBBERS:
        text = pattern.sub(replacement, text)
    return scrub_paths(text, single_component=True, uris="file")


def _scrub(text: str) -> str:
    """One line with secrets and absolute paths removed (errors may name either)."""
    return " ".join(_redact(text).split())[:_MAX_ERROR_CHARS]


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


def _default_pass1_run_id(config_path: Path, episodes: int, seed: int, suffix: str = "") -> str:
    """Deterministic id, so re-running the same command resumes the same run. ``suffix`` names
    the options that changed what is generated relative to the config file."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", config_path.stem)
    stem = re.sub(r"\.{2,}", ".", stem)[:_RUN_STEM_CHARS]  # check_run_id forbids ".."
    tail = f"-s{seed}-n{episodes}{suffix}"
    if suffix:
        stem = stem[: max(1, _RUN_ID_CHARS - len(tail))]
    stem = stem.strip("-._") or "run"  # must start alphanumeric (check_run_id)
    return f"{stem}{tail}"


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


def _missing_module(exc: ImportError, *roots: str) -> bool:
    """Whether ``exc`` is about one of the top-level packages ``roots``."""
    return (exc.name or "").split(".")[0] in roots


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
    backend: Annotated[
        PhysicsBackend | None,
        typer.Option(
            "--backend",
            case_sensitive=False,
            help="Physics backend (default: the config's). mjx needs the mjx extra, supports "
            "Franka box scenes only and is a slow correctness backend (ADR-0018).",
        ),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option(
            "--max-steps",
            min=1,
            max=1_000_000_000,
            help="Cap on physics steps per episode, for tests (default: the config's; none runs "
            "the whole controller program).",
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
    suffix = ""
    if backend is not None:
        updates["physics_backend"] = backend
        if backend is not loaded.physics_backend:
            suffix += f"-{backend.value}"
    if max_steps is not None:
        updates["max_steps"] = max_steps
        if max_steps != loaded.max_steps:
            suffix += f"-t{max_steps}"
    cfg = loaded.model_copy(update=updates) if updates else loaded
    rid = run_id or _default_pass1_run_id(config_path, cfg.n_episodes, cfg.run_seed, suffix)
    on_mjx = cfg.physics_backend is PhysicsBackend.mjx
    # every MJX run compiles for a minute and steps slowly: heavy whatever its size
    _heavy_job_notice("pass1", None if on_mjx else cfg.n_episodes, settings)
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
    except ImportError as exc:
        if not (on_mjx and _missing_module(exc, "jax", "jaxlib", "mujoco")):
            raise
        raise _fail(
            f"the mjx physics backend needs the mjx extra ({exc}): run "
            "`uv sync --extra ml-local --extra mjx`"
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
    stage: Annotated[
        str | None,
        typer.Option(
            "--stage",
            help=(
                "Run one stage: pass1, pass2 (on the episodes that exist) or all. Needed for an "
                "ER-planned corpus (pass1.er_plan, e.g. bench-erplan): run Pass 0 and `er plan "
                "run` first. Absent: build end to end (refused for an ER-planned corpus)."
            ),
        ),
    ] = None,
    target_accepted: Annotated[
        int,
        typer.Option(
            "--target-accepted",
            min=1,
            help=(
                "ER-planned corpus, Pass 1: accepted plans at which `er plan run` stopped "
                "(its --target-accepted); slots after that point may have no plan record."
            ),
        ),
    ] = 300,
) -> None:
    """Build (or resume) a benchmark corpus end to end (or one --stage) and print its report."""
    from robosearch.sim.corpus import (
        CorpusStage,
        build_corpus,
        build_corpus_stage,
        load_corpus_config,
    )

    settings = get_settings()
    chosen: CorpusStage | None = None
    if stage is not None:
        try:
            chosen = CorpusStage(stage)
        except ValueError:
            raise _usage_exit(
                f"invalid --stage {stage!r}: expected one of "
                f"{', '.join(s.value for s in CorpusStage)}"
            ) from None
    cfg = load_corpus_config(name_or_path)
    size = cfg.pass1.n_episodes
    if chosen is None or (chosen is CorpusStage.all and cfg.pass1.er_plan is None):
        # today's behaviour, byte for byte (a staged build of a plain corpus is the same build)
        if cfg.pass1.er_plan is None:  # an ER-planned corpus is refused below, nothing heavy runs
            _heavy_job_notice(
                "corpus build" if chosen is None else "corpus build --stage all", size, settings
            )
        report = build_corpus(
            name_or_path, settings=settings, progress=lambda message: typer.echo(message, err=True)
        )
        data: dict[str, object] = report.model_dump(mode="json")
        width = max((len(k) for k in data), default=0)
        for key, value in data.items():
            typer.echo(f"{key:<{width}}  {_format_report_value(key, value)}")
        if not report.balance_ok:
            typer.echo("warning: corpus is not balanced (balance_ok=False)", err=True)
        return
    _heavy_job_notice(f"corpus build --stage {chosen.value}", size, settings)
    staged = build_corpus_stage(
        name_or_path,
        stage=chosen,
        settings=settings,
        progress=lambda message: typer.echo(message, err=True),
        target_accepted=target_accepted,
    )
    flat: dict[str, object] = staged.model_dump(mode="json", exclude={"report"})
    if staged.report is not None:
        flat.update({f"report.{k}": v for k, v in staged.report.model_dump(mode="json").items()})
    width = max((len(k) for k in flat), default=0)
    for key, value in flat.items():
        typer.echo(f"{key:<{width}}  {_format_report_value(key.split('.')[-1], value)}")
    if staged.report is not None and not staged.report.balance_ok and not staged.er_planned:
        typer.echo("warning: corpus is not balanced (balance_ok=False)", err=True)


@corpus_app.command("fingerprint")
@_guarded
def corpus_fingerprint_cmd(
    name: Annotated[str, typer.Argument(help="Corpus name (bench-tiny, ...).")],
) -> None:
    """Print the deterministic fingerprint of a built corpus."""
    from robosearch.sim.corpus import corpus_fingerprint

    typer.echo(corpus_fingerprint(name, get_settings()))


# --------------------------------------------------------------------------- Phase 2 helpers
_PROGRESS_EVERY: Final[int] = 25
"""Episodes between two compact progress lines of ``annotate`` / ``index``."""
_DEFAULT_HOST: Final[str] = "127.0.0.1"  # == robosearch.api.config.DEFAULT_HOST (a test pins it)
_DEFAULT_INDEX_NAME: Final[str] = "default"  # == create_app's default; search/serve without a name
_INDEX_MANIFEST_FILE: Final[str] = "index_manifest.json"
_CAPTION_CHARS: Final[int] = 70
_MAX_TOP_K: Final[int] = 200  # == robosearch.api.config.MAX_TOP_K
_SEARCH_TOP_K: Final[int] = 10  # `search` without --top-k (and without a preset top_k)
_MAX_PER_EPISODE: Final[int] = 1000  # == SearchRequest.max_per_episode upper bound


def _scrub_text(text: str) -> str:
    """``text`` without secrets, absolute paths and URIs; layout (whitespace, length) is kept."""
    from robosearch.api.errors import scrub as scrub_uris

    text = _redact(text)
    return scrub_uris(text, limit=len(text) + 3)


def _scrub_json(value: object) -> object:
    """Deep copy of a JSON-like ``value`` with every string VALUE scrubbed (keys are kept)."""
    if isinstance(value, str):
        return _scrub_text(value)
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return {k: _scrub_json(v) for k, v in mapping.items()}
    if isinstance(value, (list, tuple)):
        items = cast("list[object]", value)
        return [_scrub_json(v) for v in items]
    return value


def _echo_json(payload: object) -> None:
    """Print ``payload`` as JSON on stdout; machine output is scrubbed like the error lines."""
    safe = _scrub_json(payload)
    typer.echo(json.dumps(safe, indent=2, ensure_ascii=False, sort_keys=False))


def _checked_name(value: str, what: str) -> str:
    """``check_name`` whose failure is a usage error (exit 2, one scrubbed line)."""
    from robosearch.pipeline._stage import check_name

    try:
        return check_name(value, what)
    except ValueError as exc:
        raise _usage_exit(_scrub(str(exc))) from exc


def _rebuild_hint(exc: BaseException) -> str:
    """The error text plus the rebuild hint (once: some refusals already carry it)."""
    text = str(exc)
    if "--rebuild" in text:
        return text
    return f"{text}; re-run `robosearch index --rebuild` to re-embed the index"


def _episode_progress(stage: str, *, every: int = _PROGRESS_EVERY) -> Callable[[str, str], None]:
    """A ``progress(episode_id, status)`` callback printing a compact count line every ``every``
    episodes; a failed or busy episode is reported at once (stderr; ids are ULIDs, no paths)."""
    counts: Counter[str] = Counter()

    def report(episode_id: str, status: str) -> None:
        counts[status] += 1
        if status in {"failed", "busy"}:
            typer.echo(f"{stage}: {status} {episode_id}", err=True)
        done = sum(counts.values())
        if done % every == 0:
            detail = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            typer.echo(f"{stage}: {done} episodes ({detail})", err=True)

    return report


def _failed_lines(failed: dict[str, str], *, limit: int = 5) -> str:
    return "; ".join(f"{eid}: {_scrub(msg)}" for eid, msg in list(failed.items())[:limit])


def _clip(text: str, width: int) -> str:
    one = " ".join(text.split())
    return one if len(one) <= width else one[: width - 1] + "…"


def _available_indexes(settings: Settings) -> list[str]:
    """Names of the indexes under ``settings.index_dir`` that have a manifest (best effort)."""
    try:
        return sorted(
            entry.name
            for entry in settings.index_dir.iterdir()
            if (entry / _INDEX_MANIFEST_FILE).is_file()
        )
    except OSError:
        return []


def _missing_index_message(settings: Settings, index_name: str) -> str:
    found = _available_indexes(settings)
    available = f"available: {', '.join(found)}" if found else "no index has been built yet"
    return (
        f"no index named {index_name!r} ({available}); "
        f"build one with `robosearch index --run-id <run> --index-name {index_name}`"
    )


# --------------------------------------------------------------------------- corpus documents
_FETCH_BATCH: Final[int] = 500
_LAKE_PLACEHOLDER: Final[str] = "<lake>"


def _index_dump(settings: Settings, run_id: str, index_name: str) -> dict[str, Any]:
    """Every document the local index holds for the annotated segments of ``run_id``, with the
    lake root replaced by ``<lake>`` (layout: ``robosearch.orchestration.compare.DUMP_LAYOUT``)."""
    from robosearch.index.local_backend import LocalIndexBackendFactory
    from robosearch.schemas import IndexManifest, uri_from_local_path
    from robosearch.storage.annotation_store import AnnotationStore
    from robosearch.storage.catalog import Catalog
    from robosearch.storage.lake_paths import LakePaths

    path = settings.index_dir / index_name
    manifest_file = path / _INDEX_MANIFEST_FILE
    if not manifest_file.is_file():
        raise _fail(_missing_index_message(settings, index_name))
    manifest = IndexManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    lake = LakePaths.from_settings(settings)
    store = AnnotationStore(lake)
    ids: list[str] = []
    for episode in Catalog(lake).query_episodes(run_id=run_id):
        record = store.read(episode.episode_id)
        if record is not None:
            ids += [segment.segment_id for segment in record.segments]
    if not ids:
        raise _fail(f"no annotated segments of run {run_id!r} in the data lake")
    ids.sort()
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), manifest, create=False)
    try:
        found = [
            document
            for start in range(0, len(ids), _FETCH_BATCH)
            for document in backend.fetch(ids[start : start + _FETCH_BATCH])
        ]
        count = backend.count()
    finally:
        backend.close()
    prefix = lake.root.rstrip("/") + "/"
    documents: dict[str, Any] = {}
    for document in found:
        fields = document.model_dump(mode="json", exclude={"vectors"})
        uris: dict[str, str | None] = fields["uris"]
        for key, uri in uris.items():
            if uri is None:
                continue
            if not uri.startswith(prefix):
                raise _fail(
                    f"segment {document.segment_id}: {key} points outside the data lake; "
                    "the dump would hold a location"
                )
            uris[key] = f"{_LAKE_PLACEHOLDER}/{uri[len(prefix) :]}"
        documents[document.segment_id] = {
            "fields": fields,
            "vectors": document.vectors.model_dump(mode="json"),
        }
    return {
        "layout": 1,
        "run_id": run_id,
        "index_name": index_name,
        "annotated_segments": len(ids),
        "count": count,
        "manifest": manifest.model_dump(mode="json", exclude={"created_at", "segment_count"}),
        "documents": documents,
    }


@corpus_app.command("documents")
@_guarded
def corpus_documents(
    run_id: Annotated[str, typer.Argument(help="Run whose indexed segments are printed.")],
    index_name: Annotated[
        str | None,
        typer.Option("--index-name", help="Local index directory name (default: the run id)."),
    ] = None,
) -> None:
    """Print the local index's documents of a run as JSON (vectors included, lake root removed)."""
    from robosearch.pipeline._stage import resolve_source_run

    _check_explicit_run_id(run_id)
    settings = get_settings()
    resolved = resolve_source_run(settings.runs_dir, run_id)
    name = _checked_name(index_name, "index name") if index_name is not None else resolved
    dump = _index_dump(settings, resolved, name)
    # data, not diagnostics: printed as it is (the only locations were replaced above)
    typer.echo(json.dumps(dump, sort_keys=True, allow_nan=False))


# --------------------------------------------------------------------------- annotate
@app.command()
@_guarded
def annotate(
    run_id: Annotated[str, typer.Option("--run-id", help="Run to annotate ('latest').")] = "latest",
    episode_ids: Annotated[
        list[str] | None,
        typer.Option("--episode-id", help="Annotate only this episode (repeatable)."),
    ] = None,
    vlm: Annotated[
        bool | None,
        typer.Option(
            "--vlm/--no-vlm",
            help="Run the optional VLM caption pass on eligible rendered segments (loads a "
            "model; default: off, ADR-0004).",
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the stage report as JSON on stdout.")
    ] = False,
) -> None:
    """Annotate every episode of a run: events, SAX, stats and template captions. Resumable."""
    from robosearch.pipeline.annotator import annotate_run, load_annotator_config

    _check_explicit_run_id(run_id)
    settings = get_settings()
    config = load_annotator_config()
    if vlm is not None:
        config = config.model_copy(update={"vlm": config.vlm.model_copy(update={"enabled": vlm})})
    if config.vlm.enabled:
        _heavy_job_notice("annotate --vlm", None, settings)
    report = annotate_run(
        run_id,
        settings=settings,
        config=config,
        episode_ids=episode_ids or None,
        progress=_episode_progress("annotate"),
    )
    if as_json:
        _echo_json(report.to_dict())
    else:
        typer.echo(f"annotate run_id={report.run_id}")
        typer.echo(
            f"episodes: {report.episodes_total} total; annotated {report.annotated}, "
            f"recovered {report.recovered}, skipped {len(report.skipped)}, "
            f"failed {len(report.failed)}, busy {len(report.busy)}"
        )
        by_type = " ".join(f"{k}={v}" for k, v in sorted(report.segments_by_type.items()))
        typer.echo(
            f"segments: {report.segments_total} total ({report.segments_annotated} written now"
            f"{'; ' + by_type if by_type else ''}); rendered episodes {report.rendered_episodes}"
        )
        typer.echo(f"annotation config: {report.annotation_config_sha256[:12]}")
        typer.echo(f"wall: {report.wall_sec:.1f} s")
    if not report.ok:
        raise _fail(
            f"annotate incomplete: {len(report.failed)} failed, {len(report.busy)} busy "
            f"({_failed_lines(report.failed) or ', '.join(report.busy[:5])}); "
            f"completed episodes are saved, re-run with --run-id {report.run_id} to retry"
        )


# --------------------------------------------------------------------------- index
_DEPLOY_SCRIPT: Final[str] = "scripts/vespa_deploy.py"
_DEPLOY_HINT: Final[str] = (
    "the Vespa server must be running and the layout of this index deployed: uv run --no-sync "
    f"python {_DEPLOY_SCRIPT} deploy --layout "
    "<text,wrist,third,canonical,robot dims of providers.yaml; 0 = absent>"
)
_VESPA_EXTRA: Final[str] = "--extra vespa"
_CAUSE_CHARS: Final[int] = 150


def _vespa_unavailable_message(exc: BaseException) -> str:
    """The backend's message when it already says what to do (the deploy command, or the missing
    extra), else that plus a hint (the cause is clipped so the hint survives the line limit)."""
    text = str(exc)
    if _DEPLOY_SCRIPT in text or _VESPA_EXTRA in text:
        return text
    return f"{_clip(_scrub(text), _CAUSE_CHARS)}; {_DEPLOY_HINT}"


def _parse_caption_overlay(spec: str | None) -> str | None:
    """The partition id of ``--caption-overlay er:<partition_id>`` (``None``: the option is absent).

    Usage error (exit 2) for another prefix, an empty or a malformed id, before anything is read.
    """
    if spec is None:
        return None
    kind, _, partition_id = spec.partition(":")
    if kind != "er" or not partition_id:
        raise _usage_exit("--caption-overlay must look like er:<partition_id>")
    from robosearch.schemas.er import parse_partition_id

    try:
        parse_partition_id(partition_id)
    except ValueError as exc:
        raise _usage_exit(_scrub(str(exc))) from exc
    return partition_id


def _overlay_payload(report: Any) -> dict[str, Any]:
    """``--json`` of an overlay build: the index report, the apply counts and the identity."""
    import dataclasses

    return {
        "index": report.index.to_dict(),
        "apply": dataclasses.asdict(report.apply),
        "identity": dict(report.identity),
        "resumed": report.resumed,
    }


def _print_overlay(report: Any) -> None:
    applied = report.apply
    typer.echo(
        f"caption overlay: {applied.overlaid} of {applied.requested} accepted caption(s) applied "
        f"(already applied {applied.already_applied}, not in the index {applied.not_in_index}, "
        f"foreign VLM base {applied.base_already_vlm}, text re-embedded {applied.reembedded}, "
        f"degenerate {applied.degenerate_text})" + (" (resumed)" if report.resumed else "")
    )
    typer.echo("overlay identity:")
    _echo_json(dict(report.identity))


@app.command()
@_guarded
def index(
    run_id: Annotated[str, typer.Option("--run-id", help="Run to index ('latest').")] = "latest",
    backend: Annotated[
        Backend, typer.Option("--backend", help="Index backend.", case_sensitive=False)
    ] = Backend.LOCAL,
    export_vespa: Annotated[
        bool,
        typer.Option(
            "--export-vespa",
            help="Not implemented (no feed-file export); feed a server with --backend vespa.",
        ),
    ] = False,
    index_name: Annotated[
        str | None,
        typer.Option("--index-name", help="Index directory name (default: the run id)."),
    ] = None,
    rebuild: Annotated[
        bool,
        typer.Option(
            "--rebuild",
            help="Delete this index and build it from scratch (after changing a model, a "
            "revision or an embedding option).",
        ),
    ] = False,
    caption_overlay: Annotated[
        str | None,
        typer.Option(
            "--caption-overlay",
            help="er:<partition_id>: build a NEW index (local backend) whose captions append the "
            "accepted ER captions of that partition (ADR-0023 A-23); never calls the API and "
            "writes no annotation file. It loads the local text embedder: run it under "
            "scripts/heavy_lock.py. The default --index-name becomes <run id>-er.",
        ),
    ] = None,
    resume_overlay: Annotated[
        bool,
        typer.Option(
            "--resume-overlay",
            help="With --caption-overlay: wipe and rebuild an overlay index left by a hard kill "
            "(only if it carries this build's start marker).",
        ),
    ] = False,
    adopt_unmarked: Annotated[
        bool,
        typer.Option(
            "--adopt-unmarked",
            help="With --caption-overlay: continue an existing index without an overlay identity "
            "in place, without any check (only when it is known to be this build's).",
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the stage report as JSON on stdout.")
    ] = False,
) -> None:
    """Embed the annotated segments of a run and build the search index. Resumable.

    `--backend vespa` needs the vespa extra, a running server and an explicitly deployed layout
    (scripts/vespa_deploy.py); use a different --index-name per backend. `search` and `serve` read
    local indexes only.

    `--caption-overlay er:<partition_id>` builds a separate local index (never the base index, never
    the API, no key) from the stored ER caption records: each caption is checked in code against the
    physics facts and appended to the template caption only if it passes. Exit 2 for a refused
    overlay (malformed partition, base index name, foreign prompt version or index).
    """
    from robosearch.pipeline._stage import resolve_source_run
    from robosearch.pipeline.indexer import (
        IndexBuildError,
        IndexBuildMismatchError,
        IndexLedgerError,
        index_run,
    )
    from robosearch.schemas import IndexUnavailableError, ManifestMismatchError

    if export_vespa:
        raise _usage_exit(
            "--export-vespa is not implemented; use --backend vespa to feed a Vespa index"
        )
    _check_explicit_run_id(run_id)
    partition_id = _parse_caption_overlay(caption_overlay)
    if partition_id is None and (resume_overlay or adopt_unmarked):
        raise _usage_exit("--resume-overlay and --adopt-unmarked need --caption-overlay")
    if partition_id is not None and (
        backend is not Backend.LOCAL or (resume_overlay and adopt_unmarked)
    ):
        raise _usage_exit(
            "--caption-overlay builds a local index (use --backend local) and takes at most one "
            "of --resume-overlay and --adopt-unmarked"
        )
    settings = get_settings()
    resolved = resolve_source_run(settings.runs_dir, run_id)
    overlay_errors: tuple[type[Exception], ...] = ()
    overlay_report: Any = None
    if partition_id is not None:
        from robosearch.pipeline.er_caption import (
            CaptionOverlayError,
            CaptionSchemaError,
            default_overlay_index_name,
        )

        overlay_errors = (CaptionOverlayError, CaptionSchemaError)
        name = (
            _checked_name(index_name, "index name")
            if index_name is not None
            else default_overlay_index_name(resolved)
        )
        if name == resolved:
            raise _usage_exit(
                f"the overlay index must have a new name, not the base index {resolved!r}"
            )
    else:
        name = _checked_name(index_name, "index name") if index_name is not None else resolved
    _heavy_job_notice("index", None, settings)
    try:
        factory = None
        if backend is Backend.VESPA:  # imported only when chosen (optional extra)
            from robosearch.index.vespa_backend import VespaIndexBackendFactory

            factory = VespaIndexBackendFactory()
        if partition_id is not None:
            from robosearch.pipeline.er_caption import run_caption_overlay

            overlay_report = run_caption_overlay(
                resolved,
                index_name=name,
                partition_id=partition_id,
                settings=settings,
                base_index_name=resolved,
                rebuild=rebuild,
                resume=resume_overlay,
                adopt_unmarked=adopt_unmarked,
                progress=_episode_progress("index"),
            )
            report = overlay_report.index
        else:
            report = index_run(
                resolved,
                index_name=name,
                settings=settings,
                rebuild=rebuild,
                backend_factory=factory,
                progress=_episode_progress("index"),
            )
    except overlay_errors as exc:
        raise _usage_exit(_scrub(f"{type(exc).__name__}: {exc}")) from exc
    except IndexUnavailableError as exc:
        raise _fail(_vespa_unavailable_message(exc)) from exc
    except (ManifestMismatchError, IndexBuildMismatchError, IndexLedgerError) as exc:
        raise _fail(f"{type(exc).__name__}: {exc}; use --rebuild to start this index over") from exc
    except IndexBuildError as exc:
        raise _fail(f"{exc}; run `robosearch annotate --run-id {resolved}` first") from exc
    if as_json:
        if overlay_report is None:
            _echo_json(report.to_dict())
        else:
            _echo_json(_overlay_payload(overlay_report))
    else:
        chosen = "" if backend is Backend.LOCAL else f" backend={backend.value}"
        typer.echo(f"index name={report.index_name} run_id={report.run_id}{chosen}")
        typer.echo(
            f"episodes: {report.episodes_total} total, {report.episodes_annotated} annotated; "
            f"indexed {report.indexed}, already done {report.skipped_done}, "
            f"not annotated {report.not_annotated}, failed {len(report.failed)}, "
            f"busy {len(report.busy)}"
        )
        typer.echo(
            f"segments: {report.segments_fed} fed now, {report.docs_in_index} in the index, "
            f"{report.rejected} rejected{' (rebuilt)' if report.rebuilt else ''}"
        )
        for vector_field, identity in sorted(report.vector_fields.items()):
            typer.echo(
                f"vectors: {vector_field}={identity} "
                f"({report.vectors_by_field.get(vector_field, 0)} fed now)"
            )
        typer.echo(f"index size: {_human_bytes(report.index_bytes)}; wall {report.wall_sec:.1f} s")
        if overlay_report is not None:
            _print_overlay(overlay_report)
    if not report.ok:
        extra = "; ".join(_scrub(e) for e in report.errors[:3])
        raise _fail(
            f"index incomplete: {len(report.failed)} failed, {len(report.busy)} busy, "
            f"{report.rejected} rejected ({_failed_lines(report.failed) or extra}); "
            f"re-run with --run-id {report.run_id} --index-name {name} to resume"
        )


# --------------------------------------------------------------------------- search
def _search_payload(response: SearchResponse, index_name: str) -> dict[str, Any]:
    """The full result as JSON-safe data: hits (with a document summary), plan, legs, timings."""
    plan = response.plan.model_copy(
        update={
            "ts_query_waveform": None,
            "vector_queries": tuple(q for q in response.plan.vector_queries if q.vector is None),
        }
    )
    hits: list[dict[str, Any]] = []
    for hit, cand in zip(response.hits(), response.candidates, strict=True):
        seg = cand.segment
        entry: dict[str, Any] = hit.model_dump(mode="json")
        entry.update(
            robot_model=seg.params.robot_model,
            task_success=seg.params.task_success,
            failure_mode=str(seg.params.failure_mode),
            segment_type=str(seg.segment_type),
            phase_label=None if seg.phase_label is None else str(seg.phase_label),
            caption_en=seg.auto_caption_en,
            event_sequence_tokens=seg.event_sequence_tokens,
        )
        hits.append(entry)
    timings = response.timings
    return {
        "query_id": response.query_id,
        "query": response.query_text,
        "index_name": index_name,
        "ranking_profile": str(response.ranking_profile),
        "hits": hits,
        "plan": plan.model_dump(mode="json"),
        "legs": [
            {
                "leg_id": leg.leg_id,
                "status": leg.status,
                "n_hits": leg.n_hits,
                "latency_ms": round(leg.latency_ms, 3),
                "reason": None if leg.reason is None else _scrub(leg.reason),
            }
            for leg in response.legs
        ],
        "n_fused": response.n_fused,
        "n_suppressed": len(response.suppressed),
        "notes": [_scrub(n) for n in response.notes],
        "timings_ms": {
            "plan": timings.plan_ms,
            "vectors": timings.vectors_ms,
            "recall": timings.recall_ms,
            "fusion": timings.fusion_ms,
            "hydrate": timings.hydrate_ms,
            "dtw": timings.dtw_ms,
            "rerank": timings.rerank_ms,
            "postprocess": timings.postprocess_ms,
            "total": timings.total_ms,
        },
    }


def _legs_summary(response: SearchResponse) -> str:
    parts: list[str] = []
    for leg in response.legs:
        if leg.status == "ok":
            parts.append(f"{leg.leg_id}={leg.n_hits}")
        else:
            parts.append(f"{leg.leg_id}={leg.status}")
    return " ".join(parts) or "-"


def _print_search_table(response: SearchResponse) -> None:
    rows: list[tuple[str, ...]] = []
    for rank, (cand, score) in enumerate(zip(response.candidates, response.scores, strict=True), 1):
        seg = cand.segment
        outcome = "success" if seg.params.task_success else str(seg.params.failure_mode)
        phase = str(seg.phase_label) if seg.phase_label is not None else str(seg.segment_type)
        rows.append(
            (
                str(rank),
                seg.segment_id,
                seg.params.robot_model,
                outcome,
                phase,
                f"{score:.4f}",
                _clip(seg.auto_caption_en, _CAPTION_CHARS),
                ",".join(sorted(cand.channel_ranks)),
            )
        )
    header = ("#", "segment_id", "robot", "outcome", "phase", "score", "caption_en", "hit_legs")
    widths = [
        max(len(header[i]), *(len(r[i]) for r in rows)) if rows else len(header[i])
        for i in range(len(header))
    ]
    widths[-2] = _CAPTION_CHARS  # captions may be CJK-wide: keep the column stable
    typer.echo("  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True)).rstrip())
    for row in rows:
        typer.echo("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())
    if not rows:
        typer.echo("(no results)")
    typer.echo(
        f"profile={response.ranking_profile} fused={response.n_fused} "
        f"suppressed={len(response.suppressed)} total={response.timings.total_ms:.0f} ms"
    )
    typer.echo(f"legs: {_legs_summary(response)}")


_USECASE_HELP: Final[str] = (
    "Use-case preset (configs/search/usecases/<name>.yaml; ADR-0021). An option given "
    "explicitly wins over the preset's value."
)
_MAX_PER_EPISODE_HELP: Final[str] = "Show at most this many segments per episode."
_EXCLUDE_HELP: Final[str] = (
    "Hide (or, with --include-same-episode, show) segments of the seed / example segment's "
    "episode; default: the preset's, else shown."
)
_AXES_HELP: Final[str] = (
    "(comma-separated and/or repeated; axes: robot_model, task_type, object, task_success, "
    "friction_bin, mass_bin; an empty value means none and overrides the preset)"
)


def _print_notes(response: SearchResponse) -> None:
    for note in response.notes:
        typer.echo(f"note: {_scrub(note)}")


def _usecase_errors() -> tuple[type[Exception], ...]:
    """The request errors of presets and variation, reported as one ``error:`` line (exit 1)."""
    from robosearch.search.orchestrator import ExampleSegmentNotFoundError, VariationError
    from robosearch.search.usecases import UnknownUseCaseError, UseCaseConfigError

    return (UnknownUseCaseError, UseCaseConfigError, VariationError, ExampleSegmentNotFoundError)


def _check_effective_top_k(top_k: int) -> None:
    """The cap of ``--top-k`` (``_MAX_TOP_K``) on the EFFECTIVE value: the option, else the
    preset's, else the default; above it is one ``error:`` line (exit 1), the API's 422
    ``top_k_out_of_range``. Read at call time (tests lower it)."""
    if top_k > _MAX_TOP_K:
        raise _fail(f"top_k_out_of_range: top_k must be in [1, {_MAX_TOP_K}], got {top_k}")


def _similar_top_k(
    orchestrator: SearchOrchestrator,
    usecase: str | None,
    *,
    top_k: int | None,
    profile: RankingProfile | None,
) -> int:
    """The effective ``top_k`` of ``similar`` (``SearchOrchestrator.similar_request``'s
    precedence): the option, else the preset's, else the resolved profile's (option > preset's >
    ``similar_to_segment.default_profile``). Raises ``UnknownUseCaseError`` for an unknown
    preset."""
    if top_k is not None:
        return top_k
    if usecase is not None:
        preset = orchestrator.usecases.get(usecase)
        if preset.top_k is not None:
            return preset.top_k
        if profile is None:
            profile = preset.ranking_profile
    profiles = orchestrator.profiles
    return profiles.get(profile if profile is not None else profiles.similar.default_profile).top_k


def _request_error(exc: Exception) -> str:
    code = getattr(exc, "code", None)
    if isinstance(exc, ValidationError):  # VariationRequest rules (duplicates, keep/vary overlap)
        return "invalid_variation: " + "; ".join(str(e["msg"]) for e in exc.errors())
    return f"{code}: {exc}" if isinstance(code, str) else str(exc)


_MEDIA_HELP: Final[str] = (
    "Search by an image (JPEG, PNG, WebP) or an MP4 clip instead of text; QUERY is then optional "
    "text. The media is parsed by ER only with the API tier allowed (--allow-api), otherwise the "
    "safe plan (visual legs plus text) runs. People in the media need notice and consent under "
    "the Gemini API terms; with the API tier the frames are sent to Google. Nothing is stored."
)
_MEDIA_CAMERAS: Final[tuple[str, ...]] = ("third", "wrist", "both")


def _search_media(
    path: Path,
    *,
    text: str | None,
    index_name: str,
    top_k: int | None,
    usecase: str | None,
    profile: str | None,
    camera: str,
    as_json: bool,
) -> None:
    """``search --media PATH``: the media-query service of ``api/media_search.py`` with the same
    limits as ``POST /v1/search/media``; prints the table and the parsed-plan summary (``--json``:
    the search payload plus a ``media`` block). Input errors exit 1 with one ``error: <code>: ...``
    line BEFORE the index is opened (an unknown ``profile`` is refused by the service before any
    decode, embedding or ER call: ``error: unknown_profile: ...``, exit 1)."""
    from robosearch.api.media_search import (
        MediaSearch,
        describe_media_search,
        format_media_summary,
        read_media_file,
    )
    from robosearch.api.state import build_default_services
    from robosearch.schemas import ManifestMismatchError
    from robosearch.search.media_query import MediaQueryError

    if camera not in _MEDIA_CAMERAS:
        raise _usage_exit(f"invalid value for --camera: {camera!r} (third, wrist or both)")
    settings = get_settings()
    name = _checked_name(index_name, "index name")
    runtime = MediaSearch(settings)
    try:
        upload = read_media_file(path, runtime.media_config())
    except MediaQueryError as exc:
        raise _fail(f"{exc.code}: {exc}") from exc
    except OSError as exc:
        raise _fail(f"cannot read the media file: {type(exc).__name__}") from exc
    try:
        services = build_default_services(settings, index_name=name)
    except FileNotFoundError as exc:
        raise _fail(_missing_index_message(settings, name)) from exc
    except ManifestMismatchError as exc:
        raise _fail(_rebuild_hint(exc)) from exc
    _heavy_job_notice("search", None, settings)  # the embedder loads its model on first use
    try:
        result = runtime.search(
            upload,
            orchestrator=services.orchestrator,
            backend=services.backend,
            image_embedder=services.image_embedder,
            text=text,
            usecase=usecase,
            top_k=top_k,
            camera=cast("Any", camera),
            profile=profile,
        )
    except MediaQueryError as exc:
        raise _fail(f"{exc.code}: {exc}") from exc
    except ManifestMismatchError as exc:
        raise _fail(_rebuild_hint(exc)) from exc
    except _usecase_errors() as exc:
        raise _fail(_request_error(exc)) from exc
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    finally:
        runtime.close()
        services.close()
    info = describe_media_search(result)
    if as_json:
        payload = _search_payload(result.response, name)
        payload["media"] = info.model_dump(mode="json")
        _echo_json(payload)
        return
    _print_search_table(result.response)
    for line in format_media_summary(info):
        typer.echo(line)
    _print_notes(result.response)


@app.command()
@_guarded
def search(
    query: Annotated[
        str | None,
        typer.Argument(
            help="Natural-language query (English or Japanese); optional text with --media."
        ),
    ] = None,
    index_name: Annotated[
        str, typer.Option("--index-name", help="Index directory name under data/index/.")
    ] = _DEFAULT_INDEX_NAME,
    top_k: Annotated[
        int | None,
        typer.Option(
            "--top-k",
            min=1,
            max=_MAX_TOP_K,
            help=f"Results to show (default: the preset's top_k, else {_SEARCH_TOP_K}).",
        ),
    ] = None,
    profile_name: Annotated[
        str | None,
        typer.Option(
            "--profile",
            help="Ranking profile, one of "
            + ", ".join(p.value for p in RankingProfile)
            + " (default: the preset's, else the router's). With --media it "
            "forces the profile of the media plan (forced profile > preset > router > default).",
        ),
    ] = None,
    usecase: Annotated[str | None, typer.Option("--usecase", help=_USECASE_HELP)] = None,
    max_per_episode: Annotated[
        int | None,
        typer.Option("--max-per-episode", min=1, max=_MAX_PER_EPISODE, help=_MAX_PER_EPISODE_HELP),
    ] = None,
    exclude_same_episode: Annotated[
        bool | None,
        typer.Option("--exclude-same-episode/--include-same-episode", help=_EXCLUDE_HELP),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the full search result as JSON on stdout.")
    ] = False,
    media: Annotated[
        Path | None,
        typer.Option(
            "--media",
            help=_MEDIA_HELP,
            dir_okay=False,
        ),
    ] = None,
    camera: Annotated[
        str, typer.Option("--camera", help="With --media: the camera legs, third, wrist or both.")
    ] = "third",
) -> None:
    """Search an index: routes the query, recalls, fuses and prints the ranked segments.

    Without --usecase, --max-per-episode and --exclude-same-episode the query runs exactly as
    before; with any of them it runs as an API ``SearchRequest`` (ADR-0021 D-9 precedence:
    option > preset > default). With --media the query is an image or an MP4 clip (the media
    query of ADR-0023 D-11, the same service and limits as ``POST /v1/search/media``).
    """
    from robosearch.api.state import build_default_services
    from robosearch.schemas import ManifestMismatchError

    profile: RankingProfile | None = None
    if profile_name is not None and media is None:  # --media: the service validates the name
        try:
            profile = RankingProfile(profile_name.strip().lower())
        except ValueError:
            valid = ", ".join(p.value for p in RankingProfile)
            raise _usage_exit(
                f"invalid value for --profile: {profile_name!r} (choose from {valid})"
            ) from None
    if media is not None:
        if max_per_episode is not None or exclude_same_episode is not None:
            raise _usage_exit(
                "--media cannot be combined with --max-per-episode or --exclude-same-episode; "
                "use --usecase"
            )
        _search_media(
            media,
            text=query,
            index_name=index_name,
            top_k=top_k,
            usecase=usecase,
            profile=None if profile_name is None else profile_name.strip().lower(),
            camera=camera,
            as_json=as_json,
        )
        return
    if query is None:
        raise _usage_exit("Missing argument 'QUERY' (give a query text, or --media PATH).")
    settings = get_settings()
    name = _checked_name(index_name, "index name")
    try:
        services = build_default_services(settings, index_name=name)
    except FileNotFoundError as exc:
        raise _fail(_missing_index_message(settings, name)) from exc
    except ManifestMismatchError as exc:
        raise _fail(_rebuild_hint(exc)) from exc
    _heavy_job_notice("search", None, settings)  # the embedders load their models on first use
    shaped = usecase is not None or max_per_episode is not None or exclude_same_episode is not None
    try:
        orchestrator = services.orchestrator
        if not shaped:
            k = _SEARCH_TOP_K if top_k is None else top_k
            response = orchestrator.search(query, top_k=k, profile=profile)
        else:
            from robosearch.schemas import SearchRequest

            payload: dict[str, object] = {"text": query}
            if usecase is not None:
                payload["usecase"] = usecase
            preset_top_k = None if usecase is None else orchestrator.usecases.get(usecase).top_k
            if top_k is not None:
                payload["top_k"] = top_k
            elif preset_top_k is None:
                payload["top_k"] = _SEARCH_TOP_K
            else:
                _check_effective_top_k(preset_top_k)  # the preset's top_k (search_request's)
            if profile is not None:
                payload["ranking_profile"] = profile
            if max_per_episode is not None:
                payload["max_per_episode"] = max_per_episode
            if exclude_same_episode is not None:
                payload["exclude_same_episode"] = exclude_same_episode
            response = orchestrator.search_request(SearchRequest.model_validate(payload))
    except ManifestMismatchError as exc:
        raise _fail(_rebuild_hint(exc)) from exc
    except _usecase_errors() as exc:
        raise _fail(_request_error(exc)) from exc
    finally:
        services.close()
    if as_json:
        _echo_json(_search_payload(response, name))
    else:
        _print_search_table(response)
        if shaped:
            _print_notes(response)


def _axes_option(values: list[str] | None, option: str) -> tuple[str, ...] | None:
    """``--keep`` / ``--vary``: ``None`` when absent; comma-separated and repeated values combine,
    empty items are skipped (``--keep ""`` = given and empty). An unknown axis is a usage error."""
    from robosearch.schemas import VariationAxis

    if values is None:
        return None
    known = {a.value for a in VariationAxis}
    out: list[str] = []
    for value in values:
        for item in (part.strip() for part in value.split(",")):
            if not item:
                continue
            if item not in known:
                raise _usage_exit(
                    f"invalid value for {option}: unknown axis {item!r} "
                    f"(axes: {', '.join(a.value for a in VariationAxis)})"
                )
            out.append(item)
    return tuple(out)


@app.command()
@_guarded
def similar(
    segment_id: Annotated[
        str, typer.Argument(help="Seed segment id (<episode_id>:<segment_type>:<nnnn>).")
    ],
    keep: Annotated[
        list[str] | None,
        typer.Option("--keep", help=f"Axes every hit shares with the seed {_AXES_HELP}."),
    ] = None,
    vary: Annotated[
        list[str] | None,
        typer.Option("--vary", help=f"Axes every hit differs from the seed on {_AXES_HELP}."),
    ] = None,
    outcome: Annotated[
        OutcomeRelation | None,
        typer.Option(
            "--outcome",
            case_sensitive=False,
            help="Task outcome relative to the seed (default: the preset's, else any).",
        ),
    ] = None,
    usecase: Annotated[str | None, typer.Option("--usecase", help=_USECASE_HELP)] = None,
    max_per_episode: Annotated[
        int | None,
        typer.Option("--max-per-episode", min=1, max=_MAX_PER_EPISODE, help=_MAX_PER_EPISODE_HELP),
    ] = None,
    exclude_same_episode: Annotated[
        bool | None,
        typer.Option("--exclude-same-episode/--include-same-episode", help=_EXCLUDE_HELP),
    ] = None,
    index_name: Annotated[
        str, typer.Option("--index-name", help="Index directory name under data/index/.")
    ] = _DEFAULT_INDEX_NAME,
    top_k: Annotated[
        int | None,
        typer.Option(
            "--top-k",
            min=1,
            max=_MAX_TOP_K,
            help="Results to show (default: the preset's top_k, else the profile's).",
        ),
    ] = None,
    profile: Annotated[
        RankingProfile | None,
        typer.Option(
            "--profile",
            help="Ranking profile (default: the preset's, else scene_discovery).",
            case_sensitive=False,
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the full search result as JSON on stdout.")
    ] = False,
) -> None:
    """Segments similar to a stored seed segment, optionally varied (GET /v1/similar).

    Every hit equals the seed on the --keep axes, differs on the --vary axes and relates to
    its task outcome as --outcome says; the seed segment itself is never shown (ADR-0021).
    """
    from robosearch.api.state import build_default_services
    from robosearch.schemas import ManifestMismatchError

    keep_axes = _axes_option(keep, "--keep")
    vary_axes = _axes_option(vary, "--vary")
    settings = get_settings()
    name = _checked_name(index_name, "index name")
    try:
        services = build_default_services(settings, index_name=name)
    except FileNotFoundError as exc:
        raise _fail(_missing_index_message(settings, name)) from exc
    except ManifestMismatchError as exc:
        raise _fail(_rebuild_hint(exc)) from exc
    _heavy_job_notice("similar", None, settings)
    try:
        _check_effective_top_k(
            _similar_top_k(services.orchestrator, usecase, top_k=top_k, profile=profile)
        )
        response = services.orchestrator.similar_request(
            segment_id,
            usecase=usecase,
            keep=keep_axes,
            vary=vary_axes,
            outcome=outcome,
            top_k=top_k,
            profile=profile,
            max_per_episode=max_per_episode,
            exclude_same_episode=exclude_same_episode,
        )
    except ManifestMismatchError as exc:
        raise _fail(_rebuild_hint(exc)) from exc
    except ValidationError as exc:
        if exc.title != "VariationRequest":
            raise
        raise _fail(_request_error(exc)) from exc
    except _usecase_errors() as exc:
        raise _fail(_request_error(exc)) from exc
    finally:
        services.close()
    if as_json:
        payload = _search_payload(response, name)
        payload["seed_segment_id"] = segment_id
        _echo_json(payload)
    else:
        _print_search_table(response)
        _print_notes(response)


# --------------------------------------------------------------------------- train-ts
def _display_path(path: str) -> str:
    """The artifact path relative to the repository root (never an absolute path)."""
    from robosearch.sim.robot_descriptor import repo_root

    try:
        return Path(path).resolve().relative_to(repo_root()).as_posix()
    except ValueError:
        return Path(path).name


@app.command("train-ts")
@_guarded
def train_ts(
    config: Annotated[
        Path | None,
        typer.Option(
            "--config", help="TS encoder config (default: configs/pipeline/ts_encoder.yaml)."
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Write the artifact here instead of the configured path."),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON on stdout.")
    ] = False,
) -> None:
    """Fit the weight-free time-series summary artifact; prints the revision to pin."""
    from dataclasses import asdict

    from robosearch.pipeline.ts_encoder import train_ts_summary

    settings = get_settings()
    config_path = None if config is None else _find_config(config, "configs/pipeline")
    target = None if output is None else output.expanduser().resolve()
    report = train_ts_summary(config_path, output=target, settings=settings)
    pinned = settings.load_providers().get("ts_embed").revision
    matches = report.revision == pinned
    if as_json:
        payload: dict[str, Any] = asdict(report)
        payload["artifact_path"] = _display_path(report.artifact_path)
        payload["pinned_revision"] = pinned
        payload["matches_pinned"] = matches
        _echo_json(payload)
    else:
        typer.echo(f"train-ts artifact={_display_path(report.artifact_path)}")
        typer.echo(
            f"episodes: {report.n_episodes} used of {report.n_pool} "
            f"({report.n_skipped} skipped); windows {report.n_windows}; rows {report.n_rows}"
        )
        typer.echo(f"revision: {report.revision}  (pin this as ts_embed.revision)")
        typer.echo(f"dims: {report.dims}; written: {str(report.written).lower()}")
        typer.echo(
            f"providers.yaml ts_embed.revision: {pinned} ({'match' if matches else 'DIFFERS'})"
        )
    if output is None and not matches:
        raise _fail(
            f"the artifact revision {report.revision} differs from the ts_embed revision pinned "
            f"in providers.yaml ({pinned}); update providers.yaml and re-index "
            "(`robosearch index --rebuild`)"
        )


# --------------------------------------------------------------------------- serve
_OMP_ENV: Final[str] = "OMP_NUM_THREADS"


def _pin_omp_threads() -> str | None:
    """``OMP_NUM_THREADS=1`` unless set (must run BEFORE torch / lightgbm are imported).

    The API process combines torch (hf_local embedders) with LightGBM (``LTRReranker``): two
    libomp copies in one process crash (OMP Error 179 / segfault) unless the thread count is 1
    when they load. LightGBM's own thread count is set by the model config, so scoring is not
    slowed. Returns a warning when the process already runs with another value (kept as is).
    """
    os.environ.setdefault(_OMP_ENV, "1")
    value = os.environ[_OMP_ENV].strip()
    if value == "1":
        return None
    return (
        f"{_OMP_ENV}={value!r} was set before start: torch and LightGBM in one process may crash "
        f"(OMP Error 179); start the command with {_OMP_ENV}=1"
    )


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


@app.command()
@_guarded
def serve(
    host: Annotated[
        str, typer.Option("--host", help="Bind address (loopback only unless --allow-remote).")
    ] = _DEFAULT_HOST,
    port: Annotated[int, typer.Option("--port", min=1, max=65535, help="TCP port.")] = 8000,
    index_name: Annotated[
        str, typer.Option("--index-name", help="Index directory name under data/index/.")
    ] = _DEFAULT_INDEX_NAME,
    allow_remote: Annotated[
        bool,
        typer.Option(
            "--allow-remote",
            help="Allow a non-loopback --host. The API has no authentication: exposing it is "
            "an explicit decision.",
        ),
    ] = False,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Build the app, run its startup/shutdown once, print the health summary and "
            "exit (0 ok, 1 degraded); binds no port.",
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="With --check: print the health body as JSON.")
    ] = False,
    no_ltr: Annotated[
        bool,
        typer.Option(
            "--no-ltr",
            help="Serve the RRF order: do not load LTR models and do not write the feature log.",
        ),
    ] = False,
    no_ltr_log: Annotated[
        bool,
        typer.Option("--no-ltr-log", help="Serve LTR models but do not write the feature log."),
    ] = False,
    models_dir: Annotated[
        Path | None,
        typer.Option(
            "--models-dir",
            help="Root of the published LTR models and their PROMOTED.json pointers (default: "
            "<data dir>/models). Only the versions the pointers name are served (see `robosearch "
            "promote`); an invalid pointer or model serves the RRF order.",
        ),
    ] = None,
    no_dtw_prewarm: Annotated[
        bool,
        typer.Option(
            "--no-dtw-prewarm",
            help="Do not load the index's episodes into the DTW cache at startup.",
        ),
    ] = False,
    feedback: Annotated[
        bool | None,
        typer.Option(
            "--feedback/--no-feedback",
            help="Record impressions and /v1/feedback events under <data dir>/logs/feedback "
            "(default: on for a loopback --host, off otherwise; --feedback is the explicit "
            "opt-in for a non-loopback bind; the loopback Host check of the write routes is not "
            "access control).",
        ),
    ] = None,
) -> None:
    """Serve the search API and the web UI /ui/ (default 127.0.0.1:8000) for the given index.

    The pointers are resolved once at startup: a promotion, demotion or rollback needs a restart.
    Demoted, restored failed and unverified models are logged as warnings. `--check` exits 0 when
    the app can search (whatever the promotion warnings say) and 1 when it would start degraded.
    """
    omp_warning = _pin_omp_threads()  # before anything below can import torch / lightgbm
    if omp_warning is not None:
        typer.echo(f"warning: {omp_warning}", err=True)
    from robosearch.api.app import create_app
    from robosearch.api.config import (
        ApiConfig,
        DtwServingConfig,
        FeedbackServingConfig,
        LtrServingConfig,
    )
    from robosearch.api.state import RemoteLakeError, Services, require_local_lake

    try:
        require_local_lake(get_settings())
    except RemoteLakeError as exc:
        raise _usage_exit(str(exc)) from exc
    loopback = _is_loopback(host)
    if not loopback:
        if not allow_remote:
            raise _usage_exit(
                f"refusing to bind {host!r}: the API has no authentication and is a local "
                "inspection service; pass --allow-remote to expose it deliberately"
            )
        typer.echo(
            f"warning: serving on non-loopback address {host!r} without authentication",
            err=True,
        )
        if feedback is None:
            typer.echo(
                "warning: feedback is off on a non-loopback address; pass --feedback to record "
                "it deliberately",
                err=True,
            )
        elif feedback:
            typer.echo(
                "warning: recording feedback on a non-loopback address without authentication: "
                "anyone who can reach this port can write to the feedback log. The loopback Host "
                "header check of /v1/feedback is not access control (a non-browser client can "
                "send 'Host: 127.0.0.1'); a browser opened on this address gets 403",
                err=True,
            )
    settings = get_settings()
    name = _checked_name(index_name, "index name")
    api_config = ApiConfig(
        ltr=LtrServingConfig(
            enabled=False if no_ltr else None,
            log=not no_ltr_log,
            models_dir=None if models_dir is None else models_dir.expanduser().resolve(),
        ),
        dtw=DtwServingConfig(prewarm=not no_dtw_prewarm),
        feedback=FeedbackServingConfig(
            enabled=loopback if feedback is None else feedback,
            allow_non_loopback=feedback is True and not loopback,
        ),
    )

    def report_ltr(services: Services) -> None:
        # the startup summary of what the model path really serves (ADR-0012 D-8.5), known only
        # once the models are loaded; there is none with --no-ltr
        ship = services.serving.ship
        if ship is not None:
            typer.echo(f"ltr: {_scrub_text(ship.summary())}", err=True)
        only = _rrf_only_line(
            [(s.profile, s.reason) for s in services.serving.skipped_models if s.code == "rrf_only"]
        )
        if only is not None:
            typer.echo(f"ltr: {_scrub_text(only)}", err=True)
        from robosearch.api.serving import experiment_lines

        for line in experiment_lines(services.orchestrator.reranker):
            typer.echo(f"ltr: {_scrub_text(line)}", err=True)

    app_ = create_app(settings, index_name=name, config=api_config, on_ready=report_ltr)
    if check:
        _serve_check(app_, name, as_json=as_json)
        return
    if name not in _available_indexes(settings):
        typer.echo(
            f"warning: {_missing_index_message(settings, name)}; starting degraded", err=True
        )
    import uvicorn

    typer.echo(f"serving index {name!r} on http://{host}:{port}/v1/health", err=True)
    if loopback:
        shown = f"[{host.strip('[]')}]" if ":" in host else host
        typer.echo(f"web UI: http://{shown}:{port}/ui/", err=True)
    uvicorn.run(app_, host=host, port=port, log_level="info")


def _rrf_only_line(pairs: Sequence[tuple[str, str]]) -> str | None:
    """The profiles that serve the RRF order by scope (skip code ``rrf_only``, ADR-0019 D-2;
    ``RRF_ONLY_PROFILES`` in ``schemas/scope.py``) with the reason, or ``None``."""
    if not pairs:
        return None
    return "rrf only: " + "; ".join(f"{profile} ({reason})" for profile, reason in pairs)


def _ship_line(ship: dict[str, Any]) -> str:
    """One line for ``/v1/health``'s ``serving.reranker.ship`` block: the profiles whose model is
    served, the shipped ones serving RRF instead and the fallback ones (with reasons), or the
    fail-safe error (ADR-0012 D-8)."""
    if ship.get("status") != "ok":
        return (
            f"ship config unavailable ({ship.get('error')}): no model is served, all profiles RRF"
        )
    from robosearch.api.serving import ship_summary

    def pairs(key: str) -> list[tuple[str, str]]:
        entries: list[dict[str, Any]] = ship.get(key) or []
        return [(f["profile"], f["reason"]) for f in entries]

    return ship_summary(
        ship.get("serving_model") or [],
        pairs("shipped_rrf"),
        pairs("rrf_fallback"),
        promoted_fallback=ship.get("promoted_fallback") or [],
        demoted=ship.get("demoted") or [],
    )


def _promotion_lines(promotion: Sequence[dict[str, Any]]) -> list[str]:
    """``/v1/health``'s ``serving.promotion`` block as ``serve --check`` prints it: one line per
    loaded experiment, then every D-14 warning."""
    lines: list[str] = []
    for entry in promotion:
        experiment: dict[str, Any] | None = entry.get("experiment")
        if experiment is None:
            continue
        treatment: dict[str, Any] = entry.get("served") or {}
        control: dict[str, Any] = entry.get("control") or {}
        lines.append(
            f"experiment {experiment['experiment_id']} ({entry['profile']}): treatment "
            f"{treatment.get('model_version') or 'rrf'} at "
            f"{experiment['treatment_share_bp']} bp, control "
            f"{control.get('model_version') or 'rrf'}"
        )
    for entry in promotion:
        warnings: list[str] = entry.get("warnings") or []
        lines.extend(f"warning: promotion: {w}" for w in warnings)
    return lines


def _feedback_line(feedback: dict[str, Any]) -> str:
    """One line for ``/v1/health``'s ``serving.feedback`` block."""
    if not feedback.get("enabled"):
        state = "off"
    elif feedback.get("usable_for_training"):
        state = "on"
    else:
        state = "on, not usable for training"
    note = feedback.get("note")
    return f"feedback: {state}" if not note else f"feedback: {state} ({note})"


def _mirror_line(mirror: dict[str, Any]) -> str:
    """One line for ``/v1/health``'s ``serving.log_mirror`` block of a configured mirror."""
    if not mirror.get("active"):
        return f"log mirror: off ({mirror.get('note') or 'unknown reason'})"
    counters: dict[str, int] = mirror.get("stats") or {}
    detail = " ".join(f"{k}={v}" for k, v in counters.items())
    return f"log mirror: on{f' ({detail})' if detail else ''}"


def _serve_check(app_: Any, index_name: str, *, as_json: bool) -> None:
    """Run the app's lifespan once through an in-process client and report ``/v1/health``."""
    from fastapi.testclient import TestClient

    with TestClient(app_) as client:
        response = client.get("/v1/health")
    body: dict[str, Any] = response.json()
    ok = response.status_code == 200
    if as_json:
        _echo_json(body)
    elif ok:
        info: dict[str, Any] = body.get("index") or {}
        typer.echo(f"serve check: ok (index {index_name!r})")
        typer.echo(
            f"segments: {info.get('segment_count')}; corpus {info.get('corpus_name')}; "
            f"schema_version {info.get('schema_version')}; reranker {body.get('reranker')}"
        )
        serving: dict[str, Any] = body.get("serving") or {}
        reranker_info: dict[str, Any] = serving.get("reranker") or {}
        modes: list[dict[str, Any]] = reranker_info.get("profiles") or []
        if modes:
            typer.echo(
                "profiles: "
                + ", ".join(f"{m['profile']}={m['model_version'] or 'rrf'}" for m in modes)
            )
        ship_info: dict[str, Any] | None = reranker_info.get("ship")
        if ship_info is not None:
            typer.echo(_ship_line(ship_info))
        skipped: list[dict[str, Any]] = reranker_info.get("skipped_models") or []
        only = _rrf_only_line(
            [(m["profile"], m["reason"]) for m in skipped if m.get("code") == "rrf_only"]
        )
        if only is not None:
            typer.echo(_scrub_text(only))
        for line in _promotion_lines(serving.get("promotion") or []):
            typer.echo(line)
        feedback_info: dict[str, Any] | None = serving.get("feedback")
        if feedback_info is not None:
            typer.echo(_feedback_line(feedback_info))
        mirror_info: dict[str, Any] = serving.get("log_mirror") or {}
        if mirror_info.get("configured"):
            typer.echo(_scrub_text(_mirror_line(mirror_info)))
        warnings: list[str] = body.get("warnings") or []
        for warning in warnings:
            typer.echo(f"warning: {warning}")
        for vf in info.get("vector_fields", []):
            typer.echo(
                f"vectors: {vf['field']}={vf['model']}@{vf['revision'][:12]} dims={vf['dims']}"
            )
    else:
        typer.echo(f"serve check: {body.get('status')} ({body.get('error_code')})")
    if not ok:
        raise _fail(
            f"the API would start degraded: {body.get('error_code')}: {body.get('error_detail')}"
        )


# --------------------------------------------------------------------------- logs
@logs_app.command("sync")
@_guarded
def logs_sync(
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the backfill report as JSON on stdout.")
    ] = False,
) -> None:
    """Send every local search and feedback log partition to ClickHouse. Safe to repeat.

    Creates the tables, then backfills; the local logs are only read. Needs the clickhouse extra,
    ROBOSEARCH_CLICKHOUSE_USER (and _PASSWORD) and a running server. Exit 1 when a partition could
    not be delivered.
    """
    from robosearch.ltr.clickhouse_sink import ClickHouseLogSink
    from robosearch.ltr.feature_logger import load_logger_config
    from robosearch.ltr.log_sink import backfill
    from robosearch.settings import ServiceConfigError

    settings = get_settings()
    search_root = settings.data_dir / load_logger_config().log_root
    try:
        sink = ClickHouseLogSink.from_settings(settings)  # does not connect
    except ServiceConfigError as exc:
        raise _fail(str(exc)) from exc
    try:
        sink.ensure_schema()
        report = backfill(sink, search_root=search_root, feedback_root=settings.feedback_logs_dir)
    finally:
        sink.close()
    if as_json:
        _echo_json(
            {
                "partitions": report.partitions,
                "rows": report.rows,
                "failed": list(report.failed),
                "skipped": list(report.skipped),
            }
        )
    else:
        typer.echo(
            f"logs sync: partitions: {report.partitions}; rows: {report.rows}; "
            f"failed: {len(report.failed)}; skipped: {len(report.skipped)}"
        )
        for name in report.failed:
            typer.echo(f"failed: {_scrub_text(name)}")
        for name in report.skipped:
            typer.echo(f"skipped: {_scrub_text(name)}  (written under another FEATURE_SPEC)")
    if report.failed:
        raise _fail(
            f"logs sync incomplete: {len(report.failed)} partition(s) not delivered; the local "
            "logs are complete, run `robosearch logs sync` again"
        )


# --------------------------------------------------------------------------- train
_FRAMES_MANIFEST: Final[str] = "manifest.json"
_MASKED_MODELS_DIR: Final[str] = "models-masked"
_TRAIN_ALL: Final[str] = "all"
_TRAIN_METRIC_ORDER: Final[tuple[str, ...]] = ("ndcg@5", "ndcg@10", "mrr", "recall@10", "recall@50")


def _rel_to_data(settings: Settings, path: Path) -> str:
    """``path`` relative to the parent of the data dir (``data/models/...``); never absolute."""
    try:
        return path.resolve().relative_to(settings.data_dir.resolve().parent).as_posix()
    except ValueError:
        return path.name


def _frames_versions(root: Path, profile: RankingProfile | None = None) -> list[str]:
    """Frames versions under ``root`` that have a manifest or a profile file, newest first.

    Newest = latest manifest mtime (directory mtime without a manifest), ties by name: the rule
    ``robosearch.ltr.evaluation`` uses for the Tier 1 qrels. With ``profile``, only versions that
    hold that profile's Parquet file.
    """
    found: list[tuple[int, str]] = []
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.is_dir():
            continue
        manifest = entry / _FRAMES_MANIFEST
        has_files = manifest.is_file() or any(entry.glob("*.parquet"))
        if not has_files:
            continue
        if profile is not None and not (entry / f"{profile.value}.parquet").is_file():
            continue
        stamp = (manifest if manifest.is_file() else entry).stat().st_mtime_ns
        found.append((stamp, entry.name))
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [name for _, name in found]


def _resolve_frames_file(
    settings: Settings, corpus: str, version: str | None, profile: RankingProfile
) -> tuple[Path, str]:
    """The frames Parquet of ``profile`` and its version; a missing set is a one-line error that
    lists the available versions."""
    root = settings.labels_dir / "frames" / corpus
    if version is None:
        versions = _frames_versions(root, profile)
        chosen = versions[0] if versions else None
    else:
        chosen = version if (root / version / f"{profile.value}.parquet").is_file() else None
    if chosen is None:
        available = _frames_versions(root)
        listing = ", ".join(available) if available else "none"
        wanted = f"version {version!r}" if version is not None else "any version"
        raise _fail(
            f"no training frames for profile {profile.value} ({wanted}) in corpus {corpus!r}; "
            f"available versions: {listing}; collect them with `python -m "
            "robosearch.ltr.collect run --tier1-version <Tier 1 version>` (the version is "
            "required and never the newest by default)"
        )
    return root / chosen / f"{profile.value}.parquet", chosen


def _metric_row(metrics: dict[str, float]) -> dict[str, float]:
    """The reported metrics of one split (the counts of queries included), rounded."""
    keys = [k for k in _TRAIN_METRIC_ORDER if k in metrics]
    keys += [k for k in metrics if k.startswith(("ndcg@", "recall@")) and k not in keys]
    out = {k: round(float(metrics[k]), 4) for k in keys}
    if "n_queries" in metrics:
        out["n_queries"] = int(metrics["n_queries"])
    return out


def _print_metric_table(title: str, rows: dict[str, dict[str, float] | None]) -> None:
    present = {name: row for name, row in rows.items() if row is not None}
    if not present:
        return
    columns = list(next(iter(present.values())))
    widths = [max(len(c), 7) for c in columns]
    typer.echo(f"  {title}")
    header = "  ".join(c.rjust(w) for c, w in zip(columns, widths, strict=True))
    typer.echo("    " + "variant".ljust(8) + header)
    for name, row in present.items():
        cells = [
            str(row.get(c, "-")).rjust(w) if c == "n_queries" else f"{row.get(c, 0.0):.4f}".rjust(w)
            for c, w in zip(columns, widths, strict=True)
        ]
        typer.echo("    " + name.ljust(8) + "  ".join(cells))


@app.command()
@_guarded
def train(
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            help="Ranking profile to train (scene_discovery, sensor_anomaly_debug, "
            "training_data_mining, sim_config_match) or 'all'.",
        ),
    ],
    frames_version: Annotated[
        str | None,
        typer.Option(
            "--frames-version",
            help="Frames version under data/labels/frames/<corpus>/ (default: the newest that "
            "holds the profile).",
        ),
    ] = None,
    corpus: Annotated[
        str, typer.Option("--corpus", help="Corpus whose frames are trained on.")
    ] = "bench-medium",
    masked: Annotated[
        bool,
        typer.Option(
            "--masked/--no-masked",
            help="Also train the masked twin (leakage-ablation features set aside, CLAUDE.md "
            "4.6); skipped with a note when the profile's ablation mask is empty.",
        ),
    ] = True,
    export: Annotated[
        bool,
        typer.Option(
            "--export/--no-export",
            help="Export the models (full to <data dir>/models, masked to "
            "<data dir>/models-masked) and log the MLflow run (local store). --no-export trains "
            "and reports only.",
        ),
    ] = True,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Trainer config (default: configs/ltr/trainer.yaml)."),
    ] = None,
    report_test: Annotated[
        bool,
        typer.Option(
            "--report-test",
            help="Also print the TEST-split metrics. Off by default to protect the held-out "
            "split: look at it once per frozen config.",
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON on stdout.")
    ] = False,
) -> None:
    """Train the LightGBM LambdaMART model of a ranking profile (val-only early stopping).

    Prints validation metrics against the RRF baseline; test metrics only with --report-test.
    An export does not change what is served: `serve` loads only what `promote` points to.
    """
    # Training loads LightGBM but never torch (no embedder), so the OpenMP clash of finding F2
    # cannot occur here. The pin is applied anyway, silently: the reference training runs of
    # P3-14 used OMP_NUM_THREADS=1 (LightGBM's own threads come from the trainer config), and it
    # protects a process that gets torch pulled in indirectly.
    _pin_omp_threads()
    name = profile.strip().lower()
    if name == _TRAIN_ALL:
        profiles = list(RankingProfile)
    else:
        try:
            profiles = [RankingProfile(name)]
        except ValueError:
            valid = ", ".join([p.value for p in RankingProfile] + [_TRAIN_ALL])
            raise _usage_exit(
                f"invalid value for --profile: {profile!r} (choose from {valid})"
            ) from None
    settings = get_settings()
    corpus_name = _checked_name(corpus, "corpus")
    if frames_version is not None:
        frames_version = _checked_name(frames_version, "frames version")
    config_path = None if config is None else _find_config(config, "configs/ltr")

    from robosearch.ltr.trainer import TrainerConfigError, TrainingSetError, config_sha256

    try:
        from robosearch.ltr.trainer import load_trainer_config

        cfg = load_trainer_config(config_path)
    except TrainerConfigError as exc:
        raise _fail(str(exc)) from exc
    # resolve every frames file before the first (long) training run
    sources = {p: _resolve_frames_file(settings, corpus_name, frames_version, p) for p in profiles}
    report: dict[str, Any] = {
        "corpus": corpus_name,
        "trainer_config_sha256": config_sha256(cfg),
        "report_test": report_test,
        "export": export,
        "profiles": {},
    }
    if not as_json:
        typer.echo(f"train corpus={corpus_name} config={config_sha256(cfg)[:12]}")
    for p in profiles:
        path, version = sources[p]
        try:
            entry = _train_one(
                p,
                path,
                version,
                cfg,
                settings=settings,
                with_masked=masked,
                export=export,
                report_test=report_test,
                quiet=as_json,
            )
        except TrainingSetError as exc:
            raise _fail(f"{p.value}: {exc}") from exc
        report["profiles"][p.value] = entry
    if as_json:
        _echo_json(report)
    elif not report_test:
        typer.echo("test metrics withheld (add --report-test once per frozen config)")


def _train_one(
    profile: RankingProfile,
    frames_file: Path,
    version: str,
    cfg: TrainerConfig,
    *,
    settings: Settings,
    with_masked: bool,
    export: bool,
    report_test: bool,
    quiet: bool,
) -> dict[str, Any]:
    """Train (+ masked twin), report, export and log one profile; returns its JSON entry."""
    import time

    from robosearch.ltr._labels.leakage import ablation_feature_mask
    from robosearch.ltr._labels.tier1_splits import SPLITS
    from robosearch.ltr.exporter import export_model_dir, latest_model_dir
    from robosearch.ltr.trainer import (
        TrainedModel,
        TrainingSet,
        log_run,
        train_profile,
        train_with_ablation,
    )

    ts = TrainingSet.load(frames_file)
    mask = tuple(sorted(ablation_feature_mask(profile)))
    started = time.monotonic()
    twin: TrainedModel | None = None
    note: str | None = None
    if with_masked and mask:
        result = train_with_ablation(ts, profile, cfg, mask)
        full, twin = result.full, result.masked
    else:
        full = train_profile(ts, profile, cfg)
        note = (
            "masked twin disabled (--no-masked)"
            if not with_masked
            else "masked twin skipped: empty ablation mask (masked == full)"
        )
    wall = time.monotonic() - started
    n_q = {sp: ts.n_queries(sp) for sp in SPLITS}

    splits = ["val", *(["test"] if report_test else [])]
    metrics: dict[str, dict[str, dict[str, float] | None]] = {}
    for split in splits:
        metrics[split] = {
            "rrf": _metric_row(full.baseline_metrics[split])
            if split in full.baseline_metrics
            else None,
            "full": _metric_row(full.metrics[split]) if split in full.metrics else None,
            "masked": None
            if twin is None or split not in twin.metrics
            else _metric_row(twin.metrics[split]),
        }
    entry: dict[str, Any] = {
        "frames_version": version,
        "n_rows": ts.n_rows,
        "n_queries": n_q,
        "ablation_mask": list(mask),
        "masked_twin": "trained" if twin is not None else note,
        "best_iteration": {
            "full": full.best_iteration,
            "masked": None if twin is None else twin.best_iteration,
        },
        "stopped_by_budget": full.stopped_by_budget
        or (twin is not None and twin.stopped_by_budget),
        "wall_sec": round(wall, 1),
        "metrics": metrics,
        "exports": {},
    }
    if not quiet:
        typer.echo(
            f"profile {profile.value}: frames {version}; {ts.n_rows} rows; queries "
            f"train/val/test = {n_q['train']}/{n_q['val']}/{n_q['test']}; "
            f"best_iteration full={full.best_iteration}"
            f"{'' if twin is None else f' masked={twin.best_iteration}'}; {wall:.1f} s"
        )
        if note is not None:
            typer.echo(f"  note: {note}")
        elif mask:
            typer.echo(f"  ablation mask: {', '.join(mask)}")
        for split in splits:
            _print_metric_table(f"{split} metrics", metrics[split])
    if export:
        masked_root = settings.data_dir / _MASKED_MODELS_DIR
        for variant, model, root in (
            ("full", full, settings.models_dir),
            ("masked", twin, masked_root),
        ):
            if model is None:
                continue
            manifest = export_model_dir(model, root=root)
            target = latest_model_dir(profile, root=root)
            run_id = log_run(
                model,
                ts,
                run_name=f"{profile.value}-{variant}",
                extra_tags={"robosearch.variant": variant},
            )
            entry["exports"][variant] = {
                "path": _rel_to_data(settings, target if target is not None else root),
                "version": manifest.version,
                "mlflow_run_id": run_id,
            }
            if not quiet:
                typer.echo(
                    f"  exported {variant}: {entry['exports'][variant]['path']} "
                    f"(version {manifest.version}, mlflow run {run_id})"
                )
    return entry


# --------------------------------------------------------------------------- eval
class _LineSink(io.TextIOBase):
    """``sys.stdout`` stand-in for the harness: collects its lines and, unless ``forward`` is off,
    echoes each scrubbed line (no absolute paths) to the real stdout as soon as it is complete."""

    def __init__(self, real: Any, *, forward: bool) -> None:
        super().__init__()
        self.lines: list[str] = []
        self._real = real
        self._forward = forward
        self._buffer = ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit(line)
        return len(text)

    def flush(self) -> None:
        if self._forward:
            self._real.flush()

    def finish(self) -> None:
        if self._buffer:
            self._emit(self._buffer)
            self._buffer = ""

    def _emit(self, line: str) -> None:
        self.lines.append(line)
        if self._forward:
            typer.echo(_scrub_text(line), file=self._real)


_WROTE_LINE: Final[re.Pattern[str]] = re.compile(r"^wrote (?P<dir>.+) in [0-9.]+s$")
_PROGRESS_LINE: Final[re.Pattern[str]] = re.compile(r"^\[\d+/\d+\] ")


def _harness_argv(
    command: str,
    *,
    config: Path | None,
    options: dict[str, Path | str | int | None],
    flags: tuple[str, ...] = (),
) -> list[str]:
    """The ``python -m robosearch.ltr.evaluation`` argv: ``--config`` (before the command),
    then the command, then every option that was given and the flags that are set."""
    argv: list[str] = [] if config is None else ["--config", str(config)]
    argv.append(command)
    for name, value in options.items():
        if value is not None:
            argv += [f"--{name}", str(value)]
    argv += [f"--{flag}" for flag in flags]
    return argv


def _run_harness(argv: list[str], *, as_json: bool) -> tuple[int, list[str]]:
    """Run ``robosearch.ltr.evaluation.main(argv)`` in this process and return ``(code, lines)``.

    The OpenMP pin is applied BEFORE the harness is imported (finding F2: torch and LightGBM in
    one process crash otherwise). Its stdout lines are scrubbed on the way out (it prints the
    absolute report directory); ``--json`` withholds them and returns them for the payload.
    """
    warning = _pin_omp_threads()
    if warning is not None:
        typer.echo(f"warning: {warning}", err=True)
    evaluation = importlib.import_module("robosearch.ltr.evaluation")
    sink = _LineSink(sys.stdout, forward=not as_json)
    try:
        with contextlib.redirect_stdout(sink):
            code = int(evaluation.main(argv))
    except SystemExit as exc:
        sink.finish()
        if exc.code is None or exc.code == 0:
            return 0, sink.lines
        if isinstance(exc.code, int):
            if exc.code == 2:  # argparse already printed its usage line on stderr
                raise typer.Exit(2) from None
            raise _fail(f"eval stopped with status {exc.code}") from None
        raise _fail(str(exc.code)) from None
    sink.finish()
    return code, sink.lines


def _load_report(lines: list[str]) -> dict[str, Any] | None:
    """``report.json`` of the run whose ``wrote <dir>`` line the harness printed (best effort)."""
    for line in lines:
        match = _WROTE_LINE.match(line)
        if match is not None:
            try:
                loaded: object = json.loads(
                    (Path(match["dir"]) / "report.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                return None
            return cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else None
    return None


def _verdicts(decisions: dict[str, Any]) -> dict[str, Any]:
    """``{profile: verdict}`` from the ``decisions`` block (its ``g3`` entry is not a profile)."""
    out: dict[str, Any] = {}
    for name, entry in decisions.items():
        if isinstance(entry, dict):
            out[name] = cast("dict[str, Any]", entry).get("verdict")
    return out


def _eval_payload(command: str, code: int, lines: list[str], settings: Settings) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "command": command,
        "exit_code": code,
        "output": [ln for ln in lines if not _PROGRESS_LINE.match(ln)],
    }
    report = _load_report(lines) if command == "run" else None
    if report is not None:
        decisions = cast("dict[str, Any]", report.get("decisions", {}))
        payload["run_id"] = report.get("run_id")
        payload["split"] = report.get("split", "test")
        payload["quality_digest"] = report.get("quality_digest")
        payload["g3"] = decisions.get("g3")
        payload["verdicts"] = _verdicts(decisions)
        match = next((m for m in map(_WROTE_LINE.match, lines) if m is not None), None)
        if match is not None:
            payload["report_dir"] = _rel_to_data(settings, Path(match["dir"]))
    return payload


def _finish_eval(command: str, code: int, lines: list[str], *, as_json: bool) -> None:
    if as_json:
        _echo_json(_eval_payload(command, code, lines, get_settings()))
    if code != 0:
        raise _fail(f"eval {command} finished with status {code}")


def _eval_options(
    model_root: Path | None,
    masked_model_root: Path | None,
    tier1_version: str | None,
    limit_per_profile: int | None,
    run_id: str | None,
    out_dir: Path | None,
) -> dict[str, Path | str | int | None]:
    _check_explicit_run_id(run_id)
    return {
        "model-root": model_root,
        "masked-model-root": masked_model_root,
        "tier1-version": tier1_version,
        "limit-per-profile": limit_per_profile,
        "run-id": run_id,
        "out-dir": out_dir,
    }


_MODEL_ROOT_HELP: Final[str] = "Exported models root (default: <data dir>/models)."
_MASKED_ROOT_HELP: Final[str] = "Root of the masked ablation twins (default: none, not_run)."
_TIER1_HELP: Final[str] = (
    "Tier 1 qrels version (default: the newest; pin it in development runs, ADR-0019 D-6)."
)
_LIMIT_HELP: Final[str] = "Smoke run: the first N queries of each profile."
_RUN_ID_HELP: Final[str] = "Override the hash-derived run id (a safe directory name)."
_OUT_DIR_HELP: Final[str] = "Write the run here instead of <data dir>/reports/p3-eval/<run id>."
_EVAL_CONFIG_HELP: Final[str] = "eval.yaml override (default: configs/ltr/eval.yaml)."


@eval_app.command("run")
@_guarded
def eval_run(
    model_root: Annotated[Path | None, typer.Option("--model-root", help=_MODEL_ROOT_HELP)] = None,
    masked_model_root: Annotated[
        Path | None, typer.Option("--masked-model-root", help=_MASKED_ROOT_HELP)
    ] = None,
    tier1_version: Annotated[str | None, typer.Option("--tier1-version", help=_TIER1_HELP)] = None,
    no_tier2: Annotated[
        bool, typer.Option("--no-tier2", help="Skip the Tier 2 (judge) queries.")
    ] = False,
    split: Annotated[
        EvalSplit,
        typer.Option(
            "--split",
            help="Tier 1 fold: 'val' picks settings without reading the test fold (implies "
            "--no-tier2, computes no verdict); 'test' is the gate run.",
            case_sensitive=False,
        ),
    ] = EvalSplit.TEST,
    profiles_config: Annotated[
        Path | None,
        typer.Option(
            "--profiles-config",
            help="profiles.yaml to run the orchestrator with (default: "
            "configs/search/profiles.yaml; read only, recorded in the report as a hash).",
        ),
    ] = None,
    fresh_vectors: Annotated[
        bool,
        typer.Option("--fresh-vectors", help="Ignore the stored query vectors and re-embed."),
    ] = False,
    limit_per_profile: Annotated[
        int | None, typer.Option("--limit-per-profile", min=1, help=_LIMIT_HELP)
    ] = None,
    run_id: Annotated[str | None, typer.Option("--run-id", help=_RUN_ID_HELP)] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir", help=_OUT_DIR_HELP)] = None,
    config: Annotated[Path | None, typer.Option("--config", help=_EVAL_CONFIG_HELP)] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the run summary as JSON on stdout.")
    ] = False,
) -> None:
    """Gate G3 quality run: baseline vs LTR vs masked ablation on the Tier 1 test fold and Tier 2.

    Holds the exclusive index lock and loads embedders: run it as `uv run python
    scripts/heavy_lock.py -- robosearch eval run`. A completed run exits 0 whatever the verdict
    (the verdict is data); 1 means the run itself failed.
    """
    options = _eval_options(
        model_root, masked_model_root, tier1_version, limit_per_profile, run_id, out_dir
    )
    options["profiles-config"] = profiles_config
    if split is not EvalSplit.TEST:  # a test run keeps the harness' default (and its run id)
        options["split"] = split.value
    argv = _harness_argv(
        "run",
        config=config,
        options=options,
        flags=tuple(
            f for f, on in (("no-tier2", no_tier2), ("fresh-vectors", fresh_vectors)) if on
        ),
    )
    code, lines = _run_harness(argv, as_json=as_json)
    _finish_eval("run", code, lines, as_json=as_json)


@eval_app.command("latency")
@_guarded
def eval_latency(
    model_root: Annotated[Path | None, typer.Option("--model-root", help=_MODEL_ROOT_HELP)] = None,
    masked_model_root: Annotated[
        Path | None, typer.Option("--masked-model-root", help=_MASKED_ROOT_HELP)
    ] = None,
    tier1_version: Annotated[str | None, typer.Option("--tier1-version", help=_TIER1_HELP)] = None,
    limit_per_profile: Annotated[
        int | None, typer.Option("--limit-per-profile", min=1, help=_LIMIT_HELP)
    ] = None,
    run_id: Annotated[str | None, typer.Option("--run-id", help=_RUN_ID_HELP)] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir", help=_OUT_DIR_HELP)] = None,
    config: Annotated[Path | None, typer.Option("--config", help=_EVAL_CONFIG_HELP)] = None,
    supersede_reason: Annotated[
        str | None,
        typer.Option(
            "--supersede-reason",
            help="Replace an attached VALID latency block (defects only, ADR-0020 item 6); the "
            "old section is kept as latency.superseded.<n>.json. Without it such a run is refused.",
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the latency summary as JSON on stdout.")
    ] = False,
) -> None:
    """Latency protocol of ADR-0009 D3 (p95 per profile, DTW cold/warm; validity rule of
    ADR-0020). Heavy, and the heavy lock is a validity precondition: the lock holder must be the
    measuring process's PARENT, so the wrapper must exec the venv Python directly, e.g.
    `uv run python scripts/heavy_lock.py -- .venv/bin/python -m robosearch.ltr.evaluation latency
    ...`; `uv run` (or this `robosearch` entry point behind another launcher) as the wrapper's
    child makes heavy_lock_holder_ok false and every block invalid.

    Exit codes are passed through from the harness: 0 attached (or a limited smoke run), 2 refused
    (a valid block is attached; give --supersede-reason), 10 invalid only (may be repeated), 11
    not attachable for another reason; 1 is an error."""
    options = _eval_options(
        model_root, masked_model_root, tier1_version, limit_per_profile, run_id, out_dir
    )
    if supersede_reason is not None:
        if not supersede_reason.strip():
            raise _fail("--supersede-reason needs a non-empty reason")
        options["supersede-reason"] = supersede_reason
    code, lines = _run_harness(
        _harness_argv("latency", config=config, options=options), as_json=as_json
    )
    if code in _LATENCY_PASSTHROUGH_CODES:  # refused / invalid / unfit keep their own codes
        if as_json:
            _echo_json(_eval_payload("latency", code, lines, get_settings()))
        typer.echo(f"error: eval latency finished with status {code}", err=True)
        raise typer.Exit(code)
    _finish_eval("latency", code, lines, as_json=as_json)


_LATENCY_PASSTHROUGH_CODES: Final[frozenset[int]] = frozenset({2, 10, 11})
"""``ltr/_eval/latency_run.py`` EXIT_REFUSED / EXIT_INVALID / EXIT_UNFIT (kept for wrappers)."""


@eval_app.command("verdict")
@_guarded
def eval_verdict(
    report: Annotated[
        Path,
        typer.Option(
            "--report", help="report.json of an `eval run` (data/reports/p3-eval/<run id>/)."
        ),
    ],
    rule: Annotated[
        VerdictRule | None,
        typer.Option(
            "--rule",
            help="G3 rule to derive under: adr-0009 or adr-0012-rev1 (ship config "
            "configs/ltr/ship.yaml). Default: the rule stored in the report (absent: adr-0009).",
        ),
    ] = None,
    write: Annotated[
        bool,
        typer.Option(
            "--write",
            help="Write verdict.<rule>.json BESIDE the report (report.json is never modified).",
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the re-derived verdicts as JSON on stdout.")
    ] = False,
) -> None:
    """Re-derive the per-profile verdicts and the G3 line from a stored report.

    No test fold is scored. There is no --config: the evidence and settings come from the report
    (and the ship config), never from eval.yaml. Without --rule the report's own rule is used;
    with --rule the verdicts are derived under that rule (a different rule is data: exit 0).
    Exits 1 only when the stored decisions differ from the ones re-derived under the STORED rule
    (an altered report or changed rules); the verdicts themselves, failing ones included, are data
    (exit 0).
    """
    rule_value = None if rule is None else rule.value
    argv = _harness_argv(
        "verdict",
        config=None,
        options={"report": report, "rule": rule_value},
        flags=("write",) if write else (),
    )
    code, _ = _run_harness(argv, as_json=as_json)
    if as_json:
        evaluation = importlib.import_module("robosearch.ltr.evaluation")
        loaded = cast("dict[str, Any]", json.loads(report.read_text(encoding="utf-8")))
        derived = cast("dict[str, Any]", evaluation.rederive_decisions(loaded, rule_value))
        _echo_json(
            {
                "command": "verdict",
                "exit_code": code,
                "stored_equals_rederived": code == 0,
                "g3": derived.get("g3"),
                "verdicts": _verdicts(derived),
                "decisions": derived,
            }
        )
    if code != 0:
        raise _fail(
            "the stored decisions differ from the re-derived ones "
            "(the report was altered or the verdict rules changed)"
        )


# --------------------------------------------------------------------------- simulate
_SIM_EXIT_USAGE: Final[int] = 2
_SIM_EXIT_ETA: Final[int] = 3
_SIM_CONFIG_HELP: Final[str] = "simulator.yaml override (default: configs/ltr/simulator.yaml)."
_SIM_RUN_ID_HELP: Final[str] = "The run (letters, digits, '.', '_' and '-')."


def _simulator_argv(
    command: str, *, config: Path | None, options: dict[str, str | int | float | None]
) -> list[str]:
    """The ``python -m robosearch.ltr.simulation`` argv: ``--config`` (before the command), then
    the command and every option that was given."""
    argv: list[str] = []
    if config is not None:
        argv += ["--config", str(_find_config(config, "configs/ltr"))]
    argv.append(command)
    for name, value in options.items():
        if value is not None:
            argv += [f"--{name}", str(value)]
    return argv


def _run_simulator(argv: list[str]) -> None:
    """Run ``robosearch.ltr.simulation.main(argv)`` with the in-process API as its transport.

    This is the L6 wiring: ``ltr`` never imports ``api``, so the transport is injected here. The
    OpenMP pin is applied BEFORE either is imported (torch and LightGBM share the process). The
    harness' stdout (a JSON summary) is scrubbed line by line; its exit status is passed on.
    """
    warning = _pin_omp_threads()
    if warning is not None:
        typer.echo(f"warning: {warning}", err=True)
    simulation = importlib.import_module("robosearch.ltr.simulation")
    inprocess = importlib.import_module("robosearch.api.inprocess")
    sink = _LineSink(sys.stdout, forward=True)
    try:
        with contextlib.redirect_stdout(sink):
            code = int(
                simulation.main(
                    argv, open_transport=inprocess.open_transport, settings=get_settings()
                )
            )
    except SystemExit as exc:  # argparse: it already printed its usage line on stderr
        sink.finish()
        if exc.code == _SIM_EXIT_USAGE:
            raise typer.Exit(_SIM_EXIT_USAGE) from None
        raise _fail(f"simulate stopped with status {exc.code}") from None
    sink.finish()
    if code == _SIM_EXIT_ETA:
        typer.echo(
            "error: no usable eta, or eta outside the tolerance (see eta_fit above)", err=True
        )
        raise typer.Exit(_SIM_EXIT_ETA)
    if code == _SIM_EXIT_USAGE:
        raise typer.Exit(_SIM_EXIT_USAGE)
    command = argv[2] if argv[:1] == ["--config"] else argv[0]
    if code != 0:
        raise _fail(f"simulate {command} finished with status {code}")
    if command == "verify" and _nothing_verified(sink.lines):
        raise _fail("nothing was verified: unknown run id, or the run has no finished session")


def _nothing_verified(lines: list[str]) -> bool:
    """True when the ``verify`` summary checked no query at all: the harness answers a run it does
    not know (an empty journal) with a vacuous pass."""
    try:
        summary: object = json.loads("\n".join(lines))
        found = cast("dict[str, Any]", summary)["verification"]
        return int(found["feedback_queries"]) + int(found["swap_queries"]) == 0
    except (ValueError, KeyError, TypeError):
        return False


@simulate_app.command("run")
@_guarded
def simulate_run(
    config: Annotated[Path | None, typer.Option("--config", help=_SIM_CONFIG_HELP)] = None,
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run-id", help="Run to create or resume (default: derived from the config)."
        ),
    ] = None,
    eta_true: Annotated[
        float | None,
        typer.Option("--eta-true", help="Position bias of the simulated user (default: 1.0)."),
    ] = None,
    streams: Annotated[
        str | None, typer.Option("--streams", help="feedback,swap (default: both).")
    ] = None,
    corpus: Annotated[
        str | None, typer.Option("--corpus", help="Corpus name of the served index.")
    ] = None,
    index_name: Annotated[
        str | None, typer.Option("--index-name", help="Index directory name under data/index/.")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Run seed.")] = None,
    feedback_sessions: Annotated[
        int | None,
        typer.Option("--feedback-sessions", min=1, help="Feedback sessions per profile."),
    ] = None,
    swap_impressions: Annotated[
        int | None,
        typer.Option("--swap-impressions", min=1, help="Counted randomised swap impressions."),
    ] = None,
    no_verify: Annotated[
        bool, typer.Option("--no-verify", help="Skip the log join verification.")
    ] = False,
) -> None:
    """Run (or resume) simulated-user sessions: real searches and feedback, written to the logs.

    Loads the embedders and the served models in this process and holds the index: run it as
    `uv run python scripts/heavy_lock.py -- robosearch simulate run`.
    """
    if index_name is not None:
        index_name = _checked_name(index_name, "index name")
    argv = _simulator_argv(
        "run",
        config=config,
        options={
            "run-id": run_id,
            "eta-true": eta_true,
            "streams": streams,
            "corpus": corpus,
            "index-name": index_name,
            "seed": seed,
            "feedback-sessions": feedback_sessions,
            "swap-impressions": swap_impressions,
        },
    )
    if no_verify:
        argv.append("--no-verify")
    _heavy_job_notice("simulate run", None, get_settings())
    _run_simulator(argv)


@simulate_app.command("fit-eta")
@_guarded
def simulate_fit_eta(
    run_id: Annotated[str, typer.Option("--run-id", help=_SIM_RUN_ID_HELP)],
    config: Annotated[Path | None, typer.Option("--config", help=_SIM_CONFIG_HELP)] = None,
) -> None:
    """Refit eta from a run's swap sessions and rewrite its report."""
    _run_simulator(_simulator_argv("fit-eta", config=config, options={"run-id": run_id}))


@simulate_app.command("verify")
@_guarded
def simulate_verify(
    run_id: Annotated[str, typer.Option("--run-id", help=_SIM_RUN_ID_HELP)],
    config: Annotated[Path | None, typer.Option("--config", help=_SIM_CONFIG_HELP)] = None,
) -> None:
    """Join a run's sessions with the server logs (orphans and mismatches fail)."""
    _run_simulator(_simulator_argv("verify", config=config, options={"run-id": run_id}))


# --------------------------------------------------------------------------- promotion (ADR-0013)
_ProfileOption = Annotated[
    RankingProfile, typer.Option("--profile", help="Ranking profile.", case_sensitive=False)
]


def _prepare_ltr() -> None:
    """The OpenMP pin, BEFORE ``robosearch.ltr`` (LightGBM) or torch is imported."""
    warning = _pin_omp_threads()
    if warning is not None:
        typer.echo(f"warning: {warning}", err=True)


_SCOPE_HINT: Final[str] = (
    "Scope: {profile} is in RRF_ONLY_PROFILES (src/robosearch/schemas/scope.py, ADR-0019 D-2); "
    "the CLI has no override; nothing was written"
)


@contextlib.contextmanager
def _promotion_errors(scope: RankingProfile | None = None) -> Generator[None]:
    """``PromotionError`` -> exit codes: a usage error 2; a refusal 1 with one line per reason;
    any other 1. Messages are scrubbed.

    ``scope``: the profile of a command that ``robosearch.ltr`` refuses for a profile of
    ``schemas.RRF_ONLY_PROFILES`` (ADR-0019 D-2: ``retrain``, ``promote run`` also with
    ``--negative-control``, ``promote share`` and a ``promote rollback`` without ``--to-rrf``).
    Such a refusal is a ``PromotionUsageError`` raised before anything is written; its usage
    message then names the ADR and ``schemas/scope.py``. The CLI offers no override of the set.
    """
    from robosearch.ltr.promotion import (
        PromotionError,
        PromotionRefusedError,
        PromotionUsageError,
    )
    from robosearch.schemas import RRF_ONLY_PROFILES

    try:
        yield
    except PromotionUsageError as exc:
        message = _scrub(str(exc))
        if scope is not None and scope in RRF_ONLY_PROFILES:
            message = f"{message}. {_SCOPE_HINT.format(profile=scope.value)}"
        raise _usage_exit(message) from exc
    except PromotionRefusedError as exc:
        for reason in exc.reasons:
            typer.echo(f"error: refused: {_scrub(reason)}", err=True)
        raise typer.Exit(1) from exc
    except PromotionError as exc:
        raise _fail(f"{type(exc).__name__}: {exc}") from exc


def _echo_lines(lines: Sequence[str]) -> None:
    for line in lines:
        typer.echo(_scrub_text(line))


class _Outcome(Protocol):
    """What every ``promote`` command returns (``CommandOutcome`` / ``PromoteOutcome``)."""

    @property
    def exit_code(self) -> int: ...

    def lines(self) -> tuple[str, ...]: ...


def _finish_outcome(outcome: _Outcome) -> None:
    """Print the outcome's lines (scrubbed) and exit with its code (ADR-0013 D-14)."""
    _echo_lines(outcome.lines())
    if outcome.exit_code != 0:
        raise typer.Exit(outcome.exit_code)


def _parse_cutoff(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise _usage_exit(f"invalid value for --cutoff: {value!r} is not ISO 8601") from None
    if moment.utcoffset() is None:
        raise _usage_exit("invalid value for --cutoff: give a UTC offset (e.g. ...+00:00)")
    return moment


@app.command()
@_guarded
def retrain(
    profile: _ProfileOption,
    session_dir: Annotated[
        list[Path] | None,
        typer.Option(
            "--session-dir",
            help="Run directory of a simulator run (<data dir>/reports/p4/sim/<run id>); repeat "
            "for EVERY run whose queries are in the logs.",
        ),
    ] = None,
    real_traffic: Annotated[
        bool,
        typer.Option(
            "--real-traffic", help="Allow impressions that belong to no simulator session."
        ),
    ] = False,
    cutoff: Annotated[
        str | None,
        typer.Option(
            "--cutoff",
            help="Ignore feedback after this ISO 8601 time with a UTC offset (default: now).",
        ),
    ] = None,
    training_corpus: Annotated[
        str | None,
        typer.Option(
            "--training-corpus",
            help="Corpus whose feedback is trained on (default: that of the Tier 1 frames).",
        ),
    ] = None,
    eta_report: Annotated[
        Path | None,
        typer.Option(
            "--eta-report",
            help="Fitted position-bias report (<data dir>/reports/p4/eta/<run id>.json); without "
            "it the default eta is used and recorded as assumed.",
        ),
    ] = None,
    negative_control: Annotated[
        bool,
        typer.Option(
            "--negative-control",
            help="Also export a degraded candidate (labels shuffled within each query), which the "
            "gate must refuse.",
        ),
    ] = False,
    frames_version: Annotated[
        str | None,
        typer.Option(
            "--frames-version",
            help="Tier 1 frames version to train on (default: the one the incumbent model was "
            "trained on; for an RRF incumbent pin it). A missing or ambiguous version is refused "
            "(ADR-0019 D-8).",
        ),
    ] = None,
    frames_corpus: Annotated[
        str | None,
        typer.Option(
            "--frames-corpus",
            help="Corpus of --frames-version when several corpora hold it (needs "
            "--frames-version).",
        ),
    ] = None,
    only_sessions: Annotated[
        bool,
        typer.Option(
            "--only-sessions",
            help="Keep only impressions of the given --session-dir runs and count every other as "
            "excluded (ADR-0019 D-8; needs --session-dir, excludes --real-traffic).",
        ),
    ] = False,
    no_null_ensemble: Annotated[
        bool,
        typer.Option(
            "--no-null-ensemble",
            help="DEVELOPMENT ONLY: skip the 99 label-shuffled null models (ADR-0019 D-3). The "
            "gate rejects a candidate without a verified null ensemble.",
        ),
    ] = False,
    trainer_config: Annotated[
        Path | None,
        typer.Option(
            "--trainer-config",
            help="DEVELOPMENT ONLY: a scratch trainer config instead of configs/ltr/trainer.yaml "
            "(ADR-0019 D-7, D-8). The gate refuses a candidate whose training exclusion differs "
            "from the committed file.",
        ),
    ] = None,
    leave_out_description: Annotated[
        bool,
        typer.Option(
            "--leave-out-description",
            help="Leave the Tier 1 'description' queries out of training: the adoption "
            "comparison of ADR-0019 D-6 and, when D-6 decided 'no augmentation', the final "
            "candidate (D-056). Recorded in the retrain report only.",
        ),
    ] = False,
) -> None:
    """Train a candidate from the feedback logs plus Tier 1 (ADR-0013 D-6, ADR-0019 D-8).

    The candidate goes to <data dir>/models-candidates only: it is NOT served until `promote run`
    promotes it. Give --session-dir (every simulator run) or --real-traffic. Exits 1 when no
    candidate was produced (for example insufficient feedback). A profile served by RRF only
    (RRF_ONLY_PROFILES in schemas/scope.py, ADR-0019 D-2: training_data_mining) is refused with
    exit 2 and nothing is written.

    --no-null-ensemble and --trainer-config are for development only: a candidate built with
    either of them cannot pass the promotion gate (ADR-0019 D-3, D-7). --leave-out-description is
    used both for the D-6 comparison and for the final candidate when D-6 decided 'no augmentation'.

    A large job on real corpora; run it as:

    \b
    OMP_NUM_THREADS=1 uv run python scripts/heavy_lock.py -- robosearch retrain ...
    """
    moment = _parse_cutoff(cutoff)
    if training_corpus is not None:
        training_corpus = _checked_name(training_corpus, "corpus")
    if frames_version is not None:
        frames_version = _checked_name(frames_version, "frames version")
    if frames_corpus is not None:
        frames_corpus = _checked_name(frames_corpus, "corpus")
    if not session_dir and not real_traffic:
        raise _usage_exit(
            "give --session-dir (every simulator run behind the logs) or --real-traffic"
        )
    if only_sessions and real_traffic:
        raise _usage_exit("--only-sessions and --real-traffic exclude each other")
    if only_sessions and not session_dir:
        raise _usage_exit("--only-sessions needs --session-dir")
    if frames_corpus is not None and frames_version is None:
        raise _usage_exit("--frames-corpus needs --frames-version")
    _prepare_ltr()
    settings = get_settings()
    _heavy_job_notice("retrain", None, settings)
    from robosearch.ltr.retrain import RetrainRequest
    from robosearch.ltr.retrain import retrain as run_retrain

    with _promotion_errors(scope=profile):
        result = run_retrain(
            settings,
            RetrainRequest(
                profile=profile,
                cutoff=moment,
                training_corpus=training_corpus,
                session_dirs=tuple(p.expanduser().resolve() for p in session_dir or ()),
                real_traffic=real_traffic,
                eta_report=None if eta_report is None else eta_report.expanduser().resolve(),
                negative_control=negative_control,
                exclude_description_queries=leave_out_description,
                frames_version=frames_version,
                frames_corpus=frames_corpus,
                only_sessions=only_sessions,
            ),
            no_null_ensemble=no_null_ensemble,
            trainer_config_path=None
            if trainer_config is None
            else trainer_config.expanduser().resolve(),
        )
    _echo_lines(result.lines())
    typer.echo(f"report: {_rel_to_data(settings, result.report_path)}")
    if result.candidate is None:
        raise _fail(f"no candidate was produced: {result.status}")


@promote_app.command("init")
@_guarded
def promote_init() -> None:
    """Bootstrap the pointers of the shipped profiles that have none (ADR-0013 D-7; once).

    Points them at the published models of the ship config's evidence run. Until this has run the
    shipped profiles serve the RRF order. All or nothing: any problem refuses the whole command.
    A profile served by RRF only (schemas/scope.py, ADR-0019 D-2) is skipped with a notice.
    """
    _prepare_ltr()
    settings = get_settings()
    from robosearch.ltr.promotion import init_pointers

    with _promotion_errors():
        outcome = init_pointers(settings)
    _finish_outcome(outcome)


@promote_app.command("rollback")
@_guarded
def promote_rollback(
    profile: _ProfileOption,
    to_rrf: Annotated[
        bool, typer.Option("--to-rrf", help="Serve no model and no experiment (the RRF order).")
    ] = False,
    restore_demoted: Annotated[
        bool,
        typer.Option(
            "--restore-demoted",
            help="Restore a model that FAILED on fresh data. This is the user's decision; "
            "automation and subagents never pass it.",
        ),
    ] = False,
) -> None:
    """Restore the previous pointer state, or the RRF order (ADR-0013 D-7, D-13.7).

    No gate is run and nothing is deleted. Restart the server to apply it. For a profile served by
    RRF only (schemas/scope.py, ADR-0019 D-2) only --to-rrf is allowed; any rollback that could
    restore a model is refused with exit 2 and nothing is written.
    """
    _prepare_ltr()
    settings = get_settings()
    from robosearch.ltr.promotion import rollback

    with _promotion_errors(scope=None if to_rrf else profile):
        outcome = rollback(settings, profile, to_rrf=to_rrf, restore_demoted=restore_demoted)
    _finish_outcome(outcome)


@promote_app.command("share")
@_guarded
def promote_share(
    profile: _ProfileOption,
    share_bp: Annotated[
        int,
        typer.Option(
            "--share-bp",
            help="Traffic of the treatment (served) model in basis points, 1..10000; 10000 ends "
            "the experiment.",
        ),
    ],
) -> None:
    """Start, change or end the A/B experiment of a profile (ADR-0013 D-11).

    The control is the experiment's control, else the previously served version, else RRF. Restart
    the server to apply it. Refused (exit 2, nothing written) for a profile served by RRF only
    (schemas/scope.py, ADR-0019 D-2).
    """
    _prepare_ltr()
    settings = get_settings()
    from robosearch.ltr.promotion import set_share

    with _promotion_errors(scope=profile):
        outcome = set_share(settings, profile, share_bp)
    _finish_outcome(outcome)


@promote_app.command("run")
@_guarded
def promote_run(
    profile: _ProfileOption,
    candidate: Annotated[
        str, typer.Option("--candidate", help="Candidate version (printed by `retrain`).")
    ],
    eval_set: Annotated[
        str,
        typer.Option("--eval-set", help="Registered eval set id (`eval gate-set register`)."),
    ],
    ab_share_bp: Annotated[
        int,
        typer.Option(
            "--ab-share-bp",
            help="Traffic of a promoted candidate in basis points (10000: all, no experiment).",
        ),
    ] = 10_000,
    negative_control: Annotated[
        bool,
        typer.Option(
            "--negative-control",
            help="Run a degraded candidate: it can never promote or demote and uses no look.",
        ),
    ] = False,
) -> None:
    """The promotion gate: evaluate a candidate and every served model, then publish (D-8, D-13).

    This is the only command that can promote a model, and it DEMOTES a served model that is not
    PASS on the fresh set to the RRF order. Each new (candidate, served models) pair uses one of
    the set's looks. Exit codes: 0 done (promote or refuse), 3 a served model was demoted, 4
    rejected, incomplete or a served model not evaluable; 2 a usage error, including a profile
    served by RRF only (schemas/scope.py, ADR-0019 D-2), also with --negative-control, for which
    nothing is written. Heavy (embedders, the judge model, the index); run it as:

    \b
    OMP_NUM_THREADS=1 uv run python scripts/heavy_lock.py -- robosearch promote run ...
    """
    _prepare_ltr()
    settings = get_settings()
    _heavy_job_notice("promote run", None, settings)
    from robosearch.ltr.promotion import PromoteRequest, run_promotion

    with _promotion_errors(scope=profile):
        outcome = run_promotion(
            settings,
            PromoteRequest(
                profile=profile,
                candidate_version=candidate,
                eval_set_id=eval_set,
                ab_share_bp=ab_share_bp,
                negative_control=negative_control,
            ),
        )
    _finish_outcome(outcome)


@promote_app.command("replay")
@_guarded
def promote_replay(
    run_id: Annotated[str, typer.Option("--run-id", help="A recorded promotion run.")],
) -> None:
    """Re-evaluate a recorded run read-only; it must reproduce the run's digest (D-9).

    Writes no pointer, look, verdict or tag. Exit codes: 0 reproduced, 1 not reproduced
    (changed inputs included), 4 no completed run of that id in the ledger, or an unreadable
    ledger. Heavy; run it as:

    \b
    OMP_NUM_THREADS=1 uv run python scripts/heavy_lock.py -- robosearch promote replay ...
    """
    _prepare_ltr()
    settings = get_settings()
    _heavy_job_notice("promote replay", None, settings)
    from robosearch.ltr.promotion import replay_run

    with _promotion_errors():
        outcome = replay_run(settings, run_id)
    _finish_outcome(outcome)


def _look_line(look: LookSummary) -> str:
    verdicts = ", ".join(f"{role} {version}={verdict}" for role, version, verdict in look.verdicts)
    line = (
        f"look {look.look_no} of {look.profile.value} on {look.eval_set_id}: "
        f"{'complete' if look.complete else 'INCOMPLETE'}; candidate {look.candidate_version}: "
        f"{look.candidate_decision or '-'}; action {look.action or '-'}; "
        f"verdicts {verdicts or '-'}; runs {', '.join(look.run_ids)}"
    )
    return line + ("; set closed" if look.closes_set else "")


@promote_app.command("status")
@_guarded
def promote_status(
    profile: Annotated[
        RankingProfile | None,
        typer.Option("--profile", help="Only this profile.", case_sensitive=False),
    ] = None,
) -> None:
    """What a server started now would load, its warnings, and every counted look (D-14, D-10).

    Read only. Exits 1 when the ledger cannot be read (the pointer status is still printed).
    """
    _prepare_ltr()
    settings = get_settings()
    from robosearch.ltr.promotion import looks_summary, promotion_status, status_lines

    with _promotion_errors():
        _, statuses = promotion_status(settings)
        if profile is not None:
            statuses = {p: s for p, s in statuses.items() if p is profile}
        _echo_lines(status_lines(statuses))
        looks = looks_summary(settings, profile)
    _echo_lines([_look_line(look) for look in looks] or ["looks: none"])


@gate_set_app.command("register")
@_guarded
def gate_set_register(
    corpus_name: Annotated[
        str, typer.Option("--corpus-name", help="Catalog name of the fresh corpus.")
    ],
    run_seed: Annotated[int, typer.Option("--run-seed", min=0, help="Run seed of that corpus.")],
    index_name: Annotated[
        str, typer.Option("--index-name", help="Index directory name under <data dir>/index/.")
    ],
    tier1_version: Annotated[
        str,
        typer.Option(
            "--tier1-version", help="Tier 1 qrels version of the corpus (corpus pool scope)."
        ),
    ],
    tier2_queries: Annotated[
        str,
        typer.Option(
            "--tier2-queries", help="New Tier 2 query file, RELATIVE to the data directory."
        ),
    ],
    judge_partition_id: Annotated[
        str | None,
        typer.Option(
            "--judge-partition-id",
            help="Judge partition (default: gate_set.judge_partition_id of promotion.yaml).",
        ),
    ] = None,
) -> None:
    """Register a fresh evaluation set BEFORE any candidate is scored on it (ADR-0013 D-9).

    Every rule is checked and any violation refuses the registration. Registering identical
    content again returns the same id. Prints the eval set id for `promote run --eval-set`.
    """
    corpus_name = _checked_name(corpus_name, "corpus")
    index_name = _checked_name(index_name, "index name")
    tier1_version = _checked_name(tier1_version, "Tier 1 version")
    queries = Path(tier2_queries)
    if queries.is_absolute() or ".." in queries.parts:
        raise _usage_exit(
            "invalid value for --tier2-queries: give a path inside the data directory, relative "
            "to it"
        )
    _prepare_ltr()
    settings = get_settings()
    from robosearch.ltr.promotion import (
        GateSetRequest,
        LakeGateSources,
        PromotionPaths,
        load_promotion_config,
        register_gate_set,
    )

    with _promotion_errors():
        config = load_promotion_config()
        record = register_gate_set(
            GateSetRequest(
                corpus_name=corpus_name,
                run_seed=run_seed,
                index_name=index_name,
                tier1_version=tier1_version,
                tier2_queries=queries.as_posix(),
                judge_partition_id=judge_partition_id or config.gate_set.judge_partition_id,
            ),
            paths=PromotionPaths.from_settings(settings),
            sources=LakeGateSources(settings),
            config=config,
        )
    identity = record.identity
    counts = ", ".join(f"{name}={n}" for name, n in sorted(identity.tier2_counts.items()))
    _echo_lines(
        [
            f"eval set {record.eval_set_id} is registered",
            f"corpus {record.corpus_name} (run seed {identity.run_seed}, "
            f"{len(identity.episode_ids)} episodes), index {record.index_name}, Tier 1 "
            f"{record.tier1_version} (seed {identity.tier1_seed})",
            f"Tier 2 queries: {counts}",
        ]
    )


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
