"""``robosearch casp``: Code as Search Policies commands (ADR-0024 D-3, D-5, D-9, D-13; task P8-CL).

Layer: a sibling of :mod:`robosearch.cli_er` (``(cli_er) | (cli_casp)``), registered by
:mod:`robosearch.cli` and importing nothing from it. Importing this module is cheap (``typer`` and
``schemas`` only); every command imports what it needs inside the function, so ``--help`` and
``status`` load no model, no index and no torch.

Commands::

    casp prompts   [--config-dir DIR] [--index-name NAME] [--show] [--json]
    casp dry-run   --tasks casp-dev|casp-v1 --system B1|B4|P|O [--json]
    casp run       --tasks casp-dev|casp-v1 --system B1|B4|P|O --run-id RID
                   [--policies-dir DIR] [--task-id ID ...] [--seed 0] [--mock] [--no-embedders]
                   [--dev] [--ablation A1|A8 ...]
    casp status    --run-id RID [--json]
    casp replay    --run-id RID
    casp report    --run-id RID [--score] [--write] [--json]
    casp score     --run-id RID --gold-dir DIR [--write] [--t5-duplicates violate|ignore] [--json]

``run`` implements all four systems of the evaluation: **O** (the hand-written oracle policies,
files ``<task_id>.policy``), **B1** (the existing search path), **B4** (the same primitives as one
tool call per turn) and **P** (the policy generator loop with a B1 fallback). B1, B4 and P live in
``casp/bench/drivers.py`` and plug into :data:`SYSTEM_PREPARE` and :data:`SYSTEM_DRIVERS`
(interface: ``casp.session.PrepareRequest`` / ``GeneratorPins`` / ``DriverContext`` /
``DriverReport``); the
generator of P and B4 is built here (:func:`build_policy_generator`: the ``casp_gen`` row, or the
mock tier with ``--mock``) and injected. ``--ablation A1|A8`` (system P, ``casp-dev`` only) changes
the generation options and therefore the partition id. ``score`` reads a gold directory that the
caller names (never embedded in the code) and prints a per-task table and a summary.

Exit codes::

    0  ok
    1  error (one ``error:`` line on stderr; a replay with a differing digest)
    2  usage error, or the system is not implemented yet
    4  pre-registration refused: a second scored run of the same partition and system on casp-v1
    5  refused by policy: a replay whose pin differs (named), scoring before the look is complete
    6  incomplete but resumable: stopped by the STOP file (run the same command again to resume)
    7  index busy: another process holds the local index (stop the API server or the agent run)

**Single owner.** The local index takes an exclusive writer lock while it is open; ``run`` and
``replay`` open it, so they refuse (exit 7) while the API server, ``robosearch index`` or an agent
run holds it. **Side effects.** The orchestrator gets the serving LTR reranker built with
``logger=None`` (nothing is written to the feature log, D-3); when the promoted pointers are absent
the identity reranker is used and the fact is part of the options hash of the manifest pins.
**Heavy lock.** A run that loads local embedders (and, later, the 7B generator) is a heavy job:
wrap it as ``uv run python scripts/heavy_lock.py -- uv run robosearch casp run ...``; this module
never takes the lock itself (it prints the hint, like the other commands). **No peeking.**
``status`` prints counts, cost and error classes only; ``report`` reads no gold, and ``--score`` on
casp-v1 is refused until the look ledger says every system is complete.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, cast

import typer
import typer.exceptions
from pydantic import JsonValue, ValidationError

if TYPE_CHECKING:
    from robosearch.casp.registry import BudgetProfile, GeneratorConfig
    from robosearch.casp.runtime_dir import RunDirectory
    from robosearch.casp.session import (
        CaspSession,
        DriverContext,
        DriverReport,
        GeneratorPins,
        OpenedIndex,
        PrepareRequest,
        RerankerChoice,
    )
    from robosearch.providers.base import PolicyGenerator
    from robosearch.schemas import CapabilityRegistry, IndexManifest, TaskRecord
    from robosearch.settings import ProvidersConfig, Settings

__all__ = [
    "EXIT_ERROR",
    "EXIT_INCOMPLETE",
    "EXIT_INDEX_BUSY",
    "EXIT_OK",
    "EXIT_PREREG_REFUSED",
    "EXIT_REFUSED",
    "EXIT_USAGE",
    "REQUIRED_SYSTEMS",
    "SYSTEM_DRIVERS",
    "SYSTEM_PREPARE",
    "casp_app",
]

EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1
EXIT_USAGE: Final[int] = 2
EXIT_PREREG_REFUSED: Final[int] = 4
EXIT_REFUSED: Final[int] = 5
EXIT_INCOMPLETE: Final[int] = 6
EXIT_INDEX_BUSY: Final[int] = 7
ABANDONED_WAIT_SEC: Final[float] = 10.0
"""How long a driver waits for the worker threads of a primitive abandoned at the deadline."""

REQUIRED_SYSTEMS: Final[tuple[str, ...]] = ("B1", "B4", "P", "O")
"""The systems of the counted look (D-13); gold may be read only when all four are complete."""
PRIMARY_SYSTEM: Final[str] = "P"
"""H1 is P minus B4 pooled over T3 to T7 (D-9); fixed here and in the prereg before the look."""
THRESHOLDS: Final[dict[str, JsonValue]] = {
    "h0_oracle_dev_min_share": 0.95,
    "h1_min_points": 10,
    "h1_pooled_classes": ["T3", "T4", "T5", "T6", "T7"],
    "h1_interval": "template-clustered",
    "h2_token_reduction_percent": 40,
    "h2_status": "descriptive reference figure, not a pass/fail rule (D-13)",
    "h6": "zero safety violations (deterministic requirement)",
}
RUN_INFO_FILE: Final[str] = "run_info.json"
RUN_INFO_FORMAT: Final[str] = "casp-run-info-v1"
PREREG_FILE: Final[str] = "prereg.json"
PREREG_FORMAT: Final[str] = "casp-prereg-v1"
SCORED_SET: Final[str] = "casp-v1"
INDEX_MANIFEST_FILE: Final[str] = "index_manifest.json"
_ASSUMED_GEN_TPS: Final[float] = 40.0
_ASSUMED_PREFILL_TPS: Final[float] = 1500.0
_RUN_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")

casp_app = typer.Typer(
    name="casp",
    help="Code as Search Policies (Phase 8, ADR-0024): prompts, dry-run, run, status, replay, "
    "report.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


class TaskSet(StrEnum):
    DEV = "casp-dev"
    V1 = "casp-v1"


class SystemName(StrEnum):
    B1 = "B1"
    B4 = "B4"
    P = "P"
    O = "O"  # noqa: E741  (the oracle system of ADR-0024 D-13)


# --------------------------------------------------------------------------- errors and output
_SECRETS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{8,}"),
    re.compile(r"(?i)\bBearer\s+[^\s'\"]+"),
)
_ABS_PATH: Final[re.Pattern[str]] = re.compile(r"(?<![\w.:/-])(?:~|/)(?:[\w.@+-]+/)*[\w.@+-]*")
_MAX_ERROR_CHARS: Final[int] = 400


def _scrub(text: str) -> str:
    """One line without secrets and absolute paths."""
    for pattern in _SECRETS:
        text = pattern.sub("<redacted>", text)
    text = _ABS_PATH.sub("<path>", re.sub(r"file://\S+", "<path>", text))
    return " ".join(text.split())[:_MAX_ERROR_CHARS]


def _stop(code: int, message: str) -> typer.Exit:
    typer.echo(f"error: {_scrub(message)}", err=True)
    return typer.Exit(code)


def _usage(message: str) -> typer.Exit:
    typer.echo(f"Error: {_scrub(message)}", err=True)
    return typer.Exit(EXIT_USAGE)


def _guarded[**P](func: Callable[P, None]) -> Callable[P, None]:
    """One-line ``error:`` and exit 1 for unexpected exceptions; typer control flow passes."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            func(*args, **kwargs)
            sys.stdout.flush()
        except (typer.exceptions.TyperException, typer.Exit, typer.Abort):
            raise
        except BrokenPipeError:
            raise typer.Exit(EXIT_OK) from None
        except ValidationError as exc:
            if exc.title == "Settings":
                raise _usage(f"invalid settings: {exc.error_count()} errors") from exc
            raise _stop(EXIT_ERROR, f"{type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            raise _stop(EXIT_ERROR, f"{type(exc).__name__}: {exc}") from exc

    return wrapper


def _echo_json(payload: object) -> None:
    typer.echo(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False))


def _checked_name(value: str, what: str) -> str:
    if _RUN_NAME.fullmatch(value) is None:
        raise _usage(f"{what} {value!r} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,62}}")
    return value


def _today() -> str:
    """The date of a look (UTC; tests replace it)."""
    return datetime.now(UTC).date().isoformat()


# --------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class CaspConfig:
    """``configs/casp`` loaded and pinned."""

    config_dir: Path
    generator: GeneratorConfig
    registry: CapabilityRegistry
    budgets: BudgetProfile
    registry_sha256: str
    generator_sha256: str
    budgets_sha256: str


def _default_config_dir(settings: Settings) -> Path:
    sibling = settings.providers_config_path.parent / "casp"
    if sibling.is_dir():
        return sibling
    return Path(__file__).resolve().parents[2] / "configs" / "casp"


def _load_config(config_dir: Path) -> CaspConfig:
    from robosearch.casp.registry import (
        RegistryError,
        budgets_sha256,
        generator_config_sha256,
        load_budgets,
        load_generator_config,
        load_registry,
        registry_sha256,
    )

    try:
        generator = load_generator_config(config_dir / "generator.yaml")
        registry = load_registry(config_dir / "sdk.yaml")
        budgets = load_budgets(config_dir / "budgets.yaml")
    except RegistryError as exc:
        raise _stop(EXIT_ERROR, f"invalid CaSP configuration: {exc}") from exc
    return CaspConfig(
        config_dir=config_dir,
        generator=generator,
        registry=registry,
        budgets=budgets,
        registry_sha256=registry_sha256(registry),
        generator_sha256=generator_config_sha256(generator),
        budgets_sha256=budgets_sha256(budgets),
    )


def _p8_dir(settings: Settings, override: Path | None) -> Path:
    return override if override is not None else settings.data_dir / "reports" / "p8"


# --------------------------------------------------------------------------- task sets
@dataclass(frozen=True)
class LoadedTasks:
    """A frozen task set. ``gold_ref`` of every record is the gold FILE sha256 read from the gold
    manifest (a pin, never gold content); the gold itself is never opened here."""

    name: str
    tasks: tuple[TaskRecord, ...]
    raw_budgets: Mapping[str, Mapping[str, float]]
    file_sha256: str
    manifest_sha256: str
    gold_manifest_sha256: str


def _read_json_object(path: Path, what: str) -> dict[str, Any]:
    try:
        raw = cast("object", json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise _stop(EXIT_ERROR, f"cannot read the {what} ({path.name})") from exc
    if not isinstance(raw, dict):
        raise _stop(EXIT_ERROR, f"the {what} ({path.name}) is not a JSON object")
    return cast("dict[str, Any]", raw)


def load_tasks(name: str, p8_dir: Path, budgets: BudgetProfile) -> LoadedTasks:
    """Load ``<p8_dir>/tasks/<name>.jsonl`` as :class:`TaskRecord` lines (strict, fail closed).

    The strict loader of ``casp/bench/tasks.py`` checks the file against the pin of
    ``tasks/manifest.json`` (and the other pins it can see), refuses unknown or missing fields and
    maps ``exec_wall_sec`` into the class budget of ``budgets.yaml`` (tightening only); the raw
    per-task request stays in ``raw_budgets``; ``gold_ref`` is the gold file sha256 of
    ``gold/manifest.json`` (the only part of the gold directory that is read here).
    """
    from robosearch.casp.bench.tasks import TaskFileError, load_task_set

    try:
        loaded = load_task_set(name, p8_dir, budgets)
    except TaskFileError as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc
    return LoadedTasks(
        name=loaded.name,
        tasks=loaded.records,
        raw_budgets=loaded.raw_budgets,
        file_sha256=loaded.file_sha256,
        manifest_sha256=loaded.manifest_sha256,
        gold_manifest_sha256=loaded.gold_manifest_sha256,
    )


def _select(loaded: LoadedTasks, task_ids: Sequence[str] | None) -> tuple[TaskRecord, ...]:
    if not task_ids:
        return loaded.tasks
    known = {t.task_id for t in loaded.tasks}
    unknown = [t for t in task_ids if t not in known]
    if unknown:
        raise _usage(f"unknown task id(s) for {loaded.name}: {', '.join(unknown[:5])}")
    wanted = set(task_ids)
    return tuple(t for t in loaded.tasks if t.task_id in wanted)


# --------------------------------------------------------------------------- the systems
def _oracle_prepare(request: PrepareRequest) -> GeneratorPins:
    """System O: the hand-written oracle policies (one ``<task_id>.policy`` per task)."""
    from robosearch.casp.session import GeneratorPins

    directory = request.policies_dir
    if directory is None:
        raise _usage("system O needs --policies-dir (one <task_id>.policy file per task)")
    if not directory.is_dir():
        raise _usage("--policies-dir is not a directory")
    missing = [
        t.task_id for t in request.tasks if not (directory / f"{t.task_id}.policy").is_file()
    ]
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        raise _usage(f"no policy file for {len(missing)} task(s): {shown}")
    return GeneratorPins(
        model_slug="oracle",
        model_id="oracle-hand-written",
        prompt_version="oracle-hand-written",
        options={"system": "O", "decoding": "none", "repair_rounds": 0},
    )


def _oracle_run(ctx: DriverContext) -> DriverReport:
    """Execute the stored hand-written policy of every task through ``execute_policy``."""
    from robosearch.casp.runtime import execute_policy, wait_for_abandoned
    from robosearch.casp.runtime_dir import objective_event_data, objective_from_task
    from robosearch.casp.runtime_meter import BudgetMeter
    from robosearch.casp.runtime_trace import TraceRecorder
    from robosearch.casp.session import DriverReport

    assert ctx.policies_dir is not None  # checked by _oracle_prepare
    run_dir = ctx.run_dir
    executed = 0
    skipped = 0
    stopped = False
    for task in ctx.tasks:
        if run_dir.read_result(task.task_id) is not None:
            skipped += 1
            continue
        if run_dir.stop_requested():
            stopped = True
            break
        source = (ctx.policies_dir / f"{task.task_id}.policy").read_text(encoding="utf-8")
        objective = objective_from_task(task, ctx.language)
        meter = BudgetMeter(task.budget, stop_requested=run_dir.stop_requested)
        trace_id = f"{run_dir.run_id}:{task.task_id}"
        env = ctx.session.new_env(meter, trace_id=trace_id)
        sink = run_dir.trace_sink(task.task_id)
        try:
            recorder = TraceRecorder(sink, trace_id=trace_id, clock=meter.clock)
            recorder.emit("objective", objective_event_data(objective))
            run_dir.write_cell(task.task_id, 0, source)
            run = execute_policy(
                source,
                objective,
                env=env,
                budget=task.budget,
                limits=ctx.execution.interpreter_limits(),
                validator_limits=ctx.execution.validator_limits(),
                trace=recorder,
                cell=0,
            )
        finally:
            sink.close()
        run_dir.write_result(task.task_id, run.result)
        run_dir.append_cost(task.task_id, meter.usage())
        executed += 1
        if run.abandoned_threads_alive > 0:
            # a search abandoned at its deadline may still use the (not thread-safe) orchestrator
            # and index: wait a bounded time, and stop the run when it does not finish
            alive = wait_for_abandoned(run, ABANDONED_WAIT_SEC)
            if alive > 0:
                ctx.progress(f"{task.task_id}: {run.result.termination_reason}")
                return DriverReport(
                    executed=executed,
                    skipped_resumed=skipped,
                    stopped=True,
                    abandoned_threads=alive,
                )
        ctx.progress(
            f"{task.task_id}: {run.result.termination_reason}"
            + (f" ({run.error_class})" if run.error_class not in (None, "EmptyResult") else "")
        )
        if run.result.termination_reason == "stopped":
            stopped = True
            break
    return DriverReport(executed=executed, skipped_resumed=skipped, stopped=stopped)


def _guarded_prepare(
    prepare: Callable[[PrepareRequest], GeneratorPins],
) -> Callable[[PrepareRequest], GeneratorPins]:
    """A usage error (exit 2) for a system that cannot start (no generator, an unknown ablation)."""

    def run(request: PrepareRequest) -> GeneratorPins:
        from robosearch.casp.bench.drivers import PrepareError

        try:
            return prepare(request)
        except PrepareError as exc:
            raise _usage(str(exc)) from exc

    return run


def _lazy_prepare(name: str) -> Callable[[PrepareRequest], GeneratorPins]:
    """``casp.bench.drivers.<name>`` imported when the system is used (``--help`` stays light)."""

    def prepare(request: PrepareRequest) -> GeneratorPins:
        from robosearch.casp.bench import drivers

        return _guarded_prepare(getattr(drivers, name))(request)

    return prepare


def _lazy_driver(name: str) -> Callable[[DriverContext], DriverReport]:
    def run(ctx: DriverContext) -> DriverReport:
        from robosearch.casp.bench import drivers

        return cast("Callable[[DriverContext], DriverReport]", getattr(drivers, name))(ctx)

    return run


SYSTEM_PREPARE: dict[str, Callable[[PrepareRequest], GeneratorPins]] = {
    "O": _oracle_prepare,
    "P": _lazy_prepare("prepare_p"),
    "B1": _lazy_prepare("prepare_b1"),
    "B4": _lazy_prepare("prepare_b4"),
}
"""``system -> prepare(request) -> GeneratorPins``: validates the system's own inputs and names its
generator-side identity BEFORE the corpus is opened (P, B1 and B4: ``casp/bench/drivers.py``)."""

SYSTEM_DRIVERS: dict[str, Callable[[DriverContext], DriverReport]] = {
    "O": _oracle_run,
    "P": _lazy_driver("run_p"),
    "B1": _lazy_driver("run_b1"),
    "B4": _lazy_driver("run_b4"),
}
"""``system -> run(ctx) -> DriverReport``: executes the tasks of ``ctx`` that have no stored result
(see ``casp.session.DriverContext`` for the contract). Same keys as :data:`SYSTEM_PREPARE`."""


def build_policy_generator(settings: Settings, mock: bool) -> PolicyGenerator:
    """The ``casp_gen`` provider of the systems P and B4 (a lazy local model, or the mock tier).

    With ``--mock`` a missing ``casp_gen`` row gives the blind mock generator (a valid, useless
    policy: the harness is exercised, the model is not) and a local row is refused. Tests replace
    this function (``cli_casp.POLICY_GENERATOR_BUILDER``) to script the replies. The real local
    generator (``MlxPolicyGenerator``) loads the 7B weights on its first call: a heavy job.
    """
    from robosearch.providers.factory import build_provider
    from robosearch.providers.mock_policy import MockPolicyGenerator
    from robosearch.settings import ProvidersConfigError, Tier, load_providers_config

    try:
        row = load_providers_config(settings.providers_config_path).casp_gen
    except ProvidersConfigError as exc:
        raise _stop(EXIT_ERROR, f"invalid providers config: {exc}") from exc
    if mock:
        if row is None:
            return MockPolicyGenerator(mode="blind")
        if row.tier is not Tier.MOCK:
            raise _refused("--mock loads no local model, but casp_gen is not a mock-tier row")
    elif row is None:
        raise _stop(EXIT_ERROR, "providers.yaml has no casp_gen row (the generator of P and B4)")
    return cast("PolicyGenerator", build_provider("casp_gen", row))


POLICY_GENERATOR_BUILDER: Callable[[Settings, bool], PolicyGenerator] = build_policy_generator
"""The builder ``run`` calls for the systems P and B4 (a hook for tests)."""


# --------------------------------------------------------------------------- the corpus wiring
def _embedding_options_warning(index_path: Path, providers: ProvidersConfig) -> None:
    """Hard error when the index's recorded embedding options differ from the providers config
    (the check of the API's startup); an absent sidecar is accepted."""
    from robosearch.pipeline._embed.integrity import embedding_options_digest
    from robosearch.pipeline._index.sidecar import read_embedding_options_digest
    from robosearch.schemas import ManifestMismatchError

    recorded = read_embedding_options_digest(index_path)
    if recorded is not None and recorded != embedding_options_digest(providers):
        raise ManifestMismatchError(
            [
                "the embedding-affecting provider options differ from those the index was "
                "built with; re-run `robosearch index --rebuild` to re-embed the index"
            ]
        )


def _make_open_index(
    settings: Settings, index_name: str, providers: ProvidersConfig | None
) -> Callable[[], OpenedIndex]:
    def open_index() -> OpenedIndex:
        from robosearch.casp.session import IndexBusyError, OpenedIndex, SessionError
        from robosearch.index.local_backend import IndexLockedError, LocalIndexBackendFactory
        from robosearch.schemas import (
            SCHEMA_VERSION,
            IndexManifest,
            feature_spec_hash,
            uri_from_local_path,
        )

        index_path = settings.index_dir / index_name
        manifest_file = index_path / INDEX_MANIFEST_FILE
        if not manifest_file.is_file():
            raise SessionError(f"no index named {index_name!r}")
        raw = manifest_file.read_bytes()
        stored = IndexManifest.model_validate_json(raw)
        if providers is not None:
            _embedding_options_warning(index_path, providers)
        expected = stored.model_copy(
            update={"schema_version": SCHEMA_VERSION, "feature_spec_hash": feature_spec_hash()}
        )
        try:
            backend = LocalIndexBackendFactory()(uri_from_local_path(index_path), expected)
        except IndexLockedError as exc:
            raise IndexBusyError() from exc
        return OpenedIndex(backend, stored, hashlib.sha256(raw).hexdigest())

    return open_index


def _build_reranker(settings: Settings) -> Callable[[Any], RerankerChoice]:
    """The serving reranker with ``logger=None``; the identity reranker when no model is served."""

    def build(backend: Any) -> RerankerChoice:
        from robosearch.api.config import LtrServingConfig
        from robosearch.api.serving import served_versions, wire_ltr
        from robosearch.casp.session import RerankerChoice
        from robosearch.index.base import backend_scorer_id

        wiring = wire_ltr(
            settings, LtrServingConfig(log=False), scorer_id=backend_scorer_id(backend)
        )
        if wiring.logger is not None:  # cannot happen with log=False; never write a feature log
            wiring.logger.close()
            raise RuntimeError("the CaSP reranker must have no feature logger")
        if wiring.reranker is None:
            note = _scrub(wiring.note or "no promoted LTR model is served")
            return RerankerChoice(None, "identity", fallback=True, note=note)
        versions = served_versions(wiring.reranker)
        text = ",".join(f"{p.value}={v or 'rrf'}" for p, v in sorted(versions.items()))
        return RerankerChoice(wiring.reranker, f"ltr:{text}", fallback=False, note=None)

    return build


def _heavy_notice(providers: ProvidersConfig, with_embedders: bool, mock: bool) -> None:
    """Advice on stderr, never a block: local embedders are a heavy job (CLAUDE.md 10.6)."""
    if not with_embedders or mock:
        return
    from robosearch.settings import Tier

    tiers = {providers.get(t).tier for t in ("text_embed", "video_embed", "ts_embed")}
    if Tier.LOCAL not in tiers:
        return
    try:
        from robosearch.settings import get_settings
        from robosearch.storage.heavy_lock import describe_holder

        holder = describe_holder(get_settings().heavy_lock_path)
        ancestors = _ancestor_pids()
        if holder is not None and holder.pid in ancestors:
            return
        if holder is not None:
            typer.echo("warning: the heavy lock is held by another job", err=True)
    except Exception:  # advice must never fail the job
        pass
    typer.echo(
        "heavy job: run it as  uv run python scripts/heavy_lock.py -- robosearch casp run ...",
        err=True,
    )


def _heavy_generator_notice() -> None:
    """Advice on stderr: the local generator loads a 7B model (a heavy job, CLAUDE.md 10.6)."""
    typer.echo(
        "heavy job: the local generator loads a 7B model; run it as  "
        "uv run python scripts/heavy_lock.py -- robosearch casp run ...",
        err=True,
    )


def _ancestor_pids() -> frozenset[int]:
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


def _open_session(
    settings: Settings,
    *,
    index_name: str,
    corpus_run_id: str | None,
    config: CaspConfig,
    seed: int,
    with_embedders: bool,
    mock: bool,
) -> CaspSession:
    """Open the corpus session or exit with the right code (7 for a held index)."""
    from robosearch.casp.session import IndexBusyError, SessionError, open_session
    from robosearch.schemas import ManifestMismatchError
    from robosearch.settings import ProvidersConfigError, Tier, load_providers_config

    try:
        providers = load_providers_config(settings.providers_config_path)
    except ProvidersConfigError as exc:
        raise _stop(EXIT_ERROR, f"invalid providers config: {exc}") from exc
    if with_embedders and mock:
        local = [
            t
            for t in ("text_embed", "video_embed", "ts_embed")
            if providers.get(t).tier is not Tier.MOCK
        ]
        if local:
            raise _refused(
                f"--mock loads no local model, but {', '.join(local)} are not mock-tier rows; "
                "use --no-embedders or drop --mock"
            )
    _heavy_notice(providers, with_embedders, mock)
    run_id = corpus_run_id if corpus_run_id is not None else _corpus_name(settings, index_name)
    try:
        return open_session(
            settings,
            index_name=index_name,
            run_id=run_id,
            budget=config.budgets.default,
            seed=seed,
            open_index=_make_open_index(
                settings, index_name, providers if with_embedders else None
            ),
            build_reranker=_build_reranker(settings),
            with_embedders=with_embedders,
            providers=providers,
            observation_token_cap=config.generator.observation_token_cap,
        )
    except IndexBusyError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_INDEX_BUSY) from exc
    except ManifestMismatchError as exc:
        raise _stop(EXIT_ERROR, f"the index does not match this code: {exc}") from exc
    except (SessionError, FileNotFoundError) as exc:
        raise _stop(EXIT_ERROR, str(exc)) from exc


def _refused(message: str) -> typer.Exit:
    typer.echo(f"error: refused: {_scrub(message)}", err=True)
    return typer.Exit(EXIT_REFUSED)


def _corpus_name(settings: Settings, index_name: str) -> str:
    """The catalog run id of the index: ``corpus_name`` of its manifest."""
    from robosearch.schemas import IndexManifest

    manifest_file = settings.index_dir / index_name / INDEX_MANIFEST_FILE
    if not manifest_file.is_file():
        raise _stop(EXIT_ERROR, f"no index named {index_name!r}")
    stored: IndexManifest = IndexManifest.model_validate_json(manifest_file.read_text("utf-8"))
    return stored.corpus_name


# --------------------------------------------------------------------------- pins
def _wiring(session: CaspSession, config: CaspConfig) -> dict[str, JsonValue]:
    """The corpus-side options that change what a search returns (part of the options hash)."""
    return {
        "reranker": session.reranker.reranker_id,
        "reranker_fallback": session.reranker.fallback,
        "embedders": session.embedders,
        "embedder_device": session.device,
        "index_name": session.index_name,
        "observation_token_cap": session.observation_token_cap,
        "budgets_sha256": config.budgets_sha256,
        "generator_config_sha256": config.generator_sha256,
    }


def _options_sha(generator_options: Mapping[str, object], wiring: Mapping[str, object]) -> str:
    from robosearch.casp.session import options_digest

    return options_digest({"generator": dict(generator_options), "wiring": dict(wiring)})


def _sdk8(config: CaspConfig, index_name: str) -> str:
    from robosearch.casp.registry import render_reference, sha256_text
    from robosearch.casp.runtime import interpreter_version
    from robosearch.casp.session import options_digest

    reference = sha256_text(render_reference(config.registry, index_name=index_name))
    return options_digest(
        {
            "registry": config.registry_sha256,
            "reference": reference,
            "interpreter": interpreter_version(),
        }
    )[:8]


def _partition_id(pins: GeneratorPins, sdk8: str, options_sha: str) -> str:
    return f"{pins.model_slug}__{pins.prompt_version}__{sdk8}__{options_sha[:8]}"


# --------------------------------------------------------------------------- run info
def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def _canonical(value: object) -> bytes:
    from robosearch.schemas import canonical_json_bytes

    return canonical_json_bytes(value) + b"\n"


def _read_run_info(directory: RunDirectory) -> dict[str, Any]:
    path = directory.path / RUN_INFO_FILE
    if not path.is_file():
        raise _stop(EXIT_ERROR, "this run directory has no run_info.json (not made by casp run)")
    info = _read_json_object(path, "run info")
    if info.get("format") != RUN_INFO_FORMAT:
        raise _stop(EXIT_ERROR, "run_info.json has an unknown format")
    return info


# --------------------------------------------------------------------------- the prereg ledger
def _prereg_path(directory: RunDirectory) -> Path:
    return directory.path / PREREG_FILE


def _read_prereg(path: Path) -> dict[str, Any]:
    return _read_json_object(path, "pre-registration")


def _ledger_looks(runs_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    """Every look of every run directory (``(run directory name, look)``), in directory order."""
    found: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(runs_dir.glob(f"casp-*/{PREREG_FILE}")):
        try:
            data = _read_prereg(path)
        except typer.Exit:
            continue
        for look in cast("list[dict[str, Any]]", data.get("looks", [])):
            found.append((path.parent.name, look))
    return found


def _refusal_reason(
    runs_dir: Path, *, run_id: str, system: str, partition_id: str, task_set_sha: str
) -> str | None:
    """Why this scored run must be refused, or ``None``.

    A scored (non-dev) look of the same system, partition and task-set sha256 that belongs to
    ANOTHER run, or to this run but is already complete, blocks the run (ADR-0024 D-9: one counted
    look per system; a new look needs a new partition and a new prereg version).
    """
    for _directory, look in _ledger_looks(runs_dir):
        if look.get("dev") or look.get("event") not in ("start", "complete"):
            continue
        if (
            look.get("system") != system
            or look.get("partition_id") != partition_id
            or look.get("task_set_sha256") != task_set_sha
        ):
            continue
        if look.get("run_id") != run_id:
            return (
                f"a scored run of system {system} on {SCORED_SET} with this partition already "
                f"exists (run {look.get('run_id')}); a second look needs a new partition and a "
                "new prereg version (use --dev for a non-counted run)"
            )
        if look.get("event") == "complete":
            return f"run {run_id} is already complete: its look is counted; use another --run-id"
    return None


def _write_prereg(
    directory: RunDirectory,
    *,
    config: CaspConfig,
    loaded: LoadedTasks,
    pins_registry: str,
    prompt_sha256: str,
    interpreter: str,
    look: dict[str, JsonValue],
) -> None:
    """Create ``prereg.json`` (frozen header) or append one look; ``looks[]`` only ever grows."""
    path = _prereg_path(directory)
    if path.is_file():
        data = _read_prereg(path)
        looks = cast("list[Any]", data.get("looks", []))
        looks.append(look)
        data["looks"] = looks
    else:
        data = {
            "format": PREREG_FORMAT,
            "tasks": loaded.name,
            "task_set_sha256": loaded.file_sha256,
            "task_manifest_sha256": loaded.manifest_sha256,
            "gold_manifest_sha256": loaded.gold_manifest_sha256,
            "registry_sha256": pins_registry,
            "prompt_sha256": prompt_sha256,
            "interpreter_version": interpreter,
            "primary_system": PRIMARY_SYSTEM,
            "required_systems": list(REQUIRED_SYSTEMS),
            "thresholds": THRESHOLDS,
            "looks": [look],
        }
    _write_atomic(path, _canonical(data))


# --------------------------------------------------------------------------- prompts
@casp_app.command("prompts")
@_guarded
def prompts_cmd(
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="configs/casp (default: the repository's).")
    ] = None,
    index_name: Annotated[
        str | None, typer.Option("--index-name", help="Index of the SDK reference.")
    ] = None,
    show: Annotated[bool, typer.Option("--show", help="Print the rendered system prompt.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
    task_params: Annotated[
        bool,
        typer.Option(
            "--task-params",
            help="Also print the B4 variant 'task params' (supplementary run, D-099): the "
            "structured params of the task are shown to B4. Changes no pin.",
        ),
    ] = False,
) -> None:
    """Print the prompt set (P and B4) with its sha256 pins and token estimates. No model."""
    from robosearch.casp.bench.b4 import B4_HINT_VERSION, load_b4_prompt
    from robosearch.casp.generate import REPAIR_TEXT_VERSION
    from robosearch.casp.registry import RegistryError, load_prompt
    from robosearch.casp.runtime import interpreter_version
    from robosearch.settings import get_settings

    settings = get_settings()
    config = _load_config(config_dir if config_dir is not None else _default_config_dir(settings))
    try:
        rendered = load_prompt(config.config_dir, index_name=index_name)
    except RegistryError as exc:
        raise _stop(EXIT_ERROR, f"cannot render the prompt: {exc}") from exc
    payload: dict[str, JsonValue] = {
        **rendered.pins(),
        "reference_tokens_estimate": rendered.reference_tokens_estimate,
        "prompt_tokens_estimate": rendered.prompt_tokens_estimate,
        "generator_config_sha256": config.generator_sha256,
        "budgets_sha256": config.budgets_sha256,
        "interpreter_version": interpreter_version(),
        "repair_text_version": REPAIR_TEXT_VERSION,
    }
    try:
        b4 = load_b4_prompt(config.config_dir, config.registry, index_name=rendered.index_name)
    except RegistryError:
        b4 = None
    if b4 is not None:
        payload["b4_prompt_version"] = b4.prompt_version
        payload["b4_prompt_sha256"] = b4.prompt_sha256
        payload["b4_hint_version"] = B4_HINT_VERSION
    if task_params:
        payload["b4_task_params"] = True
    if as_json:
        if show:
            payload["prompt_text"] = rendered.text
        _echo_json(payload)
        return
    for key in (
        "prompt_version",
        "index_name",
        "registry_sha256",
        "reference_sha256",
        "prompt_sha256",
        "generator_config_sha256",
        "budgets_sha256",
        "interpreter_version",
        "repair_text_version",
        "b4_prompt_version",
        "b4_prompt_sha256",
        "b4_hint_version",
        "b4_task_params",
        "reference_tokens_estimate",
        "prompt_tokens_estimate",
    ):
        if key in payload:
            typer.echo(f"{key}: {payload[key]}")
    typer.echo(f"examples: {', '.join(rendered.example_ids)}")
    if show:
        typer.echo("")
        typer.echo(rendered.text.rstrip("\n"))


# --------------------------------------------------------------------------- dry-run
@casp_app.command("dry-run")
@_guarded
def dry_run_cmd(
    tasks: Annotated[TaskSet, typer.Option("--tasks", help="Task set.")],
    system: Annotated[SystemName, typer.Option("--system", help="System: B1, B4, P or O.")],
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
    p8_dir: Annotated[
        Path | None, typer.Option("--p8-dir", help="Task and gold pins (data/reports/p8).")
    ] = None,
    gen_tps: Annotated[
        float, typer.Option("--assume-gen-tps", min=0.1, help="Assumed generation tokens/s.")
    ] = _ASSUMED_GEN_TPS,
    prefill_tps: Annotated[
        float, typer.Option("--assume-prefill-tps", min=0.1, help="Assumed prefill tokens/s.")
    ] = _ASSUMED_PREFILL_TPS,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    task_params: Annotated[
        bool,
        typer.Option(
            "--task-params",
            help="System B4 only: show the structured params of the task (the supplementary "
            "variant, D-099; a new partition).",
        ),
    ] = False,
) -> None:
    """Estimate generation calls, tokens and seconds for a system on a task set. No model.

    The speeds are ASSUMPTIONS (the 7B has not been measured yet, P8-PB); pass your own.
    """
    from robosearch.casp.generate import params_block
    from robosearch.casp.registry import estimate_tokens, load_prompt
    from robosearch.settings import get_settings

    if task_params and system.value != "B4":
        raise _usage("--task-params applies to system B4 only")
    settings = get_settings()
    config = _load_config(config_dir if config_dir is not None else _default_config_dir(settings))
    loaded = load_tasks(tasks.value, _p8_dir(settings, p8_dir), config.budgets)
    n = len(loaded.tasks)
    gen = config.generator
    prompt_tokens = load_prompt(config.config_dir).prompt_tokens_estimate
    task_tokens = [
        estimate_tokens(t.text_en) for t in loaded.tasks
    ]  # the EN text; JA is longer in tokens
    sys_name = system.value
    calls_min = calls_max = 0
    prefill_tokens = 0
    gen_tokens_max = 0
    notes: list[str] = []
    if sys_name == "O":
        notes.append("no model: the oracle policies are hand-written")
    elif sys_name == "P":
        calls_min, calls_max = n, n * (1 + gen.repair_rounds)
        # one prompt per attempt; a repair round adds the observation (capped) to the prompt
        prefill_tokens = n * prompt_tokens + sum(task_tokens)
        prefill_tokens += n * gen.repair_rounds * (gen.observation_token_cap + gen.max_new_tokens)
        gen_tokens_max = calls_max * gen.max_new_tokens
        notes.append("worst case assumes every task uses every repair round")
    elif sys_name == "B1":
        calls_min, calls_max = 0, n
        prefill_tokens = n * 600
        gen_tokens_max = n * 200
        notes.append("B1 = the existing rule router (an LLM only as fallback) + orchestrator")
    else:  # B4
        per_task = [
            int(loaded.raw_budgets.get(t.task_id, {}).get("llm_calls_max", 8)) for t in loaded.tasks
        ]
        calls_min, calls_max = n, sum(per_task)
        prefill_tokens = calls_max * (prompt_tokens // 2 + gen.observation_token_cap)
        gen_tokens_max = calls_max * 200
        notes.append("B4 = one tool call per turn; calls bounded by llm_calls_max of each task")
        if task_params:
            prefill_tokens += sum(
                estimate_tokens(params_block(t.params)) * pc
                for t, pc in zip(loaded.tasks, per_task, strict=True)
            )
            notes.append(
                "task_params: the structured params of the task are shown to B4 (supplementary "
                "variant, D-099; its own partition)"
            )
    seconds_max = prefill_tokens / prefill_tps + gen_tokens_max / gen_tps
    payload: dict[str, object] = {
        "tasks": tasks.value,
        "system": sys_name,
        "n_tasks": n,
        "generation_calls_min": calls_min,
        "generation_calls_max": calls_max,
        "prefill_tokens_max": prefill_tokens,
        "generated_tokens_max": gen_tokens_max,
        "seconds_max_estimate": round(seconds_max, 1),
        "assumed_generation_tokens_per_sec": gen_tps,
        "assumed_prefill_tokens_per_sec": prefill_tps,
        "estimate_basis": "generator.yaml and the prompt token estimate; speeds are assumed",
        "api_cost_usd": 0.0,
        "notes": notes,
    }
    if task_params:
        payload["task_params"] = True
    if as_json:
        _echo_json(payload)
        return
    typer.echo(f"tasks: {tasks.value} ({n})  system: {sys_name}")
    if task_params:
        typer.echo("task params: on (B4 sees the structured params of each task)")
    typer.echo(f"generation calls: {calls_min} to {calls_max}")
    typer.echo(f"prefill tokens (max): {prefill_tokens}  generated tokens (max): {gen_tokens_max}")
    typer.echo(
        f"seconds (max, assumed {gen_tps:g} gen tok/s and {prefill_tps:g} prefill tok/s): "
        f"{seconds_max:.0f}"
    )
    typer.echo("api cost: 0 USD (local and mock tiers only)")
    for note in notes:
        typer.echo(f"note: {note}")


# --------------------------------------------------------------------------- run
@casp_app.command("run")
@_guarded
def run_cmd(
    tasks: Annotated[TaskSet, typer.Option("--tasks", help="Task set: casp-dev or casp-v1.")],
    system: Annotated[SystemName, typer.Option("--system", help="System: B1, B4, P or O.")],
    run_id: Annotated[str, typer.Option("--run-id", help="Run id (directory casp-<id>).")],
    policies_dir: Annotated[
        Path | None, typer.Option("--policies-dir", help="System O: <task_id>.policy files.")
    ] = None,
    task_id: Annotated[
        list[str] | None, typer.Option("--task-id", help="Run only these tasks (repeatable).")
    ] = None,
    seed: Annotated[int, typer.Option("--seed", min=0)] = 0,
    index_name: Annotated[
        str | None, typer.Option("--index-name", help="Index (default: generator.yaml).")
    ] = None,
    corpus_run_id: Annotated[
        str | None, typer.Option("--corpus-run-id", help="Catalog run (default: index corpus).")
    ] = None,
    language: Annotated[
        str, typer.Option("--language", help="Objective language: en or ja.")
    ] = "en",
    mock: Annotated[
        bool, typer.Option("--mock", help="Hermetic: refuse any local model (mock-tier rows only).")
    ] = False,
    no_embedders: Annotated[
        bool, typer.Option("--no-embedders", help="Skip the vector legs (all systems alike).")
    ] = False,
    dev: Annotated[
        bool, typer.Option("--dev", help="casp-v1: a non-counted run (recorded as dev).")
    ] = False,
    ablation: Annotated[
        list[str] | None,
        typer.Option(
            "--ablation",
            help="System P on casp-dev only: A1 (workspace off) or A8 (repair off); repeatable. "
            "A changed option set is another partition.",
        ),
    ] = None,
    task_params: Annotated[
        bool,
        typer.Option(
            "--task-params",
            help="System B4 only: also show the structured params of the task (the same block "
            "as P; the supplementary variant, D-099). A new partition; on casp-v1 it needs "
            "--dev (never a counted look).",
        ),
    ] = False,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
    p8_dir: Annotated[Path | None, typer.Option("--p8-dir")] = None,
) -> None:
    """Run a system on a task set against the real corpus and write the run directory.

    Resumable: a task with a stored result is skipped, so the same command continues a stopped
    run (create a file named STOP in the run directory to halt before the next task). Exit
    codes: see ``robosearch casp --help`` (4 = a second scored casp-v1 run, 7 = index busy).
    """
    from robosearch.casp.lang import RunLimits, ValidatorLimits
    from robosearch.casp.registry import load_prompt
    from robosearch.casp.runtime import interpreter_version
    from robosearch.casp.runtime_dir import ExecutionConfig, ResumeMismatchError, RunDirectory
    from robosearch.casp.session import (
        DriverContext,
        PrepareRequest,
        SystemNotImplementedError,
    )
    from robosearch.settings import get_settings

    settings = get_settings()
    _checked_name(run_id, "--run-id")
    lang: Literal["en", "ja"]
    if language == "en":
        lang = "en"
    elif language == "ja":
        lang = "ja"
    else:
        raise _usage("--language must be en or ja")
    config = _load_config(config_dir if config_dir is not None else _default_config_dir(settings))
    loaded = load_tasks(tasks.value, _p8_dir(settings, p8_dir), config.budgets)
    selected = _select(loaded, task_id)
    if loaded.name == SCORED_SET and not dev and len(selected) != len(loaded.tasks):
        raise _usage(
            f"a counted look runs the whole {SCORED_SET} set; --task-id needs --dev "
            "(a non-counted run)"
        )
    sys_name = system.value
    if task_params and sys_name != "B4":
        raise _usage(f"--task-params applies to system B4 only, not to {sys_name}")
    if task_params and loaded.name == SCORED_SET and not dev:
        raise _usage(
            f"--task-params on {SCORED_SET} needs --dev: the supplementary variant is never "
            "a counted look"
        )
    index = index_name if index_name is not None else config.generator.index_name
    ablations = tuple(sorted(set(ablation or ())))
    if ablations and loaded.name == SCORED_SET:
        raise _usage(f"the ablations {', '.join(ablations)} run on casp-dev only (ADR-0024 D-13)")

    with contextlib.ExitStack() as stack:
        policy_generator: PolicyGenerator | None = None
        if sys_name in ("P", "B4"):
            policy_generator = POLICY_GENERATOR_BUILDER(settings, mock)
            stack.callback(policy_generator.close)
        try:
            generator_pins = SYSTEM_PREPARE[sys_name](
                PrepareRequest(
                    system=sys_name,
                    tasks=selected,
                    config_dir=config.config_dir,
                    generator=config.generator,
                    mock=mock,
                    policies_dir=policies_dir,
                    policy_generator=policy_generator,
                    ablations=ablations,
                    index_name=index,
                    task_params=task_params,
                )
            )
        except SystemNotImplementedError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(EXIT_USAGE) from exc
        if policy_generator is not None and not mock:
            _heavy_generator_notice()
        session = stack.enter_context(
            contextlib.closing(
                _open_session(
                    settings,
                    index_name=index,
                    corpus_run_id=corpus_run_id,
                    config=config,
                    seed=seed,
                    with_embedders=not no_embedders,
                    mock=mock,
                )
            )
        )
        wiring = _wiring(session, config)
        options_sha = _options_sha(generator_pins.options, wiring)
        partition = _partition_id(generator_pins, _sdk8(config, index), options_sha)
        if loaded.name == SCORED_SET and not dev:
            reason = _refusal_reason(
                settings.runs_dir,
                run_id=run_id,
                system=sys_name,
                partition_id=partition,
                task_set_sha=loaded.file_sha256,
            )
            if reason is not None:
                typer.echo(f"error: refused: {_scrub(reason)}", err=True)
                raise typer.Exit(EXIT_PREREG_REFUSED)
        pins = session.manifest_pins(
            registry_sha256=config.registry_sha256,
            prompt_version=generator_pins.prompt_version,
            model_id=generator_pins.model_id,
            options_sha256=options_sha,
            partition_id=partition,
            model_revision=generator_pins.model_revision,
        )
        execution = ExecutionConfig.of(ValidatorLimits(), RunLimits(), config.budgets.default)
        try:
            directory = RunDirectory.create(
                settings.runs_dir, run_id, pins=pins, execution=execution
            )
            directory.write_tasks(selected)
        except ResumeMismatchError as exc:
            raise _stop(
                EXIT_ERROR,
                f"run {run_id} exists with another {exc.pin}; use another --run-id",
            ) from exc
        info = _run_info(
            sys_name, loaded, selected, session, generator_pins, wiring, lang, mock, dev, partition
        )
        _write_run_info(directory, info)
        prompt_sha = load_prompt(config.config_dir, index_name=index).prompt_sha256
        if loaded.name == SCORED_SET:
            _write_prereg(
                directory,
                config=config,
                loaded=loaded,
                pins_registry=config.registry_sha256,
                prompt_sha256=prompt_sha,
                interpreter=interpreter_version(),
                look={
                    "event": "start",
                    "system": sys_name,
                    "model_id": generator_pins.model_id,
                    "partition_id": partition,
                    "task_set_sha256": loaded.file_sha256,
                    "run_id": run_id,
                    "date": _today(),
                    "dev": dev,
                },
            )
        typer.echo(f"run: {run_id}  system: {sys_name}  tasks: {loaded.name} ({len(selected)})")
        typer.echo(f"partition: {partition}")
        if task_params:
            typer.echo("task params: on (B4 sees the structured params of each task)")
        typer.echo(
            f"index: {index}  catalog run: {session.corpus_run_id}  snapshot: "
            f"{session.snapshot_count} episodes ({session.snapshot_sha256[:12]})"
        )
        typer.echo(
            f"reranker: {session.reranker.reranker_id}"
            + (f" (fallback: {session.reranker.note})" if session.reranker.fallback else "")
            + f"  embedders: {'cpu' if session.embedders else 'none'}"
        )
        context = DriverContext(
            system=sys_name,
            session=session,
            run_dir=directory,
            tasks=selected,
            execution=execution,
            registry=config.registry,
            generator=config.generator,
            config_dir=config.config_dir,
            language=lang,
            mock=mock,
            progress=lambda line: typer.echo(f"task {line}"),
            policies_dir=policies_dir,
            raw_budgets=loaded.raw_budgets,
            policy_generator=policy_generator,
            ablations=ablations,
            abandoned_wait_sec=ABANDONED_WAIT_SEC,
            task_params=task_params,
        )
        report = SYSTEM_DRIVERS[sys_name](context)
        done = len(directory.result_task_ids())
        typer.echo(
            f"executed: {report.executed}  resumed (skipped): {report.skipped_resumed}  "
            f"results stored: {done}/{len(selected)}"
        )
        for note in report.notes:
            typer.echo(f"note: {note}")
        if report.abandoned_threads > 0:
            typer.echo(
                f"incomplete: {report.abandoned_threads} primitive call(s) abandoned at the "
                "deadline still run; the run stopped so that no other task shares the "
                "orchestrator with them; run again to resume in a fresh process"
            )
            raise typer.Exit(EXIT_INCOMPLETE)
        if report.stopped or done < len(selected):
            typer.echo("incomplete: stopped before every task had a result; run again to resume")
            raise typer.Exit(EXIT_INCOMPLETE)
        if loaded.name == SCORED_SET:
            _write_prereg(
                directory,
                config=config,
                loaded=loaded,
                pins_registry=config.registry_sha256,
                prompt_sha256=prompt_sha,
                interpreter=interpreter_version(),
                look={
                    "event": "complete",
                    "system": sys_name,
                    "model_id": generator_pins.model_id,
                    "partition_id": partition,
                    "task_set_sha256": loaded.file_sha256,
                    "run_id": run_id,
                    "date": _today(),
                    "dev": dev,
                },
            )
            typer.echo(
                f"look recorded in {PREREG_FILE} ({'dev, not counted' if dev else 'scored'})"
            )


def _run_info(
    system: str,
    loaded: LoadedTasks,
    selected: Sequence[TaskRecord],
    session: CaspSession,
    generator_pins: GeneratorPins,
    wiring: Mapping[str, JsonValue],
    language: str,
    mock: bool,
    dev: bool,
    partition: str,
) -> dict[str, JsonValue]:
    return {
        "format": RUN_INFO_FORMAT,
        "system": system,
        "tasks": loaded.name,
        "task_set_sha256": loaded.file_sha256,
        "task_ids": [t.task_id for t in selected],
        "index_name": session.index_name,
        "corpus_run_id": session.corpus_run_id,
        "language": language,
        "mock": mock,
        "dev": dev,
        "embedders": session.embedders,
        "partition_id": partition,
        "generator_options": cast("JsonValue", dict(generator_pins.options)),
        "wiring": dict(wiring),
    }


def _write_run_info(directory: RunDirectory, info: dict[str, JsonValue]) -> None:
    path = directory.path / RUN_INFO_FILE
    data = _canonical(info)
    if path.is_file():
        stored = _read_json_object(path, "run info")
        for key in ("system", "tasks", "task_set_sha256", "partition_id", "embedders"):
            if stored.get(key) != info.get(key):
                raise _stop(EXIT_ERROR, f"the stored run has another {key}; use another --run-id")
        return  # a resume keeps the first record (the checks above refuse a different run)
    _write_atomic(path, data)


# --------------------------------------------------------------------------- status
def _open_run(settings: Settings, run_id: str) -> RunDirectory:
    from robosearch.casp.runtime_dir import RunDirectory, RunDirError

    _checked_name(run_id, "--run-id")
    try:
        return RunDirectory.open(settings.runs_dir, run_id)
    except RunDirError as exc:
        raise _stop(EXIT_ERROR, f"no CaSP run {run_id!r}: {exc}") from exc


def _execute_end_events(directory: RunDirectory, task_id: str) -> list[dict[str, JsonValue]]:
    return [
        dict(e.data)
        for e in directory.read_trace(task_id)
        if e.event == "execute" and e.data.get("phase") == "end"
    ]


@casp_app.command("status")
@_guarded
def status_cmd(
    run_id: Annotated[str, typer.Option("--run-id")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Counts, cost and error classes of a run. Never prints results or gold (no peeking)."""
    from robosearch.settings import get_settings

    settings = get_settings()
    directory = _open_run(settings, run_id)
    tasks = directory.read_tasks()
    done = directory.result_task_ids()
    terminations: Counter[str] = Counter()
    error_classes: Counter[str] = Counter()
    for task_id in done:
        result = directory.read_result(task_id)
        if result is not None:
            terminations[result.termination_reason] += 1
        for event in _execute_end_events(directory, task_id):
            cls = event.get("error_class")
            if isinstance(cls, str):
                error_classes[cls] += 1
    costs = directory.read_costs()
    totals: dict[str, float] = {}
    for record in costs:
        for key, value in record.items():
            if key != "task_id" and isinstance(value, int | float) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0.0) + value
    info = _read_run_info_optional(directory)
    prereg = _prereg_path(directory)
    looks = len(_read_prereg(prereg).get("looks", [])) if prereg.is_file() else 0
    payload: dict[str, JsonValue] = {
        "run_id": directory.run_id,
        "system": info.get("system") if info else None,
        "tasks_set": info.get("tasks") if info else None,
        "partition_id": directory.manifest.pins.partition_id,
        "tasks_in_run": len(tasks),
        "results_stored": len(done),
        "remaining": len(tasks) - len(done),
        "termination_reasons": dict(sorted(terminations.items())),
        "error_classes": dict(sorted(error_classes.items())),
        "cost": {k: round(v, 6) for k, v in sorted(totals.items())},
        "stop_requested": directory.stop_requested(),
        "looks_recorded": looks,
    }
    if as_json:
        _echo_json(payload)
        return
    typer.echo(
        f"run: {payload['run_id']}  system: {payload['system']}  set: {payload['tasks_set']}"
    )
    typer.echo(f"partition: {payload['partition_id']}")
    typer.echo(
        f"tasks: {payload['tasks_in_run']}  results: {payload['results_stored']}  "
        f"remaining: {payload['remaining']}"
    )
    typer.echo(f"termination reasons: {_counts_text(terminations)}")
    typer.echo(f"error classes: {_counts_text(error_classes)}")
    cost = cast("dict[str, float]", payload["cost"])
    typer.echo(
        f"cost: wall_sec {cost.get('wall_sec', 0.0):g}  primitive_calls "
        f"{cost.get('primitive_calls', 0):g}  generated_tokens {cost.get('generated_tokens', 0):g}"
    )
    typer.echo(f"stop requested: {'yes' if payload['stop_requested'] else 'no'}")


def _counts_text(counter: Counter[str]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(counter.items())) or "none"


def _read_run_info_optional(directory: RunDirectory) -> dict[str, Any]:
    path = directory.path / RUN_INFO_FILE
    if not path.is_file():
        return {}
    return _read_json_object(path, "run info")


# --------------------------------------------------------------------------- replay
@casp_app.command("replay")
@_guarded
def replay_cmd(
    run_id: Annotated[str, typer.Option("--run-id")],
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
    mock: Annotated[bool, typer.Option("--mock", help="Refuse any local model.")] = False,
) -> None:
    """Re-execute the stored policies through a fresh session (no model call) and compare digests.

    A differing pin (index, snapshot, registry, interpreter, reranker or options) refuses the
    replay and names the pin (exit 5); a differing result digest is exit 1.
    """
    from robosearch.casp.runtime_dir import ReplayRefusedError, replay_run
    from robosearch.settings import get_settings

    settings = get_settings()
    directory = _open_run(settings, run_id)
    info = _read_run_info(directory)
    config = _load_config(config_dir if config_dir is not None else _default_config_dir(settings))
    stored = directory.manifest.pins
    with contextlib.closing(
        _open_session(
            settings,
            index_name=str(info["index_name"]),
            corpus_run_id=str(info["corpus_run_id"]),
            config=config,
            seed=stored.seed,
            with_embedders=bool(info["embedders"]),
            mock=mock,
        )
    ) as session:
        wiring = _wiring(session, config)
        options_sha = _options_sha(cast("dict[str, object]", info["generator_options"]), wiring)
        sdk8 = _sdk8(config, session.index_name)
        slug, prompt = stored.partition_id.split("__")[:2]
        partition = f"{slug}__{prompt}__{sdk8}__{options_sha[:8]}"
        factory = session.replay_factory(
            {
                "registry_sha256": config.registry_sha256,
                "options_sha256": options_sha,
                "partition_id": partition,
            }
        )
        try:
            report = replay_run(directory, env_factory=factory)
        except ReplayRefusedError as exc:
            typer.echo(f"error: replay refused: pin {exc.pin} differs", err=True)
            raise typer.Exit(EXIT_REFUSED) from exc
    for outcome in report.outcomes:
        extra = f" ({outcome.reason})" if outcome.reason else ""
        typer.echo(f"task {outcome.task_id}: {outcome.status}{extra}")
    typer.echo(
        f"digests equal: {report.matches}  differ: {len(report.mismatches)}  "
        f"skipped: {len(report.skipped)}"
    )
    if report.mismatches:
        raise typer.Exit(EXIT_ERROR)
    if not report.ok:
        typer.echo("error: nothing was replayable", err=True)
        raise typer.Exit(EXIT_ERROR)


# --------------------------------------------------------------------------- report
def _funnel(directory: RunDirectory, task_ids: Sequence[str]) -> dict[str, JsonValue]:
    with_cell = validated = executed_ok = non_empty = 0
    for task_id in task_ids:
        if directory.cells_of(task_id):
            with_cell += 1
        events = directory.read_trace(task_id)
        if any(e.event == "validate" and e.data.get("ok") is True for e in events):
            validated += 1
        ends = [e for e in events if e.event == "execute" and e.data.get("phase") == "end"]
        if any(e.data.get("ok") is True for e in ends):
            executed_ok += 1
        result = directory.read_result(task_id)
        if result is not None and (
            result.items or (result.table is not None and result.table.rows)
        ):
            non_empty += 1
    return {
        "tasks": len(task_ids),
        "with_cell": with_cell,
        "validated": validated,
        "executed_ok": executed_ok,
        "non_empty_result": non_empty,
    }


def build_report(directory: RunDirectory) -> dict[str, JsonValue]:
    """The deterministic report of a run directory (a pure function of its stored files; no gold,
    no wall clock, no absolute path)."""
    pins = directory.manifest.pins
    info = _read_run_info_optional(directory)
    tasks = directory.read_tasks()
    done = directory.result_task_ids()
    terminations: Counter[str] = Counter()
    error_classes: Counter[str] = Counter()
    per_task: list[JsonValue] = []
    costs = {str(r["task_id"]): r for r in directory.read_costs()}
    for task_id in done:
        result = directory.read_result(task_id)
        if result is None:
            continue
        terminations[result.termination_reason] += 1
        ends = _execute_end_events(directory, task_id)
        cls = next((e.get("error_class") for e in reversed(ends)), None)
        if isinstance(cls, str):
            error_classes[cls] += 1
        cost = costs.get(task_id, {})
        per_task.append(
            {
                "task_id": task_id,
                "termination_reason": result.termination_reason,
                "error_class": cls if isinstance(cls, str) else None,
                "policy_id": result.policy_id,
                "result_digest": result.result_digest(),
                "primitive_calls": cost.get("primitive_calls"),
                "wall_sec": cost.get("wall_sec"),
            }
        )
    totals: dict[str, float] = {}
    for record in costs.values():
        for key, value in record.items():
            if key != "task_id" and isinstance(value, int | float) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0.0) + value
    body: dict[str, JsonValue] = {
        "format": "casp-report-v1",
        "run_id": directory.run_id,
        "system": info.get("system"),
        "tasks_set": info.get("tasks"),
        "partition_id": pins.partition_id,
        "pins": {
            "index_manifest_hash": pins.index_manifest_hash,
            "catalog_run_id": pins.catalog_run_id,
            "corpus_fingerprint": pins.corpus_fingerprint,
            "episode_snapshot_sha256": pins.episode_snapshot_sha256,
            "registry_sha256": pins.registry_sha256,
            "interpreter_version": pins.interpreter_version,
            "prompt_version": pins.prompt_version,
            "model_id": pins.model_id,
            "options_sha256": pins.options_sha256,
            "seed": pins.seed,
        },
        "funnel": _funnel(directory, [t.task_id for t in tasks]),
        "termination_reasons": dict(sorted(terminations.items())),
        "error_classes": dict(sorted(error_classes.items())),
        "cost": {k: round(v, 6) for k, v in sorted(totals.items())},
        "per_task": sorted(per_task, key=lambda r: str(cast("dict[str, Any]", r)["task_id"])),
    }
    body["report_sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
    return body


def _score_directory(
    directory: RunDirectory,
    *,
    p8_dir: Path,
    gold_dir: Path,
    config_dir: Path,
    duplicates_violate_unique: bool = True,
) -> dict[str, JsonValue]:
    """Score a run directory against a gold directory (the ONLY code path that opens a gold file).

    The frozen tasks come from ``p8_dir`` (strict loader: pins, unknown fields), the gold from
    ``gold_dir`` (pinned per task by ``gold_ref``); both are read now, at run time.
    """
    from robosearch.casp.bench.gold import GoldError, GoldReader
    from robosearch.casp.bench.scorers import ScorerConfigError, ScorerGoldError
    from robosearch.casp.bench.scoring import ScoreRunError, score_run
    from robosearch.casp.bench.tasks import TaskFileError, load_task_set

    info = _read_run_info(directory)
    config = _load_config(config_dir)
    try:
        loaded = load_task_set(str(info.get("tasks")), p8_dir, config.budgets)
        report = score_run(
            directory,
            loaded,
            GoldReader(gold_dir),
            system=cast("str | None", info.get("system")),
            duplicates_violate_unique=duplicates_violate_unique,
        )
    except (TaskFileError, GoldError, ScoreRunError, ScorerConfigError, ScorerGoldError) as exc:
        raise _stop(EXIT_ERROR, f"cannot score: {exc}") from exc
    return report.to_record()


def _default_score_hook(
    directory: RunDirectory, tasks: Sequence[TaskRecord], p8_dir: Path
) -> dict[str, JsonValue]:
    """The hook of ``report --score``: the gold of ``<p8_dir>/gold``."""
    from robosearch.settings import get_settings

    del tasks  # the run directory holds them; the scorer re-reads the frozen set
    return _score_directory(
        directory,
        p8_dir=p8_dir,
        gold_dir=p8_dir / "gold",
        config_dir=_default_config_dir(get_settings()),
    )


SCORE_HOOK: Callable[[RunDirectory, Sequence[TaskRecord], Path], dict[str, JsonValue]] | None = (
    _default_score_hook
)
"""``report --score`` reads the gold through this hook only (``None`` disables scoring)."""


def _complete_systems(runs_dir: Path, task_set_sha: str) -> set[str]:
    return {
        str(look["system"])
        for _d, look in _ledger_looks(runs_dir)
        if look.get("event") == "complete"
        and not look.get("dev")
        and look.get("task_set_sha256") == task_set_sha
    }


def _look_gate(settings: Settings, info: Mapping[str, Any]) -> None:
    """Refuse (exit 5) scoring casp-v1 until the look ledger says every system is complete."""
    if info.get("tasks") != SCORED_SET:
        return
    have = _complete_systems(settings.runs_dir, str(info.get("task_set_sha256")))
    missing = [s for s in REQUIRED_SYSTEMS if s not in have]
    if missing:
        raise _refused(
            f"scoring {SCORED_SET} needs every system complete in the look ledger; "
            f"missing: {', '.join(missing)}. The gold stays unread"
        )


@casp_app.command("report")
@_guarded
def report_cmd(
    run_id: Annotated[str, typer.Option("--run-id")],
    score: Annotated[
        bool, typer.Option("--score", help="Score against gold (casp-dev; casp-v1 after the look).")
    ] = False,
    write: Annotated[
        bool, typer.Option("--write", help="Write report.json into the run dir.")
    ] = False,
    p8_dir: Annotated[Path | None, typer.Option("--p8-dir")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Offline, deterministic report of a run (funnel, calls, seconds, termination reasons).

    Reads no gold unless ``--score`` is given (gold of ``<p8-dir>/gold``). ``--score`` is refused on
    casp-v1 until the look ledger says B1, B4, P and O are all complete (exit 5); ``casp score``
    takes the gold directory explicitly.
    """
    from robosearch.settings import get_settings

    settings = get_settings()
    directory = _open_run(settings, run_id)
    info = _read_run_info_optional(directory)
    if score:
        _look_gate(settings, info)
        if SCORE_HOOK is None:
            typer.echo("error: scoring is disabled (no score hook)", err=True)
            raise typer.Exit(EXIT_USAGE)
    report = build_report(directory)
    if score and SCORE_HOOK is not None:
        report["scores"] = SCORE_HOOK(directory, directory.read_tasks(), _p8_dir(settings, p8_dir))
        report.pop("report_sha256", None)
        report["report_sha256"] = hashlib.sha256(_canonical(report)).hexdigest()
    if write:
        target = directory.path / "report.json"
        data = _canonical(report)
        if target.is_file() and target.read_bytes() != data:
            raise _stop(EXIT_ERROR, "report.json exists with other bytes; it is never replaced")
        _write_atomic(target, data)
    if as_json:
        _echo_json(report)
        return
    funnel = cast("dict[str, int]", report["funnel"])
    typer.echo(f"run: {report['run_id']}  system: {report['system']}  set: {report['tasks_set']}")
    typer.echo("funnel: " + "  ".join(f"{k}={v}" for k, v in funnel.items()))
    reasons = Counter(cast("dict[str, int]", report["termination_reasons"]))
    classes = Counter(cast("dict[str, int]", report["error_classes"]))
    typer.echo(f"termination reasons: {_counts_text(reasons)}")
    typer.echo(f"error classes: {_counts_text(classes)}")
    cost = cast("dict[str, float]", report["cost"])
    typer.echo(
        f"calls: {cost.get('primitive_calls', 0):g}  seconds: {cost.get('wall_sec', 0.0):g}  "
        f"steps: {cost.get('steps', 0):g}"
    )
    typer.echo(f"report sha256: {report['report_sha256']}")


# --------------------------------------------------------------------------- score
class DuplicateRule(StrEnum):
    VIOLATE = "violate"
    IGNORE = "ignore"


def _score_lines(record: Mapping[str, Any]) -> list[str]:
    """The text table of a score report: one line per task, then the summary."""
    lines = [
        f"run: {record['run_id']}  system: {record['system']}  set: {record['tasks_set']}",
        f"partition: {record['partition_id']}",
        f"gold manifest sha256: {str(record['gold_manifest_sha256'])[:12]}",
        f"{'task':<14}{'class':<6}{'pass':<6}{'score':>7}{'calls':>7}{'shown':>7}"
        f"{'gen_tok':>9}{'wall_s':>8}  termination",
    ]
    for row in cast("list[dict[str, Any]]", record["rows"]):
        account = cast("dict[str, Any]", row["account"])
        lines.append(
            f"{row['task_id']:<14}{row['class']:<6}{'yes' if row['passed'] else 'NO':<6}"
            f"{row['score']:>7.3f}{account['primitive_calls']:>7}{account['tokens_shown']:>7}"
            f"{account['generated_tokens']:>9}{account['wall_sec']:>8.1f}  "
            f"{account['termination_reason'] or 'no result'}"
        )
    summary = cast("dict[str, Any]", record["summary"])
    overall = cast("dict[str, Any]", summary["overall"])
    lines.append(
        f"overall: {overall['passed']}/{overall['n']} passed  "
        f"(rate {overall['pass_rate']:.3f}, mean score {overall['mean_score']:.3f})"
    )
    for task_class, group in cast("dict[str, dict[str, Any]]", summary["by_class"]).items():
        lines.append(
            f"  {task_class}: {group['passed']}/{group['n']}  mean {group['mean_score']:.3f}"
        )
    pool = cast("dict[str, Any]", summary["h1_pool_t3_to_t7"])
    lines.append(f"T3 to T7 (H1 pool): {pool['passed']}/{pool['n']}")
    lines.append(f"score digest: {record['digest']}")
    return lines


@casp_app.command("score")
@_guarded
def score_cmd(
    run_id: Annotated[str, typer.Option("--run-id")],
    gold_dir: Annotated[
        Path, typer.Option("--gold-dir", help="The gold directory (read now, never embedded).")
    ],
    write: Annotated[
        bool, typer.Option("--write", help="Write score.json into the run dir (never replaced).")
    ] = False,
    p8_dir: Annotated[Path | None, typer.Option("--p8-dir", help="Frozen tasks.")] = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
    t5_duplicates: Annotated[
        DuplicateRule,
        typer.Option(
            "--t5-duplicates",
            help="T5 rule for a repeated id: violate (the explicit unique_ids constraint, "
            "default) or ignore (sets everywhere).",
        ),
    ] = DuplicateRule.VIOLATE,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Score a finished run against a gold directory: a per-task table and a summary.

    Deterministic (the same run directory, tasks and gold give the same bytes). On casp-v1 it is
    refused (exit 5) until the look ledger says B1, B4, P and O are all complete; casp-dev is free.
    The diagnostics hold counts only, never a gold value.
    """
    from robosearch.settings import get_settings

    settings = get_settings()
    directory = _open_run(settings, run_id)
    info = _read_run_info(directory)
    _look_gate(settings, info)
    record = _score_directory(
        directory,
        p8_dir=_p8_dir(settings, p8_dir),
        gold_dir=gold_dir,
        config_dir=config_dir if config_dir is not None else _default_config_dir(settings),
        duplicates_violate_unique=t5_duplicates is DuplicateRule.VIOLATE,
    )
    if write:
        target = directory.path / "score.json"
        data = _canonical(record)
        if target.is_file() and target.read_bytes() != data:
            raise _stop(EXIT_ERROR, "score.json exists with other bytes; it is never replaced")
        _write_atomic(target, data)
    if as_json:
        _echo_json(record)
        return
    for line in _score_lines(record):
        typer.echo(line)
