"""Simulated-user sessions against the API and the ``eta`` fit (ADR-0008 D-9, task P4-08).

A run drives the REAL API through an injected :class:`ApiTransport` (``ltr`` never imports ``api``):
in-process that is a ``TestClient`` over ``create_app(settings)`` with ``base_url`` on a loopback
host. The server records impressions and feature logs itself; the simulator only searches and posts
``/v1/feedback``. Two streams (``_simulation/sessions.py``): feedback sessions (the retrain data)
and randomised top-k swap sessions (the eta sample, no events). Everything the simulated user is
(``ClickModel``, ``eta_true`` included) goes into the session manifest; training reads the eta
report and never ``eta_true``.

Files under ``<data_dir>`` (``configs/ltr/simulator.yaml``)::

    reports/p4/sim/<run-id>/{run.json, journal.jsonl, manifest.json}
    reports/p4/eta/<run-id>.json

Runs are deterministic under the configuration (for the same index and served models) and
resumable: running the same command again finishes the missing sessions.

Command line (``main``; the in-process transport is a :data:`TransportOpener`, given as
``--transport module:callable`` or injected as ``open_transport=``)::

    uv run --no-sync python scripts/heavy_lock.py -- env OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \\
        uv run --no-sync python -m robosearch.ltr.simulation run --transport <module:callable>
    uv run --no-sync python -m robosearch.ltr.simulation fit-eta --run-id <id>
    uv run --no-sync python -m robosearch.ltr.simulation verify --run-id <id>

Exit codes: 0 done; 1 the run or its log verification failed (``verify``: also an unknown run id,
or a run with no query to check); 2 usage; 3 the swap sample gave no usable ``eta`` or one outside
the acceptance tolerance of the run's ``eta_true``.

For the training build (P4-06): :func:`load_seed_episode_ids` over the run directories of EVERY
simulated run that wrote into the logs, and :func:`propensity_from_eta_report`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Final, cast

from robosearch.ltr._labels.tier1_config import (
    GENERATOR_VERSION,
    Tier1Config,
    load_tier1_config,
)
from robosearch.ltr._labels.tier1_config import config_sha256 as tier1_config_sha256
from robosearch.ltr._labels.tier1_table import SegmentTable, load_corpus_table
from robosearch.ltr._labels.tier3_clicks import ClickModel
from robosearch.ltr._labels.tier3_config import Tier3Config, load_tier3_config
from robosearch.ltr._logging.config import load_logger_config
from robosearch.ltr._simulation.config import (
    SimulatorConfig,
    SimulatorConfigError,
    config_sha256,
    default_simulator_config_path,
    load_simulator_config,
    with_overrides,
)
from robosearch.ltr._simulation.eta import (
    EtaFit,
    EtaReport,
    EtaReportError,
    fit_eta,
    propensity_from_eta_report,
    rank_counts,
    read_eta_report,
    write_eta_report,
)
from robosearch.ltr._simulation.journal import (
    DESCRIPTOR_FILE,
    SessionJournal,
    SessionManifest,
    SwapSession,
    canonical_sha256,
    check_or_write_descriptor,
    load_seed_episode_ids,
    load_session_manifest,
    read_journal,
)
from robosearch.ltr._simulation.manifest import write_session_manifest
from robosearch.ltr._simulation.sessions import (
    STREAM_CODES,
    Progress,
    Stream,
    StreamContext,
    run_feedback_stream,
    run_swap_stream,
)
from robosearch.ltr._simulation.transport import (
    ApiTransport,
    ReplyLike,
    ServerSnapshot,
    SimulationError,
    read_server_snapshot,
)
from robosearch.ltr._simulation.verify import LogVerification, verify_session_logs
from robosearch.ltr._simulation.world import GradeBook, PlanOf, build_query_pool, default_plan_of
from robosearch.schemas import RankingProfile, feature_spec_hash
from robosearch.settings import Settings, get_settings
from robosearch.storage.lake_paths import LakePaths

__all__ = [
    "STREAMS",
    "ApiTransport",
    "EtaFit",
    "EtaReport",
    "EtaReportError",
    "LogVerification",
    "ReplyLike",
    "SessionManifest",
    "SetupBuilder",
    "SimulationError",
    "SimulationResult",
    "SimulationSetup",
    "SimulatorConfig",
    "SimulatorConfigError",
    "TransportOpener",
    "build_setup",
    "default_run_id",
    "fit_eta_for_run",
    "load_seed_episode_ids",
    "load_session_manifest",
    "load_simulator_config",
    "main",
    "propensity_from_eta_report",
    "read_eta_report",
    "run_simulation",
    "verify_run",
    "verify_session_logs",
    "with_overrides",
]

STREAMS: Final[tuple[Stream, ...]] = ("feedback", "swap")
DESCRIPTOR_SCHEMA: Final[str] = "robosearch-sim-run-v1"
_RUN_ID_CHARS: Final[frozenset[str]] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)
_EXIT_FAILED: Final[int] = 1
_EXIT_USAGE: Final[int] = 2
_EXIT_ETA: Final[int] = 3

TransportOpener = Callable[[Settings, str], AbstractContextManager[ApiTransport]]
"""``(settings, index_name)`` opens the API for one run (feature log and feedback on); leaving the
context must flush the server's logs (app shutdown)."""


@dataclass(frozen=True, eq=False)
class SimulationSetup:
    """Everything a run is made of except the server."""

    config: SimulatorConfig
    click_model: ClickModel
    table: SegmentTable
    tier1: Tier1Config
    tier3: Tier3Config
    plan_of: PlanOf
    run_id: str
    run_dir: Path
    eta_report_path: Path


SetupBuilder = Callable[[Settings, SimulatorConfig, float | None, str | None], SimulationSetup]


@dataclass(frozen=True, eq=False)
class SimulationResult:
    """The outcome of one :func:`run_simulation` invocation."""

    manifest: SessionManifest
    problems: tuple[str, ...]
    eta: EtaFit | None
    """The fit of every counted swap session so far (``None``: the swap stream did not run)."""
    eta_report_sha256: str | None
    eta_within_tolerance: bool | None
    """``abs(eta - eta_true) <= tolerance`` (``None`` without a usable fit)."""


def default_run_id(config: SimulatorConfig, eta_true: float) -> str:
    return f"sim-s{config.seed}-eta{eta_true:g}-{config_sha256(config)[:8]}"


def _check_run_id(run_id: str) -> str:
    if not run_id or run_id.startswith(".") or not set(run_id) <= _RUN_ID_CHARS:
        raise SimulationError("a run id holds letters, digits, '.', '_' and '-' only")
    return run_id


def build_setup(
    settings: Settings,
    config: SimulatorConfig | None = None,
    eta_true: float | None = None,
    run_id: str | None = None,
    *,
    table: SegmentTable | None = None,
    plan_of: PlanOf | None = None,
    tier1: Tier1Config | None = None,
    tier3: Tier3Config | None = None,
) -> SimulationSetup:
    """The production setup: the corpus table and waveforms from the lake, the repository configs.

    ``eta_true`` defaults to ``ClickModel().eta_true``; ``table`` / ``plan_of`` are injection points
    for tests.
    """
    cfg = config or load_simulator_config()
    t1 = tier1 or load_tier1_config()
    t3 = tier3 or load_tier3_config()
    model = ClickModel() if eta_true is None else replace(ClickModel(), eta_true=float(eta_true))
    if not t3.propensity.eta_min <= model.eta_true <= t3.propensity.eta_max:
        raise SimulationError(
            f"eta_true {model.eta_true} is outside "
            f"[{t3.propensity.eta_min}, {t3.propensity.eta_max}]"
        )
    if cfg.feedback.long_play_max_sec < t3.min_play_sec:
        raise SimulationError("feedback.long_play_max_sec is below tier3 min_play_sec")
    lake = LakePaths.from_settings(settings)
    if table is None:
        table = load_corpus_table(
            lake, cfg.corpus, phase_min_overlap_frac=t1.phase_min_overlap_frac
        )
    rid = _check_run_id(run_id or default_run_id(cfg, model.eta_true))
    return SimulationSetup(
        config=cfg,
        click_model=model,
        table=table,
        tier1=t1,
        tier3=t3,
        plan_of=plan_of or default_plan_of(lake),
        run_id=rid,
        run_dir=settings.data_dir / cfg.output_root / rid,
        eta_report_path=settings.data_dir / cfg.eta_report_root / f"{rid}.json",
    )


def _preflight(snapshot: ServerSnapshot, setup: SimulationSetup, streams: Collection[str]) -> None:
    expected = setup.config.corpus
    if snapshot.corpus_name != expected or setup.table.corpus != expected:
        raise SimulationError(
            f"corpus mismatch: configured {expected!r}, table {setup.table.corpus!r}, "
            f"served index {snapshot.corpus_name!r}"
        )
    if snapshot.feature_spec_hash != feature_spec_hash():
        raise SimulationError("the served index was built with another FEATURE_SPEC")
    if "feedback" in streams and not (
        snapshot.feedback_enabled and snapshot.usable_for_training and snapshot.logger_enabled
    ):
        raise SimulationError(
            "the server cannot record training feedback (feedback and the feature log must both "
            "be on; see /v1/health)"
        )


def run_simulation(
    transport: ApiTransport,
    setup: SimulationSetup,
    *,
    streams: Collection[Stream] = STREAMS,
    progress: Progress | None = None,
) -> SimulationResult:
    """Run (or finish) the requested streams against ``transport`` and write the manifest.

    With the swap stream the eta report is (re)written from every swap session of the run. Raises
    :class:`SimulationError` when the server cannot be used, refuses events or too many searches
    fail; the journal and an ``incomplete`` manifest remain and the same call resumes.

    The server writes impressions and feature logs asynchronously: verify them
    (:func:`verify_session_logs`) after the server flushed, e.g. after its shutdown.
    """
    wanted = tuple(s for s in STREAMS if s in set(streams))
    if not wanted or len(wanted) != len(set(streams)):
        raise SimulationError(f"streams must be a non-empty subset of {list(STREAMS)}")
    cfg = setup.config
    start = read_server_snapshot(transport)
    _preflight(start, setup, wanted)
    pool = build_query_pool(
        setup.table,
        setup.tier1,
        profiles=sorted({*cfg.feedback.profiles, *cfg.swap.profiles}),
        per_profile=cfg.queries_per_profile,
        seed=cfg.query_seed,
        n_folds=setup.tier3.splits.n_folds,
        fold_seed=setup.tier3.splits.seed,
    )
    descriptor = _descriptor(setup, start, pool)
    check_or_write_descriptor(setup.run_dir, descriptor)
    records = read_journal(setup.run_dir)
    problems: list[str] = []
    finished = False
    try:
        with SessionJournal(setup.run_dir) as journal:
            context = StreamContext(
                config=cfg,
                click_model=setup.click_model,
                min_play_sec=setup.tier3.min_play_sec,
                pool=pool,
                grades=GradeBook(setup.table, setup.tier1),
                plan_of=setup.plan_of,
                transport=transport,
                journal=journal,
                records=records,
                progress=progress,
            )
            if "feedback" in wanted:
                run_feedback_stream(context)
            if "swap" in wanted:
                run_swap_stream(context)
        end = read_server_snapshot(transport)
        lost = {
            k: v - start.counters.get(k, 0)
            for k, v in end.counters.items()
            if v > start.counters.get(k, 0)
        }
        if lost and "feedback" in wanted:
            problems.append(f"the server lost log records during the run: {lost}")
        finished = True
    finally:
        document = write_session_manifest(
            setup.run_dir,
            descriptor,
            streams=wanted,
            problems=problems,
            interrupted=not finished,
        )
    manifest = load_session_manifest(setup.run_dir)
    fit: EtaFit | None = None
    sha: str | None = None
    within: bool | None = None
    if "swap" in wanted:
        fit, sha = fit_eta_for_run(setup.run_dir, setup.eta_report_path)
        if fit.status == "ok" and fit.eta is not None:
            within = abs(fit.eta - setup.click_model.eta_true) <= cfg.eta.tolerance
    assert manifest.sha256 == document["manifest_sha256"]
    return SimulationResult(manifest, tuple(problems), fit, sha, within)


def _descriptor(
    setup: SimulationSetup,
    server: ServerSnapshot,
    pool: Mapping[RankingProfile, Sequence[Any]],
) -> dict[str, Any]:
    """The identity of a run (``run.json``); also the head of the session manifest."""
    cfg = setup.config
    ids = {p.value: [q.query_id for q in queries] for p, queries in pool.items()}
    return {
        "schema": DESCRIPTOR_SCHEMA,
        "run_id": setup.run_id,
        "corpus": {
            "name": setup.table.corpus,
            "table_fingerprint": setup.table.fingerprint,
            "n_segments": setup.table.n_segments,
            "n_episodes": setup.table.n_episodes,
        },
        "server": server.identity(),
        "tier1": {
            "generator_version": GENERATOR_VERSION,
            "config_sha256": tier1_config_sha256(setup.tier1),
            "query_seed": cfg.query_seed,
            "train_queries": {p: len(v) for p, v in sorted(ids.items())},
            "train_query_ids_sha256": hashlib.sha256(
                json.dumps(ids, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        },
        "split": {
            "n_folds": setup.tier3.splits.n_folds,
            "seed": setup.tier3.splits.seed,
            "seed_episode_fold": "train",
        },
        "click_model": asdict(setup.click_model),
        "min_play_sec": setup.tier3.min_play_sec,
        "config": cfg.model_dump(mode="json"),
        "config_sha256": config_sha256(cfg),
        "seeds": {"run": cfg.seed, "query": cfg.query_seed, "streams": dict(STREAM_CODES)},
    }


def fit_eta_for_run(run_dir: Path, report_path: Path) -> tuple[EtaFit, str]:
    """Fit ``eta`` on the counted swap sessions of a run and write its report.

    The estimator settings are the run's own (``run.json``). Returns the fit and the report sha256;
    the report content depends only on the run directory, so a refit rewrites the same bytes.
    """
    descriptor_path = run_dir / DESCRIPTOR_FILE
    if not descriptor_path.is_file():
        raise SimulationError(f"no {DESCRIPTOR_FILE} in the run directory")
    descriptor = cast("dict[str, Any]", json.loads(descriptor_path.read_text(encoding="utf-8")))
    cfg = SimulatorConfig.model_validate(descriptor["config"])
    manifest = load_session_manifest(run_dir)
    counted = sorted(
        (r for r in read_journal(run_dir) if isinstance(r, SwapSession) and r.counted),
        key=lambda r: r.attempt,
    )
    ranks = [r.r for r in counted if r.r is not None]
    impressions, clicks = rank_counts(ranks, [r.clicked for r in counted], cfg.swap.max_rank)
    fit = fit_eta(
        impressions, clicks, cfg.eta, bootstrap_seed=(cfg.seed, STREAM_CODES["bootstrap"])
    )
    sha = write_eta_report(
        report_path,
        fit,
        {
            "run_id": manifest.run_id,
            "corpus": manifest.corpus,
            "manifest_sha256": manifest.sha256,
            "run_seed": cfg.seed,
            "config_sha256": config_sha256(cfg),
            "swap_sha256": canonical_sha256([[r.attempt, r.r, r.clicked] for r in counted]),
        },
    )
    return fit, sha


def verify_run(
    settings: Settings, run_dir: Path, *, timeout_sec: float, poll_sec: float = 1.0
) -> LogVerification:
    """:func:`verify_session_logs` over the data directory's logs, retried until it passes or
    ``timeout_sec`` is over (the server's log writers are asynchronous). A journal without a query
    to check fails at once."""
    search_root = settings.data_dir / load_logger_config().log_root
    deadline = time.monotonic() + timeout_sec
    while True:
        result = verify_session_logs(run_dir, settings.feedback_logs_dir, search_root)
        if result.ok or result.nothing_to_verify or time.monotonic() >= deadline:
            return result
        time.sleep(poll_sec)


# ------------------------------------------------------------------------------------ CLI
def _load_opener(spec: str) -> TransportOpener:
    module_name, sep, attribute = spec.partition(":")
    if not sep or not module_name or not attribute:
        raise SimulationError("--transport must be module:callable")
    try:
        target: object = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise SimulationError(f"cannot load --transport ({type(exc).__name__}: {exc})") from None
    if not callable(target):
        raise SimulationError("--transport does not name a callable")
    return cast("TransportOpener", target)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robosearch.ltr.simulation")
    parser.add_argument("--config", type=Path, default=None, help="simulator.yaml override")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run (or resume) sessions against the API")
    run.add_argument(
        "--transport", default=None, help="module:callable(settings, index_name) -> transport"
    )
    run.add_argument("--run-id", default=None)
    run.add_argument("--eta-true", type=float, default=None, help="default: ClickModel().eta_true")
    run.add_argument("--streams", default=",".join(STREAMS), help="feedback,swap")
    run.add_argument("--corpus", default=None)
    run.add_argument("--index-name", default=None)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--feedback-sessions", type=int, default=None, help="per profile")
    run.add_argument("--swap-impressions", type=int, default=None)
    run.add_argument("--no-verify", action="store_true", help="skip the log join verification")
    for name, text in (
        ("fit-eta", "refit eta from a run's swap sessions and rewrite the report"),
        ("verify", "join a run's sessions with the server logs"),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("--run-id", required=True)
    return parser


def _emit(payload: Mapping[str, Any]) -> None:
    print(json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False))


def _eta_summary(fit: EtaFit) -> dict[str, Any]:
    return {
        "status": fit.status,
        "eta": fit.eta,
        "se_eta": fit.se_eta,
        "c": fit.c,
        "impressions": fit.n_impressions,
        "min_per_rank_seen": min(fit.impressions),
    }


def _show_progress(stream: Stream, finished: int, planned: int) -> None:
    if finished % 200 == 0 or finished == planned:
        print(f"[{stream}] {finished}/{planned}", file=sys.stderr, flush=True)


def main(
    argv: Sequence[str] | None = None,
    *,
    open_transport: TransportOpener | None = None,
    settings: Settings | None = None,
    setup_builder: SetupBuilder | None = None,
) -> int:
    """``python -m robosearch.ltr.simulation {run,fit-eta,verify}`` (see the module docstring).

    ``open_transport`` (how a CLI above ``ltr`` wires the API in) replaces ``--transport``;
    ``setup_builder`` replaces :func:`build_setup`.
    """
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        resolved = settings or get_settings()
        config = load_simulator_config(args.config or default_simulator_config_path())
        if args.command != "run":
            run_dir = resolved.data_dir / config.output_root / _check_run_id(args.run_id)
            if args.command == "fit-eta":
                report = resolved.data_dir / config.eta_report_root / f"{args.run_id}.json"
                fit, sha = fit_eta_for_run(run_dir, report)
                _emit({"eta_fit": _eta_summary(fit), "eta_report_sha256": sha})
                return 0 if fit.status == "ok" else _EXIT_ETA
            if not (run_dir / DESCRIPTOR_FILE).is_file():
                raise SimulationError(
                    f"unknown run id {args.run_id!r}: no {DESCRIPTOR_FILE} in its run directory"
                )
            check = verify_run(resolved, run_dir, timeout_sec=0.0)
            _emit({"verification": check.to_json()})
            return 0 if check.ok else _EXIT_FAILED

        streams = tuple(s.strip() for s in str(args.streams).split(",") if s.strip())
        if not streams or not set(streams) <= set(STREAMS):
            print(f"--streams must name {', '.join(STREAMS)}", file=sys.stderr)
            return _EXIT_USAGE
        opener = open_transport
        if opener is None:
            if args.transport is None:
                print(
                    "no transport: pass --transport module:callable (or call main with "
                    "open_transport=)",
                    file=sys.stderr,
                )
                return _EXIT_USAGE
            opener = _load_opener(args.transport)
        config = with_overrides(
            config,
            corpus=args.corpus,
            index_name=args.index_name,
            seed=args.seed,
            feedback_sessions=args.feedback_sessions,
            swap_impressions=args.swap_impressions,
        )
        build: SetupBuilder = setup_builder or build_setup
        setup = build(resolved, config, args.eta_true, args.run_id)
        with opener(resolved, setup.config.index_name) as transport:
            result = run_simulation(
                transport,
                setup,
                streams=cast("tuple[Stream, ...]", streams),
                progress=_show_progress,
            )
        summary: dict[str, Any] = {
            "run_id": setup.run_id,
            "status": result.manifest.status,
            "problems": list(result.problems),
            "sessions": result.manifest.raw["sessions"],
            "manifest_sha256": result.manifest.sha256,
            "behaviour_sha256": result.manifest.behaviour_sha256,
        }
        code = 0 if result.manifest.status == "complete" else _EXIT_FAILED
        if result.eta is not None:
            summary["eta_fit"] = _eta_summary(result.eta)
            summary["eta_report_sha256"] = result.eta_report_sha256
            summary["eta_true"] = setup.click_model.eta_true
            summary["eta_within_tolerance"] = result.eta_within_tolerance
        if not args.no_verify:
            check = verify_run(resolved, setup.run_dir, timeout_sec=setup.config.verify_timeout_sec)
            summary["verification"] = check.to_json()
            if not check.ok:
                code = _EXIT_FAILED
        if code == 0 and result.eta is not None and result.eta_within_tolerance is not True:
            code = _EXIT_ETA
        _emit(summary)
        return code
    except (SimulationError, SimulatorConfigError, EtaReportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
