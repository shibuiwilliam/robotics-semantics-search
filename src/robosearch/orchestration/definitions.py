"""The Dagster job and schedule (ADR-0017). Needs the ``orchestration`` extra.

One job, one linear chain of four ops (:data:`~robosearch.orchestration.stages.STAGES`), the
in-process executor and no retry: resuming is re-running with the same ``run_id``. The
``pipeline`` resource lives as long as the run and holds the machine-wide heavy-job lock for all
of it, so a second run waits. A stage's process group is empty before the next stage starts, and
the lock is released by closing its descriptor, so a process that escaped a stage and inherited
it keeps the machine locked until it exits. The schedule is created STOPPED.

``dagster dev -m robosearch.orchestration.definitions`` loads :data:`defs`. Dagster's own tools
need ``DAGSTER_HOME=<data dir>/dagster`` (prepared by ``run`` / ``tick``) and
``DAGSTER_DISABLE_TELEMETRY=1``; the job refuses an instance with telemetry enabled or one that
stores compute logs.
"""

import os
import sys
import time
from collections.abc import Generator
from dataclasses import dataclass
from typing import Final

import dagster as dg

from robosearch.orchestration import stages
from robosearch.orchestration.config import OrchestrationConfig, load_orchestration_config
from robosearch.orchestration.home import COMPUTE_LOG_CLASS
from robosearch.orchestration.scrub import scrub, scrub_tail
from robosearch.settings import Settings, get_settings
from robosearch.storage.heavy_lock import HeavyLock

__all__ = [
    "JOB_NAME",
    "SCHEDULE_NAME",
    "build_definitions",
    "build_job",
    "build_schedule",
    "defs",
    "pipeline_resource",
    "run_config_for",
]

JOB_NAME: Final[str] = "robosearch_pipeline"
SCHEDULE_NAME: Final[str] = "robosearch_pipeline_schedule"
_RESOURCE: Final[str] = "pipeline"
_CONFIG_SCHEMA: Final = {
    "run_id": str,
    "pass1": {"config": str, "episodes": int, "seed": int},
    "pass2": {"max_render": int},
    "index": {"index_name": str},
    "schedule": {"cron": str, "timezone": str},
    "heavy_lock_timeout_sec": float,
}


@dataclass(frozen=True)
class _PipelineRun:
    """What the ops share. ``problem`` (scrubbed) says why no stage may start."""

    settings: Settings
    config: OrchestrationConfig | None = None
    lock: HeavyLock | None = None
    problem: str | None = None


def _instance_problem(instance: dg.DagsterInstance | None) -> str | None:
    """Why this Dagster instance must not run the pipeline (ADR-0017, invariant 14)."""
    use = (
        "set DAGSTER_HOME to <data dir>/dagster (prepared by `python -m robosearch.orchestration "
        "run`) and DAGSTER_DISABLE_TELEMETRY=1"
    )
    if instance is None or instance.telemetry_enabled:
        return f"Dagster telemetry is enabled for this instance; {use}"
    if type(instance.compute_log_manager).__name__ != COMPUTE_LOG_CLASS:
        return (
            "this Dagster instance stores compute logs (raw output, absolute paths included); "
            f"it needs {COMPUTE_LOG_CLASS}: {use}"
        )
    return None


@dg.resource(config_schema=_CONFIG_SCHEMA)
def pipeline_resource(context: dg.InitResourceContext) -> Generator[_PipelineRun]:
    """The run's config and the heavy-job lock, held from the first stage to the last.

    A problem is handed to the first op instead of being raised here, so that its (scrubbed)
    text is what the run records.
    """
    # keeps tracebacks with absolute paths out of the event log also under other launchers
    os.environ.setdefault("DAGSTER_REDACT_USER_CODE_ERRORS", "1")
    settings = get_settings()
    config: OrchestrationConfig | None = None
    lock: HeavyLock | None = None
    problem: str | None = None
    try:
        problem = _instance_problem(context.instance)
        if problem is None:
            config = OrchestrationConfig.from_mapping(context.resource_config)
            waiting = HeavyLock(
                settings.heavy_lock_path,
                timeout_sec=config.heavy_lock_timeout_sec,
                label="orchestration",
                command=f"robosearch orchestration run {config.run_id}",
            )
            waiting.acquire()
            lock = waiting
    except Exception as exc:
        problem = scrub(
            f"{type(exc).__name__}: {exc}",
            roots=[settings.data_dir, settings.heavy_lock_path.parent],
        )
    try:
        yield _PipelineRun(settings, config, lock, problem)
    finally:
        if lock is not None:
            # close, never LOCK_UN: a process still holding the inherited descriptor keeps it
            lock.release(unlock=False)


def _echo(line: str) -> None:
    """Live progress on the terminal (already scrubbed; compute logs are not stored)."""
    print(line, file=sys.stderr, flush=True)


def _run_stage(context: dg.OpExecutionContext, stage: str, run: _PipelineRun) -> None:
    config = run.config
    if run.problem is not None or config is None:
        raise dg.Failure(
            description=f"stage {stage} not started: {run.problem}", allow_retries=False
        )
    roots = [run.settings.data_dir]
    argv = " ".join(stages.stage_argv(stage, config))
    context.log.info(scrub(f"stage {stage}: robosearch {argv}", roots=roots))
    started = time.perf_counter()
    try:
        result = stages.run_stage(
            stage,
            config,
            settings=run.settings,
            pass_fds=() if run.lock is None else (run.lock.fileno(),),
            echo=_echo,
        )
    except Exception as exc:
        raise dg.Failure(
            description=scrub(
                f"stage {stage} could not run: {type(exc).__name__}: {exc}", roots=roots
            ),
            allow_retries=False,
        ) from None
    tail = scrub_tail(result.tail)
    metadata = {
        "exit_code": dg.MetadataValue.int(result.returncode),
        "wall_sec": dg.MetadataValue.float(round(time.perf_counter() - started, 3)),
        "output_tail": dg.MetadataValue.text(tail),
    }
    if result.returncode != 0 or result.problem is not None:
        reason = f"exit {result.returncode}"
        if result.problem is not None:
            reason = f"{reason}; {result.problem}"
        raise dg.Failure(
            description=f"stage {stage} failed ({reason}); last output:\n{tail}",
            metadata=metadata,
            allow_retries=False,
        )
    context.add_output_metadata(metadata)


def _stage_op(stage: str, *, first: bool) -> dg.OpDefinition:
    @dg.op(
        name=stage,
        description=f"`robosearch {stage}` as a subprocess",
        ins={} if first else {"after": dg.In(dg.Nothing)},
        required_resource_keys={_RESOURCE},
    )
    def run_stage_op(context: dg.OpExecutionContext) -> None:
        _run_stage(context, stage, getattr(context.resources, _RESOURCE))

    return run_stage_op


def build_job() -> dg.JobDefinition:
    ops = [_stage_op(stage, first=i == 0) for i, stage in enumerate(stages.STAGES)]

    @dg.job(  # pyright: ignore[reportUnknownMemberType]
        name=JOB_NAME,
        description="pass1 -> pass2 -> annotate -> index through the robosearch CLI",
        executor_def=dg.in_process_executor,
        resource_defs={_RESOURCE: pipeline_resource},
    )
    def robosearch_pipeline() -> None:
        previous = ops[0]()
        for op in ops[1:]:
            previous = op(after=previous)

    return robosearch_pipeline


def run_config_for(config: OrchestrationConfig) -> dict[str, object]:
    """The Dagster run config of ``config`` (relative paths and names only)."""
    return {"resources": {_RESOURCE: {"config": config.model_dump(mode="json")}}}


def build_schedule(config: OrchestrationConfig, job: dg.JobDefinition) -> dg.ScheduleDefinition:
    return dg.ScheduleDefinition(
        name=SCHEDULE_NAME,
        job=job,
        cron_schedule=config.schedule.cron,
        execution_timezone=config.schedule.timezone,
        run_config=run_config_for(config),
        default_status=dg.DefaultScheduleStatus.STOPPED,
    )


def build_definitions(config: OrchestrationConfig) -> dg.Definitions:
    job = build_job()
    return dg.Definitions(jobs=[job], schedules=[build_schedule(config, job)])


defs: dg.Definitions = build_definitions(load_orchestration_config(None))
