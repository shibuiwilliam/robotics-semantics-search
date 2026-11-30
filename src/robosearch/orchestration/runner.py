"""``run`` and ``tick``: execute the job once against the persistent instance (ADR-0017).

``dagster`` is imported here only inside the functions, after the Dagster home (telemetry off) has
been prepared. Neither the daemon nor the webserver is started.
"""

from __future__ import annotations

import importlib
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, cast

from robosearch.orchestration.config import OrchestrationConfig
from robosearch.orchestration.home import prepare_dagster_home
from robosearch.settings import Settings, get_settings, install_settings

__all__ = [
    "OrchestrationError",
    "RunSummary",
    "StageOutcome",
    "run_job",
    "tick_schedule",
]


class OrchestrationError(RuntimeError):
    """The run cannot be started (the message holds no absolute path)."""


@dataclass(frozen=True, slots=True)
class StageOutcome:
    stage: str
    status: str
    """``success`` or ``failed``."""
    exit_code: int | None
    """``None``: the command did not run."""
    output_tail: tuple[str, ...] = ()
    message: str | None = None


@dataclass(frozen=True, slots=True)
class RunSummary:
    run_id: str
    dagster_run_id: str
    success: bool
    telemetry_enabled: bool
    nux_enabled: bool
    run_requests: int | None
    """Run requests of the evaluated schedule tick (``None``: not started by a tick)."""
    stages: tuple[StageOutcome, ...]
    """The stages that started, in the order they started."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def lines(self) -> list[str]:
        out = [
            f"orchestration run_id={self.run_id} dagster_run_id={self.dagster_run_id} "
            f"success={str(self.success).lower()}",
            f"telemetry_enabled={str(self.telemetry_enabled).lower()}",
        ]
        if self.run_requests is not None:
            out.append(f"run_requests: {self.run_requests}")
        for stage in self.stages:
            out.append(f"{stage.stage}: {stage.status} (exit {stage.exit_code})")
            if stage.message:
                out.append(stage.message)
        if not self.success and all(s.status == "success" for s in self.stages):
            out.append("the run failed outside the stages (see the output above)")
        return out


def _definitions() -> Any:
    try:
        return importlib.import_module("robosearch.orchestration.definitions")
    except ImportError as exc:
        if not (exc.name or "").startswith("dagster"):
            raise
        raise OrchestrationError(
            "the orchestration extra is not installed: run "
            "`uv sync --extra ml-local --extra orchestration`"
        ) from None


@contextmanager
def _session(settings: Settings) -> Generator[tuple[Any, Any, Any]]:
    """``(dagster, definitions, instance)`` on the prepared home, telemetry verified off."""
    prepare_dagster_home(settings)  # first: before dagster is imported or an instance exists
    definitions = _definitions()
    dagster: Any = importlib.import_module("dagster")
    previous = get_settings()
    install_settings(settings)  # the job's resource reads get_settings()
    try:
        with dagster.DagsterInstance.get() as instance:
            if instance.telemetry_enabled:
                raise OrchestrationError("the Dagster instance has telemetry enabled; refusing")
            yield dagster, definitions, instance
    finally:
        install_settings(previous)


def _stage_outcomes(events: Any) -> tuple[StageOutcome, ...]:
    order: list[str] = []
    outcomes: dict[str, StageOutcome] = {}

    def values(metadata: Any) -> tuple[int | None, tuple[str, ...]]:
        entries = cast("Mapping[str, Any]", metadata or {})
        found: dict[str, Any] = {name: value.value for name, value in entries.items()}
        code = found.get("exit_code")
        tail = str(found.get("output_tail") or "")
        return (None if code is None else int(code)), tuple(tail.splitlines())

    for event in events:
        if event.is_step_start:
            order.append(event.step_key)
        elif event.event_type_value == "STEP_OUTPUT":
            code, tail = values(event.step_output_data.metadata)
            outcomes[event.step_key] = StageOutcome(event.step_key, "success", code, tail)
        elif event.is_step_failure:
            failure = event.step_failure_data.user_failure_data
            code, tail = values(None if failure is None else failure.metadata)
            message = None if failure is None else failure.description
            outcomes[event.step_key] = StageOutcome(event.step_key, "failed", code, tail, message)
    return tuple(outcomes.get(name, StageOutcome(name, "failed", None)) for name in order)


def _summary(
    config: OrchestrationConfig, instance: Any, result: Any, run_requests: int | None
) -> RunSummary:
    return RunSummary(
        run_id=config.run_id,
        dagster_run_id=str(result.run_id),
        success=bool(result.success),
        telemetry_enabled=bool(instance.telemetry_enabled),
        nux_enabled=bool(instance.nux_enabled),
        run_requests=run_requests,
        stages=_stage_outcomes(result.all_events),
    )


def run_job(config: OrchestrationConfig, settings: Settings) -> RunSummary:
    """Execute the pipeline job once with ``config``."""
    with _session(settings) as (_, definitions, instance):
        result = definitions.build_job().execute_in_process(
            run_config=definitions.run_config_for(config),
            instance=instance,
            raise_on_error=False,
        )
        return _summary(config, instance, result, None)


def tick_schedule(
    config: OrchestrationConfig, settings: Settings, *, at: datetime | None = None
) -> RunSummary:
    """Evaluate one schedule tick at ``at`` (default now) and execute its run request."""
    moment = datetime.now(UTC) if at is None else at
    with _session(settings) as (dagster, definitions, instance):
        job = definitions.build_job()
        schedule = definitions.build_schedule(config, job)
        with dagster.build_schedule_context(
            instance=instance, scheduled_execution_time=moment
        ) as context:
            requests = list(schedule.evaluate_tick(context).run_requests or [])
        if len(requests) != 1:
            raise OrchestrationError(
                f"the schedule tick produced {len(requests)} run requests, expected exactly one"
            )
        result = job.execute_in_process(
            run_config=requests[0].run_config,
            tags=requests[0].tags,
            instance=instance,
            raise_on_error=False,
        )
        return _summary(config, instance, result, len(requests))
