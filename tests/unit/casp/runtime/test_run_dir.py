"""The run directory: layout, manifest pins, resume checks, immutability, no absolute paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from robosearch.casp.lang import RunLimits, ValidatorLimits
from robosearch.casp.runtime_dir import (
    ExecutionConfig,
    ResumeMismatchError,
    RunDirectory,
    RunDirError,
    diff_pins,
    objective_from_task,
)
from robosearch.casp.runtime_trace import MemoryTraceSink
from robosearch.schemas import ManifestPins, PolicyResult, TraceEvent

from ._support import (
    REPO_ROOT,
    default_budget,
    demo_pins,
    make_world,
    new_run_dir,
    run_task,
    task_record,
)

pytestmark = pytest.mark.unit

T2 = """
def policy(ctx, objective):
    eps = ctx.episodes(robot_model="franka_panda")
    groups = ctx.group_by(eps, keys=["task_type"])
    t = ctx.table(groups, n=ctx.count(), rate=ctx.rate("task_success"))
    return ctx.result(table=t, stop="objective_satisfied")
"""
EXECUTION = ExecutionConfig.of(ValidatorLimits(), RunLimits(), default_budget())


def test_the_directory_is_named_casp_run_id_under_runs_dir_and_has_the_layout(
    tmp_path: Path,
) -> None:
    directory = new_run_dir(tmp_path, "dev1")
    assert directory.path == tmp_path / "casp-dev1" and directory.run_id == "dev1"
    assert (directory.path / "manifest.json").is_file()
    for sub in ("cells", "traces", "results"):
        assert (directory.path / sub).is_dir()
    manifest = json.loads((directory.path / "manifest.json").read_text())
    assert manifest["format"] == "casp-run-manifest-v1" and manifest["run_id"] == "dev1"
    pins = manifest["pins"]
    for key in (
        "index_manifest_hash",
        "catalog_run_id",
        "corpus_fingerprint",
        "episode_snapshot_count",
        "episode_snapshot_sha256",
        "registry_sha256",
        "interpreter_version",
        "prompt_version",
        "model_id",
        "options_sha256",
        "embedder_device",
        "seed",
        "partition_id",
    ):
        assert key in pins, key
    assert pins["interpreter_version"].startswith("policypy-1+")
    assert pins["episode_snapshot_count"] == 72 and pins["embedder_device"] == "cpu"


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".hidden", "x" * 80, "a b"])
def test_run_ids_cannot_escape_the_runs_dir(tmp_path: Path, bad: str) -> None:
    with pytest.raises(RunDirError):
        RunDirectory.path_of(tmp_path, bad)


def test_resume_with_the_same_pins_opens_the_same_run(tmp_path: Path) -> None:
    first = new_run_dir(tmp_path)
    again = new_run_dir(tmp_path)
    assert again.path == first.path and again.manifest == first.manifest
    assert RunDirectory.open(tmp_path, "t1").manifest == first.manifest
    assert RunDirectory.open(first.path).run_id == "t1"
    with pytest.raises(RunDirError):
        RunDirectory.open(tmp_path / "nowhere")


@pytest.mark.parametrize(
    ("pin", "value"),
    [
        ("index_manifest_hash", "d" * 64),
        ("episode_snapshot_sha256", "e" * 64),
        ("registry_sha256", "f" * 64),
        ("prompt_version", "casp-gen-v2"),
        ("model_id", "other-model"),
        ("seed", 99),
        ("interpreter_version", "policypy-1+0000000000000000"),
    ],
)
def test_a_resume_with_another_pin_is_refused_and_names_the_pin(
    tmp_path: Path, pin: str, value: object
) -> None:
    new_run_dir(tmp_path)
    env = make_world().env
    other = demo_pins(env, **{pin: value})
    with pytest.raises(ResumeMismatchError) as info:
        RunDirectory.create(tmp_path, "t1", pins=other, execution=EXECUTION)
    assert info.value.pin == pin
    assert diff_pins(demo_pins(env), other) == pin


def test_a_resume_with_other_limits_is_refused(tmp_path: Path) -> None:
    new_run_dir(tmp_path)
    other = ExecutionConfig.of(ValidatorLimits(), RunLimits(), default_budget(rows=5))
    with pytest.raises(ResumeMismatchError) as info:
        RunDirectory.create(tmp_path, "t1", pins=demo_pins(make_world().env), execution=other)
    assert info.value.pin == "execution"


def test_execution_config_round_trips_the_limits() -> None:
    cfg = ExecutionConfig.of(
        ValidatorLimits(max_depth=9), RunLimits(max_steps=1234), default_budget()
    )
    again = ExecutionConfig.model_validate_json(cfg.model_dump_json())
    assert again.validator_limits() == ValidatorLimits(max_depth=9)
    assert again.interpreter_limits() == RunLimits(max_steps=1234)


def test_tasks_are_written_once_and_a_different_set_is_refused(tmp_path: Path) -> None:
    directory = new_run_dir(tmp_path)
    tasks = [task_record("task-1"), task_record("task-2")]
    directory.write_tasks(tasks)
    directory.write_tasks(tasks)  # idempotent
    assert [t.task_id for t in directory.read_tasks()] == ["task-1", "task-2"]
    with pytest.raises(ResumeMismatchError):
        directory.write_tasks([task_record("task-1")])
    assert objective_from_task(tasks[0]).intent == "aggregate"
    assert objective_from_task(tasks[0], "ja").question.startswith("最も")


def test_a_cell_is_stored_with_the_policy_suffix_and_is_immutable(tmp_path: Path) -> None:
    directory = new_run_dir(tmp_path)
    policy_id = directory.write_cell("task-1", 0, T2)
    path = directory.path / "cells" / "task-1__c0.policy"
    assert path.read_text() == T2 and path.suffix == ".policy"
    assert directory.write_cell("task-1", 0, T2) == policy_id  # same text: fine
    with pytest.raises(RunDirError):
        directory.write_cell("task-1", 0, T2 + "\n# changed\n")
    directory.write_cell("task-1", 1, "def policy(ctx, objective):\n    return ctx.result()\n")
    assert [c for c, _ in directory.cells_of("task-1")] == [0, 1]
    assert directory.read_cell("task-1", 0) == T2
    with pytest.raises(RunDirError):
        directory.read_cell("task-1", 7)
    assert not list(directory.path.rglob("*.py"))  # nothing importable is ever written
    with pytest.raises(RunDirError):
        directory.write_cell("../escape", 0, "x")


def test_a_task_run_leaves_cell_trace_result_and_cost(tmp_path: Path) -> None:
    directory = new_run_dir(tmp_path)
    task = task_record("task-1")
    directory.write_tasks([task])
    run = run_task(directory, task, T2)
    assert run.error_class is None
    result = directory.read_result("task-1")
    assert isinstance(result, PolicyResult) and result == run.result
    raw = (directory.path / "results" / "task-1.json").read_bytes()
    assert raw.endswith(b"\n") and json.loads(raw)["termination_reason"] == "objective_satisfied"
    assert (
        raw
        == json.dumps(
            json.loads(raw), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        + b"\n"
    )  # canonical bytes
    events = directory.read_trace("task-1")
    assert events[0].event == "objective" and events[-1].event == "execute"
    assert all(isinstance(e, TraceEvent) for e in events)
    assert [e.seq for e in events] == list(range(len(events)))
    (cost,) = directory.read_costs()
    assert cost["task_id"] == "task-1" and cost["primitive_calls"] == 6
    assert directory.result_task_ids() == ("task-1",)


def test_a_stored_result_is_immutable(tmp_path: Path) -> None:
    directory = new_run_dir(tmp_path)
    task = task_record("task-1")
    run = run_task(directory, task, T2)
    directory.write_result("task-1", run.result)  # same bytes: fine
    changed = run.result.model_copy(update={"unresolved": ("changed",)})
    with pytest.raises(RunDirError):
        directory.write_result("task-1", changed)
    assert directory.read_result("missing") is None


def test_the_stop_file_halts_a_run_before_its_next_primitive(tmp_path: Path) -> None:
    directory = new_run_dir(tmp_path)
    assert not directory.stop_requested()
    directory.request_stop()
    assert directory.stop_path.name == "STOP" and directory.stop_requested()
    run = run_task(directory, task_record("task-1"), T2)
    assert run.termination_reason == "stopped" and run.stats.primitive_calls == 0
    stop = [e for e in directory.read_trace("task-1") if e.event == "stop"]
    assert stop and stop[0].data["termination_reason"] == "stopped"
    directory.clear_stop()
    assert not directory.stop_requested()


def test_no_record_holds_an_absolute_path_or_a_secret(tmp_path: Path) -> None:
    directory = new_run_dir(tmp_path)
    leaky = """
def policy(ctx, objective):
    x = ctx.episodes(outcome="/Users/someone/data/lake GEMINI_API_KEY=AIzaSyFAKEFAKEFAKEFAKE00")
    return ctx.result(items=[])
"""
    for i, source in enumerate([T2, leaky, "import os\n"]):
        task = task_record(f"task-{i}")
        directory.write_tasks([task_record(f"task-{j}") for j in range(3)])
        run_task(directory, task, source)
    needles = (str(tmp_path), str(REPO_ROOT), "/Users/", "file://", "AIza", "GEMINI_API_KEY")
    scanned = 0
    for path in directory.files():
        if path.suffix == ".policy":  # generated source is model text, stored verbatim
            continue
        text = path.read_text(encoding="utf-8")
        scanned += 1
        for needle in needles:
            assert needle not in text, f"{needle!r} in {path.name}"
    assert scanned >= 8


def test_the_trace_of_a_resumed_task_continues_its_numbering(tmp_path: Path) -> None:
    directory = new_run_dir(tmp_path)
    recorder = directory.recorder("task-1", trace_id="t")
    recorder.emit("objective", {"question": "q"})
    recorder.emit("route")
    resumed = directory.recorder("task-1", trace_id="t")
    assert resumed.seq == 2
    resumed.emit("generate")
    assert [e.seq for e in directory.read_trace("task-1")] == [0, 1, 2]
    assert MemoryTraceSink().next_seq == 0


def test_pins_model_is_the_schema_model(tmp_path: Path) -> None:
    assert isinstance(new_run_dir(tmp_path).manifest.pins, ManifestPins)
